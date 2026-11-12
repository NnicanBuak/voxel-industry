//! Temporal anti-aliasing and upscaling of the standard world pass, see `shaders/taa.wgsl`.
//!
//! The scene is rendered at the internal resolution with a sub-pixel camera jitter (Halton 2,3);
//! this pass folds it into a history at the output resolution, reprojecting by camera motion and
//! depth. Off by default (`--taa`), standard path only.
use crate::PipelineGate as _;
use crate::wgpu;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};

const HISTORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Weight of the new frame when the history is valid.
const BLEND: f32 = 0.12;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    prev_view_proj: [[f32; 4]; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    delta: [f32; 4],
    jitter: [f32; 4],
    sizes: [f32; 4],
}

/// Camera of the frame being resolved. `right`/`up` carry the tangent scale like `Frame`.
pub(crate) struct TaaCamera {
    pub view_proj: Mat4,
    pub position: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub near: f32,
}

fn halton(mut index: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

pub(crate) struct Taa {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    history: Option<[wgpu::TextureView; 2]>,
    output_size: (u32, u32),
    /// History slot the next resolve writes; the other slot is read.
    parity: usize,
    frame: u32,
    previous: Option<(Mat4, Vec3)>,
}

impl Taa {
    /// Builds the resolve pipeline and its bind group layout; the pair is shared through the registry.
    pub(crate) fn compile(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        let texture = |binding, depth| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: if depth { wgpu::TextureSampleType::Depth } else { wgpu::TextureSampleType::Float { filterable: false } },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                texture(1, false),
                texture(2, true),
                texture(3, true),
                texture(4, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/taa.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("taa pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
            multiview_mask: None,
            label: Some("taa pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_taa"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_taa"),
                targets: &[Some(wgpu::ColorTargetState { format: HISTORY_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            cache,
        });
        (layout, pipeline)
    }

    pub fn new(device: &wgpu::Device, registry: Option<&crate::ShaderCache>) -> Self {
        let cache = registry.and_then(|registry| registry.pipeline.as_ref());
        let (layout, pipeline) = match registry {
            Some(registry) => registry.taa.get_or_init(|| Self::compile(device, cache)).clone(),
            None => Self::compile(device, cache),
        };
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("taa nearest"), ..Default::default() });
        Self { pipeline, layout, params, sampler, history: None, output_size: (0, 0), parity: 0, frame: 0, previous: None }
    }

    /// Sub-pixel offset of the current frame in internal pixels, each axis in -0.5..0.5.
    pub fn jitter(&self, render_scale: f32) -> Vec2 {
        // Fewer samples per output pixel are needed at full scale than when upscaling.
        let phases = if render_scale < 0.75 { 16 } else { 8 };
        let i = self.frame % phases + 1;
        Vec2::new(halton(i, 2) - 0.5, halton(i, 3) - 0.5)
    }

    fn ensure_history(&mut self, device: &wgpu::Device, output: (u32, u32)) {
        if self.history.is_some() && self.output_size == output {
            return;
        }
        let make = |label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: output.0.max(1), height: output.1.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HISTORY_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        self.history = Some([make("taa history 0"), make("taa history 1")]);
        self.output_size = output;
        self.previous = None;
    }

    /// Drops the history, e.g. after a teleport.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Resolves `scene` into the history slot of this frame. Call after every scene pass.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &TaaCamera,
        jitter: Vec2,
        internal: (u32, u32),
        output: (u32, u32),
        scene: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        viewmodel_depth: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        self.ensure_history(device, output);
        let history = self.history.as_ref().expect("history created above");
        let (prev_vp, delta) = match self.previous {
            Some((vp, pos)) => (vp, camera.position - pos),
            None => (Mat4::IDENTITY, Vec3::ZERO),
        };
        let params = Params {
            prev_view_proj: prev_vp.to_cols_array_2d(),
            cam_fwd: camera.forward.extend(0.0).to_array(),
            cam_right: camera.right.extend(0.0).to_array(),
            cam_up: camera.up.extend(0.0).to_array(),
            delta: delta.extend(camera.near).to_array(),
            jitter: [jitter.x, jitter.y, self.previous.is_some() as u8 as f32, BLEND],
            sizes: [internal.0 as f32, internal.1 as f32, output.0 as f32, output.1 as f32],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("taa inputs"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(viewmodel_depth) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&history[1 - self.parity]) },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            multiview_mask: None,
            label: Some("taa resolve"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                depth_slice: None,
                view: &history[self.parity],
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Resolved image of the last `encode`, at the output resolution.
    pub fn output(&self) -> &wgpu::TextureView {
        &self.history.as_ref().expect("encode ran before")[self.parity]
    }

    /// Composite inputs with the resolved image in place of the scene colour.
    pub fn composite_group(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout, depth: &wgpu::TextureView,
        viewmodel_depth: &wgpu::TextureView, bloom: &wgpu::TextureView, bloom_sampler: &wgpu::Sampler) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite inputs (taa)"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(self.output()) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(viewmodel_depth) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(bloom) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(bloom_sampler) },
            ],
        })
    }

    /// Remembers the unjittered camera of this frame and advances the sequence.
    pub fn finish(&mut self, camera: &TaaCamera) {
        self.previous = Some((camera.view_proj, camera.position));
        self.parity = 1 - self.parity;
        self.frame = self.frame.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_sequence_covers_the_pixel_without_repeats() {
        let points: Vec<(f32, f32)> = (1..=16).map(|i| (halton(i, 2), halton(i, 3))).collect();
        assert!(points.iter().all(|&(x, y)| (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y)));
        for (i, a) in points.iter().enumerate() {
            for b in &points[i + 1..] {
                assert!(a != b);
            }
        }
        assert_eq!(halton(1, 2), 0.5);
        assert!((halton(2, 3) - 2.0 / 3.0).abs() < 1e-6);
    }
}
