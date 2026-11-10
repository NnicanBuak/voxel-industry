use crate::PipelineGate as _;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::renderer::{Camera, SceneParams};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PreviewUniforms {
    camera: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    sun: [f32; 4],
    world: [f32; 4],
    screen: [f32; 4],
    earth: [f32; 4],
}

/// Lightweight stand-in image shown while the voxel renderer compiles its pipelines.
pub struct StartupPreview {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
}

impl StartupPreview {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self::new_cached(device, format, None)
    }

    pub fn new_cached(device: &wgpu::Device, format: wgpu::TextureFormat, cache: Option<&crate::ShaderCache>) -> Self {
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("startup preview uniforms"),
            size: std::mem::size_of::<PreviewUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("startup preview layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("startup preview bind group"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let compile = || {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("startup preview shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/startup_preview.wgsl").into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("startup preview pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
                multiview_mask: None,
                label: Some("startup preview pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                cache: cache.and_then(|c| c.pipeline.as_ref()),
            })
        };
        let pipeline = match cache {
            Some(cache) => cache.preview_pipeline(format, compile),
            None => compile(),
        };
        Self {
            pipeline,
            bind_group,
            uniforms,
        }
    }

    pub fn render(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: (u32, u32),
        camera: &Camera,
        scene: &SceneParams,
        center: Vec3,
        radius: f32,
    ) {
        let forward = camera.forward.normalize_or_zero();
        let right = forward.cross(camera.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let uniforms = PreviewUniforms {
            camera: camera.position.extend(0.0).to_array(),
            forward: forward.extend(0.0).to_array(),
            right: right.extend(0.0).to_array(),
            up: up.extend(0.0).to_array(),
            sun: scene
                .sun_dir
                .normalize_or_zero()
                .extend(scene.sun_intensity)
                .to_array(),
            world: center.extend(radius.max(1.0)).to_array(),
            screen: [
                size.0.max(1) as f32,
                size.1.max(1) as f32,
                size.0.max(1) as f32 / size.1.max(1) as f32,
                (camera.fov_y * 0.5).tan(),
            ],
            earth: scene
                .earth_dir
                .normalize_or_zero()
                .extend(scene.earth_radius)
                .to_array(),
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            multiview_mask: None,
            label: Some("startup world preview"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
