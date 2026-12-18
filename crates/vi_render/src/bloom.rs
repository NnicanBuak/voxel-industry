//! Bloom: a mip chain of the HDR scene (see `shaders/bloom.wgsl`), read by the composite pass.
//!
//! Mip 0 is half the scene resolution; each further mip halves again. Downsampling uses a 13-tap
//! filter (Karis-weighted and thresholded on the first step), upsampling a tent filter added onto
//! the next larger mip, so mip 0 ends up holding the whole glow.
use crate::PipelineGate as _;
use crate::wgpu;

const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Number of mips in the chain.
pub(crate) const MIPS: usize = 5;

/// Sizes of the chain for a scene of `source` pixels: mip 0 is half of it, then each mip halves
/// again (rounding down, never below one pixel), exactly as the GPU sizes mip levels.
pub(crate) fn mip_sizes(source: (u32, u32)) -> [(u32, u32); MIPS] {
    let mut sizes = [(1, 1); MIPS];
    let mut size = ((source.0 / 2).max(1), (source.1 / 2).max(1));
    for slot in &mut sizes {
        *slot = size;
        size = ((size.0 / 2).max(1), (size.1 / 2).max(1));
    }
    sizes
}

/// Pipelines shared through the registry.
#[derive(Clone)]
pub(crate) struct BloomPipelines {
    layout: wgpu::BindGroupLayout,
    down_first: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
}

impl BloomPipelines {
    pub(crate) fn compile(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom shader"),
            source: crate::shader_src::wgsl(include_str!("shaders/bloom.wgsl")),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let make = |label, entry, blend| {
            device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
                multiview_mask: None,
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_bloom"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState { format: BLOOM_FORMAT, blend, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                cache,
            })
        };
        Self {
            down_first: make("bloom down (first)", "fs_down_first", None),
            down: make("bloom down", "fs_down", None),
            up: make("bloom up", "fs_up", Some(additive)),
            layout,
        }
    }

    /// Pipelines from the registry when there is one (compiled once), otherwise built directly.
    pub(crate) fn get(device: &wgpu::Device, registry: Option<&crate::ShaderCache>) -> Self {
        let cache = registry.and_then(|registry| registry.pipeline.as_ref());
        match registry {
            Some(registry) => registry.bloom.get_or_init(|| Self::compile(device, cache)).clone(),
            None => Self::compile(device, cache),
        }
    }
}

/// Mip chain textures and the bind groups that read them; rebuilt when the scene size changes.
pub(crate) struct BloomChain {
    views: Vec<wgpu::TextureView>,
    /// `reads[i]` samples mip `i`.
    reads: std::sync::OnceLock<Vec<wgpu::BindGroup>>,
    sampler: wgpu::Sampler,
}

impl BloomChain {
    pub(crate) fn new(device: &wgpu::Device, source: (u32, u32)) -> Self {
        let sizes = mip_sizes(source);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom chain"),
            size: wgpu::Extent3d { width: sizes[0].0, height: sizes[0].1, depth_or_array_layers: 1 },
            mip_level_count: MIPS as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BLOOM_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let views: Vec<_> = (0..MIPS as u32)
            .map(|mip| texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("bloom mip"),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            }))
            .collect();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        Self { views, reads: std::sync::OnceLock::new(), sampler }
    }

    fn read_group(device: &wgpu::Device, pipelines: &BloomPipelines, view: &wgpu::TextureView, sampler: &wgpu::Sampler) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom read"),
            layout: &pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    }

    /// The finished glow (mip 0), sampled by the composite pass.
    pub(crate) fn result(&self) -> &wgpu::TextureView {
        &self.views[0]
    }

    pub(crate) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Builds the chain from `source`, an HDR image of any size.
    pub(crate) fn encode(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, pipelines: &BloomPipelines, source: &wgpu::TextureView) {
        let reads = self.reads.get_or_init(|| self.views.iter().map(|view| Self::read_group(device, pipelines, view, &self.sampler)).collect());
        let source_group = Self::read_group(device, pipelines, source, &self.sampler);
        let draw = |encoder: &mut wgpu::CommandEncoder, label, target: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline,
            group: &wgpu::BindGroup, load: wgpu::LoadOp<wgpu::Color>| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    depth_slice: None,
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
        draw(encoder, "bloom down 0", &self.views[0], &pipelines.down_first, &source_group, clear);
        for mip in 1..MIPS {
            draw(encoder, "bloom down", &self.views[mip], &pipelines.down, &reads[mip - 1], clear);
        }
        for mip in (1..MIPS).rev() {
            draw(encoder, "bloom up", &self.views[mip - 1], &pipelines.up, &reads[mip], wgpu::LoadOp::Load);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_sizes_halve_for_odd_resolutions() {
        assert_eq!(mip_sizes((1001, 563)), [(500, 281), (250, 140), (125, 70), (62, 35), (31, 17)]);
    }

    #[test]
    fn mip_sizes_never_collapse_below_one_pixel() {
        let sizes = mip_sizes((3, 1));
        assert_eq!(sizes, [(1, 1); MIPS]);
        let sizes = mip_sizes((64, 32));
        assert_eq!(sizes, [(32, 16), (16, 8), (8, 4), (4, 2), (2, 1)]);
    }
}
