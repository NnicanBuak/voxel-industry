use crate::PipelineGate as _;
use crate::{impostor::*, model_gpu::MaterialUniform, Camera, ModelInstance, ModelPbrSettings};

use std::{collections::HashMap, sync::Arc};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct View {
    right: [f32; 4],
    up: [f32; 4],
    direction: [f32; 4],
    rect: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    min: [f32; 4],
    max: [f32; 4],
    views: [View; 6],
    settings: MaterialUniform,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    model: [[f32; 4]; 4],
    inverse: [[f32; 4]; 4],
    normal: [[f32; 4]; 4],
    lod: [f32; 4],
}
struct Batch {
    asset: Arc<ImpostorAsset>,
    texture: wgpu::Texture,
    uniform: wgpu::Buffer,
    instances: wgpu::Buffer,
    group: wgpu::BindGroup,
    capacity: usize,
    count: u32,
    visible: u32,
    crossed: bool,
}
pub(crate) struct ImpostorRenderer {
    layout: wgpu::BindGroupLayout,
    color: Vec<Option<wgpu::RenderPipeline>>,
    pipeline: Box<dyn Fn(&wgpu::Device, u32, u32) -> wgpu::RenderPipeline + Send + Sync>,
    batches: HashMap<usize, Batch>,
    variant: usize,
    pub bytes: u64,
}
impl ImpostorRenderer {
    pub fn new(
        device: &wgpu::Device,
        scene_layout: &wgpu::BindGroupLayout,
        registry: Option<std::sync::Arc<crate::ShaderCache>>,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("impostor atlas and instances"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shared = format!(
            "{}\n{}",
            include_str!("shaders/impostor_dither.wgsl"),
            include_str!("shaders/impostor_surface.wgsl")
        );
        let color_source = format!(
            "const BUILDING_GRID_INV: f32 = {:?};\n{}\n{}\n{shared}\n{}",
            vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
            crate::shader_src::COMMON,
            include_str!("shaders/model_lighting.wgsl"),
            include_str!("shaders/impostor.wgsl")
        );
        let color_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("impostor PBR"),
            source: wgpu::ShaderSource::Wgsl(color_source.into()),
        });
        let scene_layout = scene_layout.clone();
        let batch_layout = layout.clone();
        let cache = registry.as_ref().and_then(|registry| registry.pipeline.as_ref()).cloned();
        let pipeline = move |device: &wgpu::Device, quality, planes| {
            let compile = || {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("impostor"),
                    bind_group_layouts: &[Some(&scene_layout), Some(&batch_layout)],
                    immediate_size: 0,
                });
                let constants = [("QUALITY", quality as f64), ("PLANES", planes as f64)];
                let options = wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                };
                let shader = &color_shader;
                let targets = [Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })];
                device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
                    label: Some("impostor cards"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_card"),
                        buffers: &[],
                        compilation_options: options.clone(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_card"),
                        targets: &targets,
                        compilation_options: options,
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: cache.as_ref(),
                })
            };
            match &registry {
                Some(registry) => {
                    let index = ((quality - 1) * 3 + planes - 1) as usize;
                    registry.impostors[index].get_or_init(|| {
                        let pipeline = compile();
                        registry.save_background();
                        pipeline
                    }).clone()
                }
                None => compile(),
            }
        };
        let color = (0..9).map(|_| None).collect();
        Self {
            layout,
            pipeline: Box::new(pipeline),
            color,
            batches: HashMap::new(),
            variant: 2,
            bytes: 0,
        }
    }
    /// Creates every quality/plane-count pipeline (3 qualities x 1/2/3 planes) in the registry.
    pub(crate) fn precompile_all(&self, device: &wgpu::Device) {
        for quality in 1..=3u32 {
            for planes in 1..=3u32 {
                drop((self.pipeline)(device, quality, planes));
            }
        }
    }
    fn group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        texture: &wgpu::Texture,
        uniform: &wgpu::Buffer,
        instances: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("impostor batch"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instances.as_entire_binding(),
                },
            ],
        })
    }
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cards: &[(ModelInstance, f32)],
        camera: &Camera,
        size: (u32, u32),
        _radius: f32,
        settings: ImpostorLodSettings,
        pbr: ModelPbrSettings,
    ) -> anyhow::Result<()> {
        self.variant = match settings.quality {
            ImpostorQuality::Low => 0,
            ImpostorQuality::Medium => 2,
            ImpostorQuality::High => 4,
        } + if settings.geometry == ImpostorGeometry::TriPlanar {
            1
        } else {
            0
        };
        for batch in self.batches.values_mut() {
            batch.count = 0;
            batch.visible = 0;
        }
        let mut groups: HashMap<usize, (Arc<ImpostorAsset>, Vec<Instance>, u32)> = HashMap::new();
        for (model, weight) in cards {
            let asset = model.asset.impostor().unwrap();
            let key = Arc::as_ptr(asset) as usize;
            let entry = groups
                .entry(key)
                .or_insert_with(|| (asset.clone(), Vec::new(), 0));
            let id = match model.lod {
                ModelLodPolicy::Auto { id } => id,
                _ => 0,
            };
            let pixels = projected_pixels(
                asset.bounds_min,
                asset.bounds_max,
                model.transform,
                camera,
                size,
            );
            let mip = if settings.forced_mip >= 0.0 {
                settings.forced_mip
            } else {
                (asset.mips[0].size as f32 / pixels.max(1.0)).log2()
            }
            .clamp(0.0, (asset.mips.len() - 1) as f32);
            entry.1.push(Instance {
                model: model.transform.to_cols_array_2d(),
                inverse: model.transform.inverse().to_cols_array_2d(),
                normal: model.transform.inverse().transpose().to_cols_array_2d(),
                lod: [
                    *weight,
                    (id & 65535) as f32,
                    mip,
                    model.shadow_only as u8 as f32,
                ],
            });
            if !model.shadow_only {
                entry.2 += 1;
            }
        }
        if !groups.is_empty() && self.color[self.variant].is_none() {
            let quality = (self.variant / 2 + 1) as u32;
            let planes = if self.variant % 2 == 0 { 1 } else { 3 };
            self.color[self.variant] = Some((self.pipeline)(device, quality, planes));
        }
        for (key, (asset, instances, visible)) in groups {
            let extent = asset.bounds_max - asset.bounds_min;
            let crossed = asset.policy.unwrap_or_default().reconstruction_steps > 0
                && crossed_silhouette(extent);
            let crossed_variant = 6 + self.variant / 2;
            if crossed && self.color[crossed_variant].is_none() {
                self.color[crossed_variant] = Some((self.pipeline)(device, (self.variant / 2 + 1) as u32, 2));
            }
            if !self.batches.contains_key(&key) {
                let size = asset.mips[0].size;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("prebaked impostor channels"),
                    size: wgpu::Extent3d {
                        width: size,
                        height: size,
                        depth_or_array_layers: 24,
                    },
                    mip_level_count: asset.mips.len() as u32,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                for (level, mip) in asset.mips.iter().enumerate() {
                    for layer in 0..24 {
                        let channel = layer % 4;
                        let view = layer / 4;
                        let n = (mip.size * mip.size) as usize;
                        let pixels: Vec<[f32; 4]> = mip.texels
                            [view as usize * n..(view as usize + 1) * n]
                            .iter()
                            .map(|p| match channel {
                                0 => p.base,
                                1 => p.normal_depth,
                                2 => p.material,
                                _ => p.emission,
                            })
                            .collect();
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &texture,
                                mip_level: level as u32,
                                origin: wgpu::Origin3d {
                                    x: 0,
                                    y: 0,
                                    z: layer,
                                },
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&pixels),
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(mip.size * 16),
                                rows_per_image: Some(mip.size),
                            },
                            wgpu::Extent3d {
                                width: mip.size,
                                height: mip.size,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
                let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("impostor asset projection"),
                    size: std::mem::size_of::<Uniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let capacity = instances.len().next_power_of_two();
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("impostor instances"),
                    size: (capacity * std::mem::size_of::<Instance>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let group = Self::group(device, &self.layout, &texture, &uniform, &buffer);
                self.batches.insert(
                    key,
                    Batch {
                        crossed,
                        asset: asset.clone(),
                        texture,
                        uniform,
                        instances: buffer,
                        group,
                        capacity,
                        count: 0,
                        visible: 0,
                    },
                );
            }
            let batch = self.batches.get_mut(&key).unwrap();
            if instances.len() > batch.capacity {
                batch.capacity = instances.len().next_power_of_two();
                batch.instances = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("impostor instance growth"),
                    size: (batch.capacity * std::mem::size_of::<Instance>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                batch.group = Self::group(
                    device,
                    &self.layout,
                    &batch.texture,
                    &batch.uniform,
                    &batch.instances,
                );
            }
            let mut material = crate::model_gpu::impostor_material(pbr);
            material.switches[3] = settings.debug_mip as u32;
            let uniform = Uniform {
                min: asset
                    .bounds_min
                    .extend(asset.mips[0].size as f32)
                    .to_array(),
                max: asset.bounds_max.extend(asset.mips.len() as f32).to_array(),
                views: asset.views.map(|v| View {
                    right: v.right.extend(v.half_extent[0]).to_array(),
                    up: v.up.extend(v.half_extent[1]).to_array(),
                    direction: v.direction.extend(asset.policy.unwrap_or_default().reconstruction_steps.min(256) as f32).to_array(),
                    rect: v.rect.map(|v| v as f32),
                }),
                settings: material,
            };
            crate::renderer::note_upload(
                std::mem::size_of::<Uniform>() + instances.len() * std::mem::size_of::<Instance>(),
            );
            queue.write_buffer(&batch.uniform, 0, bytemuck::bytes_of(&uniform));
            queue.write_buffer(&batch.instances, 0, bytemuck::cast_slice(&instances));
            batch.count = instances.len() as u32;
            batch.visible = visible;
            batch.crossed = crossed;
        }
        self.batches
            .retain(|_, b| b.count > 0 || Arc::strong_count(&b.asset) > 1);
        self.bytes = self
            .batches
            .values()
            .map(|b| {
                b.asset.byte_size()
                    + (b.capacity * std::mem::size_of::<Instance>()) as u64
                    + std::mem::size_of::<Uniform>() as u64
            })
            .sum();
        Ok(())
    }
    pub fn stats(&self) -> (u32, u32, u64) {
        (
            self.batches.values().map(|b| b.visible).sum(),
            self.batches.values().filter(|b| b.visible > 0).count() as u32,
            self.bytes,
        )
    }
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> (u32, u32) {
        let Some(pipeline) = self.color[self.variant].as_ref() else {
            return (0, 0);
        };
        pass.set_pipeline(pipeline);
        let (mut n, mut calls) = (0, 0);
        for b in self.batches.values().filter(|b| b.visible > 0) {
            let variant = if b.crossed { 6 + self.variant / 2 } else { self.variant };
            pass.set_pipeline(self.color[variant].as_ref().unwrap());
            pass.set_bind_group(1, &b.group, &[]);
            let vertices = if b.crossed { 12 } else if self.variant % 2 == 0 { 6 } else { 18 };
            pass.draw(0..vertices, 0..b.count);
            n += b.visible;
            calls += 1;
        }
        (n, calls)
    }
}

// Tall assets with a balanced horizontal footprint use two vertical cards.
fn crossed_silhouette(extent: glam::Vec3) -> bool {
    extent.min_element() > 0.0 && extent.y > extent.x.max(extent.z) * 1.5
        && extent.x.min(extent.z) / extent.x.max(extent.z) >= 0.4
}
#[cfg(test)]
mod shape_tests {
    use super::*;
    #[test]
    fn crossed_cards_follow_shape_instead_of_model_names() {
        assert!(crossed_silhouette(glam::Vec3::new(7.6, 16.1, 3.5)));
        assert!(!crossed_silhouette(glam::Vec3::new(18.0, 5.0, 18.0)));
        assert!(!crossed_silhouette(glam::Vec3::new(2.0, 8.0, 0.5)));
        assert!(!crossed_silhouette(glam::Vec3::ZERO));
    }
}
