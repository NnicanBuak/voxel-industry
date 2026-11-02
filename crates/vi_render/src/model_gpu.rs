use crate::model::{ModelAsset, ModelInstance, Vertex};
use anyhow::{ensure, Result};
use glam::{Mat4, Vec3};
use std::{collections::HashMap, hash::{Hash, Hasher}, sync::{Arc, Weak}};
use wgpu::util::DeviceExt;

/// Instances inside and outside the draw radius, and the draw calls recorded for the former.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ModelDrawStats {
    pub drawn: u32,
    pub culled: u32,
    pub draw_calls: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialUniform {
    base: [f32; 4],
    emission: [f32; 4], // xyz emission, w unlit
    factors: [f32; 4],  // metallic, roughness, normal scale, AO strength
    uv: [u32; 4],       // base, metallic/roughness, normal, occlusion
    flags: [f32; 4],    // emissive UV, alpha mode, cutoff, double sided
    controls: [f32; 4],
    lighting: [f32; 4],
    switches: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DrawUniform {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 4],
}

struct CachedTexture {
    view: wgpu::TextureView,
    pixels: Vec<u8>,
}

type TextureKey = (u32, u32, wgpu::TextureFormat, u64);

struct Material {
    group: wgpu::BindGroup,
    // Keep cache entries alive while the bind group uses their textures.
    _textures: Vec<Arc<CachedTexture>>,
    blend: bool,
    uniform: MaterialUniform,
    buffer: wgpu::Buffer,
}
struct Draw {
    node: usize,
    primitive: usize,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    edges: wgpu::Buffer,
    edge_count: u32,
    local_min: Vec3,
    local_max: Vec3,
    count: u32,
    material: usize,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
    center: Vec3,
}
struct Instance {
    asset: std::sync::Arc<ModelAsset>,
    materials: std::sync::Arc<Vec<Option<Material>>>,
    draws: Vec<Draw>,
    center: Vec3,
    radius: f32,
}
pub(crate) struct ModelRenderer {
    opaque: wgpu::RenderPipeline,
    blended: wgpu::RenderPipeline,
    wire: wgpu::RenderPipeline,
    material_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    instances: Vec<Instance>,
    materials: Vec<(std::sync::Arc<ModelAsset>, std::sync::Arc<Vec<Option<Material>>>)>,
    textures: HashMap<TextureKey, Vec<Weak<CachedTexture>>>,
    settings: crate::ModelPbrSettings,
}

impl ModelRenderer {
    pub fn new(device: &wgpu::Device, scene_layout: &wgpu::BindGroupLayout) -> Self {
        let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = vec![uniform(0, wgpu::ShaderStages::FRAGMENT)];
        for i in 0..5 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 1 + i * 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2 + i * 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glTF PBR material"),
            entries: &entries,
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glTF node"),
            entries: &[uniform(0, wgpu::ShaderStages::VERTEX)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("glTF PBR"),
            bind_group_layouts: &[scene_layout, &material_layout, &draw_layout],
            push_constant_ranges: &[],
        });
        let source = format!(
            "const BUILDING_GRID_INV: f32 = {:?};\n{}\n{}",
            vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
            include_str!("shaders/common.wgsl"),
            include_str!("shaders/model.wgsl")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glTF PBR"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let attributes = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x2,4=>Float32x4,5=>Float32x4];
        let pipeline = |blend, wire| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("glTF PBR"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_model"),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attributes,
                    }],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if wire { "fs_model_wire" } else { "fs_model" }),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: if blend {
                            Some(wgpu::BlendState::ALPHA_BLENDING)
                        } else {
                            None
                        },
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                // Shader culling accounts for mirrored node transforms and double-sided materials.
                primitive: wgpu::PrimitiveState {
                    topology: if wire { wgpu::PrimitiveTopology::LineList } else { wgpu::PrimitiveTopology::TriangleList },
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: !blend && !wire,
                    depth_compare: wgpu::CompareFunction::GreaterEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        Self {
            opaque: pipeline(false, false),
            blended: pipeline(true, false),
            wire: pipeline(true, true),
            material_layout,
            draw_layout,
            instances: Vec::new(),
            materials: Vec::new(),
            textures: HashMap::new(),
            settings: Default::default(),
        }
    }

    pub fn set_settings(&mut self, queue: &wgpu::Queue, settings: crate::ModelPbrSettings) {
        if self.settings == settings {
            return;
        }
        self.settings = settings;
        for (_, materials) in &self.materials {
            for m in materials.iter().flatten() {
                let mut uniform = m.uniform;
                apply_settings(&mut uniform, settings);
                queue.write_buffer(&m.buffer, 0, bytemuck::bytes_of(&uniform));
            }
        }
    }

    pub fn set_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[ModelInstance],
    ) -> Result<()> {
        self.materials.retain(|(asset, _)| std::sync::Arc::strong_count(asset) > 1);
        self.textures.retain(|_, entries| {
            entries.retain(|entry| entry.strong_count() > 0);
            !entries.is_empty()
        });
        for instance in instances {
            ensure!(
                instance.transform.is_finite() && instance.time.is_finite(),
                "model transform and animation time must be finite"
            );
            ensure!(
                instance
                    .animation
                    .is_none_or(|i| i < instance.asset.animations.len()),
                "model animation index is out of range"
            );
        }
        // Reuse immutable GPU meshes and textures when only pose/placement changes.
        if self.instances.len() != instances.len()
            || self
                .instances
                .iter()
                .zip(instances)
                .any(|(a, b)| !std::sync::Arc::ptr_eq(&a.asset, &b.asset))
        {
            let mut old = std::mem::take(&mut self.instances);
            let mut uploaded = Vec::new();
            for instance in instances {
                if let Some(index) = old.iter().position(|gpu| std::sync::Arc::ptr_eq(&gpu.asset, &instance.asset)) {
                    uploaded.push(old.swap_remove(index));
                } else {
                    uploaded.push(self.upload(device, queue, &instance.asset)?);
                }
            }
            self.instances = uploaded;
        }
        for (gpu, instance) in self.instances.iter_mut().zip(instances) {
            let pose = instance
                .asset
                .pose(instance.animation, instance.time, instance.looping);
            let mut bounds_min = Vec3::splat(f32::INFINITY);
            let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
            for draw in &mut gpu.draws {
                let node = &gpu.asset.nodes[draw.node];
                let p = &gpu.asset.meshes[node.mesh.unwrap()][draw.primitive];
                let world = instance.transform * pose[draw.node];
                let mut local_min = draw.local_min;
                let mut local_max = draw.local_max;
                if let Some(skin) = node
                    .skin
                    .filter(|_| pose[draw.node].determinant().abs() > 1e-12)
                {
                    let skin = &gpu.asset.skins[skin];
                    let matrices: Vec<_> = skin
                        .joints
                        .iter()
                        .zip(&skin.inverse_bind)
                        .map(|(&j, &bind)| pose[draw.node].inverse() * pose[j] * bind)
                        .collect();
                    let mut vertices = p.vertices.clone();
                    for (i, v) in vertices.iter_mut().enumerate() {
                        let mut matrix = Mat4::ZERO;
                        let total: f32 = p.weights[i].iter().sum();
                        if total <= 0.0 {
                            continue;
                        }
                        for k in 0..4 {
                            matrix += matrices[p.joints[i][k] as usize] * (p.weights[i][k] / total);
                        }
                        v.position = matrix
                            .transform_point3(p.vertices[i].position.into())
                            .to_array();
                        let normal_matrix = if matrix.determinant().abs() > 1e-12 {
                            matrix.inverse().transpose()
                        } else {
                            Mat4::IDENTITY
                        };
                        v.normal = normal_matrix
                            .transform_vector3(p.vertices[i].normal.into())
                            .normalize_or(Vec3::Y)
                            .to_array();
                        let tangent = glam::Vec4::from(p.vertices[i].tangent);
                        v.tangent = matrix
                            .transform_vector3(tangent.truncate())
                            .normalize_or_zero()
                            .extend(tangent.w)
                            .to_array();
                    }
                    (local_min, local_max) = vertex_bounds(&vertices);
                    queue.write_buffer(&draw.vertices, 0, bytemuck::cast_slice(&vertices));
                    crate::renderer::note_upload(std::mem::size_of_val(vertices.as_slice()));
                }
                let center = world.transform_point3((local_min + local_max) * 0.5);
                let half = (local_max - local_min) * 0.5;
                let world_half = world.x_axis.truncate().abs() * half.x
                    + world.y_axis.truncate().abs() * half.y
                    + world.z_axis.truncate().abs() * half.z;
                draw.center = center;
                bounds_min = bounds_min.min(center - world_half);
                bounds_max = bounds_max.max(center + world_half);
                // Zero-scale animation keys are valid; hide degenerate geometry without NaNs.
                let normal = if world.determinant().abs() > 1e-12 {
                    world.inverse().transpose()
                } else {
                    Mat4::IDENTITY
                };
                queue.write_buffer(
                    &draw.uniform,
                    0,
                    bytemuck::bytes_of(&DrawUniform {
                        model: world.to_cols_array_2d(),
                        normal: normal.to_cols_array_2d(),
                    }),
                );
                crate::renderer::note_upload(std::mem::size_of::<DrawUniform>());
            }
            gpu.center = (bounds_min + bounds_max) * 0.5;
            gpu.radius = (bounds_max - bounds_min).length() * 0.5;
        }
        Ok(())
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        asset: &std::sync::Arc<ModelAsset>,
    ) -> Result<Instance> {
        let mut draws = Vec::new();
        fn visible(i: usize, asset: &ModelAsset, out: &mut Vec<usize>) {
            out.push(i);
            for &c in &asset.nodes[i].children {
                visible(c, asset, out);
            }
        }
        let mut nodes = Vec::new();
        for &root in &asset.roots {
            visible(root, asset, &mut nodes);
        }
        let cached = self.materials.iter().find(|(a, _)| std::sync::Arc::ptr_eq(a, asset)).map(|(_, m)| m.clone());
        let materials = if let Some(materials) = cached {
            materials
        } else {
            let used: std::collections::HashSet<_> = nodes.iter().filter_map(|&i| asset.nodes[i].mesh)
                .flat_map(|mesh| asset.meshes[mesh].iter().map(|p| p.material)).collect();
            let default = asset.document.meshes().flat_map(|m| m.primitives())
                .find(|p| p.material().index().is_none()).map(|p| p.material());
            let materials = asset.document.materials().chain(default).enumerate()
                .map(|(i, m)| if used.contains(&i) { self.material(device, queue, asset, m).map(Some) } else { Ok(None) })
                .collect::<Result<Vec<_>>>()?;
            let materials = std::sync::Arc::new(materials);
            self.materials.push((asset.clone(), materials.clone()));
            materials
        };
        for i in nodes {
            if let Some(mesh) = asset.nodes[i].mesh {
                for (j, p) in asset.meshes[mesh].iter().enumerate() {
                    let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("glTF vertices"),
                        contents: bytemuck::cast_slice(&p.vertices),
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    });
                    let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("glTF triangles"),
                        contents: bytemuck::cast_slice(&p.indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });
                    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("glTF node"),
                        size: std::mem::size_of::<DrawUniform>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("glTF node"),
                        layout: &self.draw_layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform.as_entire_binding(),
                        }],
                    });
                    let edge_indices: Vec<u32> = p.indices.chunks_exact(3)
                        .flat_map(|t| [t[0], t[1], t[1], t[2], t[2], t[0]]).collect();
                    let edges = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("glTF triangle edges"),
                        contents: bytemuck::cast_slice(&edge_indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });
                    let (local_min, local_max) = vertex_bounds(&p.vertices);
                    draws.push(Draw {
                        edges,
                        edge_count: edge_indices.len() as u32,
                        local_min,
                        local_max,
                        node: i,
                        primitive: j,
                        vertices,
                        indices,
                        uniform,
                        group,
                        count: p.indices.len() as u32,
                        material: p.material,
                        center: Vec3::ZERO,
                    });
                }
            }
        }
        Ok(Instance {
            asset: asset.clone(),
            materials,
            draws,
            center: Vec3::ZERO,
            radius: 0.0,
        })
    }

    fn material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        asset: &ModelAsset,
        m: gltf::Material<'_>,
    ) -> Result<Material> {
        let pbr = m.pbr_metallic_roughness();
        let base = pbr.base_color_texture();
        let mr = pbr.metallic_roughness_texture();
        let normal = m.normal_texture();
        let ao = m.occlusion_texture();
        let emission = m.emissive_texture();
        let uv = [
            base.as_ref().map_or(0, |t| t.tex_coord()),
            mr.as_ref().map_or(0, |t| t.tex_coord()),
            normal.as_ref().map_or(0, |t| t.tex_coord()),
            ao.as_ref().map_or(0, |t| t.tex_coord()),
            emission.as_ref().map_or(0, |t| t.tex_coord()),
        ];
        ensure!(
            uv.iter().all(|&i| i <= 1),
            "glTF PBR supports TEXCOORD_0 and TEXCOORD_1"
        );
        let alpha = match m.alpha_mode() {
            gltf::material::AlphaMode::Opaque => 0.0,
            gltf::material::AlphaMode::Mask => 1.0,
            gltf::material::AlphaMode::Blend => 2.0,
        };
        let mut uniform = MaterialUniform {
            base: pbr.base_color_factor(),
            emission: [
                m.emissive_factor()[0] * m.emissive_strength().unwrap_or(1.0),
                m.emissive_factor()[1] * m.emissive_strength().unwrap_or(1.0),
                m.emissive_factor()[2] * m.emissive_strength().unwrap_or(1.0),
                if m.unlit() { 1.0 } else { 0.0 },
            ],
            factors: [
                pbr.metallic_factor(),
                pbr.roughness_factor(),
                normal.as_ref().map_or(1.0, |t| t.scale()),
                ao.as_ref().map_or(1.0, |t| t.strength()),
            ],
            uv: [uv[0], uv[1], uv[2], uv[3]],
            flags: [
                uv[4] as f32,
                alpha,
                m.alpha_cutoff().unwrap_or(0.5),
                if m.double_sided() { 1.0 } else { 0.0 },
            ],
            controls: [0.0; 4],
            lighting: [0.0; 4],
            switches: [0; 4],
        };
        apply_settings(&mut uniform, self.settings);
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glTF material"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let textures = [
            base.map(|t| t.texture()),
            mr.map(|t| t.texture()),
            normal.map(|t| t.texture()),
            ao.map(|t| t.texture()),
            emission.map(|t| t.texture()),
        ];
        let mut views = Vec::new();
        let mut samplers = Vec::new();
        for (i, texture) in textures.iter().enumerate() {
            let (width, height, pixels) = if let Some(t) = texture {
                rgba8(&asset.images[t.source().index()])?
            } else {
                (
                    1,
                    1,
                    if i == 2 {
                        vec![128, 128, 255, 255]
                    } else {
                        vec![255; 4]
                    },
                )
            };
            ensure!(
                width <= device.limits().max_texture_dimension_2d
                    && height <= device.limits().max_texture_dimension_2d,
                "glTF texture exceeds GPU size limit"
            );
            let format = if i == 0 || i == 4 {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            };
            views.push(self.texture(device, queue, width, height, format, pixels));
            let wrap = |m| match m {
                gltf::texture::WrappingMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
                gltf::texture::WrappingMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
                gltf::texture::WrappingMode::Repeat => wgpu::AddressMode::Repeat,
            };
            let sampler = texture.as_ref().map(|t| t.sampler());
            let nearest = sampler
                .as_ref()
                .is_some_and(|s| s.mag_filter() == Some(gltf::texture::MagFilter::Nearest));
            let min_nearest = sampler.as_ref().is_some_and(|s| {
                matches!(
                    s.min_filter(),
                    Some(
                        gltf::texture::MinFilter::Nearest
                            | gltf::texture::MinFilter::NearestMipmapNearest
                            | gltf::texture::MinFilter::NearestMipmapLinear
                    )
                )
            });
            samplers.push(
                device.create_sampler(&wgpu::SamplerDescriptor {
                    address_mode_u: sampler
                        .as_ref()
                        .map_or(wgpu::AddressMode::Repeat, |s| wrap(s.wrap_s())),
                    address_mode_v: sampler
                        .as_ref()
                        .map_or(wgpu::AddressMode::Repeat, |s| wrap(s.wrap_t())),
                    mag_filter: if nearest {
                        wgpu::FilterMode::Nearest
                    } else {
                        wgpu::FilterMode::Linear
                    },
                    min_filter: if min_nearest {
                        wgpu::FilterMode::Nearest
                    } else {
                        wgpu::FilterMode::Linear
                    },
                    ..Default::default()
                }),
            );
        }
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }];
        for i in 0..5 {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + i as u32 * 2,
                resource: wgpu::BindingResource::TextureView(&views[i].view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2 + i as u32 * 2,
                resource: wgpu::BindingResource::Sampler(&samplers[i]),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glTF PBR material"),
            layout: &self.material_layout,
            entries: &entries,
        });
        Ok(Material {
            group,
            _textures: views,
            blend: alpha == 2.0,
            uniform,
            buffer,
        })
    }

    fn texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        pixels: Vec<u8>,
    ) -> Arc<CachedTexture> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        pixels.hash(&mut hasher);
        let key = (width, height, format, hasher.finish());
        let entries = self.textures.entry(key).or_default();
        for cached in entries.iter().filter_map(Weak::upgrade) {
            // Hash collisions must never cause a different image to be displayed.
            if cached.pixels == pixels {
                return cached;
            }
        }
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glTF texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        let cached = Arc::new(CachedTexture {
            view: texture.create_view(&Default::default()),
            pixels,
        });
        entries.push(Arc::downgrade(&cached));
        cached
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, camera: Vec3, draw_radius: f32, wire: bool) -> ModelDrawStats {
        let mut blended = Vec::new();
        let mut stats = ModelDrawStats::default();
        for i in &self.instances {
            if !crate::renderer::within_object_radius(i.center - camera, i.radius, draw_radius) {
                stats.culled += 1;
                continue;
            }
            stats.drawn += 1;
            stats.draw_calls += i.draws.len() as u32;
            for d in &i.draws {
                let m = i.materials[d.material].as_ref().expect("visible material uploaded");
                if m.blend {
                    blended.push((d, m));
                } else {
                    self.draw_one(pass, d, m, wire);
                }
            }
        }
        blended.sort_by(|(a, _), (b, _)| {
            b.center
                .distance_squared(camera)
                .total_cmp(&a.center.distance_squared(camera))
        });
        for (d, m) in blended {
            self.draw_one(pass, d, m, wire);
        }
        stats
    }
    fn draw_one(&self, pass: &mut wgpu::RenderPass<'_>, d: &Draw, m: &Material, wire: bool) {
        pass.set_pipeline(if wire { &self.wire } else if m.blend { &self.blended } else { &self.opaque });
        pass.set_bind_group(1, &m.group, &[]);
        pass.set_bind_group(2, &d.group, &[]);
        pass.set_vertex_buffer(0, d.vertices.slice(..));
        pass.set_index_buffer(if wire { d.edges.slice(..) } else { d.indices.slice(..) }, wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..if wire { d.edge_count } else { d.count }, 0, 0..1);
    }
}

fn apply_settings(m: &mut MaterialUniform, s: crate::ModelPbrSettings) {
    m.controls = [
        s.metallic_override.map_or(-1.0, |v| v.clamp(0.0, 1.0)),
        s.roughness_override.map_or(-1.0, |v| v.clamp(0.045, 1.0)),
        s.normal_scale.max(0.0),
        s.emission_strength.max(0.0),
    ];
    m.lighting = [s.ambient.max(0.0), s.exposure.max(0.0), 0.0, 0.0];
    m.switches = [
        s.maps
            .iter()
            .enumerate()
            .fold(0, |a, (i, &b)| a | ((b as u32) << i)),
        s.debug_view,
        0,
        0,
    ];
}

fn rgba8(image: &gltf::image::Data) -> Result<(u32, u32, Vec<u8>)> {
    use gltf::image::Format::*;
    let (channels, bytes) = match image.format {
        R8 => (1, 1),
        R8G8 => (2, 1),
        R8G8B8 => (3, 1),
        R8G8B8A8 => (4, 1),
        R16 => (1, 2),
        R16G16 => (2, 2),
        R16G16B16 => (3, 2),
        R16G16B16A16 => (4, 2),
        R32G32B32FLOAT => (3, 4),
        R32G32B32A32FLOAT => (4, 4),
    };
    let mut rgba = Vec::with_capacity(image.width as usize * image.height as usize * 4);
    for pixel in image.pixels.chunks_exact(channels * bytes) {
        let mut c = [0, 0, 0, 255];
        for i in 0..channels {
            c[i] = match bytes {
                1 => pixel[i],
                2 => (u16::from_ne_bytes([pixel[i * 2], pixel[i * 2 + 1]]) / 257) as u8,
                _ => (f32::from_ne_bytes(pixel[i * 4..i * 4 + 4].try_into().unwrap())
                    .clamp(0.0, 1.0)
                    * 255.0)
                    .round() as u8,
            };
        }
        if channels <= 2 {
            c[2] = c[0];
            if channels == 2 {
                c[3] = c[1];
            }
            c[1] = c[0];
        }
        rgba.extend_from_slice(&c);
    }
    Ok((image.width, image.height, rgba))
}

fn vertex_bounds(vertices: &[Vertex]) -> (Vec3, Vec3) {
    vertices.iter().fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(min, max), v| {
        let p = Vec3::from_array(v.position);
        (min.min(p), max.max(p))
    })
}
