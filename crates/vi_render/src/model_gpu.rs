use crate::PipelineGate as _;
use crate::model::{ModelAsset, ModelInstance, Vertex};
use crate::model_reflection::{ReflectionScene, Triangle};
use anyhow::{ensure, Result};
use glam::{Mat4, Vec3};
use std::{collections::HashMap, hash::{Hash, Hasher}, sync::{Arc, Weak}};
use wgpu::util::DeviceExt;

/// Which layers one `draw` call renders. Player models are drawn apart from the rest so they can
/// read a shadow map without their own casters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DrawSet {
    /// World and Player layers (wireframe path).
    Scene,
    /// World layer only.
    World,
    Player,
    Viewmodel,
}

impl DrawSet {
    fn includes(self, layer: crate::ModelLayer) -> bool {
        use crate::ModelLayer as L;
        match self {
            DrawSet::Scene => layer != L::Viewmodel,
            DrawSet::World => layer == L::World,
            DrawSet::Player => layer == L::Player,
            DrawSet::Viewmodel => layer == L::Viewmodel,
        }
    }
}

/// Instances inside and outside the draw radius, and the draw calls recorded for the former.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ModelDrawStats {
    pub drawn: u32,
    pub culled: u32,
    pub draw_calls: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialUniform {
    base: [f32; 4],
    emission: [f32; 4], // xyz emission, w unlit
    factors: [f32; 4],  // metallic, roughness, normal scale, AO strength
    uv: [u32; 4],       // base, metallic/roughness, normal, occlusion
    flags: [f32; 4],    // emissive UV, alpha mode, cutoff, double sided
    controls: [f32; 4],
    lighting: [f32; 4],
    pub(crate) switches: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DrawUniform {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 4],
    /// `BuildFx::uniform`: progress/height/flag, then the base plane. Zero for finished models.
    build: [[f32; 4]; 2],
}

struct CachedTexture {
    view: wgpu::TextureView,
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    mip_levels: u32,
}

impl CachedTexture {
    // Secondary hit radiance uses the triangle centroid and the base/emission palette.
    fn sample_linear(&self, uv: glam::Vec2) -> Vec3 {
        let x = (uv.x.rem_euclid(1.0) * self.width as f32) as u32;
        let y = (uv.y.rem_euclid(1.0) * self.height as f32) as u32;
        let offset = ((y.min(self.height-1) * self.width + x.min(self.width-1))*4) as usize;
        let srgb = |v: u8| { let c=v as f32/255.0; if c<=0.04045 { c/12.92 } else { ((c+0.055)/1.055).powf(2.4) } };
        Vec3::new(srgb(self.pixels[offset]),srgb(self.pixels[offset+1]),srgb(self.pixels[offset+2]))
    }
}

/// glTF specifies six independent minification/mipmap combinations. Absent
/// filters are implementation-defined; trilinear is our antialiasing default.
fn minification(filter: Option<gltf::texture::MinFilter>) -> (wgpu::FilterMode, wgpu::MipmapFilterMode, bool) {
    use gltf::texture::MinFilter as F;
    use wgpu::{FilterMode as Min, MipmapFilterMode as Mip};
    match filter {
        Some(F::Nearest) => (Min::Nearest, Mip::Nearest, false),
        Some(F::Linear) => (Min::Linear, Mip::Nearest, false),
        Some(F::NearestMipmapNearest) => (Min::Nearest, Mip::Nearest, true),
        Some(F::LinearMipmapNearest) => (Min::Linear, Mip::Nearest, true),
        Some(F::NearestMipmapLinear) => (Min::Nearest, Mip::Linear, true),
        Some(F::LinearMipmapLinear) | None => (Min::Linear, Mip::Linear, true),
    }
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
/// Immutable GPU geometry of one primitive, shared by every instance of the asset.
struct Mesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    edges: wgpu::Buffer,
    edge_count: u32,
    local_min: Vec3,
    local_max: Vec3,
    count: u32,
}

/// (mesh index, primitive index) inside one asset.
type MeshKey = (usize, usize);

struct Draw {
    node: usize,
    primitive: usize,
    mesh: Arc<Mesh>,
    /// Per-instance vertices of skinned nodes; static nodes draw the shared mesh.
    skinned: Option<wgpu::Buffer>,
    reflection_vertices: Option<Vec<Vertex>>,
    // Only allocated while model texel splatting is enabled and in range.
    splats: Option<(wgpu::Buffer, u32)>,
    splat_unsupported: bool,
    material: usize,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
    center: Vec3,
    uploaded_world: Option<Mat4>,
    build: [[f32; 4]; 2],
    /// Mesh node switched off by the instance's `PoseTweak::hidden_meshes`: never drawn or skinned.
    hidden: bool,
}

impl Draw {
    fn vertex_buffer(&self) -> &wgpu::Buffer {
        self.skinned.as_ref().unwrap_or(&self.mesh.vertices)
    }
}

/// Pass state already set by this renderer. Consecutive draws of the same asset skip the
/// redundant calls; all pipelines share one layout, so bind groups survive pipeline changes.
#[derive(Default)]
struct Bound<'a> {
    pipeline: Option<u8>,
    material: Option<&'a Material>,
    vertices: Option<&'a wgpu::Buffer>,
    indices: Option<&'a wgpu::Buffer>,
}

fn changed<T>(slot: &Option<&T>, value: &T) -> bool {
    if slot.is_some_and(|bound| std::ptr::eq(bound, value)) {
        return false;
    }
    true
}

/// Exact pose inputs, scoped to an instance of the same immutable asset.
/// The clock and loop flag cannot change the bind pose when animation is disabled.
#[derive(Clone, Debug, PartialEq)]
struct InstanceState {
    transform: Mat4,
    animation: Option<(usize, u32, bool)>,
    tweak: Option<std::sync::Arc<crate::PoseTweak>>,
}

impl InstanceState {
    fn new(instance: &ModelInstance) -> Self {
        Self {
            transform: instance.transform,
            animation: instance.animation.map(|clip| (clip, instance.time.to_bits(), instance.looping)),
            tweak: instance.pose_tweak.clone(),
        }
    }
}

struct Instance {
    asset: std::sync::Arc<ModelAsset>,
    materials: std::sync::Arc<Vec<Option<Material>>>,
    draws: Vec<Draw>,
    center: Vec3,
    radius: f32,
    state: Option<InstanceState>,
    /// Skipped by `draw`; `draw_shadows` still renders it.
    shadow_only: bool,
    layer: crate::ModelLayer,
}
#[derive(Clone)]
pub(crate) struct ModelPipelines {
    opaque: wgpu::RenderPipeline,
    blended: wgpu::RenderPipeline,
    wire: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    material_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    reflection_layout: Option<wgpu::BindGroupLayout>,
}

pub(crate) struct ModelRenderer {
    opaque: wgpu::RenderPipeline,
    blended: wgpu::RenderPipeline,
    wire: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    shadow_revision: u64,
    material_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    instances: Vec<Instance>,
    materials: Vec<(std::sync::Arc<ModelAsset>, std::sync::Arc<Vec<Option<Material>>>)>,
    geometry: Vec<(Arc<ModelAsset>, Arc<HashMap<MeshKey, Arc<Mesh>>>)>,
    textures: HashMap<TextureKey, Vec<Weak<CachedTexture>>>,
    settings: crate::ModelPbrSettings,
    reflection_scene: Option<ReflectionScene>,
    reflection_key: Vec<(Arc<ModelAsset>, InstanceState, [[f32;4];2])>,
    reflection_settings: Option<crate::ModelPbrSettings>,
    pub(crate) pending: Vec<ModelInstance>,
    splats_enabled: bool,
}

impl ModelRenderer {
    fn compile(
        device: &wgpu::Device,
        scene_layout: &wgpu::BindGroupLayout,
        shadow_layout: &wgpu::BindGroupLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> ModelPipelines {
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
            entries: &[uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        // The shared scene layout already uses ten fragment storage buffers. On smaller
        // devices retain direct PBR lighting without the inaccurate voxel-only mirror.
        let reflection_layout = (device.limits().max_storage_buffers_per_shader_stage >= 11
            && device.limits().max_bind_groups >= 4).then(|| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("model reflection BVH"),
                entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None }],
            }));
        let mut layouts = vec![Some(scene_layout), Some(&material_layout), Some(&draw_layout)];
        if let Some(reflection) = reflection_layout.as_ref() { layouts.push(Some(reflection)); }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("glTF PBR"),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
        let source = format!(
            "const BUILDING_GRID_INV: f32 = {:?};\n{}\n{}",
            vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
            crate::shader_src::COMMON,
            [include_str!("shaders/model_build.wgsl"),
                if reflection_layout.is_some() { include_str!("shaders/model_reflection.wgsl") } else {
                    crate::shader_shake::MODEL_REFLECTION_FALLBACK
                }, include_str!("shaders/model_lighting.wgsl"), include_str!("shaders/model.wgsl")].join("\n")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glTF PBR"),
            source: crate::shader_src::wgsl(&source),
        });
        let attributes = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x2,4=>Float32x4,5=>Float32x4];
        let pipeline = |blend, wire| {
            device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
                multiview_mask: None,
                label: Some("glTF PBR"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_model"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attributes,
                    })],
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
                    depth_write_enabled: Some(!blend && !wire),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                cache,
            })
        };
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glTF triangle shadow"),
            source: crate::shader_src::wgsl(&[include_str!("shaders/model_build.wgsl"), include_str!("shaders/model_shadow.wgsl")].join("\n")),
        });
        let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("glTF triangle shadow"),
            bind_group_layouts: &[Some(shadow_layout), Some(&material_layout), Some(&draw_layout)],
            immediate_size: 0,
        });
        let shadow = device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
            multiview_mask: None,
            label: Some("glTF triangle shadow"), layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState { module: &shadow_shader, entry_point: Some("vs_shadow"),
                compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes,
                })] },
            fragment: Some(wgpu::FragmentState { module: &shadow_shader, entry_point: Some("fs_shadow"),
                compilation_options: Default::default(), targets: &[] }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            }),
            multisample: Default::default(), cache,
        });
        ModelPipelines {
            opaque: pipeline(false, false),
            blended: pipeline(true, false),
            wire: pipeline(true, true),
            shadow,
            material_layout,
            draw_layout,
            reflection_layout,
        }
    }

    pub fn new(
        device: &wgpu::Device,
        scene_layout: &wgpu::BindGroupLayout,
        shadow_layout: &wgpu::BindGroupLayout,
        registry: Option<&Arc<crate::ShaderCache>>,
    ) -> Self {
        let cache = registry.and_then(|registry| registry.pipeline.as_ref());
        let compile = || Self::compile(device, scene_layout, shadow_layout, cache);
        let ModelPipelines { opaque, blended, wire, shadow, material_layout, draw_layout, reflection_layout } = match registry {
            Some(registry) => registry.models.get_or_init(compile).clone(),
            None => compile(),
        };
        Self {
            shadow,
            shadow_revision: 0,
            opaque,
            blended,
            wire,
            material_layout,
            draw_layout,
            instances: Vec::new(),
            materials: Vec::new(),
            geometry: Vec::new(),
            textures: HashMap::new(),
            settings: Default::default(),
            reflection_scene: reflection_layout.map(|layout| ReflectionScene::new(device, layout)),
            reflection_key: Vec::new(),
            reflection_settings: None,
            pending: Vec::new(),
            splats_enabled: false,
        }
    }

    /// Builds the model and shadow pipelines into the registry.
    pub(crate) fn precompile(
        device: &wgpu::Device, scene_layout: &wgpu::BindGroupLayout, shadow_layout: &wgpu::BindGroupLayout,
        registry: &Arc<crate::ShaderCache>,
    ) {
        Self::new(device, scene_layout, shadow_layout, Some(registry));
        registry.save();
    }

    /// Uploads the instances queued in `pending` for this frame.
    pub(crate) fn prepare_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<()> {
        let inputs = self.pending.clone();
        self.set_instances(device, queue, &inputs)
    }

    /// Capture nearby opaque model surfaces on a fixed world-voxel lattice. Off is a
    /// constant-time branch; enabling never adds pipeline compilation or world passes.
    pub(crate) fn prepare_texel_splats(&mut self, device: &wgpu::Device, camera: Vec3, draw_radius: f32, enabled: bool) {
        use crate::model_splats::{self as splat, Capture};
        if !enabled {
            if self.splats_enabled {
                for instance in &mut self.instances {
                    for draw in &mut instance.draws {
                        draw.splats = None;
                        draw.splat_unsupported = false;
                    }
                }
            }
            self.splats_enabled = false;
            return;
        }
        self.splats_enabled = true;
        let mut budget = splat::SplatBudget::default();
        let mut remaining = splat::MAX_SPLATS_PER_FRAME;
        let distance = draw_radius.min(splat::MAX_DISTANCE);
        let mut order: Vec<_> = (0..self.instances.len()).collect();
        order.sort_by(|&a,&b| self.instances[a].center.distance_squared(camera)
            .total_cmp(&self.instances[b].center.distance_squared(camera)));
        for index in order {
            let instance = &mut self.instances[index];
            let eligible = !instance.shadow_only && instance.layer != crate::ModelLayer::Viewmodel
                && instance.radius.is_finite() && instance.radius <= splat::MAX_DRAW_RADIUS
                && crate::renderer::within_object_radius(instance.center - camera, instance.radius, distance);
            for draw in &mut instance.draws {
                if !eligible || draw.hidden || draw.build[0][3].abs() > 0.5 || remaining == 0 {
                    draw.splats = None;
                    continue;
                }
                // Hidden or not-yet-uploaded primitives do not own a live material.
                let Some(material) = instance.materials[draw.material].as_ref() else {
                    draw.splats = None;
                    continue;
                };
                if material.uniform.flags[1] != 0.0 {
                    draw.splats = None;
                    continue;
                }
                if let Some((_, count)) = &draw.splats {
                    let samples = *count as usize / 6;
                    if samples <= remaining {
                        remaining -= samples;
                        continue;
                    }
                    draw.splats = None;
                }
                if draw.splat_unsupported { continue; }
                let Some(world) = draw.uploaded_world else { continue; };
                let node = &instance.asset.nodes[draw.node];
                let primitive = &instance.asset.meshes[node.mesh.unwrap()][draw.primitive];
                let vertices = draw.reflection_vertices.as_deref().unwrap_or(&primitive.vertices);
                match splat::capture(vertices, &primitive.indices, world, material.uniform.uv[2], &mut budget,
                    remaining.min(splat::MAX_SPLATS_PER_DRAW)) {
                    Capture::Vertices(vertices) => {
                        remaining -= vertices.len() / 6;
                        let count = vertices.len() as u32;
                        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("glTF world texel quads"),
                            contents: bytemuck::cast_slice(&vertices),
                            usage: wgpu::BufferUsages::VERTEX,
                        });
                        crate::renderer::note_upload(std::mem::size_of_val(vertices.as_slice()));
                        draw.splats = Some((buffer, count));
                    }
                    Capture::Unsupported => draw.splat_unsupported = true,
                    Capture::Deferred => {}
                }
            }
        }
    }

    pub(crate) fn texel_splat_count(&self) -> u32 {
        if !self.splats_enabled { return 0; }
        self.instances.iter().flat_map(|instance| instance.draws.iter())
            .filter_map(|draw| draw.splats.as_ref().map(|(_, vertices)| *vertices / 6))
            .sum()
    }

    pub fn set_settings(&mut self, queue: &wgpu::Queue, settings: crate::ModelPbrSettings) {
        if self.settings == settings {
            return;
        }
        self.settings = settings;
        self.shadow_revision = self.shadow_revision.wrapping_add(1);
        for (_, materials) in &self.materials {
            for m in materials.iter().flatten() {
                let mut uniform = m.uniform;
                apply_settings(&mut uniform, settings);
                queue.write_buffer(&m.buffer, 0, bytemuck::bytes_of(&uniform));
            }
        }
    }

    pub(crate) fn validate_instances(instances: &[ModelInstance]) -> Result<()> {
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
        Ok(())
    }

    pub fn set_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[ModelInstance],
    ) -> Result<()> {
        self.materials.retain(|(asset, _)| std::sync::Arc::strong_count(asset) > 1);
        self.geometry.retain(|(asset, _)| Arc::strong_count(asset) > 1);
        self.textures.retain(|_, entries| {
            entries.retain(|entry| entry.strong_count() > 0);
            !entries.is_empty()
        });
        Self::validate_instances(instances)?;
        let mut shadow_changed = false;
        // Reuse immutable GPU meshes and textures when only pose/placement changes.
        if self.instances.len() != instances.len()
            || self
                .instances
                .iter()
                .zip(instances)
                .any(|(a, b)| !std::sync::Arc::ptr_eq(&a.asset, &b.asset))
        {
            shadow_changed = true;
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
            shadow_changed |= gpu.layer != instance.layer || gpu.shadow_only != instance.shadow_only;
            gpu.layer = instance.layer;
            gpu.shadow_only = instance.shadow_only;
            let state = InstanceState::new(instance);
            let build = instance.build.map_or([[0.0; 4]; 2], |b| b.uniform());
            if gpu.state.as_ref() == Some(&state) && gpu.draws.first().is_none_or(|d| d.build == build) {
                continue;
            }
            let pose = instance
                .asset
                .pose_with(instance.animation, instance.time, instance.looping, instance.pose_tweak.as_deref());
            let mut bounds_min = Vec3::splat(f32::INFINITY);
            let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
            for draw in &mut gpu.draws {
                draw.hidden = instance.pose_tweak.as_deref().is_some_and(|t| t.hidden_meshes.contains(&draw.node));
                if draw.hidden {
                    // Forces the uniform upload when the mesh comes back.
                    draw.uploaded_world = None;
                    draw.splats = None;
                    draw.splat_unsupported = false;
                    continue;
                }
                let node = &gpu.asset.nodes[draw.node];
                let p = &gpu.asset.meshes[node.mesh.unwrap()][draw.primitive];
                let world = instance.transform * pose[draw.node];
                if draw.uploaded_world != Some(world) || node.skin.is_some() || draw.build != build {
                    draw.splats = None;
                    draw.splat_unsupported = false;
                }
                let mut local_min = draw.mesh.local_min;
                let mut local_max = draw.mesh.local_max;
                if let Some(skin) = node
                    .skin
                    .filter(|_| pose[draw.node].determinant().abs() > 1e-12)
                {
                    shadow_changed = true;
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
                    queue.write_buffer(
                        draw.skinned.as_ref().expect("skinned node owns its vertices"),
                        0,
                        bytemuck::cast_slice(&vertices),
                    );
                    crate::renderer::note_upload(std::mem::size_of_val(vertices.as_slice()));
                    draw.reflection_vertices = Some(vertices);
                } else {
                    draw.reflection_vertices = None;
                }
                let center = world.transform_point3((local_min + local_max) * 0.5);
                let half = (local_max - local_min) * 0.5;
                let world_half = world.x_axis.truncate().abs() * half.x
                    + world.y_axis.truncate().abs() * half.y
                    + world.z_axis.truncate().abs() * half.z;
                draw.center = center;
                bounds_min = bounds_min.min(center - world_half);
                bounds_max = bounds_max.max(center + world_half);
                // Animated assets often contain rigid nodes. Keep their GPU uniforms and
                // inverse matrices until the node transform actually changes. Skinned bounds
                // and vertices above still update even when the mesh node itself stays put.
                if draw.uploaded_world != Some(world) || draw.build != build {
                    shadow_changed = true;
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
                            build,
                            model: world.to_cols_array_2d(),
                            normal: normal.to_cols_array_2d(),
                        }),
                    );
                    crate::renderer::note_upload(std::mem::size_of::<DrawUniform>());
                    draw.uploaded_world = Some(world);
                    draw.build = build;
                }
            }
            gpu.center = (bounds_min + bounds_max) * 0.5;
            gpu.radius = (bounds_max - bounds_min).length() * 0.5;
            gpu.state = Some(state);
        }
        if shadow_changed { self.shadow_revision = self.shadow_revision.wrapping_add(1); }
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
        let geometry = self.geometry(device, asset, &nodes);
        for i in nodes {
            if let Some(mesh) = asset.nodes[i].mesh {
                for (j, p) in asset.meshes[mesh].iter().enumerate() {
                    let skinned = asset.nodes[i].skin.map(|_| {
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("glTF skinned vertices"),
                            contents: bytemuck::cast_slice(&p.vertices),
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        })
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
                    draws.push(Draw {
                        node: i,
                        primitive: j,
                        mesh: geometry[&(mesh, j)].clone(),
                        skinned,
                        reflection_vertices: None,
                        splats: None,
                        splat_unsupported: false,
                        material: p.material,
                        uniform,
                        group,
                        center: Vec3::ZERO,
                        uploaded_world: None,
                        build: [[0.0; 4]; 2],
                        hidden: false,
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
            state: None,
            shadow_only: false, layer: crate::ModelLayer::World,
        })
    }

    /// GPU buffers are per asset, not per instance: thousands of identical machines share one copy.
    fn geometry(
        &mut self,
        device: &wgpu::Device,
        asset: &Arc<ModelAsset>,
        nodes: &[usize],
    ) -> Arc<HashMap<MeshKey, Arc<Mesh>>> {
        if let Some((_, cached)) = self.geometry.iter().find(|(a, _)| Arc::ptr_eq(a, asset)) {
            return cached.clone();
        }
        let mut meshes = HashMap::new();
        for &i in nodes {
            let Some(mesh) = asset.nodes[i].mesh else { continue };
            for (j, p) in asset.meshes[mesh].iter().enumerate() {
                meshes.entry((mesh, j)).or_insert_with(|| {
                    let buffer = |label, contents: &[u8], usage| {
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
                    };
                    let edge_indices: Vec<u32> = p.indices.chunks_exact(3)
                        .flat_map(|t| [t[0], t[1], t[1], t[2], t[2], t[0]]).collect();
                    let (local_min, local_max) = vertex_bounds(&p.vertices);
                    Arc::new(Mesh {
                        vertices: buffer("glTF vertices", bytemuck::cast_slice(&p.vertices),
                            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST),
                        indices: buffer("glTF triangles", bytemuck::cast_slice(&p.indices), wgpu::BufferUsages::INDEX),
                        edges: buffer("glTF triangle edges", bytemuck::cast_slice(&edge_indices), wgpu::BufferUsages::INDEX),
                        edge_count: edge_indices.len() as u32,
                        local_min,
                        local_max,
                        count: p.indices.len() as u32,
                    })
                });
            }
        }
        let meshes = Arc::new(meshes);
        self.geometry.push((asset.clone(), meshes.clone()));
        meshes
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
            switches: [0, 0, normal.is_some() as u32, u32::from(m.name() == Some("vi_beacon"))],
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
                width > 0 && height > 0
                    && width <= device.limits().max_texture_dimension_2d
                    && height <= device.limits().max_texture_dimension_2d,
                "glTF texture has invalid dimensions or exceeds GPU size limit"
            );
            ensure!(pixels.len() == width as usize * height as usize * 4,
                "glTF texture data length does not match dimensions");
            let format = if i == 0 || i == 4 {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            };
            let sampler = texture.as_ref().map(|t| t.sampler());
            let (min_filter, mipmap_filter, mipmapped) = minification(sampler.as_ref().and_then(|s| s.min_filter()));
            views.push(self.texture(device, queue, width, height, format, pixels, mipmapped));
            let wrap = |m| match m {
                gltf::texture::WrappingMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
                gltf::texture::WrappingMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
                gltf::texture::WrappingMode::Repeat => wgpu::AddressMode::Repeat,
            };
            let nearest = sampler
                .as_ref()
                .is_some_and(|s| s.mag_filter() == Some(gltf::texture::MagFilter::Nearest));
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
                    min_filter,
                    mipmap_filter,
                    lod_max_clamp: if mipmapped { 32.0 } else { 0.0 },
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
        mipmapped: bool,
    ) -> Arc<CachedTexture> {
        let mip_levels = crate::model_mip::level_count(width, height, mipmapped);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        pixels.hash(&mut hasher);
        let key = (width, height, format, hasher.finish());
        let entries = self.textures.entry(key).or_default();
        for cached in entries.iter().filter_map(Weak::upgrade) {
            // Hash collisions must never cause a different image to be displayed.
            if cached.pixels == pixels && cached.mip_levels >= mip_levels {
                return cached;
            }
        }
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glTF texture"),
            size,
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let upload_level = |level, width, height, data: &[u8]| {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        };
        upload_level(0, width, height, &pixels);
        if mip_levels > 1 {
            let srgb = format == wgpu::TextureFormat::Rgba8UnormSrgb;
            let (mut w, mut h, mut lower) = crate::model_mip::next_level(&pixels, width, height, srgb);
            upload_level(1, w, h, &lower);
            for level in 2..mip_levels {
                (w, h, lower) = crate::model_mip::next_level(&lower, w, h, srgb);
                upload_level(level, w, h, &lower);
            }
        }
        let cached = Arc::new(CachedTexture {
            view: texture.create_view(&Default::default()),
            pixels,
            width,
            height,
            mip_levels,
        });
        entries.push(Arc::downgrade(&cached));
        cached
    }

    /// Rebuild only when relevant model poses or material debug switches change. Geometry is
    /// bounded to the visible object radius plus the longest secondary ray (240 voxels).
    pub(crate) fn prepare_reflections(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: Vec3, draw_radius: f32) {
        let Some(scene) = self.reflection_scene.as_mut() else { return; };
        let visible = self.instances.iter().filter(|i| !i.shadow_only && i.layer != crate::ModelLayer::Viewmodel
            && crate::renderer::within_object_radius(i.center-camera,i.radius,draw_radius+240.0)).collect::<Vec<_>>();
        let key = visible.iter().filter_map(|i| i.state.as_ref().map(|state|
            (i.asset.clone(),state.clone(),i.draws.first().map_or([[0.0;4];2],|d| d.build)))).collect::<Vec<_>>();
        if self.reflection_settings == Some(self.settings) && self.reflection_key.len() == key.len()
            && self.reflection_key.iter().zip(&key).all(|(a,b)| Arc::ptr_eq(&a.0,&b.0) && a.1==b.1 && a.2==b.2) { return; }
        self.reflection_key = key;
        self.reflection_settings = Some(self.settings);
        let mut triangles = Vec::new();
        for i in visible {
            for d in i.draws.iter().filter(|d| !d.hidden) {
                let Some(world) = d.uploaded_world else { continue; };
                let p = &i.asset.meshes[i.asset.nodes[d.node].mesh.unwrap()][d.primitive];
                let m = i.materials[d.material].as_ref().expect("visible material uploaded");
                // Blended materials transmit light. Alpha-masked triangles conservatively occlude
                // here; exact alpha-tested secondary texture sampling is a separate refinement.
                if m.blend { continue; }
                let vertices = d.reflection_vertices.as_deref().unwrap_or(&p.vertices);
                let build = d.build[0];
                let build_level = if build[3] < 0.5 || build[0] >= 0.9 { 1e9 }
                    else { ((build[0]/0.9).clamp(0.0,1.0)*build[1]).floor() };
                for ids in p.indices.chunks_exact(3) {
                    let v = [&vertices[ids[0] as usize],&vertices[ids[1] as usize],&vertices[ids[2] as usize]];
                    let points = v.map(|v| world.transform_point3(v.position.into()));
                    if !points.iter().all(|p| p.is_finite()) || (points[1]-points[0]).cross(points[2]-points[0]).length_squared() <= 1e-12 { continue; }
                    if triangles.len() == scene.max_triangles { scene.upload(device,queue,None); return; }
                    let uv = |set| v.iter().map(|v| glam::Vec2::from_array(if set == 1 { v.uv1 } else { v.uv0 })).sum::<glam::Vec2>()/3.0;
                    let color = v.iter().map(|v| glam::Vec4::from_array(v.color).truncate()).sum::<Vec3>()/3.0;
                    let base = glam::Vec4::from_array(m.uniform.base).truncate()*color
                        * if self.settings.maps[0] { m._textures[0].sample_linear(uv(m.uniform.uv[0])) } else { Vec3::ONE };
                    let emission = if self.settings.maps[4] {
                        glam::Vec4::from_array(m.uniform.emission).truncate()*self.settings.emission_strength
                            * m._textures[4].sample_linear(uv(m.uniform.flags[0] as u32))
                    } else { Vec3::ZERO };
                    triangles.push(Triangle { points, base, emission: emission.extend(m.uniform.emission[3]).to_array(),
                        build_level, build_plane: d.build[1] });
                }
            }
        }
        scene.upload(device,queue,Some(triangles));
    }

    pub fn has_viewmodels(&self) -> bool { self.instances.iter().any(|i| i.layer == crate::ModelLayer::Viewmodel && !i.shadow_only) }

    /// A Player-layer model is on screen and needs the player-free shadow map to avoid self-shadowing.
    pub fn has_visible_player(&self) -> bool { self.instances.iter().any(|i| i.layer == crate::ModelLayer::Player && !i.shadow_only) }

    pub fn shadow_revision(&self) -> u64 { self.shadow_revision }

    pub fn draw_shadows(&self, pass: &mut wgpu::RenderPass<'_>, camera: Vec3, draw_radius: f32, exclude_player: bool) -> u32 {
        pass.set_pipeline(&self.shadow);
        let mut bound = Bound::default();
        let mut count = 0;
        for instance in &self.instances {
            if instance.layer == crate::ModelLayer::Viewmodel || (exclude_player && instance.layer == crate::ModelLayer::Player) { continue; }
            if !crate::renderer::within_object_radius(instance.center - camera, instance.radius, draw_radius) {
                continue;
            }
            for draw in instance.draws.iter().filter(|d| !d.hidden) {
                let material = instance.materials[draw.material].as_ref().expect("visible material uploaded");
                if material.blend { continue; }
                Self::bind(pass, &mut bound, draw, material, false);
                pass.draw_indexed(0..draw.mesh.count, 0, 0..1);
                count += 1;
            }
        }
        count
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, camera: Vec3, draw_radius: f32, wire: bool, set: DrawSet) -> ModelDrawStats {
        let viewmodel = set == DrawSet::Viewmodel;
        let mut blended = Vec::new();
        let mut stats = ModelDrawStats::default();
        let mut bound = Bound::default();
        for i in self.instances.iter().filter(|i| !i.shadow_only && set.includes(i.layer)) {
            if !viewmodel && !crate::renderer::within_object_radius(i.center - camera, i.radius, draw_radius) {
                stats.culled += 1;
                continue;
            }
            stats.drawn += 1;
            stats.draw_calls += i.draws.iter().filter(|d| !d.hidden).count() as u32;
            for d in i.draws.iter().filter(|d| !d.hidden) {
                let m = i.materials[d.material].as_ref().expect("visible material uploaded");
                if m.blend {
                    blended.push((d, m));
                } else {
                    self.draw_one(pass, &mut bound, d, m, wire);
                }
            }
        }
        blended.sort_by(|(a, _), (b, _)| {
            b.center
                .distance_squared(camera)
                .total_cmp(&a.center.distance_squared(camera))
        });
        for (d, m) in blended {
            self.draw_one(pass, &mut bound, d, m, wire);
        }
        stats
    }

    fn bind<'a>(pass: &mut wgpu::RenderPass<'_>, bound: &mut Bound<'a>, d: &'a Draw, m: &'a Material, wire: bool) {
        if changed(&bound.material, m) {
            pass.set_bind_group(1, &m.group, &[]);
            bound.material = Some(m);
        }
        pass.set_bind_group(2, &d.group, &[]);
        let vertices = d.vertex_buffer();
        if changed(&bound.vertices, vertices) {
            pass.set_vertex_buffer(0, vertices.slice(..));
            bound.vertices = Some(vertices);
        }
        let indices = if wire { &d.mesh.edges } else { &d.mesh.indices };
        if changed(&bound.indices, indices) {
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            bound.indices = Some(indices);
        }
    }

    fn draw_one<'a>(&self, pass: &mut wgpu::RenderPass<'_>, bound: &mut Bound<'a>, d: &'a Draw, m: &'a Material, wire: bool) {
        let kind = if wire { 0 } else if m.blend { 1 } else { 2 };
        if bound.pipeline != Some(kind) {
            pass.set_pipeline(match kind { 0 => &self.wire, 1 => &self.blended, _ => &self.opaque });
            bound.pipeline = Some(kind);
            if let Some(reflection) = &self.reflection_scene {
                pass.set_bind_group(3, &reflection.group, &[]);
            }
        }
        if !wire && !m.blend {
            if let Some((vertices, count)) = &d.splats {
                if changed(&bound.material, m) {
                    pass.set_bind_group(1, &m.group, &[]);
                    bound.material = Some(m);
                }
                pass.set_bind_group(2, &d.group, &[]);
                if changed(&bound.vertices, vertices) {
                    pass.set_vertex_buffer(0, vertices.slice(..));
                    bound.vertices = Some(vertices);
                }
                pass.draw(0..*count, 0..1);
                return;
            }
        }
        Self::bind(pass, bound, d, m, wire);
        pass.draw_indexed(0..if wire { d.mesh.edge_count } else { d.mesh.count }, 0, 0..1);
    }
}

pub(crate) fn apply_settings(m: &mut MaterialUniform, s: crate::ModelPbrSettings) {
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
        m.switches[2], // actual normal-map presence, independent of debug switches
        m.switches[3], // immutable generated beacon material tag
    ];
}

pub(crate) fn rgba8(image: &gltf::image::Data) -> Result<(u32, u32, Vec<u8>)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gltf_sampler_preserves_all_minification_modes() {
        use gltf::texture::MinFilter as F;
        use wgpu::{FilterMode as Min, MipmapFilterMode as Mip};
        assert_eq!(minification(Some(F::Nearest)), (Min::Nearest, Mip::Nearest, false));
        assert_eq!(minification(Some(F::Linear)), (Min::Linear, Mip::Nearest, false));
        assert_eq!(minification(Some(F::NearestMipmapNearest)), (Min::Nearest, Mip::Nearest, true));
        assert_eq!(minification(Some(F::LinearMipmapNearest)), (Min::Linear, Mip::Nearest, true));
        assert_eq!(minification(Some(F::NearestMipmapLinear)), (Min::Nearest, Mip::Linear, true));
        assert_eq!(minification(Some(F::LinearMipmapLinear)), (Min::Linear, Mip::Linear, true));
        assert_eq!(minification(None), (Min::Linear, Mip::Linear, true));
    }

    fn fixture() -> ModelInstance {
        ModelInstance {
            asset: Arc::new(ModelAsset::from_slice(include_bytes!("../../../assets/models/animated_cube.glb")).unwrap()),
            transform: Mat4::IDENTITY,
            animation: None,
            time: 0.0,
            looping: false,
            shadow_only: false, layer: crate::ModelLayer::World, build: None, pose_tweak: None,
        }
    }

    #[test]
    fn bind_pose_state_ignores_clock_but_tracks_placement() {
        let mut instance = fixture();
        let initial = InstanceState::new(&instance);
        let bind_pose = instance.asset.pose(instance.animation, instance.time, instance.looping);
        instance.time = 3.5;
        instance.looping = true;
        assert_eq!(initial, InstanceState::new(&instance));
        assert_eq!(bind_pose, instance.asset.pose(instance.animation, instance.time, instance.looping));
        instance.transform = Mat4::from_translation(Vec3::new(1.0e-6, 0.0, 0.0));
        assert_ne!(initial, InstanceState::new(&instance), "even sub-voxel motion must invalidate");
    }

    #[test]
    fn animated_state_tracks_time_clip_and_loop_policy() {
        let mut instance = fixture();
        instance.animation = Some(0);
        instance.time = 0.5;
        let initial = InstanceState::new(&instance);
        assert_eq!(initial, InstanceState::new(&instance));
        instance.time = f32::from_bits(instance.time.to_bits() + 1);
        assert_ne!(initial, InstanceState::new(&instance), "no animation time tolerance");
        instance.time = 0.5;
        instance.looping = true;
        assert_ne!(initial, InstanceState::new(&instance));
        instance.looping = false;
        instance.animation = None;
        assert_ne!(initial, InstanceState::new(&instance));
        instance.animation = Some(1);
        assert_ne!(initial, InstanceState::new(&instance));
    }

    #[test]
    fn skin_joints_can_move_while_mesh_uniform_stays_unchanged() {
        let asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/skinned_cube.gltf")).unwrap();
        let before = asset.pose(Some(0), 0.0, false);
        let after = asset.pose(Some(0), 1.0, false);
        let mesh = asset.nodes.iter().position(|node| node.skin.is_some()).unwrap();
        let skin = &asset.skins[asset.nodes[mesh].skin.unwrap()];
        assert_eq!(before[mesh], after[mesh]);
        assert!(skin.joints.iter().any(|&joint| before[joint] != after[joint]),
            "vertex updates must remain independent of the mesh uniform cache");
    }
}
