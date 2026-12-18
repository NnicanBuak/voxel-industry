//! Passes of the ray tracing path: trace в†’ G-buffer, sun shadows в†’ mask, then a fullscreen
//! lighting pass that runs the shared `shade_hit` on both. The scene bind group (group 0) is the
//! one every other voxel pass uses; group 1 holds the acceleration structure and the buffers.

use crate::PipelineGate as _;
use wgpu::util::DeviceExt;

use super::{RtGi, RtScene};

/// Bytes of one G-buffer texel (`RtHit` in rt_gbuffer.wgsl); it also holds the sun visibility.
const HIT_STRIDE: u64 = 20;

/// Shader source of the compute passes. `building_grid_inv` is prepended like for every voxel shader.
pub fn trace_source(building_grid_inv: f32) -> String {
    format!(
        "enable wgpu_ray_query;\nconst BUILDING_GRID_INV: f32 = {building_grid_inv:?};\n{}\n{}\n{}\n{}",
        crate::shader_src::COMMON.replace(
            "// HW_RESIDENT_BODY", include_str!("../shaders/rt_resident.wgsl")),
        include_str!("../shaders/world.wgsl"),
        include_str!("../shaders/rt_gbuffer.wgsl"),
        include_str!("../shaders/rt_trace.wgsl"),
    )
}

/// Shader source of the lighting pass.
pub fn light_source(building_grid_inv: f32) -> String {
    format!(
        "const BUILDING_GRID_INV: f32 = {building_grid_inv:?};\n{}\n{}\n{}\n{}",
        crate::shader_src::COMMON,
        include_str!("../shaders/world.wgsl"),
        include_str!("../shaders/rt_gbuffer.wgsl"),
        include_str!("../shaders/rt_light.wgsl"),
    )
}

// The legacy RT-bound software comparison remains callable, but is no longer compiled
// when the actual renderer uses hardware rays. Explicit software mode uses DdaFrame.
#[derive(Clone)]
struct RtComparison {
    device: wgpu::Device,
    layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    cache: Option<wgpu::PipelineCache>,
    pipelines: std::sync::Arc<std::sync::OnceLock<(wgpu::ComputePipeline, wgpu::ComputePipeline)>>,
}

impl RtComparison {
    fn pipelines(&self) -> &(wgpu::ComputePipeline, wgpu::ComputePipeline) {
        self.pipelines.get_or_init(|| {
            let make = |entry| self.device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&self.layout), module: &self.shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("HARDWARE_TRAVERSAL", 0.0)], ..Default::default()
                },
                cache: self.cache.as_ref(),
            });
            (make("dda_primary"), make("dda_shadow"))
        })
    }
}

#[derive(Clone)]
pub(crate) struct RtPipelines {
    trace_layout: wgpu::BindGroupLayout,
    light_layout: wgpu::BindGroupLayout,
    primary: wgpu::ComputePipeline,
    shadow: wgpu::ComputePipeline,
    comparison: RtComparison,
    light: wgpu::RenderPipeline,
}

impl RtPipelines {
    pub(crate) fn trace_layout(&self) -> &wgpu::BindGroupLayout { &self.trace_layout }
}

/// Pipelines and per-resolution buffers of the RT path.
pub struct RtFrame {
    pub indirect_quality: crate::LightingQuality,
    size: (u32, u32),
    hits: wgpu::Buffer,
    params: wgpu::Buffer,
    trace_layout: wgpu::BindGroupLayout,
    light_layout: wgpu::BindGroupLayout,
    trace_group: wgpu::BindGroup,
    light_group: wgpu::BindGroup,
    /// `RtScene::generation` the trace group was made for.
    generation: u64,
    primary: wgpu::ComputePipeline,
    shadow: wgpu::ComputePipeline,
    comparison: RtComparison,
    light: wgpu::RenderPipeline,
    /// Indirect light passes; present while the setting is on. The lighting pass reads their result.
    gi: Option<RtGi>,
    /// Stand-ins for the GI buffers while the passes are off (the lighting pass always binds them).
    gi_dummy: wgpu::Buffer,
    gi_offsets: wgpu::Buffer,
}

fn storage(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl RtFrame {
    /// Whether the G-buffer of this resolution fits the device's storage binding limit.
    pub fn supported(device: &wgpu::Device, size: (u32, u32)) -> bool {
        u64::from(size.0) * u64::from(size.1) * HIT_STRIDE <= u64::from(device.limits().max_storage_buffer_binding_size)
    }

    pub(crate) fn compile(
        device: &wgpu::Device,
        scene_layout: &wgpu::BindGroupLayout,
        targets: &[Option<wgpu::ColorTargetState>],
        depth: Option<wgpu::DepthStencilState>,
        cache: Option<&wgpu::PipelineCache>,
    ) -> RtPipelines {
        let compute = wgpu::ShaderStages::COMPUTE;
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt trace"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: compute,
                    ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
                    count: None,
                },
                storage(1, compute, true),
                storage(2, compute, true),
                storage(3, compute, false),
                uniform(4, compute),
            ],
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt light"),
            entries: &[storage(0, fragment, true), uniform(1, fragment), storage(2, fragment, true), uniform(3, fragment)],
        });
        let building_grid_inv = vi_core::units::BUILDING_BLOCK_VOXELS.recip();
        let trace_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt trace"),
            source: crate::shader_src::wgsl(&trace_source(building_grid_inv)),
        });
        let light_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt light"),
            source: crate::shader_src::wgsl(&light_source(building_grid_inv)),
        });
        let trace_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt trace"),
            bind_group_layouts: &[Some(scene_layout), Some(&trace_layout)],
            immediate_size: 0,
        });
        let light_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt light"),
            bind_group_layouts: &[Some(scene_layout), Some(&light_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = |entry: &'static str| {
            let constants = [("HARDWARE_TRAVERSAL", if entry.starts_with("rt_") { 1.0 } else { 0.0 })];
            device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&trace_pipeline_layout),
                module: &trace_module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                cache,
            })
        };
        let primary = compute_pipeline("rt_primary");
        let shadow = compute_pipeline("rt_shadow");
        let comparison = RtComparison { device: device.clone(), layout: trace_pipeline_layout.clone(),
            shader: trace_module.clone(), cache: cache.cloned(), pipelines: Default::default() };
        let constants = [("SHADOW_FROM_BUFFER", 1.0), ("EVALUATE_SHADOWS", 1.0)];
        let options = || wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() };
        let light = device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
            multiview_mask: None,
            label: Some("rt light"),
            layout: Some(&light_pipeline_layout),
            vertex: wgpu::VertexState { module: &light_module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: options() },
            fragment: Some(wgpu::FragmentState { module: &light_module, entry_point: Some("fs_world_rt"), targets, compilation_options: options() }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth,
            multisample: wgpu::MultisampleState::default(),
            cache,
        });

        RtPipelines { trace_layout, light_layout, primary, shadow, comparison, light }
    }

    pub(crate) fn from_pipelines(
        device: &wgpu::Device,
        scene: &RtScene,
        size: (u32, u32),
        pipelines: RtPipelines,
    ) -> Self {
        let RtPipelines { trace_layout, light_layout, primary, shadow, comparison, light } = pipelines;
        let gi_dummy = buffer(device, "rt gi placeholder", 16);
        let gi_offsets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt gi offsets"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let (hits, params, trace_group, light_group) =
            Self::resources(device, &trace_layout, &light_layout, scene, size, &gi_dummy, &gi_offsets);
        Self {
            size,
            hits,
            params,
            indirect_quality: crate::LightingQuality::default(),
            trace_layout,
            light_layout,
            trace_group,
            light_group,
            generation: scene.generation,
            primary,
            shadow,
            comparison,
            light,
            gi: None,
            gi_dummy,
            gi_offsets,
        }
    }

    /// Buffers and bind groups that depend on the resolution.
    fn resources(
        device: &wgpu::Device,
        trace_layout: &wgpu::BindGroupLayout,
        light_layout: &wgpu::BindGroupLayout,
        scene: &RtScene,
        size: (u32, u32),
        gi_data: &wgpu::Buffer,
        gi_offsets: &wgpu::Buffer,
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup, wgpu::BindGroup) {
        let pixels = u64::from(size.0) * u64::from(size.1);
        let hits = buffer(device, "rt g-buffer", pixels * HIT_STRIDE);
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt frame size"),
            contents: bytemuck::cast_slice(&[size.0, size.1, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let light_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt light"),
            layout: light_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: hits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: gi_data.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: gi_offsets.as_entire_binding() },
            ],
        });
        let trace_group = Self::trace_group(device, trace_layout, scene, &hits, &params);
        (hits, params, trace_group, light_group)
    }

    /// Reallocates the G-buffer for a new resolution; the pipelines are kept.
    pub fn resize(&mut self, device: &wgpu::Device, scene: &RtScene, size: (u32, u32)) {
        // The GI state is sized to the frame: it is created again by `set_gi`.
        self.gi = None;
        let (hits, params, trace_group, light_group) =
            Self::resources(device, &self.trace_layout, &self.light_layout, scene, size, &self.gi_dummy, &self.gi_offsets);
        self.hits = hits;
        self.params = params;
        self.trace_group = trace_group;
        self.light_group = light_group;
        self.generation = scene.generation;
        self.size = size;
    }

    fn trace_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        scene: &RtScene,
        hits: &wgpu::Buffer,
        params: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt trace"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: scene.tlas().as_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scene.aabb_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: scene.mask_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: hits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: params.as_entire_binding() },
            ],
        })
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Bytes of the G-buffer.
    pub fn bytes(&self) -> u64 {
        self.hits.size()
    }

    /// Switches the indirect light passes on or off, creating their buffers for the current size.
    /// Returns whether they are running (they need a state buffer within the storage binding limit).
    pub fn set_gi(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_layout: &wgpu::BindGroupLayout,
        wanted: bool,
        cache: Option<&crate::ShaderCache>,
    ) -> bool {
        let wanted = wanted && RtGi::supported(device, self.size);
        if wanted == self.gi.is_some() {
            return wanted;
        }
        self.gi = wanted.then(|| {
            let pipelines = match cache {
                Some(cache) => cache.rt_gi_pipelines(device, scene_layout, &self.trace_layout),
                None => RtGi::compile(device, scene_layout, &self.trace_layout, None),
            };
            RtGi::new(device, self.size, pipelines)
        });
        let (data, offsets) = match &self.gi {
            Some(gi) => gi.result(),
            None => (&self.gi_dummy, [0; 4]),
        };
        queue.write_buffer(&self.gi_offsets, 0, bytemuck::cast_slice(&offsets));
        self.light_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt light"),
            layout: &self.light_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.hits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: data.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.gi_offsets.as_entire_binding() },
            ],
        });
        wanted
    }

    /// Whether the indirect light passes run in this frame's `encode`.
    pub fn gi_ready(&self) -> bool {
        self.gi.is_some()
    }

    /// Advances the indirect light history to the current camera; call once per frame, before `encode`.
    pub fn gi_begin(&mut self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], cam_pos: [f32; 4]) {
        if let Some(gi) = self.gi.as_mut() {
            gi.begin_frame(queue, view_proj, cam_pos, self.indirect_quality);
        }
    }

    /// Rebinds the acceleration structure and pools after `scene` reallocated them.
    pub fn sync(&mut self, device: &wgpu::Device, scene: &RtScene) {
        if self.generation != scene.generation {
            self.trace_group = Self::trace_group(device, &self.trace_layout, scene, &self.hits, &self.params);
            self.generation = scene.generation;
        }
    }

    /// Trace and shadow passes. Call [`Self::sync`] first. `scene_group` is the voxel scene bind
    /// group; `software` runs the DDA instead of the hardware rays.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        software: bool,
        shadows: bool,
        scene_group: &wgpu::BindGroup,
        trace_timing: Option<wgpu::ComputePassTimestampWrites<'_>>,
        shadow_timing: Option<wgpu::ComputePassTimestampWrites<'_>>,
        gi_timing: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let groups = (self.size.0.div_ceil(8), self.size.1.div_ceil(8));
        let (primary, shadow) = if software { let p = self.comparison.pipelines(); (&p.0, &p.1) } else { (&self.primary, &self.shadow) };
        for (label, pipeline, timestamp_writes) in [("g-buffer trace", primary, trace_timing), ("g-buffer shadows", shadow, shadow_timing)] {
            // With shadows off the lighting pass treats every hit as lit; no shadow job is needed.
            if !shadows && label == "g-buffer shadows" { continue; }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, scene_group, &[]);
            pass.set_bind_group(1, &self.trace_group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        if let Some(gi) = &self.gi {
            gi.encode(encoder, software, scene_group, &self.trace_group, gi_timing);
        }
    }

    /// Lighting draw inside the HDR scene pass; group 0 must already be the scene bind group.
    pub fn draw_light(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(1, &self.light_group, &[]);
        pass.set_pipeline(&self.light);
        pass.draw(0..3, 0..1);
    }
}

const DDA_HIT_STRIDE: u64 = 32;
const DDA_REFLECTION_STRIDE: u64 = 32;

/// Software shader source, with no ray-query syntax or acceleration structure bindings.
pub fn dda_trace_source(building_grid_inv: f32) -> String {
    format!("const BUILDING_GRID_INV: f32 = {building_grid_inv:?};\n{}\n{}\n{}\n{}",
        crate::shader_src::COMMON, include_str!("../shaders/world.wgsl"),
        include_str!("../shaders/rt_gbuffer.wgsl"), include_str!("../shaders/dda_trace.wgsl"))
}

/// Retain the exact shared material code but remove its inline sun / secondary ray work.
pub fn dda_light_source(building_grid_inv: f32) -> String {
    let common = crate::shader_src::COMMON.replace(
        "reflection_radiance(origin, direction, distance)",
        "select(dda_cached_mirror, dda_cached_behind, exit_ray)");
    let mut dda_world = include_str!("../shaders/world.wgsl").to_owned();
    let start = dda_world.find("    var shadow = 0.0;\n    if (SHADOW_FROM_BUFFER)").expect("world shadow branch");
    let end = start + dda_world[start..].find("    if (!terrain_sun_uses_shading_normal(natural) && frame.params.w >= 0.0)").expect("world shadow end");
    dda_world.replace_range(start..end, "    var shadow = shadow_in;\n    if (frame.params.w < 0.0) {\n        let surface = p + n * 0.05;\n        shadow = mix(sun_sky_access(surface), far_sun_access(surface), far_shadow_fade(hit.t));\n    }\n");
    format!("const BUILDING_GRID_INV: f32 = {building_grid_inv:?};\n{common}\n{dda_world}\n{}\n{}",
        include_str!("../shaders/rt_gbuffer.wgsl"), include_str!("../shaders/dda_light.wgsl"))
}

#[derive(Clone)]
pub(crate) struct DdaPipelines {
    trace_layout: wgpu::BindGroupLayout,
    light_layout: wgpu::BindGroupLayout,
    primary: wgpu::ComputePipeline,
    shadow: wgpu::ComputePipeline,
    reflections: wgpu::ComputePipeline,
    light: wgpu::RenderPipeline,
}

pub(crate) struct DdaFrame {
    size: (u32, u32),
    material_detail: bool,
    _hits: wgpu::Buffer,
    _reflections: wgpu::Buffer,
    _params: wgpu::Buffer,
    trace_group: wgpu::BindGroup,
    light_group: wgpu::BindGroup,
    pipelines: DdaPipelines,
}

impl DdaFrame {
    pub(crate) fn capable(device: &wgpu::Device) -> bool {
        // Group 0 has ten storage buffers visible to the compute/fragment stages.
        device.limits().max_storage_buffers_per_shader_stage >= 12
    }

    pub(crate) fn supported(device: &wgpu::Device, size: (u32, u32)) -> bool {
        let bytes = u64::from(size.0) * u64::from(size.1) * DDA_HIT_STRIDE;
        Self::capable(device) && bytes <= u64::from(device.limits().max_storage_buffer_binding_size)
            && bytes <= device.limits().max_buffer_size
    }

    pub(crate) fn compile(device: &wgpu::Device, scene: &wgpu::BindGroupLayout,
        targets: &[Option<wgpu::ColorTargetState>], depth: Option<wgpu::DepthStencilState>,
        cache: Option<&wgpu::PipelineCache>) -> DdaPipelines {
        let c = wgpu::ShaderStages::COMPUTE;
        let f = wgpu::ShaderStages::FRAGMENT;
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DDA G-buffer write"),
            entries: &[storage(0, c, false), uniform(1, c), storage(2, c, false)],
        });
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DDA G-buffer read"),
            entries: &[storage(0, f, true), uniform(1, f), storage(2, f, true)],
        });
        let trace_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("DDA trace layout"), bind_group_layouts: &[Some(scene), Some(&trace_layout)], immediate_size: 0,
        });
        let light_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("DDA material layout"), bind_group_layouts: &[Some(scene), Some(&light_layout)], immediate_size: 0,
        });
        let inv = vi_core::units::BUILDING_BLOCK_VOXELS.recip();
        let trace_source = dda_trace_source(inv);
        let compute = |entry| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry), source: crate::shader_src::wgsl_selected_defaults(&trace_source, &[entry]),
            });
            device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&trace_pipeline_layout), module: &module,
                entry_point: Some(entry), compilation_options: Default::default(), cache,
            })
        };
        let primary = compute("dda_primary");
        let shadow = compute("dda_sun");
        let reflections = compute("dda_reflect");
        let light_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DDA material light"), source: crate::shader_src::wgsl_selected_defaults(&dda_light_source(inv), &["vs_fullscreen", "fs_world_dda"]),
        });
        let light = device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
            multiview_mask: None, label: Some("DDA material light"), layout: Some(&light_pipeline_layout),
            vertex: wgpu::VertexState { module: &light_module, entry_point: Some("vs_fullscreen"),
                buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &light_module, entry_point: Some("fs_world_dda"),
                targets, compilation_options: Default::default() }),
            primitive: Default::default(), depth_stencil: depth, multisample: Default::default(), cache,
        });
        DdaPipelines { trace_layout, light_layout, primary, shadow, reflections, light }
    }

    pub(crate) fn bytes(&self) -> u64 { self._hits.size() + self._reflections.size() }

    pub(crate) fn matches(&self, size: (u32, u32), material_detail: bool) -> bool {
        self.size == size && self.material_detail == material_detail
    }

    pub(crate) fn new(device: &wgpu::Device, size: (u32, u32), material_detail: bool, pipelines: DdaPipelines) -> Self {
        let pixels = u64::from(size.0) * u64::from(size.1);
        let hits = buffer(device, "DDA G-buffer", pixels * DDA_HIT_STRIDE);
        let reflections = buffer(device, "DDA ice secondary radiance",
            if material_detail { pixels * DDA_REFLECTION_STRIDE } else { DDA_REFLECTION_STRIDE });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("DDA frame size"), contents: bytemuck::cast_slice(&[size.0, size.1, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = |layout| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("DDA frame"), layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: hits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: reflections.as_entire_binding() },
            ],
        });
        let trace_group = group(&pipelines.trace_layout);
        let light_group = group(&pipelines.light_layout);
        Self { size, material_detail, _hits: hits, _reflections: reflections, _params: params,
            trace_group, light_group, pipelines }
    }

    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, shadows: bool,
        scene: &wgpu::BindGroup, trace_timing: Option<wgpu::ComputePassTimestampWrites<'_>>,
        shadow_timing: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        let groups = (self.size.0.div_ceil(8), self.size.1.div_ceil(8));
        for (label, pipeline, enabled, timestamp_writes) in [
            ("DDA primary", &self.pipelines.primary, true, trace_timing),
            ("DDA sun", &self.pipelines.shadow, shadows, shadow_timing),
            ("DDA ice reflections", &self.pipelines.reflections, self.material_detail, None),
        ] {
            if !enabled { continue; }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, scene, &[]);
            pass.set_bind_group(1, &self.trace_group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
    }

    pub(crate) fn draw_light(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(1, &self.light_group, &[]);
        pass.set_pipeline(&self.pipelines.light);
        pass.draw(0..3, 0..1);
    }
}
