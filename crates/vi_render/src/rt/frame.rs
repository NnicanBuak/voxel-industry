//! Passes of the ray tracing path: trace → G-buffer, sun shadows → mask, then a fullscreen
//! lighting pass that runs the shared `shade_hit` on both. The scene bind group (group 0) is the
//! one every other voxel pass uses; group 1 holds the acceleration structure and the buffers.

use wgpu::util::DeviceExt;

use super::RtScene;

/// Bytes of one G-buffer texel (`RtHit` in rt_gbuffer.wgsl).
const HIT_STRIDE: u64 = 20;
/// Bytes of one shadow mask value.
const SHADOW_STRIDE: u64 = 4;

/// Shader source of the compute passes. `building_grid_inv` is prepended like for every voxel shader.
pub fn trace_source(building_grid_inv: f32) -> String {
    format!(
        "enable wgpu_ray_query;\nconst BUILDING_GRID_INV: f32 = {building_grid_inv:?};\n{}\n{}\n{}\n{}",
        include_str!("../shaders/common.wgsl"),
        include_str!("../shaders/world.wgsl"),
        include_str!("../shaders/rt_gbuffer.wgsl"),
        include_str!("../shaders/rt_trace.wgsl"),
    )
}

/// Shader source of the lighting pass.
pub fn light_source(building_grid_inv: f32) -> String {
    format!(
        "const BUILDING_GRID_INV: f32 = {building_grid_inv:?};\n{}\n{}\n{}\n{}",
        include_str!("../shaders/common.wgsl"),
        include_str!("../shaders/world.wgsl"),
        include_str!("../shaders/rt_gbuffer.wgsl"),
        include_str!("../shaders/rt_light.wgsl"),
    )
}

/// Pipelines and per-resolution buffers of the RT path.
pub struct RtFrame {
    size: (u32, u32),
    hits: wgpu::Buffer,
    shadows: wgpu::Buffer,
    params: wgpu::Buffer,
    trace_layout: wgpu::BindGroupLayout,
    light_layout: wgpu::BindGroupLayout,
    trace_group: wgpu::BindGroup,
    light_group: wgpu::BindGroup,
    /// `RtScene::generation` the trace group was made for.
    generation: u64,
    primary: wgpu::ComputePipeline,
    shadow: wgpu::ComputePipeline,
    dda_primary: wgpu::ComputePipeline,
    dda_shadow: wgpu::ComputePipeline,
    light: wgpu::RenderPipeline,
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

    /// `scene_layout` is the voxel scene bind group layout; `targets` and `depth` describe the HDR
    /// scene pass the lighting draws into.
    pub fn new(
        device: &wgpu::Device,
        scene_layout: &wgpu::BindGroupLayout,
        scene: &RtScene,
        size: (u32, u32),
        targets: &[Option<wgpu::ColorTargetState>],
        depth: Option<wgpu::DepthStencilState>,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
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
                storage(4, compute, false),
                uniform(5, compute),
            ],
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt light"),
            entries: &[storage(0, fragment, true), storage(1, fragment, true), uniform(2, fragment)],
        });
        let building_grid_inv = vi_core::units::BUILDING_BLOCK_VOXELS.recip();
        let trace_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt trace"),
            source: wgpu::ShaderSource::Wgsl(trace_source(building_grid_inv).into()),
        });
        let light_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt light"),
            source: wgpu::ShaderSource::Wgsl(light_source(building_grid_inv).into()),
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
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&trace_pipeline_layout),
                module: &trace_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        };
        let primary = compute_pipeline("rt_primary");
        let shadow = compute_pipeline("rt_shadow");
        let dda_primary = compute_pipeline("dda_primary");
        let dda_shadow = compute_pipeline("dda_shadow");
        let constants = [("SHADOW_FROM_BUFFER", 1.0), ("EVALUATE_SHADOWS", 1.0)];
        let options = || wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() };
        let light = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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

        let (hits, shadows, params, trace_group, light_group) = Self::resources(device, &trace_layout, &light_layout, scene, size);
        Self {
            size,
            hits,
            shadows,
            params,
            trace_layout,
            light_layout,
            trace_group,
            light_group,
            generation: scene.generation,
            primary,
            shadow,
            dda_primary,
            dda_shadow,
            light,
        }
    }

    /// Buffers and bind groups that depend on the resolution.
    fn resources(
        device: &wgpu::Device,
        trace_layout: &wgpu::BindGroupLayout,
        light_layout: &wgpu::BindGroupLayout,
        scene: &RtScene,
        size: (u32, u32),
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup, wgpu::BindGroup) {
        let pixels = u64::from(size.0) * u64::from(size.1);
        let hits = buffer(device, "rt g-buffer", pixels * HIT_STRIDE);
        let shadows = buffer(device, "rt shadow mask", pixels * SHADOW_STRIDE);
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
                wgpu::BindGroupEntry { binding: 1, resource: shadows.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            ],
        });
        let trace_group = Self::trace_group(device, trace_layout, scene, &hits, &shadows, &params);
        (hits, shadows, params, trace_group, light_group)
    }

    /// Reallocates the G-buffer for a new resolution; the pipelines are kept.
    pub fn resize(&mut self, device: &wgpu::Device, scene: &RtScene, size: (u32, u32)) {
        let (hits, shadows, params, trace_group, light_group) =
            Self::resources(device, &self.trace_layout, &self.light_layout, scene, size);
        self.hits = hits;
        self.shadows = shadows;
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
        shadows: &wgpu::Buffer,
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
                wgpu::BindGroupEntry { binding: 4, resource: shadows.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: params.as_entire_binding() },
            ],
        })
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Bytes of the G-buffer and the shadow mask.
    pub fn bytes(&self) -> u64 {
        self.hits.size() + self.shadows.size()
    }

    /// Rebinds the acceleration structure and pools after `scene` reallocated them.
    pub fn sync(&mut self, device: &wgpu::Device, scene: &RtScene) {
        if self.generation != scene.generation {
            self.trace_group = Self::trace_group(device, &self.trace_layout, scene, &self.hits, &self.shadows, &self.params);
            self.generation = scene.generation;
        }
    }

    /// Trace and shadow passes. Call [`Self::sync`] first. `scene_group` is the voxel scene bind
    /// group; `software` runs the DDA instead of the hardware rays.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        software: bool,
        scene_group: &wgpu::BindGroup,
        trace_timing: Option<wgpu::ComputePassTimestampWrites<'_>>,
        shadow_timing: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let groups = (self.size.0.div_ceil(8), self.size.1.div_ceil(8));
        let (primary, shadow) = if software { (&self.dda_primary, &self.dda_shadow) } else { (&self.primary, &self.shadow) };
        for (label, pipeline, timestamp_writes) in [("g-buffer trace", primary, trace_timing), ("g-buffer shadows", shadow, shadow_timing)] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, scene_group, &[]);
            pass.set_bind_group(1, &self.trace_group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
    }

    /// Lighting draw inside the HDR scene pass; group 0 must already be the scene bind group.
    pub fn draw_light(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(1, &self.light_group, &[]);
        pass.set_pipeline(&self.light);
        pass.draw(0..3, 0..1);
    }
}
