//! Indirect diffuse light on the RT G-buffer (shaders/rt_gi.wgsl): a quarter-resolution trace pass,
//! a resolve pass that folds the samples into the reprojected history, and a spatial filter. All
//! state lives in one storage buffer, in `vec2<u32>` units:
//!
//! | part | size |
//! |---|---|
//! | raw samples, 2 per half-resolution pixel | `2 * Q` |
//! | history colour and count, 2 frames | `2 * N` |
//! | history normal and distance, 2 frames | `2 * N` |
//! | smoothed result read by the lighting pass | `N` |
//!
//! `N` is the pixel count, `Q` the half-resolution pixel count.

use crate::PipelineGate as _;
use wgpu::util::DeviceExt;

/// Mirror of `GiParams` in rt_gi.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GiParams {
    prev_view_proj: [[f32; 4]; 4],
    prev_cam: [f32; 4],
    /// Frame index, history parity, pixel count, half-resolution pixel count.
    info: [u32; 4],
    /// Half-resolution width and height.
    half_size: [u32; 4],
}

/// Shader source of the GI passes: the trace module plus `rt_gi.wgsl`.
pub fn gi_source(building_grid_inv: f32) -> String {
    format!("{}\n{}", super::frame::trace_source(building_grid_inv), include_str!("../shaders/rt_gi.wgsl"))
}

fn half(size: (u32, u32)) -> (u32, u32) {
    (size.0.div_ceil(2), size.1.div_ceil(2))
}

/// Offset in `vec2<u32>` units of the smoothed result, which the lighting pass reads.
fn result_offset(size: (u32, u32)) -> u32 {
    let pixels = size.0 * size.1;
    let quarter = half(size).0 * half(size).1;
    2 * quarter + 4 * pixels
}

// Matches RtComparison in frame.rs. Only the diagnostic hardware-vs-software
// comparison uses this entry point. Production software rendering uses its own path.
#[derive(Clone)]
struct GiComparison {
    device: wgpu::Device,
    layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    cache: Option<wgpu::PipelineCache>,
    pipeline: std::sync::Arc<std::sync::OnceLock<wgpu::ComputePipeline>>,
}

impl GiComparison {
    fn pipeline(&self) -> &wgpu::ComputePipeline {
        self.pipeline.get_or_init(|| self.device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
            label: Some("gi_trace_dda"),
            layout: Some(&self.layout),
            module: &self.shader,
            entry_point: Some("gi_trace_dda"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("HARDWARE_TRAVERSAL", 0.0)], ..Default::default()
            },
            cache: self.cache.as_ref(),
        }))
    }
}

#[derive(Clone)]
pub(crate) struct GiPipelines {
    layout: wgpu::BindGroupLayout,
    trace_rt: wgpu::ComputePipeline,
    comparison: GiComparison,
    resolve: wgpu::ComputePipeline,
    spatial: wgpu::ComputePipeline,
}

pub struct RtGi {
    size: (u32, u32),
    trace_size: (u32, u32),
    data: wgpu::Buffer,
    params: wgpu::Buffer,
    group: wgpu::BindGroup,
    trace_rt: wgpu::ComputePipeline,
    comparison: GiComparison,
    resolve: wgpu::ComputePipeline,
    spatial: wgpu::ComputePipeline,
    frame_index: u32,
    previous: ([[f32; 4]; 4], [f32; 4]),
    started: bool,
}

impl RtGi {
    /// Bytes of the state buffer for `size`.
    pub fn bytes(size: (u32, u32)) -> u64 {
        let pixels = u64::from(size.0) * u64::from(size.1);
        let quarter = u64::from(half(size).0) * u64::from(half(size).1);
        (2 * quarter + 5 * pixels) * 8
    }

    /// Whether the state buffer of this resolution fits the device's storage binding limit.
    pub fn supported(device: &wgpu::Device, size: (u32, u32)) -> bool {
        Self::bytes(size) <= u64::from(device.limits().max_storage_buffer_binding_size)
    }

    pub fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        let compute = wgpu::ShaderStages::COMPUTE;
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt gi"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        })
    }

    /// `scene_layout` and `trace_layout` are the groups 0 and 1 of the trace passes.
    pub(crate) fn compile(
        device: &wgpu::Device,
        scene_layout: &wgpu::BindGroupLayout,
        trace_layout: &wgpu::BindGroupLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> GiPipelines {
        let layout = Self::layout(device);
        let building_grid_inv = vi_core::units::BUILDING_BLOCK_VOXELS.recip();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt gi"),
            source: crate::shader_src::wgsl(&gi_source(building_grid_inv)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt gi"),
            bind_group_layouts: &[Some(scene_layout), Some(trace_layout), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &'static str| {
            let constants = [("HARDWARE_TRAVERSAL", if entry == "gi_trace_rt" { 1.0 } else { 0.0 })];
            device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                cache,
            })
        };
        GiPipelines {
            layout,
            trace_rt: pipeline("gi_trace_rt"),
            comparison: GiComparison {
                device: device.clone(), layout: pipeline_layout.clone(), shader: module.clone(),
                cache: cache.cloned(), pipeline: Default::default(),
            },
            resolve: pipeline("gi_resolve"),
            spatial: pipeline("gi_spatial"),
        }
    }

    pub(crate) fn new(device: &wgpu::Device, size: (u32, u32), pipelines: GiPipelines) -> Self {
        let GiPipelines { layout, trace_rt, comparison, resolve, spatial } = pipelines;
        let data = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt gi state"),
            size: Self::bytes(size),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt gi params"),
            contents: bytemuck::bytes_of(&<GiParams as bytemuck::Zeroable>::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt gi"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: data.as_entire_binding() },
            ],
        });
        Self {
            size,
            trace_size: half(size),
            data,
            params,
            group,
            trace_rt,
            comparison,
            resolve,
            spatial,
            frame_index: 0,
            previous: ([[0.0; 4]; 4], [0.0; 4]),
            started: false,
        }
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// The state buffer and the uniform for the lighting pass: the offset of the smoothed result.
    pub fn result(&self) -> (&wgpu::Buffer, [u32; 4]) {
        (&self.data, [result_offset(self.size), 0, 0, 0])
    }

    /// Advances to a new frame. `view_proj` and `cam_pos` are the current camera (camera-relative
    /// projection, position in voxels); the previous ones reproject the history.
    pub fn begin_frame(&mut self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], cam_pos: [f32; 4], quality: crate::LightingQuality) {
        if !self.started {
            self.previous = (view_proj, cam_pos);
            self.started = true;
        }
        self.frame_index = self.frame_index.wrapping_add(1);
        let pixels = self.size.0 * self.size.1;
        let quarter = half(self.size).0 * half(self.size).1;
        let stride = if quality == crate::LightingQuality::Low { 4 } else { 2 };
        let rays = if quality == crate::LightingQuality::High { 2 } else { 1 };
        self.trace_size = (self.size.0.div_ceil(stride), self.size.1.div_ceil(stride));
        let params = GiParams {
            prev_view_proj: self.previous.0,
            prev_cam: self.previous.1,
            info: [self.frame_index, self.frame_index & 1, pixels, quarter],
            half_size: [self.trace_size.0, self.trace_size.1, stride, rays],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.previous = (view_proj, cam_pos);
    }

    /// Trace, resolve and filter passes after the G-buffer and its shadows exist. `software`
    /// follows the primary tracer: the DDA instead of the hardware rays.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        software: bool,
        scene_group: &wgpu::BindGroup,
        trace_group: &wgpu::BindGroup,
        timing: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let full = (self.size.0.div_ceil(8), self.size.1.div_ceil(8));
        let quarter = (self.trace_size.0.div_ceil(8), self.trace_size.1.div_ceil(8));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt gi"), timestamp_writes: timing });
        pass.set_bind_group(0, scene_group, &[]);
        pass.set_bind_group(1, trace_group, &[]);
        pass.set_bind_group(2, &self.group, &[]);
        pass.set_pipeline(if software { self.comparison.pipeline() } else { &self.trace_rt });
        pass.dispatch_workgroups(quarter.0, quarter.1, 1);
        pass.set_pipeline(&self.resolve);
        pass.dispatch_workgroups(full.0, full.1, 1);
        pass.set_pipeline(&self.spatial);
        pass.dispatch_workgroups(full.0, full.1, 1);
    }
}
