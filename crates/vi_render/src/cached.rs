//! Full-resolution intersection reuse. GPU coverage and four-frame deadlines override budgets.
use crate::PipelineGate as _;
use crate::{wgpu, Camera, ShaderCache};
use bytemuck::{Pod, Zeroable};
use std::sync::mpsc::{self, Receiver};

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub primary_rays: u32,
    pub reused: u32,
    pub pixels: u32,
    pub coverage: u32,
    pub max_age: u32,
    pub geometry_ms: f32,
    pub gi_ms: f32,
    pub gi_rays: u32,
    pub clipmap_texels: u32,
    pub gi_age: u32,
    pub timestamps: bool,
    /// World-space irradiance cache, when it provides the indirect light.
    pub hvic: crate::hvic::HvicStats,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    size: [u32; 4],
    state: [u32; 4],
    camera: [f32; 4],
    budget: [f32; 4],
}
#[derive(Clone)]
pub(crate) struct CachedPipelines {
    layout: wgpu::BindGroupLayout,
    empty_layout: wgpu::BindGroupLayout,
    source: String,
    compute: Vec<wgpu::ComputePipeline>,
    render: wgpu::RenderPipeline,
    /// Hit resolve alone, and shading with screen-space smoothed normals (Smoothness Quality Screen).
    hits: wgpu::RenderPipeline,
    smooth: wgpu::RenderPipeline,
}
struct Gi {
    groups: [wgpu::BindGroup; 2],
    pipeline: Option<wgpu::RenderPipeline>,
    pending: Option<Receiver<wgpu::RenderPipeline>>,
}
struct Readback {
    buffer: wgpu::Buffer,
    pending: Option<Receiver<Result<(), wgpu::BufferAsyncError>>>,
    recorded: bool,
}

pub(crate) struct CachedRenderer {
    pub indirect_quality: crate::LightingQuality,
    pipeline_cache: Option<std::sync::Arc<crate::ShaderCache>>,
    size: (u32, u32),
    groups: [wgpu::BindGroup; 2],
    params: wgpu::Buffer,
    dirty: wgpu::Buffer,
    work: wgpu::Buffer,
    _hits: [wgpu::Buffer; 2],
    layout: wgpu::BindGroupLayout,
    /// Group 1 is unused by the cached passes; kept so the cache keeps group 2.
    empty_layout: wgpu::BindGroupLayout,
    empty: wgpu::BindGroup,
    scene_layout: wgpu::BindGroupLayout,
    source: String,
    pipelines: CachedPipelines,
    gi: Option<Gi>,
    hvic: Option<crate::hvic::Hvic>,
    readbacks: Vec<Readback>,
    previous: Option<Camera>,
    frame: u32,
    index: usize,
    enabled: bool,
    refresh: f32,
    gi_fraction: f32,
    old_light: Option<[f32; 4]>,
    revision: u32,
    pub stats: CacheStats,
}

impl CachedRenderer {
    pub fn supported(device: &wgpu::Device, size: (u32, u32)) -> bool {
        u64::from(size.0) * u64::from(size.1) * 48
            <= device.limits().max_storage_buffer_binding_size as u64
            && device.limits().max_storage_buffers_per_shader_stage >= 15
    }
    pub fn size(&self) -> (u32, u32) {
        self.size
    }
    pub(crate) fn compile(
        device: &wgpu::Device,
        scene: &wgpu::BindGroupLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> CachedPipelines {
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cached intersections"),
            entries: &[
                storage(0, true),
                storage(1, false),
                storage(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(4, true),
            ],
        });
        let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unused cached group"),
            entries: &[],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cached voxel pipeline"),
        bind_group_layouts: &[Some(scene), Some(&empty_layout), Some(&layout)],
        immediate_size: 0,
        });
        let source = format!(
        "const BUILDING_GRID_INV: f32 = {:?};\n{}\n{}\n{}",
        vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
        crate::shader_src::COMMON,
        include_str!("shaders/world.wgsl"),
        include_str!("shaders/cached.wgsl")
        );
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cached geometry"),
            source: crate::shader_src::wgsl(&source),
        });
        let compute = [
            "cache_clear",
            "cache_depth",
            "cache_owner",
            "cache_coverage",
            "cache_classify",
        ]
        .map(|entry| {
            device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &m,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: cache,
            })
        })
        .to_vec();
        let render = render_pipeline(
            device,
            &pipeline_layout,
            &m,
            "fs_cached",
            false,
            cache,
        );
        let hits = overlay_pipeline(device, &pipeline_layout, &m, "fs_cached_hits", true, false, cache);
        let smooth = render_pipeline(device, &pipeline_layout, &m, "fs_cached_smooth", false, cache);
        CachedPipelines { layout, empty_layout, source, compute, render, hits, smooth }
    }

    pub fn new(
        device: &wgpu::Device,
        size: (u32, u32),
        scene: &wgpu::BindGroupLayout,
        pipeline_cache: Option<std::sync::Arc<ShaderCache>>,
        pipelines: CachedPipelines,
    ) -> Self {
        let layout = pipelines.layout.clone();
        let empty_layout = pipelines.empty_layout.clone();
        let source = pipelines.source.clone();
        let buffer = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let pixels = u64::from(size.0) * u64::from(size.1);
        let hits = std::array::from_fn(|_| buffer("persistent voxel hits", pixels * 48));
        // Header, one depth and owner per pixel, then one priority flag per tile.
        let tile_count = u64::from(size.0.div_ceil(8) * size.1.div_ceil(8));
        let work = buffer("cached depth arbitration and counters", 64 + pixels * 8 + tile_count * 4);
        let dirty = buffer(
            "dirty screen tiles",
            u64::from(size.0.div_ceil(8) * size.1.div_ceil(8)) * 4,
        );
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cache frame parameters"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cache ping pong"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: hits[1 - i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: hits[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: work.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dirty.as_entire_binding(),
                    },
                ],
            })
        });
        let empty = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("unused cached group"),
            layout: &empty_layout,
            entries: &[],
        });
        let readbacks = (0..3)
            .map(|_| Readback {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cache asynchronous statistics"),
                    // Cache counters, pass timings, then HVIC counters.
                    size: 304,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                pending: None,
                recorded: false,
            })
            .collect();
        Self {
            size,
            groups,
            params,
            dirty,
            work,
            _hits: hits,
            layout,
            empty_layout,
            empty,
            scene_layout: scene.clone(),
            source,
            pipelines,
            gi: None,
            hvic: None,
            readbacks,
            previous: None,
            frame: 0,
            index: 0,
            enabled: false,
            refresh: 0.0,
            indirect_quality: crate::LightingQuality::default(),
            pipeline_cache,
            gi_fraction: 1.0 / 16.0,
            old_light: None,
            revision: 0,
            stats: CacheStats::default(),
        }
    }
    pub fn poll(&mut self, device: &wgpu::Device, period: f32) {
        if let Some(hvic) = &mut self.hvic {
            hvic.poll();
        }
        if let Some(gi) = &mut self.gi {
            if let Some(Ok(p)) = gi.pending.as_ref().map(|r| r.try_recv()) {
                gi.pipeline = Some(p);
                gi.pending = None;
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in &mut self.readbacks {
            if slot.recorded {
                let (tx, rx) = mpsc::channel();
                slot.buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        let _ = tx.send(r);
                    });
                slot.pending = Some(rx);
                slot.recorded = false;
            }
            if let Some(Ok(result)) = slot.pending.as_ref().map(|r| r.try_recv()) {
                if result.is_ok() {
                    let data = slot.buffer.slice(..).get_mapped_range().unwrap();
                    let count: &[u32] = bytemuck::cast_slice(&data[..64]);
                    self.stats.primary_rays = count[1];
                    self.stats.reused = count[2];
                    self.stats.coverage = count[0];
                    self.stats.max_age = count[5];
                    self.stats.gi_rays = count[4];
                    self.stats.gi_age = count[6];
                    self.stats.pixels = self.size.0 * self.size.1;
                    let ticks: &[u64] = bytemuck::cast_slice(&data[64..]);
                    let ms = |i: usize| {
                        ticks[i * 2 + 1].saturating_sub(ticks[i * 2]) as f32 * period / 1e6
                    };
                    self.stats.geometry_ms = ms(0) + ms(6) + ms(3) + ms(8);
                    self.stats.gi_ms = ms(9);
                    if self.stats.timestamps && self.stats.geometry_ms > 0.0 {
                        self.refresh = (self.refresh + 0.05 * (8.0 / self.stats.geometry_ms - 1.0))
                            .clamp(0.0, 0.75);
                    }
                    if self.stats.timestamps && self.stats.gi_ms > 0.0 {
                        self.gi_fraction = (self.gi_fraction
                            * (2.0 * self.indirect_quality.budget_scale() / self.stats.gi_ms).clamp(0.5, 1.5))
                        .clamp(1.0 / 256.0, 0.25);
                    }
                    if let Some(hvic) = &mut self.hvic {
                        hvic.read_counters(bytemuck::cast_slice(&data[240..304]));
                        // The GI slot spans every HVIC pass, update and gather.
                        if self.stats.timestamps { hvic.adapt(self.stats.gi_ms / self.indirect_quality.budget_scale()); }
                        self.stats.hvic = hvic.stats;
                    } else {
                        self.stats.hvic = Default::default();
                    }
                    drop(data);
                    slot.buffer.unmap();
                }
                slot.pending = None;
            }
        }
    }
    pub fn preparing(&self) -> bool {
        self.gi.as_ref().is_some_and(|g| g.pipeline.is_none())
            || self.hvic.as_ref().is_some_and(|h| !h.ready())
    }
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: Camera,
        enabled: bool,
        gi: bool,
        rects: &[[u32; 4]],
        revision: u32,
        light: [f32; 4],
        timestamps: bool,
        hvic: bool,
        edits: &[(glam::IVec3, glam::IVec3)],
    ) {
        self.stats.timestamps = timestamps;
        let moving = self.previous.is_some_and(|p| {
            p.position.distance(camera.position) > 1e-4
                || p.forward.distance(camera.forward) > 1e-5
                || p.up.distance(camera.up) > 1e-5
        });
        let reset = self.previous.is_none_or(|p| {
            p.position.distance(camera.position) > 64.0
                || p.forward.dot(camera.forward) < 0.7
                || p.fov_y != camera.fov_y
        })
            || self.enabled != enabled
            || self.frame >= 1 << 20;
        if self.frame >= 1 << 20 {
            self.frame = 0;
        }
        self.frame += 1;
        let light_steady = self
            .old_light
            .is_some_and(|old| old.iter().zip(light).all(|(a, b)| (*a - b).abs() < 0.001));
        let history = light_steady && !reset;
        let changed = self.revision != revision;
        let tiles_x = self.size.0.div_ceil(8);
        let tiles_y = self.size.1.div_ceil(8);
        let mut dirty = vec![0u32; (tiles_x * tiles_y) as usize];
        for &[x, y, w, h] in rects {
            for ty in y / 8..(y + h).div_ceil(8).min(tiles_y) {
                for tx in x / 8..(x + w).div_ceil(8).min(tiles_x) {
                    dirty[(ty * tiles_x + tx) as usize] = 1;
                }
            }
        }
        queue.write_buffer(&self.dirty, 0, bytemuck::cast_slice(&dirty));
        let params = Params {
            size: [self.size.0, self.size.1, tiles_x, tiles_y],
            state: [
                self.frame,
                reset as u32,
                moving as u32,
                changed as u32 | ((!enabled as u32) << 1),
            ],
            camera: self
                .previous
                .map_or([0.; 4], |p| p.position.extend(0.).to_array()),
            budget: [
                if timestamps { self.refresh } else { 0.0 },
                if timestamps { self.gi_fraction } else { self.gi_fraction * self.indirect_quality.budget_scale() },
                history as u32 as f32,
                0.,
            ],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.previous = Some(camera);
        self.enabled = enabled;
        self.revision = revision;
        self.old_light = Some(light);
        if !gi {
            self.gi = None;
            self.hvic = None;
        } else if hvic {
            // HVIC is world-space: camera cuts and resets keep its light.
            self.gi = None;
            if self.hvic.is_none() { self.create_hvic(device); }
            self.hvic.as_mut().unwrap().prepare(queue, edits, !light_steady, timestamps, self.indirect_quality);
        } else {
            self.hvic = None;
            if self.gi.is_none() { self.create_gi(device); }
        }
    }

    pub fn hvic_active(&self) -> bool {
        self.hvic.is_some()
    }

    /// Creates the HVIC and diffuse-GI pipelines (normally built when the setting is first
    /// enabled) and waits for their background compilation. One after the other: concurrent
    /// compilation crashed Intel's Vulkan driver (see `PipelineGate`).
    pub(crate) fn precompile_optional(&mut self, device: &wgpu::Device) {
        self.create_hvic(device);
        self.wait_optional(device);
        self.hvic = None;
        self.create_gi(device);
        self.wait_optional(device);
    }

    /// Warm only the selected indirect-light algorithm for the startup mode.
    pub(crate) fn precompile_selected_indirect(&mut self, device: &wgpu::Device, hvic: bool) {
        if hvic { self.create_hvic(device); } else { self.create_gi(device); }
        assert!(self.wait_optional(device), "selected cached indirect-light pipeline did not finish");
    }

    fn wait_optional(&mut self, device: &wgpu::Device) -> bool {
        let started = std::time::Instant::now();
        while started.elapsed() < std::time::Duration::from_secs(300) {
            self.poll(device, 0.0);
            let hvic_ready = self.hvic.as_ref().is_none_or(|h| h.ready());
            let gi_ready = self.gi.as_ref().is_none_or(|g| g.pipeline.is_some());
            if hvic_ready && gi_ready { return true; }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        log::warn!("optional cached pipelines did not finish within 300 s");
        false
    }

    fn create_hvic(&mut self, device: &wgpu::Device) {
        self.hvic = Some(crate::hvic::Hvic::new(
            device,
            [&self.scene_layout, &self.empty_layout, &self.layout],
            &self.source,
            self.size,
            self.pipeline_cache.clone(),
            |d, pl, m, entry, add, cache| overlay_pipeline(d, pl, m, entry, true, add, cache),
        ));
    }
    fn create_gi(&mut self, device: &wgpu::Device) {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("optional GI history"),
            entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding == 0,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let buffers: [wgpu::Buffer; 2] = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GI diffuse history"),
                size: u64::from(self.size.0) * u64::from(self.size.1) * 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let groups = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("GI ping pong"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers[1 - i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers[i].as_entire_binding(),
                    },
                ],
            })
        });
        // Reuse the scene layout from the main pipeline, adding optional group 3.
        let source = format!(
            "{}\n{}",
            self.source,
            include_str!("shaders/cached_gi.wgsl")
        );
        let (tx, rx) = mpsc::channel();
        let d = device.clone();
        let scene = self.scene_layout.clone();
        let empty_layout = self.empty_layout.clone();
        let cache_layout = self.layout.clone();
        let cache = self.pipeline_cache.clone();
        let _ = crate::spawn_pipeline("optional-diffuse-GI", move || {
            let compile = || {
                let _stage = crate::ShaderCache::stage(&cache, "cached indirect light");
                let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("diffuse GI"),
                    bind_group_layouts: &[Some(&scene), Some(&empty_layout), Some(&cache_layout), Some(&layout)],
                    immediate_size: 0,
                });
                let m = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("single bounce diffuse GI"),
                    source: crate::shader_src::wgsl(&source),
                });
                render_pipeline(&d, &pl, &m, "fs_cached_gi", true, cache.as_ref().and_then(|c| c.pipeline.as_ref()))
            };
            let p = match &cache {
                Some(cache) => cache.cached_gi.get_or_init(compile).clone(),
                None => compile(),
            };
            let _ = tx.send(p);
        });
        self.gi = Some(Gi {
            groups,
            pipeline: None,
            pending: Some(rx),
        });
    }
    pub fn encode_prepare(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::BindGroup,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let p = &self.pipelines;
        for (i, pipeline) in p.compute.iter().enumerate() {
            let writes = timestamps
                .as_ref()
                .map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: t.query_set,
                    beginning_of_pass_write_index: if i == 0 {
                        t.beginning_of_pass_write_index
                    } else {
                        None
                    },
                    end_of_pass_write_index: if i + 1 == p.compute.len() {
                        t.end_of_pass_write_index
                    } else {
                        None
                    },
                })
                // Interior passes have no boundary timestamps. wgpu rejects
                // Some(writes) when both indices are None.
                .filter(|t| {
                    t.beginning_of_pass_write_index.is_some()
                        || t.end_of_pass_write_index.is_some()
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cache reprojection/classification"),
                timestamp_writes: writes,
            });
            pass.set_bind_group(0, scene, &[]);
            pass.set_bind_group(1, &self.empty, &[]);
            pass.set_bind_group(2, &self.groups[self.index], &[]);
            pass.set_pipeline(pipeline);
            let groups = (self.size.0 * self.size.1).div_ceil(64);
            pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
        }
    }
    /// `smoothing` splits the pass: [`Self::draw_hits`] first, then this draw shades from the hits.
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &'a wgpu::BindGroup,
        smoothing: bool,
    ) {
        pass.set_pipeline(if smoothing { &self.pipelines.smooth } else { &self.pipelines.render });
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, &self.empty, &[]);
        pass.set_bind_group(2, &self.groups[self.index], &[]);
        pass.draw(0..3, 0..1);
    }
    /// Resolves and stores every primary hit without shading, so the shading pass can blur normals
    /// across neighbouring pixels. Run in its own render pass before [`Self::draw`] with smoothing.
    pub fn draw_hits<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &'a wgpu::BindGroup,
    ) {
        pass.set_pipeline(&self.pipelines.hits);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, &self.empty, &[]);
        pass.set_bind_group(2, &self.groups[self.index], &[]);
        pass.draw(0..3, 0..1);
    }
    /// HVIC passes use `split` (start on its first compute pass, end on the gather) so the GI
    /// slot covers the whole cache; the screen-space GI uses `timestamps`.
    pub fn draw_gi(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        scene: &wgpu::BindGroup,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
        split: Option<(wgpu::ComputePassTimestampWrites<'_>, wgpu::RenderPassTimestampWrites<'_>)>,
        hvic_debug: bool,
    ) {
        if let Some(hvic) = &self.hvic {
            if !hvic.ready() { return; }
            let groups = [scene, &self.empty, &self.groups[self.index]];
            let (begin, end) = split.map_or((None, None), |(b, e)| (Some(b), Some(e)));
            hvic.encode(encoder, groups, begin, self.size.0 * self.size.1);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some("HVIC gather"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view: hdr,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: end,
                occlusion_query_set: None,
            });
            hvic.gather(&mut pass, groups, hvic_debug);
            return;
        }
        let Some(gi) = &self.gi else {
            return;
        };
        let Some(p) = &gi.pipeline else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            multiview_mask: None,
            label: Some("single bounce GI"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                view: hdr,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
        });
        pass.set_pipeline(p);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, &self.empty, &[]);
        pass.set_bind_group(2, &self.groups[self.index], &[]);
        pass.set_bind_group(3, &gi.groups[self.index], &[]);
        pass.draw(0..3, 0..1);
    }
    pub fn finish(&mut self, encoder: &mut wgpu::CommandEncoder, timings: Option<&wgpu::Buffer>) {
        if let Some(slot) = self
            .readbacks
            .iter_mut()
            .find(|s| !s.recorded && s.pending.is_none())
        {
            encoder.copy_buffer_to_buffer(&self.work, 0, &slot.buffer, 0, 64);
            if let Some(t) = timings {
                encoder.copy_buffer_to_buffer(t, 0, &slot.buffer, 64, 176);
            } else {
                encoder.clear_buffer(&slot.buffer, 64, Some(176));
            }
            if let Some(hvic) = &self.hvic {
                encoder.copy_buffer_to_buffer(&hvic.counters, 0, &slot.buffer, 240, 64);
            } else {
                encoder.clear_buffer(&slot.buffer, 240, Some(64));
            }
            slot.recorded = true;
        }
        self.index = 1 - self.index;
    }
}

fn render_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fragment: &str,
    gi: bool,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    overlay_pipeline(device, layout, module, fragment, gi, gi, cache)
}

/// `overlay`: a full-screen pass over the finished image, without depth; `additive` blends.
fn overlay_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fragment: &str,
    overlay: bool,
    additive: bool,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    let constants = [];
    device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
        multiview_mask: None,
        label: Some(fragment),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: if additive {
                    Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::REPLACE,
                    })
                } else {
                    None
                },
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
        }),
        primitive: Default::default(),
        depth_stencil: if overlay {
            None
        } else {
            Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            })
        },
        multisample: Default::default(),
        cache,
    })
}
