//! Hierarchical Voxel Irradiance Cache (architecture stage 6), see `shaders/hvic.wgsl`.
//!
//! A world-space hash of irradiance cells at power-of-two levels, independent of the geometry
//! representation (Grid, SVO or HashDAG), so the same cache serves every backend and tracer.
//! The CPU side owns the buffers, the per-frame parameters, edit invalidation boxes and the
//! Adaptive Ray Budget controller; the GPU decides which entries need rays.
use crate::PipelineGate as _;
use crate::wgpu;
use bytemuck::{Pod, Zeroable};
use glam::IVec3;
use std::sync::mpsc::{self, Receiver};

/// Entries in the hash table; a power of two. 64 B per entry (counters, keys, queue, data).
pub const HVIC_CAPACITY: u32 = 1 << 18;
const COUNTERS: u64 = 16;
/// Edit boxes per frame; more are merged into their bounding box (conservative).
const MAX_BOXES: usize = 512;
/// Rays per frame without GPU timers, and the controller's bounds.
pub const FIXED_RAY_BUDGET: u32 = 16_384;
// High enough that cells converge: converged leaves end the gather's climb at the first
// lookup, so starving rays makes lookups, the larger cost, more expensive.
const MIN_RAY_BUDGET: u32 = 8_192;
const MAX_RAY_BUDGET: u32 = 262_144;
/// GPU time the controller aims at for the whole HVIC (update and gather), milliseconds.
const TARGET_MS: f32 = 3.0;
/// Voxels around an edit whose light is invalidated: bounce light reaches beyond the edit.
const INVALIDATION_MARGIN: i32 = 12;
/// Frames between refresh rays of a converged entry that stays visible.
const REFRESH_FRAMES: u32 = 45;
const MAX_SAMPLES: u32 = 64;
/// A cell spans about this many pixels: irradiance is smooth and the gather interpolates,
/// while 6 px cells filled the hash to 57 % and made lookups the main cost.
const CELL_PIXELS: f32 = 16.0;
/// Indirect gain shared with the screen-space GI it replaces, sky weight, ambient term.
const BOUNCE: f32 = 0.35;
const SKY: f32 = 0.12;
const AMBIENT: f32 = 0.025;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    counts: [u32; 4],
    work: [u32; 4],
    tuning: [f32; 4],
    screen: [u32; 4],
}

/// HVIC counters of the last read frame, for diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct HvicStats {
    pub enabled: bool,
    /// Entries queued for rays: unconverged or invalidated, and stale refreshes.
    pub urgent: u32,
    pub refresh: u32,
    /// Rays traced and the ray budget in effect.
    pub rays: u32,
    pub budget: u32,
    pub inserted: u32,
    pub evicted: u32,
    pub invalidated: u32,
    /// Longest wait of a served entry since its previous ray, frames.
    pub oldest_wait: u32,
    /// Pixels without any cached light yet.
    pub missed: u32,
    /// Queued work left for later frames.
    pub deferred: u32,
}

#[derive(Clone)]
pub(crate) struct HvicPipelines {
    begin: wgpu::ComputePipeline,
    invalidate: wgpu::ComputePipeline,
    request: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    gather: wgpu::RenderPipeline,
    debug: wgpu::RenderPipeline,
}

pub(crate) struct Hvic {
    group: wgpu::BindGroup,
    pub(crate) counters: wgpu::Buffer,
    boxes: wgpu::Buffer,
    params: wgpu::Buffer,
    pipelines: Option<HvicPipelines>,
    pending: Option<Receiver<HvicPipelines>>,
    frame: u32,
    box_count: u32,
    /// Resolve tiles (4x4 pixels) of the cache resolution.
    tiles: (u32, u32),
    budget: f32,
    pub stats: HvicStats,
}

impl Hvic {
    pub fn new(
        device: &wgpu::Device,
        layouts: [&wgpu::BindGroupLayout; 3],
        source: &str,
        size: (u32, u32),
        shader_cache: Option<std::sync::Arc<crate::ShaderCache>>,
        gather_pipeline: impl Fn(&wgpu::Device, &wgpu::PipelineLayout, &wgpu::ShaderModule, &str, bool, Option<&wgpu::PipelineCache>) -> wgpu::RenderPipeline + Send + 'static,
    ) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let storage = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HVIC"),
            entries: &[
                entry(0, storage(false)),
                entry(1, storage(false)),
                entry(2, storage(true)),
                entry(3, wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }),
            ],
        });
        let capacity = u64::from(HVIC_CAPACITY);
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let storage_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        // Counters, hashes, two key words, last use, queued frame, then a two-sided queue.
        let counters = buffer("HVIC hash, keys and queues", (COUNTERS + capacity * 7) * 4, storage_usage);
        let tiles = (size.0.div_ceil(4), size.1.div_ceil(4));
        let tile_words = u64::from(tiles.0) * u64::from(tiles.1) * 3;
        let data = buffer("HVIC irradiance, surfaces, normals and resolve tiles", (capacity * 3 + tile_words) * 16, storage_usage);
        let boxes = buffer("HVIC invalidation boxes", MAX_BOXES as u64 * 32, storage_usage);
        let params = buffer("HVIC parameters", std::mem::size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HVIC"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: counters.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: data.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: boxes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
            ],
        });
        // Fresh buffers are zeroed by wgpu: empty hashes, no samples.
        let (tx, rx) = mpsc::channel();
        let d = device.clone();
        let [scene, empty, cache] = layouts.map(Clone::clone);
        let source = format!("{source}\n{}", include_str!("shaders/hvic.wgsl"));
        let _ = crate::spawn_pipeline("hvic-pipelines", move || {
            let compile = || {
                let _stage = crate::ShaderCache::stage(&shader_cache, "HVIC");
                let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("HVIC"),
                    bind_group_layouts: &[Some(&scene), Some(&empty), Some(&cache), Some(&layout)],
                    immediate_size: 0,
                });
                let m = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("HVIC"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                let pipeline_cache = shader_cache.as_ref().and_then(|c| c.pipeline.as_ref());
                let compute = |entry: &str| d.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &m,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: pipeline_cache,
                });
                HvicPipelines {
                    begin: compute("hvic_begin"),
                    invalidate: compute("hvic_invalidate"),
                    request: compute("hvic_request"),
                    update: compute("hvic_update"),
                    resolve: compute("hvic_resolve"),
                    gather: gather_pipeline(&d, &pl, &m, "fs_hvic_gather", true, pipeline_cache),
                    debug: gather_pipeline(&d, &pl, &m, "fs_hvic_debug", false, pipeline_cache),
                }
            };
            let pipelines = match &shader_cache {
                Some(cache) => cache.hvic.get_or_init(compile).clone(),
                None => compile(),
            };
            let _ = tx.send(pipelines);
        });
        Self {
            group,
            counters,
            boxes,
            params,
            pipelines: None,
            pending: Some(rx),
            // Starts high so "frame - last use" never underflows for zeroed entries.
            frame: 1_000,
            box_count: 0,
            tiles,
            budget: FIXED_RAY_BUDGET as f32,
            stats: HvicStats { enabled: true, budget: FIXED_RAY_BUDGET, ..Default::default() },
        }
    }

    pub fn poll(&mut self) {
        if let Some(Ok(p)) = self.pending.as_ref().map(|r| r.try_recv()) {
            self.pipelines = Some(p);
            self.pending = None;
        }
    }

    pub fn ready(&self) -> bool {
        self.pipelines.is_some()
    }

    /// Writes this frame's parameters. `edits` are (min, max) voxel boxes of changed geometry;
    /// `light_changing` shortens the averaging window so moving sunlight is followed.
    pub fn prepare(&mut self, queue: &wgpu::Queue, edits: &[(IVec3, IVec3)], light_changing: bool, timestamps: bool, quality: crate::LightingQuality) {
        self.frame = self.frame.wrapping_add(1).max(1_000);
        if !timestamps { self.budget = FIXED_RAY_BUDGET as f32 * quality.budget_scale(); }
        let boxes = invalidation_boxes(edits);
        self.box_count = boxes.len() as u32 / 2;
        if !boxes.is_empty() {
            queue.write_buffer(&self.boxes, 0, bytemuck::cast_slice(&boxes));
        }
        let params = Params {
            counts: [HVIC_CAPACITY, self.budget as u32, self.frame, light_changing as u32],
            work: [self.box_count, REFRESH_FRAMES, MAX_SAMPLES, HVIC_CAPACITY],
            tuning: [CELL_PIXELS, BOUNCE, SKY, AMBIENT],
            screen: [self.tiles.0, self.tiles.1, HVIC_CAPACITY * 3, 0],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.stats.budget = self.budget as u32;
    }

    /// Adaptive Ray Budget: scales the rays per frame towards [`TARGET_MS`] of GPU time.
    /// The cached light is kept whatever the budget; only the refinement rate changes.
    pub fn adapt(&mut self, gpu_ms: f32) {
        self.budget = next_budget(self.budget, gpu_ms);
    }

    pub fn read_counters(&mut self, words: &[u32]) {
        let queued = words[0].min(HVIC_CAPACITY) + words[1].min(HVIC_CAPACITY);
        self.stats.urgent = words[0];
        self.stats.refresh = words[1];
        self.stats.rays = words[2];
        self.stats.inserted = words[3];
        self.stats.evicted = words[4];
        self.stats.invalidated = words[5];
        self.stats.oldest_wait = words[6];
        self.stats.missed = words[7];
        self.stats.deferred = queued.saturating_sub(words[2]);
    }

    /// Invalidation, requests and budgeted rays; call after the frame's cached hits exist.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        groups: [&wgpu::BindGroup; 3],
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
        pixels: u32,
    ) {
        let Some(p) = &self.pipelines else { return };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("HVIC update"),
            timestamp_writes: timestamps,
        });
        for (i, g) in groups.iter().enumerate() { pass.set_bind_group(i as u32, *g, &[]); }
        pass.set_bind_group(3, &self.group, &[]);
        let dispatch = |pass: &mut wgpu::ComputePass<'_>, threads: u32| {
            let groups = threads.div_ceil(64);
            pass.dispatch_workgroups(groups.min(65_535), groups.div_ceil(65_535), 1);
        };
        pass.set_pipeline(&p.begin);
        dispatch(&mut pass, COUNTERS as u32);
        if self.box_count > 0 {
            pass.set_pipeline(&p.invalidate);
            dispatch(&mut pass, HVIC_CAPACITY);
        }
        pass.set_pipeline(&p.request);
        dispatch(&mut pass, pixels);
        pass.set_pipeline(&p.update);
        dispatch(&mut pass, self.budget as u32);
        pass.set_pipeline(&p.resolve);
        dispatch(&mut pass, self.tiles.0 * self.tiles.1);
    }

    /// Adds the indirect light, or with `debug` replaces the image with the cache view.
    pub fn gather<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, groups: [&'a wgpu::BindGroup; 3], debug: bool) {
        let Some(p) = &self.pipelines else { return };
        if debug {
            pass.set_pipeline(&p.debug);
            for (i, g) in groups.iter().enumerate() { pass.set_bind_group(i as u32, *g, &[]); }
            pass.set_bind_group(3, &self.group, &[]);
            pass.draw(0..3, 0..1);
            return;
        }
        pass.set_pipeline(&p.gather);
        for (i, g) in groups.iter().enumerate() { pass.set_bind_group(i as u32, *g, &[]); }
        pass.set_bind_group(3, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// One controller step: proportional, limited to a factor of 1.5 per frame against noise.
fn next_budget(budget: f32, gpu_ms: f32) -> f32 {
    if gpu_ms <= 0.0 { return budget; }
    (budget * (TARGET_MS / gpu_ms).clamp(0.5, 1.5)).clamp(MIN_RAY_BUDGET as f32, MAX_RAY_BUDGET as f32)
}

/// Edit boxes expanded by [`INVALIDATION_MARGIN`], as (min, max) pairs of `[x, y, z, 0]`.
/// Beyond [`MAX_BOXES`], the rest is merged into one bounding box, which only widens the area.
fn invalidation_boxes(edits: &[(IVec3, IVec3)]) -> Vec<[i32; 4]> {
    let margin = IVec3::splat(INVALIDATION_MARGIN);
    let mut out = Vec::with_capacity(edits.len().min(MAX_BOXES) * 2);
    let mut rest: Option<(IVec3, IVec3)> = None;
    for (i, &(lo, hi)) in edits.iter().enumerate() {
        let (lo, hi) = (lo - margin, hi + margin);
        if i + 1 < MAX_BOXES {
            out.push(lo.extend(0).to_array());
            out.push(hi.extend(0).to_array());
        } else {
            rest = Some(rest.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
        }
    }
    if let Some((lo, hi)) = rest {
        out.push(lo.extend(0).to_array());
        out.push(hi.extend(0).to_array());
    }
    out
}

/// Voxel boxes of the 8³ chunks in `(region, mask)` edits; full masks become one region box.
pub(crate) fn edit_boxes(edits: &[(usize, u64)], dims: u32) -> Vec<(IVec3, IVec3)> {
    let n = dims as usize;
    let mut boxes = Vec::new();
    for &(region, mask) in edits {
        let origin = IVec3::new((region % n) as i32, (region / n % n) as i32, (region / (n * n)) as i32) * 32;
        if mask == u64::MAX {
            boxes.push((origin, origin + IVec3::splat(32)));
            continue;
        }
        for b in 0..64 {
            if mask & (1u64 << b) == 0 { continue; }
            let lo = origin + IVec3::new(b % 4, b / 4 % 4, b / 16) * 8;
            boxes.push((lo, lo + IVec3::splat(8)));
        }
    }
    boxes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_boxes_cover_masked_chunks_and_whole_regions() {
        let boxes = edit_boxes(&[(1, 1 << 5), (2, u64::MAX)], 4);
        assert_eq!(boxes, vec![(IVec3::new(40, 8, 0), IVec3::new(48, 16, 8)), (IVec3::new(64, 0, 0), IVec3::new(96, 32, 32))]);
    }

    #[test]
    fn invalidation_overflow_widens_and_never_drops_an_edit() {
        let edits: Vec<_> = (0..MAX_BOXES as i32 + 10).map(|i| (IVec3::splat(i * 10), IVec3::splat(i * 10 + 8))).collect();
        let boxes = invalidation_boxes(&edits);
        assert_eq!(boxes.len(), MAX_BOXES * 2);
        let (lo, hi) = (boxes[boxes.len() - 2], boxes[boxes.len() - 1]);
        for &(a, b) in &edits[MAX_BOXES - 1..] {
            assert!(lo[0] <= a.x - INVALIDATION_MARGIN && hi[0] >= b.x + INVALIDATION_MARGIN);
        }
        assert_eq!(boxes[0], [-INVALIDATION_MARGIN, -INVALIDATION_MARGIN, -INVALIDATION_MARGIN, 0]);
    }

    #[test]
    fn ray_budget_follows_gpu_time_within_bounds() {
        let mut budget = FIXED_RAY_BUDGET as f32;
        for _ in 0..40 { budget = next_budget(budget, 8.0); }
        assert_eq!(budget, MIN_RAY_BUDGET as f32, "slow GPU: the budget shrinks to its floor");
        for _ in 0..40 { budget = next_budget(budget, 0.1); }
        assert_eq!(budget, MAX_RAY_BUDGET as f32);
        assert_eq!(next_budget(20000.0, TARGET_MS), 20000.0, "on target: unchanged");
        assert_eq!(next_budget(20000.0, 0.0), 20000.0, "no timing: unchanged");
    }
}
