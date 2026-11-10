//! Per-voxel normals of natural ground.
//!
//! Owns settings, bounded world-coordinate GPU pages and their incremental invalidation.
//! Lighting requests pages without fetching neighbours. A compute pass shares an occupancy
//! halo per 8-cubed page and publishes compact gradients before lighting can read them.
//! Dirty pages retain their last published normals until the complete replacement is ready.
//! Only a genuinely uncached surface uses a geometric fallback.

use crate::PipelineGate as _;
use glam::IVec3;

const PAGE_COUNT: u64 = 4096;
const PAGE_BYTES: u64 = 16 + 512 * 4;
const COUNTER_OFFSET: u64 = 16 + 128 * 16;
const HEADER_BYTES: u64 = COUNTER_OFFSET + 32 + 32 * 4;
const DATA_BYTES: u64 = PAGE_COUNT * PAGE_BYTES;
const CONTROL_BYTES: u64 = HEADER_BYTES + PAGE_COUNT * 32;
const CACHE_BYTES: u64 = DATA_BYTES + CONTROL_BYTES;

#[derive(Debug)]
struct GpuCache {
    buffer: wgpu::Buffer,
    data: wgpu::Buffer,
    pages: u32,
    prepare: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    frame: u32,
    radius: u32,
    settings_flags: u32,
    readback: wgpu::Buffer,
    recorded: bool,
    pending: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    read_enabled: bool,
    resource_epoch: u64,
    read_epoch: u64,
}

/// Last asynchronous sample; counting individual lookups is opt-in to avoid hot atomic counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct NormalCacheStats {
    pub sample_frame: u32,
    pub gpu_bytes: u64,
    pub ready_pages: u32,
    pub pending_pages: u32,
    pub updated_pages: u32,
    pub invalidated_pages: u32,
    pub evicted_pages: u32,
    pub hits: u32,
    pub misses: u32,
}

/// Bit of `frame.dims.y`: 5x5x5 filter instead of 3x3x3.
const FILTER_WIDE_FLAG: u32 = 256;
/// Bit of `frame.dims.y`: trilinear blend of the filtered field.
const INTERPOLATION_FLAG: u32 = 512;
/// Shift of the strength byte in `frame.dims.y`.
const STRENGTH_SHIFT: u32 = 16;

/// What the player asked for, independent of how normals are produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalSettings {
    /// 0..1: blend between the geometric face normal (0) and the local normal (1).
    pub strength: f32,
    /// Filter radius in voxels: 1 = 3 cubed, 2 = 5 cubed.
    pub filter_radius: u32,
    /// Interpolates the filtered field between voxel centres.
    pub interpolation: bool,
}

impl Default for NormalSettings {
    fn default() -> Self {
        Self { strength: 1.0, filter_radius: 1, interpolation: false }
    }
}

/// Bounded normal storage, keyed by world-space 8-cubed pages rather than DAG nodes.
/// Pages are requested only by local surface shading. After 120 unused frames they may
/// be reclaimed under allocation pressure; age alone never discards a published normal.
#[derive(Debug, Default)]
pub struct VoxelNormalCache {
    settings: NormalSettings,
    gpu: Option<GpuCache>,
    diagnostics: bool,
    stats: NormalCacheStats,
    timing_samples: std::collections::VecDeque<f32>,
    last_timing: u32,
}

#[derive(Clone)]
pub(crate) struct NormalPipelines {
    prepare: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
}

impl VoxelNormalCache {
    pub(crate) fn compile(
        device: &wgpu::Device, layout: &wgpu::BindGroupLayout, cache: Option<&wgpu::PipelineCache>,
    ) -> NormalPipelines {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel normal precomputation"),
            source: wgpu::ShaderSource::Wgsl(format!("const BUILDING_GRID_INV: f32 = 0.2;\n{}\n{}",
                crate::shader_src::COMMON.replace("var<storage, read> voxel_normal_data:", "var<storage, read_write> voxel_normal_data:"), include_str!("shaders/voxel_normal_update.wgsl")).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel normal precomputation"), bind_group_layouts: &[Some(layout)], immediate_size: 0,
        });
        let pipeline = |entry| device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
            label: Some(entry), layout: Some(&pipeline_layout), module: &module, entry_point: Some(entry),
            compilation_options: Default::default(), cache,
        });
        NormalPipelines { prepare: pipeline("prepare_normal_pages"), update: pipeline("update_normal_pages") }
    }

    pub(crate) fn new(device: &wgpu::Device, pipelines: NormalPipelines) -> Self {
        let NormalPipelines { prepare, update } = pipelines;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel normal pages (bounded 8.19 MiB)"),
            size: CONTROL_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let data = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compact voxel normal data (read-only during lighting)"), size: DATA_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("normal cache asynchronous counters"), size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        Self { gpu: Some(GpuCache { buffer, data, pages: PAGE_COUNT as u32, prepare,
            update, frame: 0, radius: 0, settings_flags: 0, readback, recorded: false, pending: None, read_enabled: false, resource_epoch: 0, read_epoch: 0 }), stats: NormalCacheStats { gpu_bytes: CACHE_BYTES + 32, ..Default::default() }, ..Self::default() }
    }

    /// Shrink disabled/standard quality without changing the visual options. Data allocations
    /// are replaced as a pair; the renderer rebinds them before encoding any commands.
    pub(crate) fn resize(&mut self, device: &wgpu::Device) -> bool {
        let pages = if !self.enabled() { 1 } else if self.settings.filter_radius >= 2 || self.settings.interpolation { 4096 } else { 2048 };
        let Some(gpu) = self.gpu.as_mut() else { return false };
        if pages == gpu.pages { return false; }
        gpu.data = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compact voxel normals"), size: pages as u64 * PAGE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        gpu.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel normal requests and invalidations"), size: HEADER_BYTES + pages as u64 * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        gpu.pages = pages;
        gpu.resource_epoch = gpu.resource_epoch.wrapping_add(1);
        gpu.radius = 0;
        self.stats = NormalCacheStats { gpu_bytes: allocated_bytes(pages), ..Default::default() };
        true
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer { &self.gpu.as_ref().expect("GPU normal cache initialized").data }

    pub(crate) fn control(&self) -> &wgpu::Buffer { &self.gpu.as_ref().expect("GPU normal cache initialized").buffer }

    /// Opt-in per-query hit/miss counters. Disabled by default to avoid contention.
    pub fn set_diagnostics(&mut self, enabled: bool) { self.diagnostics = enabled; }

    pub fn stats(&self) -> NormalCacheStats { self.stats }

    pub(crate) fn log_stats(&mut self, timing: Option<(u32, f32)>) {
        if let Some((sample, ms)) = timing {
            if sample < self.last_timing { self.timing_samples.clear(); }
            if sample != self.last_timing && ms.is_finite() && ms >= 0.0 {
                self.last_timing = sample;
                if self.timing_samples.len() == 600 { self.timing_samples.pop_front(); }
                self.timing_samples.push_back(ms);
            }
        }
        let Some(gpu) = self.gpu.as_ref() else { return };
        if gpu.frame % 120 != 0 { return; }
        let s = self.stats;
        let mut times: Vec<_> = self.timing_samples.iter().copied().collect();
        times.sort_by(f32::total_cmp);
        let percentile = |q: f32| times.get(((times.len().saturating_sub(1)) as f32*q).round() as usize).copied();
        log::info!("voxel normal cache: frame {}, sample {}, {:.3} MiB, ready {}, pending {}, updated {}, invalidated {}, evicted {}, GPU samples {}, p50/p95/p99/max ms {:?}/{:?}/{:?}/{:?}",
            gpu.frame, s.sample_frame, s.gpu_bytes as f64 / (1024.0*1024.0), s.ready_pages,
            s.pending_pages, s.updated_pages, s.invalidated_pages, s.evicted_pages, times.len(),
            percentile(0.50), percentile(0.95), percentile(0.99), times.last());
    }

    /// Fixed upper bound, including keys, gradients, work queue and invalidation boxes.
    pub fn gpu_bytes(&self) -> u64 { self.gpu.as_ref().map_or(0, |gpu| allocated_bytes(gpu.pages)) }

    pub(crate) fn prepare(&mut self, queue: &wgpu::Queue, changed: &[usize], edits: &[(usize, u64)], dims: u32) {
        let enabled = self.enabled();
        let radius = self.settings.filter_radius.clamp(1, 2);
        let settings_flags = self.frame_flags();
        let Some(gpu) = self.gpu.as_mut() else { return };
        if gpu.recorded && gpu.pending.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            gpu.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            gpu.pending = Some(rx);
            gpu.recorded = false;
        }
        if let Some(result) = gpu.pending.as_ref().and_then(|rx| rx.try_recv().ok()) {
            if result.is_ok() {
                let data = gpu.readback.slice(..).get_mapped_range().unwrap();
                let c: &[u32] = bytemuck::cast_slice(&data);
                let updated = if gpu.read_enabled { c[0].min(32) } else { 0 };
                if gpu.read_epoch == gpu.resource_epoch {
                    self.stats = NormalCacheStats { sample_frame: c[7], gpu_bytes: allocated_bytes(gpu.pages), ready_pages: c[4] + updated,
                    pending_pages: c[5].saturating_sub(updated), updated_pages: updated,
                    invalidated_pages: c[3], evicted_pages: c[6], hits: c[1], misses: c[2] };
                }
                drop(data);
                gpu.readback.unmap();
            }
            gpu.pending = None;
        }
        gpu.frame = gpu.frame.wrapping_add(1);
        let reset = gpu.radius != radius || gpu.frame == 0;
        gpu.radius = radius;
        // Reserve frame zero for the initial empty buffer; wrapping clears ages conservatively.
        if gpu.frame == 0 { gpu.frame = 1; }
        let shading_changed = gpu.settings_flags != settings_flags;
        gpu.settings_flags = settings_flags;
        let params = [gpu.frame, radius, reset as u32 | ((shading_changed as u32) << 1), enabled as u32 | ((self.diagnostics as u32) << 1)];
        queue.write_buffer(&gpu.buffer, 0, bytemuck::cast_slice(&params));
        let boxes = invalidation_boxes(changed, edits, dims, radius as i32 + 1);
        let mut packed = [[0i32; 4]; 128];
        for (i, (lo, hi)) in boxes.into_iter().enumerate() {
            packed[i*2] = [lo.x, lo.y, lo.z, 1];
            packed[i*2+1] = [hi.x, hi.y, hi.z, 0];
        }
        queue.write_buffer(&gpu.buffer, 16, bytemuck::cast_slice(&packed));
        queue.write_buffer(&gpu.buffer, COUNTER_OFFSET, &[0; 32]);
        crate::renderer::note_upload(16 + 128 * 16 + 32);
    }

    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, group: &wgpu::BindGroup, timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        // Maintenance still runs with normals disabled: edits must never leave stale pages.
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("voxel normal invalidation and budget"), timestamp_writes: timestamps,
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&gpu.prepare);
        pass.dispatch_workgroups(gpu.pages.div_ceil(64), 1, 1);
        if !self.enabled() { return; }
        pass.set_pipeline(&gpu.update);
        pass.dispatch_workgroups(32, 1, 1);
    }

    pub(crate) fn finish(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let enabled = self.enabled();
        let Some(gpu) = self.gpu.as_mut() else { return };
        if gpu.pending.is_none() && !gpu.recorded {
            encoder.copy_buffer_to_buffer(&gpu.buffer, COUNTER_OFFSET, &gpu.readback, 0, 32);
            gpu.recorded = true;
            gpu.read_enabled = enabled;
            gpu.read_epoch = gpu.resource_epoch;
        }
    }

    pub fn settings(&self) -> NormalSettings {
        self.settings
    }

    pub fn set_settings(&mut self, settings: NormalSettings) {
        self.settings = NormalSettings { strength: settings.strength.clamp(0.0, 1.0), ..settings };
    }

    /// Whether any local normal is shaded; at zero strength the geometric face normal is used.
    pub fn enabled(&self) -> bool {
        self.strength_byte() != 0
    }

    fn strength_byte(&self) -> u32 {
        (self.settings.strength.clamp(0.0, 1.0) * 255.0).round() as u32
    }

    /// Bits of `frame.dims.y` that carry the options; the shaders read them in `voxel_normals.wgsl`.
    pub fn frame_flags(&self) -> u32 {
        (if self.settings.filter_radius >= 2 { FILTER_WIDE_FLAG } else { 0 })
            | (if self.settings.interpolation { INTERPOLATION_FLAG } else { 0 })
            | self.strength_byte() << STRENGTH_SHIFT
            | if self.diagnostics { 1 << 28 } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalidation_covers_halo_across_page_and_region_boundaries() {
        let boxes = invalidation_boxes(&[0], &[(0, 1 << 63)], 4, 3);
        assert_eq!(boxes, vec![(IVec3::splat(21), IVec3::splat(34))]);
        assert!(invalidation_boxes(&[], &[], 4, 3).is_empty());
        let boxes = invalidation_boxes(&[0, 1], &[(0, 1)], 4, 3);
        assert!(boxes.contains(&(IVec3::splat(-3), IVec3::splat(10))));
        assert!(boxes.contains(&(IVec3::new(29,-3,-3), IVec3::new(66,34,34))));
    }

    #[test]
    fn many_changes_merge_conservatively_within_fixed_box_budget() {
        let changed: Vec<_> = (0..128).collect();
        let boxes = invalidation_boxes(&changed, &[], 8, 3);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0], (IVec3::splat(-3), IVec3::new(258,258,66)));
        assert_eq!(CACHE_BYTES, 8_587_440);
        assert_eq!(allocated_bytes(1), 4352);
        assert_eq!(allocated_bytes(2048), 4_294_864);
        assert_eq!(allocated_bytes(4096), 8_587_472);
    }

    #[test]
    fn flags_round_trip_the_options() {
        let mut cache = VoxelNormalCache::default();
        assert_eq!(cache.frame_flags(), 255 << 16);
        cache.set_settings(NormalSettings { strength: 0.5, filter_radius: 2, interpolation: true });
        assert_eq!(cache.frame_flags(), 256 | 512 | (128 << 16));
        cache.set_settings(NormalSettings { strength: 0.0, filter_radius: 1, interpolation: false });
        assert_eq!(cache.frame_flags(), 0);
        assert!(!cache.enabled());
    }

    #[test]
    fn strength_is_clamped_and_bits_do_not_overlap_other_flags() {
        let mut cache = VoxelNormalCache::default();
        cache.set_settings(NormalSettings { strength: 7.0, ..NormalSettings::default() });
        assert_eq!(cache.settings().strength, 1.0);
        // Bits used elsewhere in `frame.dims.y`: debug flags below 256, svo/hashdag at 1024/4096,
        // flat shading, structure view from bit 24.
        let flags = VoxelNormalCache::default().frame_flags();
        assert_eq!(flags & (1 | 2 | 32 | 64 | 1024 | 4096 | (15 << 24)), 0);
    }
}

/// Changes from the GPU mirror already cover streaming, hidden flying cells and residency.
/// Keep fine edit masks where available; streaming/backend changes invalidate whole regions.
fn invalidation_boxes(changed: &[usize], edits: &[(usize, u64)], dims: u32, margin: i32) -> Vec<(IVec3, IVec3)> {
    let mut masks = std::collections::HashMap::new();
    for &(index, mask) in edits { *masks.entry(index).or_insert(0u64) |= mask; }
    for &index in changed { masks.entry(index).or_insert(u64::MAX); }
    let mut result = Vec::new();
    for (index, mut mask) in masks {
        let n = dims as usize;
        let region = IVec3::new((index % n) as i32, ((index / n) % n) as i32, (index / (n*n)) as i32) * 32;
        if mask == u64::MAX {
            result.push((region - IVec3::splat(margin), region + IVec3::splat(31 + margin)));
        } else {
            while mask != 0 {
                let bit = mask.trailing_zeros(); mask &= mask - 1;
                let origin = region + IVec3::new((bit & 3) as i32, ((bit >> 2) & 3) as i32, (bit >> 4) as i32) * 8;
                result.push((origin - IVec3::splat(margin), origin + IVec3::splat(7 + margin)));
            }
        }
    }
    if result.len() > 64 {
        let lo = result.iter().fold(IVec3::splat(i32::MAX), |a, b| a.min(b.0));
        let hi = result.iter().fold(IVec3::splat(i32::MIN), |a, b| a.max(b.1));
        result = vec![(lo, hi)];
    }
    result
}

fn allocated_bytes(pages: u32) -> u64 { HEADER_BYTES + pages as u64 * (PAGE_BYTES + 32) + 32 }
