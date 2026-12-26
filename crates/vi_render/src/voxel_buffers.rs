use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;

use glam::{IVec3, Vec3};
use vi_core::{MaterialId, AIR};
use vi_world::chunk::brick_index;
use vi_world::{voxel_index, Brick, BrickView, Chunk, VoxelWorld, BRICKS_PER_CHUNK, BRICK_VOLUME, CHUNK_SIZE};

use crate::lod_l1;
use crate::svo::{self, Svo};
pub use crate::svo::{COARSE_FLAG, PROCEDURAL_FLAG, UNIFORM_FLAG};

/// Radial bucket width of the explicit-region histogram, voxels.
const SHELL_VOXELS: f32 = 32.0;
// 64 chunk words, a four-word header (word 0: level-1 page, word 1: edited region), then 8³ + 4³ + 2³ + 1 four-word
// LOD records. The 16³ level-1 records (87 % of the pyramid) live in the hybrid pool of `lod_l1`.
const TABLE_WORDS: usize = BRICKS_PER_CHUNK + 4 + LOD_TABLE_CELLS * 4;
const LOD_HEADER: usize = BRICKS_PER_CHUNK;
const LOD_RECORDS: usize = BRICKS_PER_CHUNK + 4;
/// Pyramid cells kept in the table: levels 2..=5.
const LOD_TABLE_CELLS: usize = 585;
/// Level-1 cells (16³) per region.
const LOD_PAGE_CELLS: usize = lod_l1::REGION_CELLS;
/// Initial level-1 pool: 1 KiB chunk slots (4 MiB).
const LOD_POOL_SLOTS: u32 = 4096;
const NO_LOD_PAGE: u32 = u32::MAX;
/// A region gets its level-1 page while its nearest point is within this footprint (voxels
/// per pixel) of the camera, and keeps it up to the release footprint. Level 1 is drawn below
/// 4; the margins cover camera motion until the page is uploaded.
const LOD_PAGE_GRANT_FOOTPRINT: f32 = 8.0;
const LOD_PAGE_RELEASE_FOOTPRINT: f32 = 12.0;
/// Camera travel, voxels, below which level-1 page grants and releases are not re-evaluated.
const LOD_VIEW_STEP: f32 = 64.0;
/// Page grants per sync: up to 64 KiB each, which bounds the upload burst.
const LOD_PAGE_GRANTS_PER_SYNC: usize = 64;
/// CPU time per sync for level-1 page grants, ms.
const LOD_PAGE_BUDGET_MS: f32 = 3.0;
const TABLE_STRIDE: u64 = (TABLE_WORDS * 4) as u64;
const BRICK_STRIDE: u64 = BRICK_VOLUME as u64;

/// Bytes of level-of-detail data per brick slot (see [`brick_lod`]).
const LOD_STRIDE: u64 = 16;
/// Bound temporary staging during the first upload of a large scene.
const UPLOAD_BATCH_BYTES: usize = 4 * 1024 * 1024;

/// Feedback frames after which a region no longer counts as visible.
const VISIBLE_FRAMES: u64 = 8;
/// Feedback frames a demoted region waits before it may be promoted again (anti-thrashing).
pub(crate) const PROMOTE_COOLDOWN: u64 = 30;
/// Promotions per sync; bounds the upload burst when the camera turns.
const PROMOTIONS_PER_SYNC: usize = 8;
/// Share of the hard buffer limit used as the default exact-detail budget.
const DEFAULT_BUDGET_SHARE: f64 = 0.75;
/// Base CPU time per sync for streamed regions with explicit data, milliseconds (see `stream_plan::budget_ms`). They are uploaded
/// nearest the camera first; the rest wait and keep their previous valid voxel level. Uniform
/// and procedural regions are cheap and never wait; edits are never deferred. Bounds the CPU
/// spikes of a camera flight (each new region rebuilds its LOD pyramid and chunk data).
/// Hard stop inside the upload loop, as a multiple of the budget: the estimate can be off.
const STREAM_HARD_FACTOR: f32 = 1.5;
/// Regions per pyramid batch while streaming (the time check runs between batches).
const STREAM_BATCH: usize = 2;
/// Asynchronous pyramid jobs in flight per worker thread; further streamed regions wait in the queue.
const PYRAMID_JOBS_PER_THREAD: usize = 2;
/// Cells of a region LOD pyramid (16³ + 8³ + 4³ + 2³ + 1).
const LOD_CELLS: usize = 4681;

/// Pyramid of a streamed region being built on a worker thread. The region keeps its previous
/// GPU entry until the result is committed; any later change to the region cancels the job.
struct PyramidJob {
    id: u64,
    /// Upload mask to apply on commit (whole region).
    mask: u64,
    far: bool,
}

/// Finished pyramid of a [`PyramidJob`]: a full cache of the region data at snapshot time.
struct PyramidDone {
    index: usize,
    id: u64,
    cache: Vec<LodCell>,
}

/// Pyramid computed ahead of `update_chunk`: the updated cache, the cells that changed relative
/// to the cache it started from, and whether every cell must be written (the slot was released).
struct Precomputed {
    cache: Vec<LodCell>,
    changed: Vec<usize>,
    full: bool,
}

/// Velocity of the streaming focus, measured between `set_focus` calls on the wall clock.
#[derive(Default)]
struct FocusMotion {
    /// Voxels per second, filtered (`vi_world::stream_order::smooth_velocity`).
    velocity: Vec3,
    last: Option<(Vec3, std::time::Instant)>,
}

/// Calls closer together than this are one frame seen twice: no new sample.
const MOTION_MIN_DT_S: f32 = 0.002;

impl FocusMotion {
    fn update(&mut self, focus: Vec3) {
        let now = std::time::Instant::now();
        if let Some((previous, at)) = self.last {
            let dt = now.duration_since(at).as_secs_f32();
            if dt < MOTION_MIN_DT_S { return; }
            self.velocity = vi_world::stream_order::smooth_velocity(self.velocity, focus - previous, dt);
        }
        self.last = Some((focus, now));
    }
}

/// Why a region still lacks exact data (diagnostics, see [`GpuWorld::unsettled_near`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Unsettled { None, Queued, Far, Bare }

/// Budget of a sync: the adaptive one from the planner, raised to the floor a loading screen asks
/// for (never lowered; floor 0 = gameplay).
fn effective_stream_budget_ms(adaptive: f32, floor: f32) -> f32 {
    adaptive.max(floor)
}

/// Exact-detail residency of the GPU mirror (architecture stage 4).
///
/// The world keeps exact voxels; the GPU holds a region either exactly or as its far tier:
/// the coarse 8³-chunk silhouette with the pyramid of the exact data. Both are valid voxel
/// LODs, so memory pressure shows no holes, never falls back to the generator and loses no
/// edit. Without a table slot the region becomes one coarse 32³ cell (see [`region_fallback`]).
#[derive(Default)]
struct Residency {
    /// Exact-detail budget, bytes; `None` uses [`DEFAULT_BUDGET_SHARE`] of the buffer limit.
    budget: Option<u64>,
    /// Regions with exact world data mirrored as the far tier.
    far: HashSet<usize>,
    last_visible: HashMap<usize, u64>,
    demoted_at: HashMap<usize, u64>,
    frame: u64,
    focus: Vec3,
    /// Pixel angle of the last rendered view, radians; 0 until a frame was rendered, when
    /// every region keeps its level-1 page.
    pixel_angle: f32,
}

/// Upload counters for the debug overlay.
#[derive(Clone, Copy, Debug, Default)]
pub struct UploadStats {
    pub chunks: u32,
    pub bricks: u32,
    pub bricks_in_use: u32,
    pub brick_capacity: u32,
    pub gpu_bytes: u64,
    pub dag_nodes: u32,
    pub dag_slots: u32,
    pub dag_revision: u64,
    pub writes: u32,
    pub upload_bytes: u64,
    /// Exact detail on the GPU (dense chunks or live DAG nodes) and its budget, bytes.
    pub detail_bytes: u64,
    pub detail_budget: u64,
    /// Regions with exact world data that the GPU holds only as the far tier.
    pub far_regions: u32,
    /// Residency changes during the last sync.
    pub demotions: u32,
    pub promotions: u32,
    /// Streamed regions waiting for a later sync (see `STREAM_REGIONS_PER_SYNC`).
    pub deferred_regions: u32,
    /// Non-streamed (partial mask / neighbour LOD) regions run this sync.
    pub rest_regions: u32,
    /// Region budget of the last sync (exact-region units) and the measured cost of one, ms.
    pub stream_limit: f32,
    pub stream_cost_ms: f32,
    pub stream_budget_ms: f32,
    /// Runtime exact range in voxels; `RANGE_MAX` when nothing is throttled.
    pub effective_range: f32,
    /// Regions the planner pushed to a later sync this frame, and syncs so far that hit the budget.
    pub deferred_new: u32,
    /// Streamed regions run by the last sync: exact, silhouette; and whether the hard time stop cut it short.
    pub run_exact: u32,
    pub run_silhouette: u32,
    /// Items run with the never-deferred flag: edits and whole-region replacements of uniform/procedural chunks.
    pub run_urgent: u32,
    pub hard_stopped: bool,
    pub budget_hit_frames: u32,
    pub dirty_regions: u32,
    pub merged_regions: u32,
    pub dirty_prep_ms: f32,
    pub pyramid_ms: f32,
    /// Part of `pyramid_ms` spent starting asynchronous jobs (halo read on this thread), ms.
    pub pyramid_spawn_ms: f32,
    /// Regions whose pyramid ran synchronously this sync (edits, partial refreshes), and the
    /// partial ones among them (neighbour edges only).
    pub pyramid_sync_regions: u32,
    pub pyramid_sync_partial: u32,
    /// Streamed regions whose pyramid is being built on worker threads, and results committed this sync.
    pub pyramid_jobs: u32,
    pub pyramid_commits: u32,
    /// Jobs dropped this sync because their region changed after the snapshot.
    pub pyramid_cancels: u32,
    pub update_ms: f32,
    pub residency_ms: f32,
    pub lod_pages_ms: f32,
    pub lod_page_candidates: u32,
    pub flush_ms: f32,
    pub device_wait_ms: f32,
    pub rt_occupancy_ms: f32,
    pub chunk_lod_ms: f32,
    /// Sub-timings of the last sync, ms. `dirty_merge` drains the world's dirty list; `replan` cancels
    /// obsolete pyramid jobs; `neighbours` marks face neighbours; `plan` builds candidates and runs
    /// the stream planner; `promote` / `enforce` are the two halves of `residency_ms`; `commit`
    /// publishes finished asynchronous pyramids; `pyramid_sync` is the blocking `precompute_pyramids`;
    /// `update_chunk` writes regions into the mirror (`update_ms` = commit + update_chunk);
    /// `buffer_grow` is GPU buffer creation and copy; `rt_candidates` feeds the RT rebuild.
    pub dirty_merge_ms: f32,
    pub replan_ms: f32,
    pub neighbours_ms: f32,
    pub plan_ms: f32,
    pub promote_ms: f32,
    pub enforce_ms: f32,
    pub commit_ms: f32,
    pub pyramid_sync_ms: f32,
    pub update_chunk_ms: f32,
    pub buffer_grow_ms: f32,
    pub buffer_grows: u32,
    pub rt_candidates_ms: f32,
    /// Regions by what the GPU holds: exact detail, a coarse silhouette (incl. far tier) or nothing
    /// but the procedural fallback. Refreshed every `RESIDENT_COUNT_PERIOD` syncs (a scan of every
    /// resident region), so it can lag by that many frames.
    pub resident_exact: u32,
    pub resident_coarse: u32,
    pub resident_procedural: u32,
    /// Work of the last sync by reason: executed, deferred and cancelled regions.
    pub ledger: crate::work_ledger::WorkLedger,
    /// Regions holding level 1, dense level-1 chunks (1 KiB each) and live pool bytes (chunks + index blocks).
    pub lod_pages: u32,
    pub lod_page_chunks: u32,
    pub lod_page_bytes: u64,
}

struct BrickUpload {
    slot: u32,
    data: [MaterialId; BRICK_VOLUME],
}

/// Elements of unchanged mirror data an upload may include to join two ranges. Each
/// `write_buffer` costs far more than a few hundred bytes: pyramid edits under thousands of
/// moving voxels produced ~8000 calls per frame before ranges were joined across gaps.
const UPLOAD_JOIN_GAP: usize = 256;

/// Merge ranges against the final CPU mirror, so overlapping writes and reused pages keep
/// their last value rather than depending on the order of many small queue writes. Ranges
/// closer than [`UPLOAD_JOIN_GAP`] join: the mirror is authoritative, so the gap re-uploads
/// values the GPU already holds.
fn merged_ranges(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|r| r.start);
    let mut result: Vec<Range<usize>> = Vec::new();
    for range in ranges {
        if let Some(last) = result.last_mut() {
            if range.start <= last.end + UPLOAD_JOIN_GAP {
                last.end = last.end.max(range.end);
                continue;
            }
        }
        result.push(range);
    }
    result
}

/// Fixed-size slot allocator with a free list.
struct SlotAlloc {
    next: u32,
    capacity: u32,
    free: Vec<u32>,
}

impl SlotAlloc {
    fn alloc(&mut self) -> Option<u32> {
        if let Some(slot) = self.free.pop() {
            return Some(slot);
        }
        if self.next < self.capacity {
            self.next += 1;
            return Some(self.next - 1);
        }
        None
    }

    fn release(&mut self, slot: u32) {
        self.free.push(slot);
    }

    fn in_use(&self) -> u32 {
        self.next - self.free.len() as u32
    }
}

/// Cells hidden from the GPU copy, grouped by region: (8³ chunk index, voxel index) pairs.
type HiddenCells = HashMap<usize, Vec<(u8, u16)>>;

/// Groups world cells by region for [`GpuWorld::set_hidden`]; cells outside the world are dropped.
fn group_hidden(dims: u32, cells: impl IntoIterator<Item = IVec3>) -> HiddenCells {
    let n = dims as i32;
    let mut grouped = HiddenCells::new();
    for c in cells {
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(IVec3::splat(n * CHUNK_SIZE)).any() {
            continue;
        }
        let r = c.div_euclid(IVec3::splat(CHUNK_SIZE));
        let l = c - r * CHUNK_SIZE;
        let index = (r.x + r.y * n + r.z * n * n) as usize;
        grouped.entry(index).or_default().push((brick_index(l.x, l.y, l.z) as u8, voxel_index(l.x, l.y, l.z) as u16));
    }
    for cells in grouped.values_mut() { cells.sort_unstable(); cells.dedup(); }
    grouped
}

fn hidden_changes(previous: &HiddenCells, next: &HiddenCells) -> Vec<(usize,u64)> {
    let indices: std::collections::HashSet<_> = previous.keys().chain(next.keys()).copied().collect();
    let mut changes=Vec::new();
    for index in indices {
        let old=previous.get(&index).map_or(&[][..],Vec::as_slice);
        let new=next.get(&index).map_or(&[][..],Vec::as_slice);
        let mut mask=0;
        for &(b,v) in old { if new.binary_search(&(b,v)).is_err() { mask |= 1u64<<b; } }
        for &(b,v) in new { if old.binary_search(&(b,v)).is_err() { mask |= 1u64<<b; } }
        if mask!=0 { changes.push((index,mask)); }
    }
    changes
}

/// GPU entry of one 8³ chunk with `hidden` voxel indices replaced by air. Without hidden cells
/// this is [`brick_entry`]; with them, a uniform chunk expands to dense data.
fn masked_brick_entry(brick: &Brick, hidden: &[u16]) -> Result<u32, Box<[MaterialId; BRICK_VOLUME]>> {
    if hidden.is_empty() {
        return brick_entry(brick).map_err(|data| Box::new(*data));
    }
    let mut data = match brick {
        Brick::Uniform(m) => Box::new([*m; BRICK_VOLUME]),
        Brick::Dense(d) => d.clone(),
    };
    for &v in hidden {
        data[v as usize] = AIR;
    }
    match data.iter().all(|&m| m == data[0]) {
        true => Ok(UNIFORM_FLAG | data[0] as u32),
        false => Err(data),
    }
}

/// Sparse GPU mirror: Grid/SVO with dense chunks, or Grid with material HashDAG
/// payloads. LOD context stays per region. Missing cells use the procedural silhouette.
pub struct GpuWorld {
    /// Regions whose GPU representation changed since the last clipmap update.
    pub changed_regions: Vec<usize>,
    /// (region, chunk mask) edited by the simulation or flights since the renderer last took
    /// them. Whole-region uploads are streaming and stay out, so loading keeps its progressive fill.
    pub edited_chunks: Vec<(usize, u64)>,
    dims: u32,
    svo: Svo,
    svo_enabled: bool,
    dag: Option<vi_world::dag::MaterialDag>,
    dag_lod: Vec<[u32; 4]>,
    dag_lod_writes: Vec<Range<usize>>,
    grid: Vec<u32>,
    grid_used: usize,
    free_pages: Vec<usize>,
    grid_writes: Vec<Range<usize>>,
    chunk_slot: std::collections::HashMap<usize, u32>,
    /// Per LOD table slot: the 64 chunk words of the region (uniform entry or dense brick slot).
    chunk_words: Vec<[u32; BRICKS_PER_CHUNK]>,
    tables: Vec<u32>,
    table_alloc: SlotAlloc,
    brick_alloc: SlotAlloc,
    max_buffer_bytes: u64,
    pending: std::collections::HashMap<usize, u64>,
    /// Destination cells of voxels drawn as moving cubes. The GPU copy holds air there, so rays
    /// never see a grain twice and the shaders need no per-step lookup.
    hidden: HiddenCells,
    /// Generated halo tiles shared by region LOD blocks.
    halo_cache: std::sync::Arc<HaloCache>,
    /// Regions that may hold explicit solids (anything but procedural or uniform air), counted per
    /// shell of [`SHELL_VOXELS`] around the moon centre; see [`Self::explicit_radius`].
    explicit_shells: Vec<u32>,
    table_writes: Vec<Range<usize>>,
    brick_writes: Vec<BrickUpload>,
    first_upload: bool,
    /// Occupancy of every updated region for the ray tracing mirror, while tracking is enabled.
    rt_track: bool,
    rt_candidates: Option<HashSet<usize>>,
    rt_candidate_changes: Vec<(usize, bool)>,
    rt_candidate_dirty: HashSet<usize>,
    /// Include coarse proxies; required by rendering to cover every resident voxel LOD.
    rt_coarse: bool,
    lod_cache: HashMap<usize, Vec<LodCell>>,
    lod_pending: HashMap<usize, u64>,
    /// Pyramid cells changed by the parallel pre-pass of this sync, per region; the caches in
    /// `lod_cache` are already updated. Valid only while the region keeps its cache.
    lod_precomputed: HashMap<usize, Precomputed>,
    /// Streamed regions whose pyramid is built asynchronously (see [`PyramidJob`]).
    pyramid_jobs: HashMap<usize, PyramidJob>,
    pyramid_next_id: u64,
    pyramid_tx: std::sync::mpsc::Sender<PyramidDone>,
    /// Mutex only for `Sync` (rayon closures borrow `self`); always accessed through `get_mut`.
    pyramid_rx: std::sync::Mutex<std::sync::mpsc::Receiver<PyramidDone>>,
    /// Received results not committed yet (commit budget exhausted).
    pyramid_ready: std::collections::VecDeque<PyramidDone>,
    /// Streamed regions waiting for upload. Kept apart from `pending`: their neighbours were
    /// already queued for LOD sums on arrival and must not be re-queued every frame.
    deferred_stream: HashMap<usize, u64>,
    /// Why each queued region exists (strongest reason); consumed when it runs.
    work_reason: HashMap<usize, crate::work_ledger::WorkReason>,
    syncs: u64,
    /// Measured CPU cost of one streamed region with explicit data, ms (moving average).
    stream_cost_ms: f32,
    /// Lower bound of the per-sync upload budget, ms. Non-zero only during the loading-screen warm-up.
    stream_budget_floor_ms: f32,
    range: crate::stream_plan::RangeController,
    motion: FocusMotion,
    /// Queue length after the previous plan; scales this sync's budget.
    deferred_prev: u32,
    rt_changes: Vec<(usize, Vec<crate::rt::Prim>)>,
    residency: Residency,
    /// Two-level grid pages, or octree nodes with node 0 as the root when SVO is enabled.
    pub node_buf: wgpu::Buffer,
    /// Per explicit region: 64 chunk words and the LOD aggregate pyramid.
    pub table_buf: wgpu::Buffer,
    /// Dense voxels, or eight-u32 material DAG nodes in HashDAG mode.
    pub brick_buf: wgpu::Buffer,
    /// Chunk occupancy/material summaries: per dense slot, or per region/chunk in HashDAG.
    pub brick_lod_buf: wgpu::Buffer,
    /// Hybrid level-1 pool (see `lod_l1`); a table header names the index block of its region.
    pub lod_page_buf: wgpu::Buffer,
    lod_pool: lod_l1::Pool,
    /// Registry colours by material id, for uniform level-1 chunks.
    lod_colors: Box<[[f32; 3]; 256]>,
    lod_colors_ready: bool,
    region_page: HashMap<usize, u32>,
    lod_slot_bins: BTreeMap<(i32, i32, i32), HashSet<usize>>,
    lod_slots_added: Vec<usize>,
    lod_grants: BTreeSet<(u32, usize)>,
    lod_view: Option<(Vec3, f32)>,
    /// Bumped whenever a buffer is reallocated so bind groups get rebuilt.
    pub generation: u64,
    pub stats: UploadStats,
}

#[inline]
fn brick_entry(brick: &Brick) -> Result<u32, &[MaterialId; BRICK_VOLUME]> {
    match brick {
        Brick::Uniform(m) => Ok(UNIFORM_FLAG | *m as u32),
        Brick::Dense(data) => match brick.uniform_value() {
            Some(m) => Ok(UNIFORM_FLAG | m as u32),
            None => Err(data),
        },
    }
}

/// `flat` marker of a chunk that is not uniform (material ids fit in 8 bits).
const FLAT_NONE: u16 = u16::MAX;

#[derive(Clone, Copy, Default)]
struct LodCell {
    count: u32,
    color: Vec3,
    normal: Vec3,
    area: u32,
    material: u32,
}

fn pack_lod(cell: LodCell) -> [u32; 4] {
    let rgb = (cell.color / cell.count.max(1) as f32).clamp(Vec3::ZERO,Vec3::ONE)*255.0;
    let n = cell.normal / cell.area.max(1) as f32;
    let enc = |v: f32| ((v.clamp(-1.0,1.0)*511.0).round() as i32 as u32)&1023;
    [cell.count | cell.material<<16,
     rgb.x.round() as u32 | (rgb.y.round() as u32)<<8 | (rgb.z.round() as u32)<<16,
     enc(n.x) | enc(n.y)<<10 | enc(n.z)<<20, cell.area]
}

// Exact, unpacked sums prevent quantization drift during incremental updates.
// Recompute touched 2³ cells and their ancestors, not the entire region.
fn update_lod(cache: &mut Vec<LodCell>, mask: u64, sample: impl Fn(IVec3)->MaterialId,
    registry: &vi_core::MaterialRegistry) -> Vec<usize> {
    let fresh = cache.is_empty();
    cache.resize(LOD_CELLS,LodCell::default());
    let mask = if fresh { u64::MAX } else { mask };
    if mask == 0 { return Vec::new(); }
    // One registry lookup per material id, not per sample: a fresh region reads 230k samples.
    let mut opaque = [false; 256];
    let mut colors = [Vec3::ZERO; 256];
    for m in 1..256 {
        let material = registry.get(m as MaterialId);
        opaque[m] = !material.invisible;
        colors[m] = Vec3::from_array(material.color);
    }
    // A chunk whose 10³ voxel neighbourhood holds one material has identical cells and exposes
    // no face: it costs 1000 samples instead of 64 cells × 56.
    let mut flat = [FLAT_NONE; 64];
    for b in 0..64 {
        if mask & (1u64<<b)==0 { continue; }
        let origin = IVec3::new(b%4,b/4%4,b/16)*8-IVec3::ONE;
        let first = sample(origin);
        let uniform = (0..10).all(|z| (0..10).all(|y| (0..10).all(|x| sample(origin+IVec3::new(x,y,z))==first)));
        if uniform { flat[b as usize] = first as u16; }
    }
    // Each dirty chunk covers 64 leaves, eight parents and one grandparent.
    let mut changed = Vec::with_capacity(mask.count_ones() as usize * 73 + 9);
    for b in 0..64 {
        if mask & (1u64 << b) == 0 { continue; }
        for local in 0..64 {
            let i = lod_l1::cell_of(b, local);
            let mut cell = LodCell::default();
            let flat_material = flat[b];
            if flat_material != FLAT_NONE {
                let m = flat_material as MaterialId;
                if opaque[m as usize] {
                    for _ in 0..8 { cell.color+=colors[m as usize]; }
                    cell.count=8; cell.material=m as u32;
                }
                cache[i]=cell; changed.push(i);
                continue;
            }
            let origin = IVec3::new(i as i32%16,i as i32/16%16,i as i32/256)*2;
            for z in 0..2 { for y in 0..2 { for x in 0..2 {
                let p = origin+IVec3::new(x,y,z);
                let m = sample(p);
                if !opaque[m as usize] { continue; }
                cell.count+=1; cell.material=m as u32;
                cell.color+=colors[m as usize];
                for d in [IVec3::X,IVec3::Y,IVec3::Z,IVec3::NEG_X,IVec3::NEG_Y,IVec3::NEG_Z] {
                    let neighbor=sample(p+d);
                    if !opaque[neighbor as usize] {
                        cell.normal+=d.as_vec3(); cell.area+=1;
                    }
                }
            } } }
            cache[i]=cell; changed.push(i);
        }
    }
    // The 4³ level has one bit per chunk. Collapse those bits onto the eight
    // octants for the 2³ level, then always update the root of a nonempty edit.
    let mut octants = 0u64;
    let mut remaining = mask;
    while remaining != 0 {
        let b = remaining.trailing_zeros();
        remaining &= remaining - 1;
        octants |= 1 << ((b >> 1 & 1) + (b >> 2 & 2) + (b >> 3 & 4));
    }
    let mut offset = 0;
    for (side, dirty) in [(16usize, mask), (8, mask), (4, octants), (2, 1)] {
        let n = side / 2;
        let next_offset = offset + side * side * side;
        for i in 0..n*n*n {
            let x = i % n;
            let y = i / n % n;
            let z = i / (n*n);
            // At side 8 each chunk covers a 2³ block, then one cell per bit.
            let bit = if n == 8 { (x / 2) + (y / 2) * 4 + (z / 2) * 16 } else { i };
            if dirty & (1u64 << bit) == 0 { continue; }
            let mut cell = LodCell::default();
            let mut largest = 0;
            for dz in 0..2 { for dy in 0..2 { for dx in 0..2 {
                let j = (2*x+dx) + (2*y+dy)*side + (2*z+dz)*side*side;
                let child = cache[offset+j];
                cell.count += child.count;
                cell.color += child.color;
                cell.normal += child.normal;
                cell.area += child.area;
                if child.count > largest { largest = child.count; cell.material = child.material; }
            } } }
            cache[next_offset + i] = cell;
            changed.push(next_offset + i);
        }
        offset = next_offset;
    }
    changed
}

#[cfg(test)]
fn region_lod(data: &[MaterialId], registry: &vi_core::MaterialRegistry) -> Vec<u32> {
    let mut cache=Vec::new();
    update_lod(&mut cache,u64::MAX,|p| data[((p.x+1)+(p.y+1)*34+(p.z+1)*34*34) as usize],registry);
    cache.into_iter().flat_map(pack_lod).collect()
}

/// Level-of-detail summary of a dense brick, read by the shader for distant rays:
/// `[0..1]` 64-bit mask of 2³-voxel cells, `[2]` bits 0–7 mask of 4³-voxel cells, bits 8–15
/// dominant non-air material, bit 16 whole brick solid, `[3]` non-air voxel count (0–512,
/// used for smooth distant normals). A coarse cell counts as solid when at
/// least half of its voxels are, which keeps the silhouette where the surface really is.
pub fn brick_lod(data: &[MaterialId; BRICK_VOLUME]) -> [u32; 4] {
    let mut count2 = [0u8; 64];
    let mut count4 = [0u16; 8];
    let mut total = 0u32;
    let mut tally: Vec<(MaterialId, u32)> = Vec::with_capacity(4);
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let m = data[x + y * 8 + z * 64];
                if m == AIR {
                    continue;
                }
                total += 1;
                count2[(x >> 1) + (y >> 1) * 4 + (z >> 1) * 16] += 1;
                count4[(x >> 2) + (y >> 2) * 2 + (z >> 2) * 4] += 1;
                match tally.iter_mut().find(|(t, _)| *t == m) {
                    Some((_, n)) => *n += 1,
                    None => tally.push((m, 1)),
                }
            }
        }
    }
    let mut mask2 = 0u64;
    for (i, &c) in count2.iter().enumerate() {
        if c >= 4 {
            mask2 |= 1 << i;
        }
    }
    let mut mask4 = 0u32;
    for (i, &c) in count4.iter().enumerate() {
        if c >= 32 {
            mask4 |= 1 << i;
        }
    }
    let dominant = tally.iter().max_by_key(|(_, n)| *n).map(|(m, _)| *m).unwrap_or(AIR);
    let solid8 = (total >= (BRICK_VOLUME / 2) as u32) as u32;
    [mask2 as u32, (mask2 >> 32) as u32, mask4 | (dominant as u32) << 8 | solid8 << 16, total]
}

impl GpuWorld {
    /// Defaults to the two-level grid; SVO requires explicit opt-in.
    /// Unresident cells use the shared procedural silhouette, never an air placeholder.
    pub fn new(device: &wgpu::Device, _queue: &wgpu::Queue, world: &VoxelWorld) -> Self {
        Self::new_with_svo(device, _queue, world, false)
    }

    fn new_with_svo(device: &wgpu::Device, _queue: &wgpu::Queue, world: &VoxelWorld, svo_enabled: bool) -> Self {
        Self::new_with_backend(device, _queue, world, svo_enabled, false)
    }

    fn new_with_backend(device: &wgpu::Device, _queue: &wgpu::Queue, world: &VoxelWorld, svo_enabled: bool, hashdag: bool) -> Self {
        let svo_enabled = svo_enabled && !hashdag;
        let dims = world.dims() as u32;
        let limits = device.limits();
        let max_buffer_bytes = (limits.max_storage_buffer_binding_size as u64 & !0xff).min(limits.max_buffer_size);
        let svo = Svo::new(dims);
        let roots = (dims.div_ceil(8) as usize).pow(3);
        let grid = if svo_enabled { Vec::new() } else { vec![PROCEDURAL_FLAG; roots + 65_536] };
        let tables = vec![0; 1024 * TABLE_WORDS];
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let (pyramid_tx, pyramid_rx) = std::sync::mpsc::channel();
        let mut result = Self {
            pyramid_jobs: HashMap::new(), pyramid_next_id: 0, pyramid_tx, pyramid_rx: std::sync::Mutex::new(pyramid_rx), pyramid_ready: Default::default(),
            lod_cache: HashMap::new(), lod_pending: HashMap::new(), lod_precomputed: HashMap::new(), deferred_stream: HashMap::new(), work_reason: HashMap::new(), syncs: 0, stream_cost_ms: 0.5, range: Default::default(), motion: FocusMotion::default(), deferred_prev: 0, stream_budget_floor_ms: 0.0,
            dag: hashdag.then(vi_world::dag::MaterialDag::new),
            dag_lod: if hashdag { vec![[0; 4]; 1024 * 64] } else { Vec::new() },
            dag_lod_writes: Vec::new(),
            svo_enabled, grid_used: roots, free_pages: Vec::new(), grid_writes: Vec::new(),
            dims, chunk_words: vec![[UNIFORM_FLAG; BRICKS_PER_CHUNK]; 1024], chunk_slot: std::collections::HashMap::new(),
            pending: world.resident_chunks().map(|(i, _)| (i, u64::MAX)).collect(),
            table_writes: Vec::new(), brick_writes: Vec::new(), first_upload: true,
            rt_track: false, rt_candidates: None, rt_candidate_changes: Vec::new(), rt_candidate_dirty: HashSet::new(), rt_coarse: false, rt_changes: Vec::new(),
            residency: Residency::default(),
            hidden: HiddenCells::new(),
            halo_cache: Default::default(),
            explicit_shells: Vec::new(),
            table_alloc: SlotAlloc { next: 0, capacity: 1024, free: Vec::new() },
            brick_alloc: SlotAlloc { next: 0, capacity: if hashdag { 0 } else { 16_384 }, free: Vec::new() },
            max_buffer_bytes,
            node_buf: create_init(device, "octree nodes", bytemuck::cast_slice(if svo_enabled { &svo.nodes } else { &grid }), usage),
            table_buf: create_init(device, "region tables", bytemuck::cast_slice(&tables), usage),
            brick_buf: create_init(device, "voxel chunks", &vec![0; if hashdag { 32 * 1024 } else { 16_384 * BRICK_VOLUME }], usage),
            brick_lod_buf: create_init(device, "chunk lod", &vec![0; if hashdag { 1024 * 64 * 16 } else { 16_384 * LOD_STRIDE as usize }], usage),
            lod_page_buf: create_init(device, "level-1 LOD pool", &vec![0; LOD_POOL_SLOTS as usize * lod_l1::SLOT_WORDS * 4], usage),
            lod_pool: lod_l1::Pool::new(LOD_POOL_SLOTS),
            lod_colors: Box::new([[0.0; 3]; 256]),
            lod_colors_ready: false,
            region_page: HashMap::new(),
            lod_slot_bins: BTreeMap::new(),
            lod_slots_added: Vec::new(),
            lod_grants: BTreeSet::new(),
            lod_view: None,
            svo, grid, tables, generation: 0, stats: UploadStats::default(), changed_regions: Vec::new(), edited_chunks: Vec::new(),
        };
        result.refresh_stats();
        result
    }

    pub fn dims(&self) -> u32 { self.dims }

    pub fn hashdag_enabled(&self) -> bool { self.dag.is_some() }

    /// Octree root height, or root-grid width for the two-level lookup.
    pub fn root_height(&self) -> u32 {
        if self.svo_enabled { self.svo.height() } else { self.dims.div_ceil(8) }
    }

    pub fn svo_enabled(&self) -> bool { self.svo_enabled }

    #[cfg(test)]
    pub fn set_svo_enabled(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &VoxelWorld, enabled: bool) {
        self.set_backend(device, queue, world, enabled, false);
    }

    pub fn set_backend(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &VoxelWorld, svo: bool, hashdag: bool) {
        let svo = svo && !hashdag;
        if svo == self.svo_enabled && hashdag == self.dag.is_some() { return; }
        let mut replacement = Self::new_with_backend(device, queue, world, svo, hashdag);
        replacement.hidden = std::mem::take(&mut self.hidden);
        // Demand and budget survive a backend switch; the tiers are rebuilt from scratch.
        replacement.residency.budget = self.residency.budget;
        replacement.residency.last_visible = std::mem::take(&mut self.residency.last_visible);
        replacement.residency.frame = self.residency.frame;
        replacement.residency.focus = self.residency.focus;
        replacement.motion = std::mem::take(&mut self.motion);
        replacement.residency.pixel_angle = self.residency.pixel_angle;
        replacement.generation = self.generation + 1;
        if self.rt_track { replacement.enable_rt_tracking(world, self.rt_coarse); }
        *self = replacement;
    }

    /// Starts collecting per-region occupancy for [`crate::rt::RtScene`]. Regions already resident
    /// are queued at once; later updates arrive with the regular [`Self::sync`].
    pub fn enable_rt_candidates(&mut self, world: &VoxelWorld) {
        let started = std::time::Instant::now();
        let indices = world.resident_chunks().map(|(index, _)| index).collect();
        let occupied: HashSet<_> = self.rt_occupancy(indices).into_iter()
            .filter_map(|(index, occupied)| occupied.then_some(index)).collect();
        self.rt_candidate_changes.extend(occupied.iter().map(|&index| (index, true)));
        self.rt_candidates = Some(occupied);
        self.stats.rt_occupancy_ms += started.elapsed().as_secs_f32() * 1000.0;
    }

    fn rt_occupancy(&self, mut indices: Vec<usize>) -> Vec<(usize, bool)> {
        use rayon::prelude::*;
        indices.sort_unstable();
        let measure = |index| (index, self.rt_entry_has_geometry(index, self.region_entry(index)));
        if indices.len() >= 64 {
            indices.into_par_iter().with_min_len(16).map(measure).collect()
        } else {
            indices.into_iter().map(measure).collect()
        }
    }

    fn update_rt_candidates(&mut self) {
        if self.rt_candidate_dirty.is_empty() { return; }
        let started = std::time::Instant::now();
        let indices = self.rt_candidate_dirty.drain().collect();
        for (index, occupied) in self.rt_occupancy(indices) {
            self.record_rt_candidate(index, occupied);
        }
        self.stats.rt_occupancy_ms += started.elapsed().as_secs_f32() * 1000.0;
    }

    pub fn rt_candidates_enabled(&self) -> bool {
        self.rt_candidates.is_some()
    }

    pub fn disable_rt_candidates(&mut self) {
        self.rt_candidates = None;
        self.rt_candidate_changes.clear();
        self.rt_candidate_dirty.clear();
    }

    pub fn take_rt_candidates(&mut self) -> Vec<(usize, bool)> {
        std::mem::take(&mut self.rt_candidate_changes)
    }

    fn entry_has_geometry(entry: u32) -> bool {
        entry != PROCEDURAL_FLAG && (entry & UNIFORM_FLAG == 0 || entry & 0xFF != AIR as u32)
    }

    fn rt_entry_has_geometry(&self, index: usize, entry: u32) -> bool {
        if entry & svo::PTR_FLAG != 0 {
            // LOD aggregates omit invisible hulls. The packed chunk table still includes
            // them when models are disabled, and coarse regions can use either source.
            self.lod_cache.get(&index).and_then(|levels| levels.last()).is_some_and(|root| root.count > 0)
                || self.chunk_slot.get(&index).is_none_or(|&slot| {
                    self.chunk_words[slot as usize].iter().copied().any(Self::entry_has_geometry)
                })
        } else {
            Self::entry_has_geometry(entry)
        }
    }

    fn record_rt_candidate(&mut self, index: usize, occupied: bool) {
        let Some(state) = &mut self.rt_candidates else { return };
        let changed = if occupied {
            state.insert(index)
        } else {
            state.remove(&index)
        };
        if changed { self.rt_candidate_changes.push((index, occupied)); }
    }

    pub fn enable_rt_tracking(&mut self, world: &VoxelWorld, coarse: bool) {
        if std::mem::replace(&mut self.rt_track, true) { return; }
        self.rt_coarse = coarse;
        for (index, chunk) in world.resident_chunks() {
            let hidden = self.hidden.get(&index).map_or(&[][..], Vec::as_slice);
            self.rt_changes.push((index, crate::rt::region_prims_with(chunk, hidden, self.rt_coarse)));
        }
    }

    /// Occupancy changes since the last call, oldest first; a later entry for a region replaces an earlier one.
    #[cfg(test)]
    pub fn take_rt_changes(&mut self) -> Vec<(usize, Vec<crate::rt::Prim>)> {
        std::mem::take(&mut self.rt_changes)
    }

    /// Distance from the moon centre, voxels, beyond which no region holds explicit voxels. Rays
    /// past it (plus the cache's reach) see only the procedural surface, so they may skip the
    /// density cache. Zero when every region is procedural or air.
    pub fn explicit_radius(&self) -> f32 {
        self.explicit_shells.iter().rposition(|&count| count > 0).map_or(0.0, |shell| (shell + 1) as f32 * SHELL_VOXELS)
    }

    /// Shell of the farthest corner of a region, for [`Self::explicit_radius`].
    fn shell_of(&self, index: usize, center: Vec3) -> usize {
        let n = self.dims as usize;
        let c = IVec3::new((index % n) as i32, (index / n % n) as i32, (index / (n * n)) as i32);
        let middle = c.as_vec3() * 32.0 + Vec3::splat(16.0);
        // A region's corner lies at most 16 * sqrt(3) voxels from its middle.
        ((middle.distance(center) + 28.0) / SHELL_VOXELS) as usize
    }

    /// Replaces the hidden cells. Chunks gaining or losing one are queued for the next
    /// [`Self::sync`], so a grain that landed reappears in the same upload as the new flights.
    pub fn set_hidden(&mut self, cells: impl IntoIterator<Item = IVec3>) {
        let next = group_hidden(self.dims, cells);
        for (index, mask) in hidden_changes(&self.hidden,&next) {
            *self.pending.entry(index).or_default() |= mask;
            self.edited_chunks.push((index, mask));
        }
        self.hidden = next;
    }

    /// Exact-detail budget in bytes; `None` restores the default share of the buffer limit.
    /// Lowering it demotes regions on the next [`Self::sync`]; their world data is unchanged.
    pub fn set_detail_budget(&mut self, bytes: Option<u64>) {
        self.residency.budget = bytes;
    }

    /// Records one frame of GPU feedback: regions whose detail the camera requested.
    /// Visible far-tier regions are promoted by the next [`Self::sync`] while budget allows.
    pub fn note_visible(&mut self, regions: &[u32], focus: Vec3) {
        let r = &mut self.residency;
        r.frame += 1;
        r.focus = focus;
        for &i in regions { r.last_visible.insert(i as usize, r.frame); }
        let frame = r.frame;
        r.last_visible.retain(|_, seen| frame - *seen <= VISIBLE_FRAMES);
        r.demoted_at.retain(|_, at| frame - *at < PROMOTE_COOLDOWN);
    }

    /// Updates the LOD pyramids of pending regions on all cores before the sequential upload.
    /// A pyramid depends only on world data and hidden cells, never on the GPU tier, so the
    /// result equals the sequential one; a region whose cache `update_chunk` drops recomputes.
    fn precompute_pyramids(&mut self, world: &VoxelWorld, pending: &[(usize, u64)]) {
        use rayon::prelude::*;
        let mut jobs = Vec::new();
        for &(index, mask) in pending {
            let pointer = match world.chunk(index) {
                Chunk::Bricked(_) | Chunk::Coarse(_) => true,
                Chunk::Uniform(m) => *m != AIR && self.hidden.contains_key(&index),
                Chunk::Procedural => false,
            };
            if !pointer { continue; }
            let lod_mask = self.lod_pending.get(&index).copied().unwrap_or(mask);
            let cache = self.lod_cache.remove(&index).unwrap_or_default();
            if lod_mask == 0 && !cache.is_empty() {
                self.lod_cache.insert(index, cache);
                continue;
            }
            jobs.push((index, lod_mask, cache));
        }
        if jobs.is_empty() { return; }
        let hidden = &self.hidden;
        let halo = &self.halo_cache;
        let n = world.dims();
        let done: Vec<_> = jobs.into_par_iter().map(|(index, lod_mask, mut cache)| {
            let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n * n)) * 32;
            let fresh = cache.is_empty();
            let block = region_block(world.chunk(index), origin, world, hidden, halo, index, if fresh { u64::MAX } else { lod_mask });
            let changed = update_lod(&mut cache, lod_mask, |l| block[pad_index(l)], world.materials());
            (index, cache, changed)
        }).collect();
        // NOTE: the cache stays out of `lod_cache` until `update_chunk` takes it, so a slot
        // released in between (coarse rebuild) still reuses the work instead of recomputing.
        for (index, cache, changed) in done {
            self.lod_precomputed.insert(index, Precomputed { cache, changed, full: false });
        }
    }

    /// Starts the pyramid of a whole streamed region on a worker thread. The halo needs the world
    /// and is read here; the interior is a copy of the region, so later edits cannot race the
    /// worker. The region keeps its GPU entry until [`Self::commit_pyramid`].
    fn spawn_pyramid(&mut self, world: &VoxelWorld, index: usize, mask: u64, far: bool) {
        let n = world.dims();
        let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n * n)) * 32;
        let mut deferred = HaloDeferred::default();
        let mut block = region_halo(origin, world, &self.hidden, &self.halo_cache, u64::MAX, Some(&mut deferred));
        let generator = world.generator().clone();
        let halo = self.halo_cache.clone();
        let interior = world.chunk(index).clone();
        let own = self.hidden.get(&index).cloned().unwrap_or_default();
        let registry = world.materials().clone();
        let tx = self.pyramid_tx.clone();
        let id = self.pyramid_next_id;
        self.pyramid_next_id += 1;
        // The job rebuilds the whole pyramid; bits set later are applied after the commit.
        self.lod_pending.remove(&index);
        self.pyramid_jobs.insert(index, PyramidJob { id, mask, far });
        vi_world::workers::spawn_streaming(move || {
            deferred.fill(&mut block, origin, &generator, &halo);
            fill_interior(&mut block, &interior, u64::MAX, |_| AIR);
            hide_own(&mut block, &own);
            let mut cache = Vec::new();
            update_lod(&mut cache, u64::MAX, |l| block[pad_index(l)], &registry);
            // Send fails only after the mirror was rebuilt; the result is obsolete then.
            let _ = tx.send(PyramidDone { index, id, cache });
        });
    }

    /// Drops the job of a region that changed after its snapshot; the region is queued again.
    fn cancel_pyramid(&mut self, index: usize) {
        if let Some(job) = self.pyramid_jobs.remove(&index) {
            *self.pending.entry(index).or_default() |= job.mask;
            *self.lod_pending.entry(index).or_default() |= u64::MAX;
            if job.far { self.residency.far.insert(index); }
        }
    }

    /// Uploads a region with its finished pyramid. Neighbour changes that arrived during the job
    /// (`lod_pending` bits) stay queued as an incremental refresh for the next sync.
    fn commit_pyramid(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &VoxelWorld, done: PyramidDone) {
        let index = done.index;
        let Some(job) = self.pyramid_jobs.remove(&index) else { return };
        if job.far { self.residency.far.insert(index); }
        let leftover = self.lod_pending.remove(&index).unwrap_or(0);
        self.lod_precomputed.insert(index, Precomputed { cache: done.cache, changed: Vec::new(), full: true });
        self.update_chunk(device, queue, world, index, job.mask);
        // Not taken when the region collapsed to a non-pointer entry.
        self.lod_precomputed.remove(&index);
        if leftover != 0 {
            *self.lod_pending.entry(index).or_default() |= leftover;
            self.pending.entry(index).or_insert(0);
        }
    }

    /// Camera position for residency and streaming order, voxels.
    pub fn set_focus(&mut self, focus: Vec3) {
        self.motion.update(focus);
        self.residency.focus = focus;
    }

    /// Lower bound of the upload budget of one sync, ms. Loading screens raise it, gameplay keeps
    /// the planner's adaptive budget (`None`).
    pub fn set_stream_budget_floor_ms(&mut self, floor: Option<f32>) {
        self.stream_budget_floor_ms = floor.unwrap_or(0.0).max(0.0);
    }

    /// Regions still waiting for upload within `radius` voxels of the focus.
    pub fn waiting_within(&self, radius: f32) -> u32 {
        let near = |index: &usize| self.focus_distance(*index) <= radius;
        (self.deferred_stream.keys().filter(|i| near(i)).count()
            + self.pyramid_jobs.keys().filter(|i| near(i)).count()
            + self.pending.keys().filter(|i| !self.deferred_stream.contains_key(i) && near(i)).count()) as u32
    }

    /// Whether region `index` still lacks the exact data a player standing in it needs: queued
    /// for upload, held only as the far tier, a bare silhouette, or a cave region the GPU's
    /// procedural terrain would draw as solid rock.
    pub fn region_unsettled(&self, world: &VoxelWorld, index: usize) -> bool {
        self.unsettled_kind(world, index) != Unsettled::None
    }

    /// The region entry actually visible this frame, independent of pending CPU/GPU work.
    pub(crate) fn cave_region_waiting(&self, index: usize) -> bool {
        let entry = self.region_entry(index);
        entry == PROCEDURAL_FLAG || (entry & COARSE_FLAG) != 0
    }

    fn unsettled_kind(&self, world: &VoxelWorld, index: usize) -> Unsettled {
        if self.deferred_stream.contains_key(&index) || self.pending.contains_key(&index) || self.pyramid_jobs.contains_key(&index) {
            return Unsettled::Queued;
        }
        if self.residency.far.contains(&index) {
            return Unsettled::Far;
        }
        // Regions nobody asks for (hidden behind rock) rightly stay silhouettes or procedural.
        match world.chunk(index) {
            Chunk::Coarse(_) | Chunk::Procedural if world.is_requested(index) => Unsettled::Bare,
            _ => Unsettled::None,
        }
    }

    /// Unsettled regions (see [`Self::region_unsettled`]) within `radius` regions (Chebyshev) of
    /// the focus, as `[queued for upload, far tier only, requested but not generated]`.
    pub fn unsettled_near(&self, world: &VoxelWorld, radius: i32) -> [u32; 3] {
        let n = world.dims();
        let center = (self.residency.focus / 32.0).floor().as_ivec3();
        let mut count = [0u32; 3];
        for z in -radius..=radius {
            for y in -radius..=radius {
                for x in -radius..=radius {
                    let c = center + IVec3::new(x, y, z);
                    if c.cmplt(IVec3::ZERO).any() || c.cmpge(IVec3::splat(n)).any() { continue; }
                    match self.unsettled_kind(world, (c.x + c.y * n + c.z * n * n) as usize) {
                        Unsettled::None => {}
                        Unsettled::Queued => count[0] += 1,
                        Unsettled::Far => count[1] += 1,
                        Unsettled::Bare => count[2] += 1,
                    }
                }
            }
        }
        count
    }

    /// Configured streaming radius, voxels (`None`: the default maximum).
    pub fn set_stream_radius(&mut self, radius: Option<f32>) {
        self.range.set_max(radius);
    }

    /// Effective exact range of the stream controller, voxels.
    pub fn stream_range(&self) -> f32 {
        self.range.range()
    }

    /// Pixel angle of the view being rendered, radians; drives level-1 page residency.
    pub fn set_pixel_angle(&mut self, angle: f32) {
        self.residency.pixel_angle = angle;
    }

    /// Whether region `index` has its level-1 aggregate page.
    #[cfg(test)]
    pub fn has_lod_page(&self, index: usize) -> bool {
        self.region_page.contains_key(&index)
    }

    /// Smallest footprint (voxels per pixel) any ray can have in region `index`: rays reach it
    /// from at least the camera distance of its nearest point (`t + t_base` is never less).
    fn min_footprint(&self, index: usize) -> f32 {
        // A region's corner lies at most 16 * sqrt(3) < 27.8 voxels from its middle. The view is
        // the one of the last evaluation, so grants, releases and removals share one set of keys.
        self.lod_footprint(index, self.lod_view.unwrap_or((self.residency.focus, self.residency.pixel_angle)))
    }

    fn lod_footprint(&self, index: usize, (focus, angle): (Vec3, f32)) -> f32 {
        let centre = self.region_coords(index).as_vec3() * 32.0 + Vec3::splat(16.0);
        (centre.distance(focus) - 27.8).max(0.0) * angle
    }

    fn lod_bin(&self, index: usize) -> (i32, i32, i32) {
        let coord = self.region_coords(index) / 8;
        (coord.z, coord.y, coord.x)
    }

    fn lod_grant(&self, index: usize) -> Option<(u32, usize)> {
        if self.region_page.contains_key(&index) || !self.lod_cache.contains_key(&index) {
            return None;
        }
        let footprint = self.min_footprint(index);
        // Nonnegative float bits preserve numeric order, then the region index breaks ties.
        (footprint < LOD_PAGE_GRANT_FOOTPRINT).then(|| (footprint.to_bits(), index))
    }

    /// Reevaluate the nearby spatial bins and the already allocated pages when the view moves.
    /// With a fixed view, only new slots and the bounded queue of grants need attention.
    fn update_lod_pages(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.stats.lod_page_candidates = 0;
        let view = (self.residency.focus, self.residency.pixel_angle);
        // Grant and release thresholds are 4 footprint units apart (>= 2000 voxels), so a camera step
        // under `LOD_VIEW_STEP` cannot change a decision: skip the pass over all candidates and pages.
        let moved = self.lod_view.is_none_or(|old| old.1 != view.1 || old.0.distance_squared(view.0) >= LOD_VIEW_STEP * LOD_VIEW_STEP);
        if moved {
            self.lod_view = Some(view);
            let releases: Vec<_> = self.region_page.keys().copied()
                .filter(|&index| self.min_footprint(index) > LOD_PAGE_RELEASE_FOOTPRINT)
                .collect();
            for index in releases { self.release_page(index); }

            // Bins cover 8 regions (256 voxels) per axis. Use the same conservative
            // centre distance as min_footprint, then test each candidate exactly.
            let radius = LOD_PAGE_GRANT_FOOTPRINT / view.1 + 27.8;
            let max_bin = (self.dims as i32 - 1) / 8;
            let bin = |position: Vec3| (position / 256.0).floor().as_ivec3().clamp(IVec3::ZERO, IVec3::splat(max_bin));
            let (lo, hi) = if radius.is_finite() {
                (bin(view.0 - Vec3::splat(radius)), bin(view.0 + Vec3::splat(radius)))
            } else {
                (IVec3::ZERO, IVec3::splat(max_bin))
            };
            let mut candidates = 0;
            self.lod_grants = self.lod_slot_bins.range((lo.z, 0, 0)..=(hi.z, max_bin, max_bin))
                .filter(|&(&(_, y, x), _)| (lo.y..=hi.y).contains(&y) && (lo.x..=hi.x).contains(&x))
                .flat_map(|(_, indices)| indices.iter().copied())
                .inspect(|_| candidates += 1)
                .filter_map(|index| self.lod_grant(index))
                .collect();
            self.stats.lod_page_candidates = candidates;
            self.lod_slots_added.clear();
        } else {
            for index in std::mem::take(&mut self.lod_slots_added) {
                self.stats.lod_page_candidates += 1;
                if let Some(grant) = self.lod_grant(index) { self.lod_grants.insert(grant); }
            }
        }

        // A grant packs 4096 cells: bound the sync by time too, one grant minimum.
        let grants_started = std::time::Instant::now();
        for _ in 0..LOD_PAGE_GRANTS_PER_SYNC {
            if grants_started.elapsed().as_secs_f32() * 1000.0 > LOD_PAGE_BUDGET_MS { break; }
            let Some(&(priority, index)) = self.lod_grants.first() else { break };
            if !self.grant_page(device, queue, index) { break; }
            self.lod_grants.remove(&(priority, index));
        }
    }

    fn grant_page(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, index: usize) -> bool {
        // At most 64 dense chunks plus a slot that holds index blocks. At the buffer limit the
        // shader can still traverse the exact children.
        if !self.reserve_lod_slots(device, queue, lod_l1::CHUNKS as u32 + 1) { return false; }
        let slot = self.chunk_slot[&index];
        let cache = &self.lod_cache[&index];
        let colors = &*self.lod_colors;
        let Some(block) = self.lod_pool.grant(|i| pack_lod(cache[i]), |m| colors[m as usize & 255]) else { return false };
        self.region_page.insert(index, block);
        self.set_lod_header(slot, block);
        true
    }

    fn release_page(&mut self, index: usize) {
        let Some(block) = self.region_page.remove(&index) else { return };
        self.lod_pool.release(block);
        if let Some(&slot) = self.chunk_slot.get(&index) { self.set_lod_header(slot, NO_LOD_PAGE); }
    }

    fn set_lod_header(&mut self, slot: u32, page: u32) {
        let i = slot as usize * TABLE_WORDS + LOD_HEADER;
        if self.tables[i] != page {
            self.tables[i] = page;
            self.table_writes.push(i..i + 1);
        }
    }

    /// Grows the level-1 pool until `need` slots are free; false at the buffer limit.
    fn reserve_lod_slots(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, need: u32) -> bool {
        while self.lod_pool.room() < need {
            let before = self.lod_pool.capacity();
            self.grow_lod_pool(device, queue);
            if self.lod_pool.capacity() == before { return false; }
        }
        true
    }

    fn grow_lod_pool(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let stride = lod_l1::SLOT_WORDS as u64 * 4;
        let old = self.lod_pool.capacity() as u64;
        let new = ((old * 3 / 2 + LOD_POOL_SLOTS as u64) * stride).min(self.max_buffer_bytes) / stride;
        if new <= old { return; }
        let started = std::time::Instant::now();
        self.flush_uploads(queue);
        self.lod_page_buf = grow_buffer(device, queue, &self.lod_page_buf, new * stride, "level-1 LOD pool");
        self.lod_pool.set_capacity(new as u32);
        self.generation += 1;
        log::info!("level-1 LOD pool grown to {new} slots in {:.1} ms ({} regions, {} dense chunks, {} KiB live)",
            started.elapsed().as_secs_f64() * 1e3, self.region_page.len(), self.lod_pool.dense_chunks(), self.lod_pool.bytes_in_use() / 1024);
    }

    /// Fills the colour table of uniform level-1 chunks once; the registry is fixed per world.
    fn ensure_lod_colors(&mut self, registry: &vi_core::MaterialRegistry) {
        if self.lod_colors_ready { return; }
        for m in 1..256 { self.lod_colors[m] = registry.get(m as MaterialId).color; }
        self.lod_colors_ready = true;
    }

    /// Whether the GPU holds region `index` as its far tier.
    #[cfg(test)]
    pub fn is_far(&self, index: usize) -> bool {
        self.residency.far.contains(&index)
    }

    /// Runtime exact range in voxels (`stream_plan::RANGE_MAX` when unthrottled).

    fn budget(&self) -> u64 {
        let limit = (self.max_buffer_bytes as f64 * DEFAULT_BUDGET_SHARE) as u64;
        self.residency.budget.map_or(limit, |b| b.min(limit))
    }

    /// GPU bytes of exact detail; shared DAG nodes count once.
    fn detail_bytes(&self) -> u64 {
        match &self.dag {
            Some(dag) => dag.stats().live_nodes as u64 * 32,
            None => self.brick_alloc.in_use() as u64 * (BRICK_STRIDE + LOD_STRIDE),
        }
    }

    fn recently_visible(&self, index: usize) -> bool {
        let r = &self.residency;
        r.last_visible.get(&index).is_some_and(|&seen| r.frame - seen <= VISIBLE_FRAMES)
    }

    fn visible_for_upload(&self, index: usize) -> bool {
        !crate::stream_plan::legacy()
            && self.residency.last_visible.get(&index) == Some(&self.residency.frame)
    }

    fn focus_distance(&self, index: usize) -> f32 {
        (self.region_coords(index).as_vec3() * 32.0 + Vec3::splat(16.0)).distance(self.residency.focus)
    }

    /// Upload priority of a region: its distance to the focus, biased towards the direction of travel.
    fn priority_distance(&self, index: usize) -> f32 {
        let center = self.region_coords(index).as_vec3() * 32.0 + Vec3::splat(16.0);
        let velocity = if crate::stream_plan::legacy() { Vec3::ZERO } else { self.motion.velocity };
        vi_world::stream_order::priority(center, self.residency.focus, velocity)
    }

    /// Focus velocity in voxels per second, filtered over the last frames.
    pub fn focus_velocity(&self) -> Vec3 {
        self.motion.velocity
    }

    /// Records why a region is queued, keeping the strongest reason seen so far.
    fn note_reason(&mut self, index: usize, reason: crate::work_ledger::WorkReason) {
        let entry = self.work_reason.entry(index).or_insert(reason);
        *entry = entry.stronger(reason);
    }

    /// Reason of a queued region, without consuming it.
    fn reason_of(&self, index: usize) -> crate::work_ledger::WorkReason {
        self.work_reason.get(&index).copied().unwrap_or(crate::work_ledger::WorkReason::VisibleDemand)
    }

    /// Reason of a region that just ran.
    fn take_reason(&mut self, index: usize) -> crate::work_ledger::WorkReason {
        self.work_reason.remove(&index).unwrap_or(crate::work_ledger::WorkReason::VisibleDemand)
    }

    /// Queues visible far-tier regions for exact upload, nearest first, below 7/8 of the budget.
    /// The gap to the budget and the cooldown keep a region from alternating every frame.
    fn promote_visible(&mut self, world: &VoxelWorld) {
        if self.residency.far.is_empty() { return; }
        self.residency.far.retain(|&i| matches!(world.chunk(i), Chunk::Bricked(_)));
        let room = self.detail_bytes() < self.budget() / 8 * 7;
        let mut wanted: Vec<_> = self.residency.far.iter().copied().filter_map(|i| {
            let near = world.is_near_stream_focus(i, self.residency.focus);
            // Beyond the throttled range a promotion would be demoted again at once.
            if !near && self.focus_distance(i) > self.range.range() { return None; }
            (near || (room && self.recently_visible(i) && !self.residency.demoted_at.contains_key(&i)))
                .then(|| ((!self.visible_for_upload(i), !near), self.focus_distance(i), i))
        })
            .collect();
        wanted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (_, _, i) in wanted.into_iter().take(PROMOTIONS_PER_SYNC) {
            self.residency.far.remove(&i);
            *self.pending.entry(i).or_default() |= u64::MAX;
            self.note_reason(i, crate::work_ledger::WorkReason::ResidencyPromotion);
            self.stats.promotions += 1;
        }
    }

    /// Demotes exact regions to the far tier until detail fits the budget: regions the camera
    /// has not requested go first, then the farthest from the focus.
    fn enforce_budget(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &VoxelWorld) {
        let budget = self.budget();
        if self.detail_bytes() <= budget { return; }
        let mut candidates: Vec<(bool, f32, usize)> = self.chunk_slot.keys().copied()
            .filter(|&i| !self.residency.far.contains(&i) && matches!(world.chunk(i), Chunk::Bricked(_))
                && !world.is_near_stream_focus(i, self.residency.focus))
            .map(|i| (self.recently_visible(i), -self.focus_distance(i), i))
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (_, _, index) in candidates {
            if self.detail_bytes() <= budget { break; }
            self.demote(device, queue, world, index);
        }
    }

    fn demote(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &VoxelWorld, index: usize) {
        self.residency.far.insert(index);
        self.residency.demoted_at.insert(index, self.residency.frame);
        self.stats.demotions += 1;
        self.stats.ledger.executed(crate::work_ledger::WorkReason::ResidencyDemotion, 1);
        self.update_chunk(device, queue, world, index, u64::MAX);
    }

    fn refresh_stats(&mut self) {
        self.stats.detail_bytes = self.detail_bytes();
        self.stats.detail_budget = self.budget();
        self.stats.far_regions = self.residency.far.len() as u32;
        self.stats.lod_pages = self.region_page.len() as u32;
        self.stats.lod_page_chunks = self.lod_pool.dense_chunks();
        self.stats.lod_page_bytes = self.lod_pool.bytes_in_use();
        if let Some(dag) = &self.dag {
            self.stats.dag_nodes = dag.stats().live_nodes as u32;
            self.stats.dag_slots = dag.stats().allocated_slots as u32;
        }
        self.stats.bricks_in_use = self.brick_alloc.in_use();
        self.stats.brick_capacity = self.brick_alloc.capacity;
        self.stats.gpu_bytes = self.node_buf.size() + self.table_buf.size() + self.brick_buf.size()
            + self.brick_lod_buf.size() + self.lod_page_buf.size();
    }

    /// Submit encoders using the previous revision before calling sync again.
    /// Queue order protects already-submitted work; on growth wgpu retains the old
    /// buffers until their submitted commands finish. Roots and node deltas are
    /// uploaded before the next dispatch, never exposed as independent revisions.
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut VoxelWorld) {
        use std::time::Instant;
        let started = Instant::now();
        let ms = |t: Instant| t.elapsed().as_secs_f32() * 1000.0;
        self.ensure_lod_colors(world.materials());
        self.stats.dirty_regions = 0;
        self.stats.flush_ms = 0.0;
        self.stats.residency_ms = 0.0;
        self.stats.device_wait_ms = 0.0;
        self.stats.rt_occupancy_ms = 0.0;
        self.stats.chunk_lod_ms = 0.0;
        self.stats.chunks = 0;
        self.stats.bricks = 0;
        self.stats.writes = 0;
        self.stats.upload_bytes = 0;
        self.stats.demotions = 0;
        self.stats.promotions = 0;
        self.stats.deferred_regions = 0;
        self.stats.ledger = Default::default();
        let (grow_ms_before, grows_before) = GROW.with(|g| g.get());
        use crate::work_ledger::WorkReason;
        // Regions edited this sync (partial mask or modified), for exposure detection below.
        let mut edited_now: HashSet<usize> = HashSet::new();
        let drain = Instant::now();
        for (index, mask, origin) in world.drain_dirty_tagged() {
            self.stats.dirty_regions += 1;
            self.note_reason(index as usize, WorkReason::from_origin(origin));
            if mask != u64::MAX || world.is_modified(index as usize) { edited_now.insert(index as usize); }
            *self.pending.entry(index as usize).or_default() |= mask;
            // NOTE: streaming always replaces whole regions; edits mark only touched chunks.
            if mask != u64::MAX {
                self.edited_chunks.push((index as usize, mask));
            }
        }
        self.stats.dirty_merge_ms = ms(drain);
        let residency = Instant::now();
        self.promote_visible(world);
        self.stats.promote_ms = ms(residency);
        self.stats.residency_ms += self.stats.promote_ms;
        let replan = Instant::now();
        // A region changed after its pyramid snapshot: the job is obsolete and the region queues again.
        // An edit (partial mask) of such a region stays urgent although the merged mask is whole.
        let restarted: Vec<(usize, bool)> = self.pending.iter()
            .filter(|&(i, &m)| m != 0 && self.pyramid_jobs.contains_key(i))
            .map(|(&i, &m)| (i, m != u64::MAX || world.is_modified(i))).collect();
        // Edited chunks and their face neighbours: never throttled.
        let mut edit_set: std::collections::HashSet<usize> = std::collections::HashSet::new();
        self.stats.pyramid_cancels = restarted.len() as u32;
        for (index, edited) in restarted {
            self.cancel_pyramid(index);
            let reason = self.reason_of(index);
            self.stats.ledger.cancelled(reason, 1);
            if edited { edit_set.insert(index); }
        }
        self.stats.replan_ms = ms(replan);
        let neighbours = Instant::now();
        // Only dirty chunks and face-adjacent chunks can change the surface sums.
        let dirty: Vec<_> = self.pending.iter().map(|(&i,&m)|(i,m)).collect();
        for (index, mask) in dirty {
            let region = self.region_coords(index);
            for (offset, affected) in lod_neighbour_masks(mask) {
                if affected == 0 { continue; }
                let Some(i) = world.chunk_index(region + offset) else { continue };
                if i != index && self.pyramid_jobs.contains_key(&i) {
                    // The snapshot predates this change: refreshed after the commit.
                    *self.lod_pending.entry(i).or_default() |= affected;
                    continue;
                }
                if i != index && !self.chunk_slot.contains_key(&i) { continue; }
                if mask != u64::MAX { edit_set.insert(i); }
                *self.lod_pending.entry(i).or_default() |= affected;
                self.pending.entry(i).or_insert(0);
                if i != index || mask != u64::MAX { self.note_reason(i, WorkReason::FaceNeighbour); }
            }
        }
        self.stats.neighbours_ms = ms(neighbours);
        let plan_started = Instant::now();
        for (index, mask) in self.deferred_stream.drain() {
            *self.pending.entry(index).or_default() |= mask;
        }
        let pending: Vec<_> = self.pending.drain().collect();
        self.stats.merged_regions = pending.len() as u32;
        let mut spent_units = 0.0f32;
        let run: Vec<crate::stream_plan::Planned>;
        self.stats.rest_regions = 0;
        self.stats.deferred_new = 0;
        self.stats.run_exact = 0;
        self.stats.run_silhouette = 0;
        self.stats.run_urgent = 0;
        self.stats.hard_stopped = false;
        if self.first_upload {
            run = pending.into_iter().map(|(index, mask)| crate::stream_plan::Planned { index, mask, edit: true, far: false }).collect();
        } else {
            use crate::stream_plan::{Candidate, Class};
            let cands: Vec<Candidate> = pending.into_iter().map(|(index, mask)| {
                let class = if edit_set.contains(&index) { Class::Edit }
                    else if mask == u64::MAX {
                        match world.chunk(index) {
                            Chunk::Bricked(_) => Class::Exact,
                            Chunk::Coarse(_) => Class::Silhouette,
                            _ => Class::Trivial,
                        }
                    } else { Class::Rest };
                let dense = match world.chunk(index) {
                    Chunk::Bricked(bricks) => bricks.iter().filter(|b| matches!(b, Brick::Dense(_))).count() as u8,
                    _ => 64,
                };
                let visible = self.visible_for_upload(index);
                Candidate { index, mask, class, visible, dist: self.priority_distance(index), dense }
            }).collect();
            let near_waiting = crate::stream_plan::near_work_waiting(&cands);
            let budget = effective_stream_budget_ms(crate::stream_plan::budget_with_near_ms(self.deferred_prev, near_waiting), self.stream_budget_floor_ms);
            self.stats.stream_budget_ms = budget;
            let plan = crate::stream_plan::plan(cands, self.stream_cost_ms, budget, self.range.range());
            self.stats.stream_limit = plan.limit;
            self.stats.rest_regions = plan.run.iter().filter(|r| r.mask != u64::MAX && !r.edit).count() as u32;
            spent_units = plan.spent;
            self.deferred_stream.extend(plan.deferred.iter().copied());
            for &(index, _) in &plan.deferred {
                let reason = self.reason_of(index);
                self.stats.ledger.deferred(reason, 1);
            }
            self.stats.deferred_new = plan.deferred.len() as u32;
            self.stats.budget_hit_frames += (!plan.deferred.is_empty()) as u32;
            self.range.update(plan.backlog_exact, plan.backlog_far_dist);
            self.deferred_prev = plan.deferred.len() as u32;
            self.stats.run_exact = plan.run.iter().filter(|r| !r.edit && matches!(world.chunk(r.index), Chunk::Bricked(_))).count() as u32;
            self.stats.run_silhouette = plan.run.iter().filter(|r| !r.edit && matches!(world.chunk(r.index), Chunk::Coarse(_))).count() as u32;
            self.stats.run_urgent = plan.run.iter().filter(|r| r.edit).count() as u32;
            run = plan.run;
        }
        self.stats.plan_ms = ms(plan_started);
        let upload_started = std::time::Instant::now();
        self.stats.dirty_prep_ms = ms(started) - self.stats.residency_ms;
        self.stats.pyramid_ms = 0.0;
        self.stats.pyramid_spawn_ms = 0.0;
        self.stats.pyramid_sync_regions = 0;
        self.stats.pyramid_sync_partial = 0;
        self.stats.update_ms = 0.0;
        let hard_stop_ms = self.stats.stream_budget_ms * STREAM_HARD_FACTOR;
        // Finished asynchronous pyramids first: their regions waited longest. Half the budget,
        // at least one per sync so the queue always drains.
        self.stats.pyramid_commits = 0;
        self.stats.commit_ms = 0.0;
        self.stats.pyramid_sync_ms = 0.0;
        self.stats.update_chunk_ms = 0.0;
        self.stats.enforce_ms = 0.0;
        while let Ok(done) = self.pyramid_rx.get_mut().unwrap().try_recv() { self.pyramid_ready.push_back(done); }
        while let Some(done) = self.pyramid_ready.pop_front() {
            if self.pyramid_jobs.get(&done.index).map(|j| j.id) != Some(done.id) { continue; }
            if self.stats.pyramid_commits > 0 && ms(upload_started) > self.stats.stream_budget_ms * 0.5 {
                self.pyramid_ready.push_front(done);
                break;
            }
            let update = Instant::now();
            let committed = done.index;
            self.commit_pyramid(device, queue, world, done);
            let spent = ms(update);
            self.stats.commit_ms += spent;
            self.stats.update_ms += spent;
            self.stats.pyramid_commits += 1;
            let reason = self.take_reason(committed);
            self.stats.ledger.executed(reason, 1);
            let residency = Instant::now();
            self.enforce_budget(device, queue, world);
            let spent = ms(residency);
            self.stats.enforce_ms += spent;
            self.stats.residency_ms += spent;
            if self.brick_writes.len() * (BRICK_VOLUME + LOD_STRIDE as usize) >= UPLOAD_BATCH_BYTES {
                self.flush_uploads(queue);
            }
        }
        // Streamed regions with explicit data get their pyramid on worker threads, including
        // partial edge refreshes caused by a neighbour's commit (the job rebuilds the whole
        // pyramid and uploads the item's mask). Edits, player-modified regions, trivial regions
        // and the first upload stay synchronous.
        let mut run = run;
        if !self.first_upload {
            let cap = rayon::current_num_threads().max(1) * PYRAMID_JOBS_PER_THREAD;
            let pyramid = Instant::now();
            run.retain(|item| {
                // NOTE: edits can arrive with a whole mask and stay synchronous: an edit of a
                // procedural region materializes it (modified), digging exposes its procedural
                // face neighbours as coarse proxies (see `VoxelWorld::expose_neighbors`).
                let streamed = !item.edit && !world.is_modified(item.index)
                    && match world.chunk(item.index) {
                        Chunk::Bricked(_) => true,
                        Chunk::Coarse(_) => !face_neighbour_of(world, item.index, &edited_now),
                        _ => false,
                    };
                if !streamed { return true; }
                if self.pyramid_jobs.len() < cap && ms(upload_started) <= hard_stop_ms {
                    self.spawn_pyramid(world, item.index, item.mask, item.far);
                } else {
                    // Not run after all: keep the run counters to regions that started.
                    match world.chunk(item.index) {
                        Chunk::Bricked(_) => self.stats.run_exact -= 1,
                        _ => self.stats.run_silhouette -= 1,
                    }
                    self.deferred_stream.insert(item.index, item.mask);
                    let reason = self.reason_of(item.index);
                    self.stats.ledger.deferred(reason, 1);
                }
                false
            });
            self.stats.pyramid_ms += ms(pyramid);
            self.stats.pyramid_spawn_ms = ms(pyramid);
        }
        self.stats.pyramid_jobs = self.pyramid_jobs.len() as u32;
        // Pyramids are built per small batch right before their upload, so the time check
        // between batches also bounds the (parallel, uninterruptible) pyramid work.
        let mut next = 0;
        while next < run.len() {
            let edit = run[next].edit;
            if !edit && !self.first_upload && ms(upload_started) > hard_stop_ms {
                // The estimate was off: the rest waits for the next sync.
                self.stats.hard_stopped = true;
                for item in &run[next..] {
                    if !item.edit {
                        self.deferred_stream.insert(item.index, item.mask);
                        let reason = self.reason_of(item.index);
                        self.stats.ledger.deferred(reason, 1);
                    }
                }
                break;
            }
            let limit = if edit || self.first_upload { usize::MAX } else { STREAM_BATCH };
            let end = (next..run.len()).take(limit).take_while(|&i| run[i].edit == edit).last().map_or(next + 1, |i| i + 1);
            let batch = &run[next..end];
            next = end;
            let pyramid = Instant::now();
            let input: Vec<(usize, u64)> = batch.iter().map(|r| (r.index, r.mask)).collect();
            self.stats.pyramid_sync_regions += input.len() as u32;
            self.stats.pyramid_sync_partial += input.iter().filter(|r| r.1 != u64::MAX).count() as u32;
            self.precompute_pyramids(world, &input);
            let spent = ms(pyramid);
            self.stats.pyramid_sync_ms += spent;
            self.stats.pyramid_ms += spent;
            for item in batch {
                let (index, mask) = (item.index, item.mask);
                if item.far { self.residency.far.insert(index); }
                let update = Instant::now();
                self.update_chunk(device, queue, world, index, mask);
                let spent = ms(update);
                self.stats.update_chunk_ms += spent;
                self.stats.update_ms += spent;
                let reason = self.take_reason(index);
                self.stats.ledger.executed(reason, 1);
                // Inside the loop: a burst of new regions must not reach the hard buffer limit.
                let residency = Instant::now();
                self.enforce_budget(device, queue, world);
                let spent = ms(residency);
                self.stats.enforce_ms += spent;
                self.stats.residency_ms += spent;
                if self.brick_writes.len() * (BRICK_VOLUME + LOD_STRIDE as usize) >= UPLOAD_BATCH_BYTES {
                    self.flush_uploads(queue);
                    if self.first_upload {
                        let wait = Instant::now();
                        queue.submit([]);
                        device.poll(wgpu::PollType::wait_indefinitely()).expect("initial voxel upload failed");
                        self.stats.device_wait_ms += ms(wait);
                    }
                }
            }
        }
        self.lod_precomputed.clear();
        self.stats.deferred_regions = self.deferred_stream.len() as u32;
        self.stats.effective_range = self.range.range();
        self.stats.stream_cost_ms = self.stream_cost_ms;
        let explicit_streamed = spent_units;
        if explicit_streamed > 0.0 {
            // Includes edits of the same sync: conservative, it only lowers the next limit.
            let cost = upload_started.elapsed().as_secs_f32() * 1000.0 / explicit_streamed;
            self.stream_cost_ms = self.stream_cost_ms * 0.8 + cost * 0.2;
        }
        // Also without pending work: a lowered budget must take effect on the next sync.
        let residency = Instant::now();
        self.enforce_budget(device, queue, world);
        let spent = ms(residency);
        self.stats.enforce_ms += spent;
        self.stats.residency_ms += spent;
        let lod = Instant::now();
        self.update_lod_pages(device, queue);
        self.stats.lod_pages_ms = ms(lod);
        let rt_candidates = Instant::now();
        self.update_rt_candidates();
        self.stats.rt_candidates_ms = ms(rt_candidates);
        let (grow_ms_after, grows_after) = GROW.with(|g| g.get());
        self.stats.buffer_grow_ms = grow_ms_after - grow_ms_before;
        self.stats.buffer_grows = grows_after - grows_before;
        self.flush_uploads(queue);
        self.first_upload = false;
        self.syncs += 1;
        if self.syncs % RESIDENT_COUNT_PERIOD == 1 {
            let (mut exact, mut coarse) = (0u32, 0u32);
            for &index in self.chunk_slot.keys() {
                match world.chunk(index) {
                    Chunk::Bricked(_) if !self.residency.far.contains(&index) => exact += 1,
                    Chunk::Bricked(_) | Chunk::Coarse(_) => coarse += 1,
                    _ => {}
                }
            }
            self.stats.resident_exact = exact;
            self.stats.resident_coarse = coarse;
            self.stats.resident_procedural = (world.chunk_count() as u32).saturating_sub(exact + coarse);
        }
        self.refresh_stats();
    }

    fn flush_uploads(&mut self, queue: &wgpu::Queue) {
        use rayon::prelude::*;
        let started = std::time::Instant::now();
        let uploaded_before = self.stats.upload_bytes;
        if let Some(dag) = &mut self.dag {
            let delta = dag.take_delta();
            self.stats.dag_revision = delta.revision;
            // Slots are unique and sorted; upload each contiguous run once.
            let mut start = 0;
            let mut packed = Vec::new();
            for (slot, words) in delta.nodes {
                if !packed.is_empty() && slot != start + packed.len() {
                    queue.write_buffer(&self.brick_buf, start as u64 * 32, bytemuck::cast_slice(&packed));
                    self.stats.writes += 1; self.stats.upload_bytes += packed.len() as u64 * 32;
                    packed.clear();
                }
                if packed.is_empty() { start = slot; }
                packed.push(words);
            }
            if !packed.is_empty() {
                queue.write_buffer(&self.brick_buf, start as u64 * 32, bytemuck::cast_slice(&packed));
                self.stats.writes += 1; self.stats.upload_bytes += packed.len() as u64 * 32;
            }
            for range in merged_ranges(std::mem::take(&mut self.dag_lod_writes)) {
                let data = bytemuck::cast_slice(&self.dag_lod[range.clone()]);
                queue.write_buffer(&self.brick_lod_buf, range.start as u64 * 16, data);
                self.stats.writes += 1; self.stats.upload_bytes += data.len() as u64;
            }
        }
        let ranges = if self.svo_enabled { self.svo.take_writes() } else { std::mem::take(&mut self.grid_writes) };
        for range in merged_ranges(ranges) {
            let words = if self.svo_enabled { &self.svo.nodes } else { &self.grid };
            let data = bytemuck::cast_slice(&words[range.clone()]);
            queue.write_buffer(&self.node_buf, range.start as u64 * 4, data);
            self.stats.writes += 1;
            self.stats.upload_bytes += data.len() as u64;
        }
        for range in merged_ranges(self.lod_pool.take_writes()) {
            // The shadow is segmented: one write per segment piece.
            for piece in lod_l1::Pool::split(range) {
                let data = bytemuck::cast_slice(self.lod_pool.words(piece.clone()));
                queue.write_buffer(&self.lod_page_buf, piece.start as u64 * 4, data);
                self.stats.writes += 1;
                self.stats.upload_bytes += data.len() as u64;
            }
        }
        for range in merged_ranges(std::mem::take(&mut self.table_writes)) {
            let data = bytemuck::cast_slice(&self.tables[range.clone()]);
            queue.write_buffer(&self.table_buf, range.start as u64 * 4, data);
            self.stats.writes += 1;
            self.stats.upload_bytes += data.len() as u64;
        }
        let mut order: Vec<_> = (0..self.brick_writes.len()).collect();
        // Only the latest write for a slot reaches the GPU, including after slot reuse.
        order.sort_unstable_by_key(|&i| (self.brick_writes[i].slot, std::cmp::Reverse(i)));
        order.dedup_by_key(|i| self.brick_writes[*i].slot);
        let lod_started = std::time::Instant::now();
        let summarize = |&i: &usize| brick_lod(&self.brick_writes[i].data);
        let summaries: Vec<_> = if order.len() >= 64 {
            order.par_iter().with_min_len(16).map(summarize).collect()
        } else {
            order.iter().map(summarize).collect()
        };
        self.stats.chunk_lod_ms += lod_started.elapsed().as_secs_f32() * 1000.0;
        let mut data = Vec::new();
        let mut lod = Vec::<[u32; 4]>::new();
        let mut start = 0u32;
        let mut end = 0u32;
        for (i, summary) in order.into_iter().zip(summaries) {
            let write = &self.brick_writes[i];
            if !data.is_empty() && write.slot > end {
                queue.write_buffer(&self.brick_buf, start as u64 * BRICK_STRIDE, &data);
                queue.write_buffer(&self.brick_lod_buf, start as u64 * LOD_STRIDE, bytemuck::cast_slice(&lod));
                self.stats.writes += 2;
                self.stats.upload_bytes += data.len() as u64 + (lod.len() as u64 * LOD_STRIDE);
                data.clear();
                lod.clear();
            }
            if data.is_empty() { start = write.slot; }
            data.extend_from_slice(&write.data);
            lod.push(summary);
            end = write.slot + 1;
        }
        if !data.is_empty() {
            queue.write_buffer(&self.brick_buf, start as u64 * BRICK_STRIDE, &data);
            queue.write_buffer(&self.brick_lod_buf, start as u64 * LOD_STRIDE, bytemuck::cast_slice(&lod));
            self.stats.writes += 2;
            self.stats.upload_bytes += data.len() as u64 + (lod.len() as u64 * LOD_STRIDE);
        }
        self.brick_writes.clear();
        crate::renderer::note_upload((self.stats.upload_bytes - uploaded_before) as usize);
        self.stats.flush_ms += started.elapsed().as_secs_f32() * 1000.0;
    }

    fn region_coords(&self, index: usize) -> IVec3 {
        let n = self.dims as usize;
        IVec3::new((index % n) as i32, (index / n % n) as i32, (index / (n * n)) as i32)
    }

    /// Keeps room for one region's nodes, growing the GPU copy before any write can reach past it.
    fn reserve_nodes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.svo_enabled { return; }
        // A region needs 9 nodes and a split path of at most one node per level.
        if !self.svo.reserve(32 + self.svo.height() as usize) { return; }
        let size = self.svo.nodes.len() as u64 * 4;
        assert!(size <= self.max_buffer_bytes, "octree exceeds GPU limit");
        self.flush_uploads(queue);
        self.node_buf = grow_buffer(device, queue, &self.node_buf, size, "octree nodes");
        self.generation += 1;
    }

    fn grid_address(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, index: usize) -> usize {
        let n = self.dims as usize;
        let c = [index % n, index / n % n, index / (n * n)];
        let r = self.dims.div_ceil(8) as usize;
        let root = c[0] / 8 + c[1] / 8 * r + c[2] / 8 * r * r;
        if self.grid[root] == PROCEDURAL_FLAG {
            let page = self.free_pages.pop().unwrap_or(self.grid_used);
            let needed = page + 512;
            if needed > self.grid.len() {
                let size = (self.grid.len() * 3 / 2).max(needed);
                assert!(size as u64 * 4 <= self.max_buffer_bytes, "sparse page pool exceeds GPU limit");
                self.grid.resize(size, PROCEDURAL_FLAG);
                self.flush_uploads(queue);
                self.node_buf = grow_buffer(device, queue, &self.node_buf, size as u64 * 4, "sparse grid");
                self.generation += 1;
            }
            self.grid[page..needed].fill(PROCEDURAL_FLAG);
            self.grid_writes.push(page..needed);
            self.grid[root] = page as u32;
            self.grid_writes.push(root..root + 1);
            self.grid_used = self.grid_used.max(needed);
        }
        self.grid[root] as usize + (c[0] & 7) + (c[1] & 7) * 8 + (c[2] & 7) * 64
    }

    /// Current GPU entry of a region, without allocating a page for it.
    fn grid_entry(&self, index: usize) -> u32 {
        let n = self.dims as usize;
        let c = [index % n, index / n % n, index / (n * n)];
        let r = self.dims.div_ceil(8) as usize;
        let page = self.grid[c[0] / 8 + c[1] / 8 * r + c[2] / 8 * r * r];
        if page == PROCEDURAL_FLAG { return PROCEDURAL_FLAG; }
        self.grid[page as usize + (c[0] & 7) + (c[1] & 7) * 8 + (c[2] & 7) * 64]
    }

    fn region_entry(&self, index: usize) -> u32 {
        if self.svo_enabled { self.svo.get(self.region_coords(index)) } else { self.grid_entry(index) }
    }

    fn build_region(&mut self, coords: IVec3, words: &[u32; BRICKS_PER_CHUNK], coarse: bool, slot: u32) -> u32 {
        if self.svo_enabled {
            return self.svo.build_region(self.svo.region_node(coords), words, coarse, slot);
        }
        let base = slot as usize * TABLE_WORDS;
        if self.tables[base..base + BRICKS_PER_CHUNK] != words[..] {
            self.tables[base..base + BRICKS_PER_CHUNK].copy_from_slice(words);
            self.table_writes.push(base..base + BRICKS_PER_CHUNK);
        }
        svo::PTR_FLAG | (if coarse { COARSE_FLAG } else { 0 }) | slot
    }

    fn table_slot(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, index: usize) -> Option<u32> {
        if let Some(&slot) = self.chunk_slot.get(&index) { return Some(slot); }
        if self.table_alloc.next == self.table_alloc.capacity && self.table_alloc.free.is_empty() { self.grow_tables(device, queue); }
        let slot = self.table_alloc.alloc()?;
        self.chunk_slot.insert(index, slot);
        let bin = self.lod_bin(index);
        self.lod_slot_bins.entry(bin).or_default().insert(index);
        self.lod_slots_added.push(index);
        // A reused slot may still name the page of its previous region.
        self.set_lod_header(slot, NO_LOD_PAGE);
        Some(slot)
    }

    fn update_chunk(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &VoxelWorld, index: usize, mask: u64) {
        self.reserve_nodes(device, queue);
        let lod_mask=self.lod_pending.remove(&index).unwrap_or(mask);
        if mask != 0 { self.changed_regions.push(index); self.stats.chunks += 1; }
        let hidden = self.hidden.get(&index).cloned().unwrap_or_default();
        let source = world.chunk(index);
        if !matches!(source, Chunk::Bricked(_)) { self.residency.far.remove(&index); }
        let far = self.residency.far.contains(&index);
        // A solid uniform region can only hide a cell as explicit chunks.
        let expanded;
        let proxy;
        let chunk = match source {
            // Far tier: the GPU sees the coarse silhouette; the pyramid still reads `source`.
            Chunk::Bricked(_) if far => {
                proxy = Chunk::Coarse(source.coarse_proxy());
                &proxy
            }
            Chunk::Uniform(m) if !hidden.is_empty() && *m != AIR => {
                expanded = Chunk::Bricked(std::sync::Arc::new(std::array::from_fn(|_| Brick::Uniform(*m))));
                &expanded
            }
            chunk => chunk,
        };
        if self.rt_track && mask != 0 {
            self.rt_changes.push((index, crate::rt::region_prims_with(chunk, &hidden, self.rt_coarse)));
        }
        let coords = self.region_coords(index);
        let previous = self.region_entry(index);
        // A root is spatial; only immutable material nodes are shared. Hidden flight
        // destinations are part of the same exact mirror as in Grid/SVO.
        let dag_root = if let Some(dag) = &mut self.dag {
            match chunk {
                Chunk::Uniform(_) | Chunk::Bricked(_) => {
                    let read_mask = if dag.packed_root(index as u32).is_some() { mask } else { u64::MAX };
                    let mut masked;
                    let exact = if hidden.is_empty() || read_mask == 0 { chunk } else {
                        // The DAG only reads selected chunks. Do not clone every dense
                        // chunk just to hide a single moving voxel; clean subtrees retain
                        // their previous (already masked) references.
                        masked = match chunk {
                            Chunk::Bricked(bricks) => Chunk::Bricked(std::sync::Arc::new(std::array::from_fn(|b| {
                                if read_mask & (1u64 << b) != 0 { bricks[b].clone() } else { Brick::Uniform(AIR) }
                            }))),
                            Chunk::Uniform(m) => Chunk::Uniform(*m),
                            _ => unreachable!(),
                        };
                        for &(b, v) in &hidden {
                            if read_mask & (1u64 << b) == 0 { continue; }
                            let p = IVec3::new((b % 4) as i32, (b / 4 % 4) as i32, (b / 16) as i32) * 8
                                + IVec3::new((v % 8) as i32, (v / 8 % 8) as i32, (v / 64) as i32);
                            masked.set(p.x, p.y, p.z, AIR);
                        }
                        &masked
                    };
                    dag.update_region(index as u32, exact, mask).expect("exact DAG region");
                    dag.packed_root(index as u32)
                }
                _ => { dag.remove_region(index as u32); None }
            }
        } else { None };
        if let Some(dag) = &self.dag {
            let bytes = (dag.stats().allocated_slots.max(1) as u64 * 32).next_multiple_of(32 * 1024);
            // NOTE: unreachable while `enforce_budget` keeps live nodes under a share of the
            // limit: freed slots are reused first, so the high-water mark follows the live count.
            assert!(bytes <= self.max_buffer_bytes, "HashDAG exceeds GPU node limit");
            if bytes > self.brick_buf.size() {
                self.brick_buf = grow_buffer(device, queue, &self.brick_buf, bytes, "HashDAG nodes");
                self.generation += 1;
            }
        }
        let entry = match chunk {
            Chunk::Uniform(m) => { self.release_chunk(index); UNIFORM_FLAG | *m as u32 }
            Chunk::Procedural => { self.release_chunk(index); PROCEDURAL_FLAG }
            Chunk::Coarse(_) if mask == 0 => previous,
            Chunk::Coarse(data) => {
                self.release_chunk(index);
                match self.table_slot(device, queue, index) {
                    None => region_fallback(data),
                    Some(slot) => {
                        let words = std::array::from_fn(|b| UNIFORM_FLAG | data[b] as u32);
                        self.chunk_words[slot as usize] = words;
                        self.build_region(coords, &words, true, slot)
                    }
                }
            }
            Chunk::Bricked(bricks) if self.dag.is_some() => {
                let root = dag_root.expect("resident DAG root");
                if root & UNIFORM_FLAG != 0 {
                    self.release_chunk(index);
                    root
                } else {
                    let new = !self.chunk_slot.contains_key(&index) || previous & COARSE_FLAG != 0;
                    if previous & COARSE_FLAG != 0 { self.release_chunk(index); }
                    let Some(slot) = self.table_slot(device, queue, index) else {
                        self.residency.far.insert(index);
                        return self.update_chunk(device, queue, world, index, u64::MAX);
                    };
                    let mask = if new { u64::MAX } else { mask };
                    for b in 0..64 {
                        if mask & (1u64 << b) == 0 { continue; }
                        let cells: Vec<_> = hidden.iter().filter(|&&(hb, _)| hb as usize == b).map(|&(_, v)| v).collect();
                        let summary = match masked_brick_entry(&bricks[b], &cells) {
                            Ok(word) => {
                                if word & 255 == 0 { [0; 4] } else { [u32::MAX, u32::MAX, 255 | ((word & 255) << 8) | (1 << 16), 512] }
                            }
                            Err(data) => brick_lod(&data),
                        };
                        self.dag_lod[slot as usize * 64 + b] = summary;
                        self.dag_lod_writes.push(slot as usize * 64 + b..slot as usize * 64 + b + 1);
                    }
                    let mut words = [UNIFORM_FLAG; 64]; words[0] = root;
                    self.chunk_words[slot as usize] = words;
                    self.build_region(coords, &words, false, slot)
                }
            }
            Chunk::Bricked(bricks) => {
                // NOTE: a coarse proxy's chunk words are silhouette samples, not bricks.
                // A partial dirty mask after it would keep those samples for every clean chunk
                // and show 8³ holes (air samples) or blocks, so the whole region is rebuilt.
                if previous & COARSE_FLAG != 0 { self.release_chunk(index); }
                let was_new = !self.chunk_slot.contains_key(&index);
                let Some(slot) = self.table_slot(device, queue, index) else {
                    self.residency.far.insert(index);
                    return self.update_chunk(device, queue, world, index, u64::MAX);
                };
                let mut words = self.chunk_words[slot as usize];
                if was_new { words = [UNIFORM_FLAG; BRICKS_PER_CHUNK]; }
                let mut cells = Vec::new();
                let mut overflow = false;
                for (b, brick) in bricks.iter().enumerate() {
                    if !was_new && mask & (1u64 << b) == 0 { continue; }
                    cells.clear();
                    cells.extend(hidden.iter().filter(|&&(hb, _)| hb as usize == b).map(|&(_, v)| v));
                    let old = words[b];
                    words[b] = match masked_brick_entry(brick, &cells) {
                        Ok(uniform) => { if old & UNIFORM_FLAG == 0 { self.brick_alloc.release(old); } uniform }
                        Err(data) => {
                            let target = if old & UNIFORM_FLAG == 0 { Some(old) } else { self.alloc_brick(device, queue) };
                            let Some(t) = target else { overflow = true; break; };
                            self.brick_writes.push(BrickUpload { slot: t, data: *data });
                            self.stats.bricks += 1;
                            t
                        }
                    };
                }
                self.chunk_words[slot as usize] = words;
                if overflow {
                    // Hard buffer limit: the stored words own every allocated chunk, so the far
                    // tier releases them; the world keeps the exact voxels.
                    self.residency.far.insert(index);
                    return self.update_chunk(device, queue, world, index, u64::MAX);
                }
                let word = self.build_region(coords, &words, false, slot);
                // Equal uniform chunks collapse the region into a leaf with no dense bricks left.
                if word & svo::PTR_FLAG == 0 { self.release_chunk(index); }
                word
            }
        };
        if entry & svo::PTR_FLAG != 0 {
            let slot = self.chunk_slot[&index];
            // Edited regions stay requested farther (shader `request_detail`).
            let edited = slot as usize * TABLE_WORDS + LOD_HEADER + 1;
            let flag = world.is_modified(index) as u32;
            if self.tables[edited] != flag {
                self.tables[edited] = flag;
                self.table_writes.push(edited..edited + 1);
            }
            let n = world.dims();
            let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n*n)) * 32;
            let pyramid = if far { source } else { chunk };
            // Each voxel is read up to seven times by the face-normal sums; a padded block read
            // once per update replaces per-sample region lookups and hidden-cell searches.
            let fresh = !self.lod_cache.contains_key(&index);
            let changed = match self.lod_precomputed.remove(&index) {
                Some(p) => {
                    self.lod_cache.insert(index, p.cache);
                    if p.full { (0..LOD_CELLS).collect() } else { p.changed }
                }
                None => {
                    let block = if lod_mask != 0 || fresh {
                        region_block(pyramid, origin, world, &self.hidden, &self.halo_cache, index, if fresh { u64::MAX } else { lod_mask })
                    } else { Vec::new() };
                    let sample = |local: IVec3| block[pad_index(local)];
                    update_lod(self.lod_cache.entry(index).or_default(),lod_mask,sample,world.materials())
                }
            };
            let cache=&self.lod_cache[&index];
            let base=slot as usize*TABLE_WORDS;
            // Level-1 chunks touched by the change; without a page they are built at grant time.
            let mut chunks = 0u64;
            for i in changed {
                if i < LOD_PAGE_CELLS {
                    chunks |= 1 << lod_l1::locate(i).0;
                } else {
                    let words=pack_lod(cache[i]);
                    let start = base + LOD_RECORDS + (i - LOD_PAGE_CELLS) * 4;
                    if self.tables[start..start + 4] != words {
                        self.tables[start..start + 4].copy_from_slice(&words);
                        self.table_writes.push(start..start + 4);
                    }
                }
            }
            if let Some(block) = self.region_page.get(&index).copied().filter(|_| chunks != 0) {
                let mut stored = self.reserve_lod_slots(device, queue, chunks.count_ones());
                if stored {
                    let cache = &self.lod_cache[&index];
                    let colors = &*self.lod_colors;
                    let mut left = chunks;
                    while left != 0 && stored {
                        let chunk = left.trailing_zeros() as usize;
                        left &= left - 1;
                        stored = self.lod_pool.update_chunk(block, chunk, &|i| pack_lod(cache[i]), &|m| colors[m as usize & 255]).is_ok();
                    }
                }
                // Out of pool space: drop level 1; the shader traverses the exact children.
                if !stored { self.release_page(index); }
            }
        }

        if mask != 0 && self.rt_candidates.is_some() {
            self.rt_candidate_dirty.insert(index);
        }
        if previous != entry {
            let (was, is) = (Self::entry_has_geometry(previous), Self::entry_has_geometry(entry));
            if was || is {
                let shell = self.shell_of(index, world.center());
                if self.explicit_shells.len() <= shell { self.explicit_shells.resize(shell + 1, 0); }
                if was { self.explicit_shells[shell] -= 1; }
                if is { self.explicit_shells[shell] += 1; }
            }
            if self.svo_enabled {
                self.svo.set_region(coords, entry);
            } else {
                let address = self.grid_address(device, queue, index);
                self.grid[address] = entry;
                self.grid_writes.push(address..address + 1);
                if entry == PROCEDURAL_FLAG {
                    let roots = (self.dims.div_ceil(8) as usize).pow(3);
                    let page = roots + (address - roots) / 512 * 512;
                    if self.grid[page..page + 512].iter().all(|&v| v == PROCEDURAL_FLAG) {
                        let r = self.dims.div_ceil(8) as usize;
                        let c = coords.as_uvec3();
                        let root = (c.x / 8) as usize + (c.y / 8) as usize * r + (c.z / 8) as usize * r * r;
                        self.grid[root] = PROCEDURAL_FLAG;
                        self.grid_writes.push(root..root + 1);
                        self.free_pages.push(page);
                    }
                }
            }
        }
    }

    fn release_chunk(&mut self, index: usize) {
        self.release_page(index);
        self.lod_cache.remove(&index);
        // A new slot starts empty: a precomputed pyramid must then write every cell.
        if let Some(p) = self.lod_precomputed.get_mut(&index) { p.full = true; }
        let Some(slot) = self.chunk_slot.remove(&index) else { return };
        let bin = self.lod_bin(index);
        if let std::collections::btree_map::Entry::Occupied(mut entry) = self.lod_slot_bins.entry(bin) {
            entry.get_mut().remove(&index);
            if entry.get().is_empty() { entry.remove(); }
        }
        if let Some(view) = self.lod_view {
            self.lod_grants.remove(&(self.lod_footprint(index, view).to_bits(), index));
        }
        if self.dag.is_none() {
            for &e in &self.chunk_words[slot as usize] {
                if e & UNIFORM_FLAG == 0 { self.brick_alloc.release(e); }
            }
        }
        self.chunk_words[slot as usize] = [UNIFORM_FLAG; BRICKS_PER_CHUNK];
        self.table_alloc.release(slot);
    }

    fn alloc_brick(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<u32> {
        if let Some(b) = self.brick_alloc.alloc() { return Some(b); }
        let old = self.brick_alloc.capacity as u64;
        let new = ((old * 3 / 2 + 4096) * BRICK_STRIDE).min(self.max_buffer_bytes) / BRICK_STRIDE;
        if new <= old { return None; }
        self.flush_uploads(queue);
        self.brick_buf = grow_buffer(device, queue, &self.brick_buf, new * BRICK_STRIDE, "voxel chunks");
        self.brick_lod_buf = grow_buffer(device, queue, &self.brick_lod_buf, new * LOD_STRIDE, "chunk lod");
        self.brick_alloc.capacity = new as u32;
        self.generation += 1;
        self.brick_alloc.alloc()
    }

    fn grow_tables(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let old = self.table_alloc.capacity as u64;
        let new = ((old * 3 / 2 + 256) * TABLE_STRIDE).min(self.max_buffer_bytes) / TABLE_STRIDE;
        if new <= old { return; }
        self.flush_uploads(queue);
        self.table_buf = grow_buffer(device, queue, &self.table_buf, new * TABLE_STRIDE, "region tables");
        self.tables.resize(new as usize * TABLE_WORDS, 0);
        if self.dag.is_some() {
            self.brick_lod_buf = grow_buffer(device, queue, &self.brick_lod_buf, new * 64 * 16, "HashDAG chunk summaries");
            self.dag_lod.resize(new as usize * 64, [0; 4]);
        }
        self.chunk_words.resize(new as usize, [UNIFORM_FLAG; BRICKS_PER_CHUNK]);
        self.table_alloc.capacity = new as u32;
        self.generation += 1;
    }
}
const PAD: usize = CHUNK_SIZE as usize + 2;

/// Expand a dirty 4x4x4 chunk mask by one face step. Keep each region's bits together
/// so even a full replacement only visits each neighbour's residency and work queues once.
fn lod_neighbour_masks(mask: u64) -> [(IVec3, u64); 7] {
    // Chunk bit index is x + 4*y + 16*z. Border bits wrap onto the opposite
    // face of the adjacent region, never onto the next row of this region.
    const X: u64 = 0x1111_1111_1111_1111;
    const Y: u64 = 0x000f_000f_000f_000f;
    const Z: u64 = 0x0000_0000_0000_ffff;
    let local = mask
        | ((mask & !X) >> 1) | ((mask & !(X << 3)) << 1)
        | ((mask & !Y) >> 4) | ((mask & !(Y << 12)) << 4)
        | ((mask & !Z) >> 16) | ((mask & !(Z << 48)) << 16);
    [
        (IVec3::ZERO, local),
        (IVec3::X, (mask >> 3) & X),
        (IVec3::Y, (mask >> 12) & Y),
        (IVec3::Z, (mask >> 48) & Z),
        (IVec3::NEG_X, (mask & X) << 3),
        (IVec3::NEG_Y, (mask & Y) << 12),
        (IVec3::NEG_Z, (mask & Z) << 48),
    ]
}

/// Whether a face neighbour of region `index` is in `regions`.
fn face_neighbour_of(world: &VoxelWorld, index: usize, regions: &HashSet<usize>) -> bool {
    if regions.is_empty() { return false; }
    let n = world.dims();
    let c = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n * n));
    [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z].iter()
        .filter_map(|&d| world.chunk_index(c + d))
        .any(|i| regions.contains(&i))
}

/// Index of region-local `l` (each axis in -1..=32) in a [`region_block`].
#[inline]
fn pad_index(l: IVec3) -> usize {
    (l.x + 1) as usize + (l.y + 1) as usize * PAD + (l.z + 1) as usize * PAD * PAD
}

/// Region-local voxel of a (chunk, voxel) pair of [`HiddenCells`].
fn hidden_local(b: u8, v: u16) -> IVec3 {
    let (b, v) = (b as i32, v as i32);
    IVec3::new(b % 4, b / 4 % 4, b / 16) * 8 + IVec3::new(v % 8, v / 8 % 8, v / 64)
}

/// Materials of region `index` with a one-voxel face halo (34³), hidden cells as air on both
/// sides of the border. `interior` supplies the region itself: exact chunks, or the exact source
/// of a far-tier region. Only what [`update_lod`] reads for the 8³ chunks in `mask` is filled:
/// those chunks, their face neighbours and the halo faces they touch; the rest stays air.
fn region_block(interior: &Chunk, origin: IVec3, world: &VoxelWorld, hidden: &HiddenCells, halo: &HaloCache, index: usize, mask: u64) -> Vec<MaterialId> {
    let mut block = region_halo(origin, world, hidden, halo, mask, None);
    fill_interior(&mut block, interior, mask, |l| world.get(origin + l));
    hide_own(&mut block, hidden.get(&index).map_or(&[][..], Vec::as_slice));
    block
}

/// Region-local cells of `hidden` (the region's own hidden cells) set to air. Interior only.
fn hide_own(block: &mut [MaterialId], hidden: &[(u8, u16)]) {
    for &(b, v) in hidden {
        block[pad_index(hidden_local(b, v))] = AIR;
    }
}

/// Interior part of [`region_block`]: chunks in `mask` and their face neighbours. `procedural`
/// reads a region-local voxel and is called only for a procedural interior.
fn fill_interior(block: &mut [MaterialId], interior: &Chunk, mask: u64, procedural: impl Fn(IVec3) -> MaterialId) {
    let brick = |b: i32| IVec3::new(b % 4, b / 4 % 4, b / 16);
    let mut needed = mask;
    for b in 0..64 {
        if mask & (1u64 << b) == 0 { continue; }
        for d in [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z] {
            let q = brick(b) + d;
            if q.cmpge(IVec3::ZERO).all() && q.cmplt(IVec3::splat(4)).all() { needed |= 1u64 << (q.x + q.y * 4 + q.z * 16); }
        }
    }
    for b in 0..64 {
        if needed & (1u64 << b) == 0 { continue; }
        let o = brick(b) * 8;
        // Uniform chunks fill whole rows; air is already there. Caves are mostly such chunks.
        let uniform = match interior {
            Chunk::Bricked(bs) => match &bs[brick_index(o.x, o.y, o.z)] { Brick::Uniform(m) => Some(*m), Brick::Dense(_) => None },
            Chunk::Coarse(cs) => Some(cs[brick_index(o.x, o.y, o.z)]),
            Chunk::Uniform(m) => Some(*m),
            Chunk::Procedural => None,
        };
        if let Some(m) = uniform {
            if m != AIR {
                for z in o.z..o.z + 8 { for y in o.y..o.y + 8 {
                    let start = pad_index(IVec3::new(o.x, y, z));
                    block[start..start + 8].fill(m);
                } }
            }
            continue;
        }
        for z in o.z..o.z + 8 { for y in o.y..o.y + 8 { for x in o.x..o.x + 8 {
            let m = match interior {
                Chunk::Bricked(b) => match &b[brick_index(x, y, z)] {
                    Brick::Uniform(m) => *m,
                    Brick::Dense(d) => d[voxel_index(x, y, z)],
                },
                Chunk::Coarse(b) => b[brick_index(x, y, z)],
                Chunk::Uniform(m) => *m,
                Chunk::Procedural => procedural(IVec3::new(x, y, z)),
            };
            block[pad_index(IVec3::new(x, y, z))] = m;
        } } }
    }
}

/// World-dependent part of [`region_block`]: a block of air with the halo faces touched by
/// `mask` filled and the neighbours' hidden cells cleared. Interior cells stay air.
/// With `defer`, uncached generator tiles are listed there instead of evaluated (see
/// [`HaloDeferred::fill`]); the block then holds air at those tiles.
fn region_halo(origin: IVec3, world: &VoxelWorld, hidden: &HiddenCells, halo: &HaloCache, mask: u64, mut defer: Option<&mut HaloDeferred>) -> Vec<MaterialId> {
    let mut block = vec![AIR; PAD * PAD * PAD];
    let region = origin / CHUNK_SIZE;
    for axis in 0..3 {
        for side in [-1, CHUNK_SIZE] {
            let mut offset = IVec3::ZERO;
            offset[axis] = if side < 0 { -1 } else { 1 };
            fill_halo_face(&mut block, world, halo, origin, axis, side, mask, defer.as_deref_mut().map(|d| &mut d.tiles));
            let Some(neighbor) = world.chunk_index(region + offset) else { continue };
            for &(b, v) in hidden.get(&neighbor).map_or(&[][..], Vec::as_slice) {
                let l = hidden_local(b, v) + offset * CHUNK_SIZE;
                if l.cmpge(IVec3::NEG_ONE).all() && l.cmple(IVec3::splat(CHUNK_SIZE)).all() {
                    block[pad_index(l)] = AIR;
                    if let Some(d) = defer.as_deref_mut() { d.cleared.push(pad_index(l)); }
                }
            }
        }
    }
    block
}

/// Halo tile of pristine generated terrain left for a worker: block-local corner and axis.
struct HaloTile {
    local: IVec3,
    axis: u8,
}

/// Halo work [`region_halo`] leaves to a worker thread: generator tiles, and the neighbours'
/// hidden cells to clear again after them (pad indices).
#[derive(Default)]
struct HaloDeferred {
    tiles: Vec<HaloTile>,
    cleared: Vec<usize>,
}

impl HaloDeferred {
    /// Evaluates the deferred tiles of the region at `origin` into `block` through `cache`.
    /// Pristine generated voxels read exactly `generator.voxel` (`VoxelWorld::get`), so no world is needed.
    fn fill(&self, block: &mut [MaterialId], origin: IVec3, generator: &vi_world::Generator, cache: &HaloCache) {
        for tile in &self.tiles {
            let axis = tile.axis as usize;
            let t = halo_tile(cache, (origin + tile.local, tile.axis), |l| generator.voxel(origin + l), tile.local, axis);
            for v in 0..8 { for u in 0..8 {
                let mut l = tile.local;
                l[(axis + 1) % 3] += u;
                l[(axis + 2) % 3] += v;
                block[pad_index(l)] = t[(u + v * 8) as usize];
            } }
        }
        for &i in &self.cleared { block[i] = AIR; }
    }
}

/// Cached 8×8 halo tile `key`, evaluated by `voxel` (block-local position) on a miss.
fn halo_tile(cache: &HaloCache, key: (IVec3, u8), voxel: impl Fn(IVec3) -> MaterialId, base: IVec3, axis: usize) -> Box<[MaterialId; 64]> {
    if let Some(hit) = cache.0.lock().unwrap().get(&key).cloned() { return hit; }
    let mut t = Box::new([AIR; 64]);
    for v in 0..8 { for u in 0..8 {
        let mut l = base;
        l[(axis + 1) % 3] += u;
        l[(axis + 2) % 3] += v;
        t[(u + v * 8) as usize] = voxel(l);
    } }
    cache.0.lock().unwrap().insert(key, t.clone());
    t
}

/// Halo tiles (8×8, one layer) of pristine generated terrain, keyed by world-voxel tile corner and
/// axis. Generator voxels are deterministic and the same neighbour face is requested by several
/// regions and repeated rebuilds, so each tile is evaluated once. Only never-edited, archive-free
/// procedural/coarse chunks are cached (see `VoxelWorld::is_pristine_generated`).
#[derive(Default)]
pub(crate) struct HaloCache(std::sync::Mutex<std::collections::HashMap<(IVec3, u8), Box<[MaterialId; 64]>>>);

/// Fills the halo face (`axis`, `side` = -1 or 32) of `block`, only for 8³ tiles whose inside
/// chunk is in `mask`. One `brick_view` lookup per tile: uniform tiles are flooded, dense ones
/// read directly; unclassified generated tiles come from `cache`, anything else (archives) is
/// read per voxel through `world.get`.
#[allow(clippy::too_many_arguments)]
fn fill_halo_face(block: &mut [MaterialId], world: &VoxelWorld, cache: &HaloCache, origin: IVec3, axis: usize, side: i32, mask: u64, mut defer: Option<&mut Vec<HaloTile>>) {
    for tv in 0..4 { for tu in 0..4 {
        let mut tile = IVec3::ZERO;
        tile[axis] = if side < 0 { 0 } else { 3 };
        tile[(axis + 1) % 3] = tu;
        tile[(axis + 2) % 3] = tv;
        if mask & (1u64 << (tile.x + tile.y * 4 + tile.z * 16)) == 0 { continue; }
        let mut base = IVec3::ZERO;
        base[axis] = side;
        base[(axis + 1) % 3] = tu * 8;
        base[(axis + 2) % 3] = tv * 8;
        let view = world.brick_view(origin + base);
        if let BrickView::Uniform(AIR) = view { continue; } // block starts as air
        let cached = if matches!(view, BrickView::Unknown) && world.is_pristine_generated(origin + base) {
            let key = (origin + base, axis as u8);
            if let Some(d) = defer.as_deref_mut() {
                if !cache.0.lock().unwrap().contains_key(&key) {
                    d.push(HaloTile { local: base, axis: axis as u8 });
                    continue;
                }
            }
            Some(halo_tile(cache, key, |l| world.get(origin + l), base, axis))
        } else { None };
        for v in 0..8 { for u in 0..8 {
            let mut l = base;
            l[(axis + 1) % 3] += u;
            l[(axis + 2) % 3] += v;
            let p = origin + l;
            block[pad_index(l)] = match (&view, &cached) {
                (_, Some(t)) => t[(u + v * 8) as usize],
                (BrickView::Uniform(m), _) => *m,
                (BrickView::Dense(d), _) => d[voxel_index(p.x, p.y, p.z)],
                _ => world.get(p),
            };
        } }
    } }
}

/// Last-resort entry without a table slot: one coarse 32³ cell. It is solid only when every
/// chunk sample is solid; any air makes it air, so a cave or the sky above a surface never
/// turns into a rock cube. COARSE keeps requesting detail, so the entry is never final.
fn region_fallback(samples: &[MaterialId; BRICKS_PER_CHUNK]) -> u32 {
    let mut counts = [0u8; 256];
    for &m in samples.iter() { counts[m as usize] += 1; }
    let solid = BRICKS_PER_CHUNK - counts[AIR as usize] as usize;
    counts[AIR as usize] = 0;
    let dominant = (0..256).max_by_key(|&m| counts[m]).unwrap_or(0) as u32;
    UNIFORM_FLAG | COARSE_FLAG | if solid == BRICKS_PER_CHUNK { dominant } else { AIR as u32 }
}

fn create_init(device: &wgpu::Device, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (data.len() as u64).max(16).next_multiple_of(4),
        usage,
        mapped_at_creation: true,
    });
    buffer.slice(..).get_mapped_range_mut().unwrap().slice(..data.len()).copy_from_slice(data);
    buffer.unmap();
    buffer
}

/// Reallocates a buffer and copies the old contents.
///
/// The copy is submitted immediately: `queue.write_buffer` calls made afterwards target the new
/// buffer and run at the start of the next submit, so they must not be overwritten by a copy
/// recorded later in the same frame.
/// Syncs between scans that count resident regions by tier.
const RESIDENT_COUNT_PERIOD: u64 = 16;

thread_local! {
    /// Accumulated GPU buffer growth on this thread: milliseconds and count. `GpuWorld::sync`
    /// reads the difference across one call.
    static GROW: std::cell::Cell<(f32, u32)> = const { std::cell::Cell::new((0.0, 0)) };
}

fn grow_buffer(device: &wgpu::Device, queue: &wgpu::Queue, old: &wgpu::Buffer, size: u64, label: &str) -> wgpu::Buffer {
    let t0 = std::time::Instant::now();
    let new = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: old.usage(), mapped_at_creation: false });
    let t1 = t0.elapsed();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("grow") });
    encoder.copy_buffer_to_buffer(old, 0, &new, 0, old.size());
    queue.submit([encoder.finish()]);
    GROW.with(|g| { let (ms, n) = g.get(); g.set((ms + t0.elapsed().as_secs_f32() * 1000.0, n + 1)); });
    log::info!("grew {label} buffer to {} MiB (create {:.1} ms, total {:.1} ms)", size / (1024 * 1024), t1.as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3);
    new
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lod_neighbour_masks_match_chunk_face_walk() {
        let steps = [IVec3::ZERO, IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z];
        for mask in (0..64).map(|b| 1u64 << b).chain([0, u64::MAX, 0x1020_8001_0300_f0aa]) {
            let mut expected = HashMap::<IVec3, u64>::new();
            for b in 0..64 {
                if mask & (1u64 << b) == 0 { continue; }
                let chunk = IVec3::new(b % 4, b / 4 % 4, b / 16);
                for step in steps {
                    // Start in the centre region to keep the reference coordinates positive.
                    let p = IVec3::splat(4) + chunk + step;
                    let local = p & IVec3::splat(3);
                    *expected.entry(p / 4 - IVec3::ONE).or_default() |= 1u64 << (local.x + 4 * local.y + 16 * local.z);
                }
            }
            let actual: HashMap<_, _> = lod_neighbour_masks(mask).into_iter().filter(|&(_, m)| m != 0).collect();
            assert_eq!(actual, expected, "dirty mask {mask:#018x}");
        }
    }

    #[test]
    fn stream_budget_defaults_without_warmup_and_never_drops_below_it() {
        assert_eq!(effective_stream_budget_ms(6.0, 0.0), 6.0, "gameplay keeps the adaptive budget");
        assert_eq!(effective_stream_budget_ms(12.0, 5.0), 12.0, "a floor never lowers it");
        assert_eq!(effective_stream_budget_ms(6.0, 60.0), 60.0);
    }

    #[test]
    fn region_block_matches_world_reads_with_hidden_cells_on_both_sides() {
        let mut world = vi_world::test_util::small_world(64);
        let center = world.center().as_ivec3();
        let origin = (center + IVec3::Y * (world.radius() as i32 - 8)) & IVec3::splat(-32);
        let index = world.chunk_index(origin / 32).unwrap();
        world.prepare_region(origin.as_vec3() - Vec3::splat(2.0), origin.as_vec3() + Vec3::splat(34.0));
        let rock = world.materials().require("anorthosite").unwrap();
        for i in 0..64 { world.set(origin + IVec3::new(i % 32, 3 + i % 5, i / 2 % 32), rock); }
        // Hidden cells inside the region and just across its +X and -Y faces.
        let cells = [origin + IVec3::new(5, 4, 6), origin + IVec3::new(32, 7, 9), origin + IVec3::new(3, -1, 30)];
        let hidden = group_hidden(world.dims() as u32, cells);
        let hidden_at = |p: IVec3| cells.contains(&p);
        let halo = HaloCache::default();
        let chunk = world.chunk(index).clone();
        for mask in [u64::MAX, 1u64 << 3 | 1u64 << 60, 1u64 << 0] {
            let block = region_block(&chunk, origin, &world, &hidden, &halo, index, mask);
            for b in 0..64i32 {
                if mask & (1u64 << b) == 0 { continue; }
                let o = IVec3::new(b % 4, b / 4 % 4, b / 16) * 8;
                for z in -1..9 { for y in -1..9 { for x in -1..9 {
                    let l = o + IVec3::new(x, y, z);
                    // update_lod reads face neighbours only: skip edges and corners of the shell.
                    let outside = (IVec3::new(x, y, z).cmplt(IVec3::ZERO) | IVec3::new(x, y, z).cmpgt(IVec3::splat(7))).bitmask().count_ones();
                    if outside > 1 || l.cmplt(IVec3::NEG_ONE).any() || l.cmpgt(IVec3::splat(32)).any() { continue; }
                    let p = origin + l;
                    let expected = if hidden_at(p) { AIR } else { world.get(p) };
                    assert_eq!(block[pad_index(l)], expected, "mask {mask:#x}, local {l}");
                } } }
            }
        }
    }

    /// Reference: the original per-voxel `world.get` halo.
    fn region_block_reference(interior: &Chunk, origin: IVec3, world: &VoxelWorld, hidden: &HiddenCells, index: usize, mask: u64) -> Vec<MaterialId> {
        let mut block = region_block(interior, origin, world, &HiddenCells::new(), &HaloCache::default(), index, mask);
        let region = origin / CHUNK_SIZE;
        for axis in 0..3 {
            for side in [-1, CHUNK_SIZE] {
                for v in 0..CHUNK_SIZE { for u in 0..CHUNK_SIZE {
                    let mut l = IVec3::ZERO;
                    l[axis] = side;
                    l[(axis + 1) % 3] = u;
                    l[(axis + 2) % 3] = v;
                    let inside = l.clamp(IVec3::ZERO, IVec3::splat(CHUNK_SIZE - 1)) / 8;
                    if mask & (1u64 << (inside.x + inside.y * 4 + inside.z * 16)) == 0 { continue; }
                    block[pad_index(l)] = world.get(origin + l);
                } }
                let mut offset = IVec3::ZERO;
                offset[axis] = if side < 0 { -1 } else { 1 };
                let Some(neighbor) = world.chunk_index(region + offset) else { continue };
                for &(b, v) in hidden.get(&neighbor).map_or(&[][..], Vec::as_slice) {
                    let l = hidden_local(b, v) + offset * CHUNK_SIZE;
                    if l.cmpge(IVec3::NEG_ONE).all() && l.cmple(IVec3::splat(CHUNK_SIZE)).all() {
                        block[pad_index(l)] = AIR;
                    }
                }
            }
        }
        for &(b, v) in hidden.get(&index).map_or(&[][..], Vec::as_slice) {
            block[pad_index(hidden_local(b, v))] = AIR;
        }
        block
    }

    #[test]
    fn region_block_equals_reference_on_every_region_with_edits_and_holes() {
        let mut world = vi_world::test_util::small_world(64);
        let n = world.dims();
        let size = n * 32;
        // Materialise only part of the world so procedural/coarse/uniform/bricked neighbours mix.
        let c = world.center();
        world.prepare_region(c - Vec3::splat(40.0), c + Vec3::new(30.0, 50.0, 20.0));
        let rock = world.materials().require("anorthosite").unwrap();
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut cells = Vec::new();
        for _ in 0..4000 {
            let p = IVec3::new((rnd() % size as u64) as i32, (rnd() % size as u64) as i32, (rnd() % size as u64) as i32);
            // Random edits including holes (air); only materialised regions accept them.
            if rnd() % 2 == 0 && world.chunk(world.chunk_index(VoxelWorld::chunk_of(p)).unwrap()).get(0, 0, 0).is_some() { world.set(p, if rnd() % 3 == 0 { AIR } else { rock }); }
            if rnd() % 8 == 0 { cells.push(p); }
        }
        // Hidden cells hugging region borders.
        for _ in 0..600 {
            let r = IVec3::new((rnd() % n as u64) as i32, (rnd() % n as u64) as i32, (rnd() % n as u64) as i32);
            let l = IVec3::new((rnd() % 32) as i32, (rnd() % 32) as i32, (rnd() % 32) as i32);
            let mut l = l;
            let a = (rnd() % 3) as usize;
            l[a] = if rnd() % 2 == 0 { 0 } else { 31 };
            cells.push(r * 32 + l);
        }
        let cells: Vec<_> = cells.into_iter().filter(|p| world.in_bounds(*p)).collect();
        let hidden = group_hidden(n as u32, cells);
        let registry = world.materials();
        let halo = HaloCache::default();
        let mut checked = 0;
        for index in 0..(n * n * n) as usize {
            let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n * n)) * 32;
            let chunk = world.chunk(index).clone();
            for mask in [u64::MAX, 1 | 1 << 63, 0xF0F0_0F0F_1234_5678] {
                let a = region_block(&chunk, origin, &world, &hidden, &halo, index, mask);
                let b = region_block_reference(&chunk, origin, &world, &hidden, index, mask);
                assert!(a == b, "region {index} mask {mask:#x}");
                let (mut ca, mut cb) = (Vec::new(), Vec::new());
                let ra = update_lod(&mut ca, mask, |l| a[pad_index(l)], registry);
                let rb = update_lod(&mut cb, mask, |l| b[pad_index(l)], registry);
                assert_eq!(ra, rb);
                assert!(ca.iter().copied().flat_map(pack_lod).eq(cb.iter().copied().flat_map(pack_lod)));
                checked += 1;
            }
        }
        eprintln!("{checked} region blocks equal reference");
    }

    #[test]
    fn region_fallback_is_a_coarse_cell_that_keeps_requesting_detail() {
        let mut full = [4; BRICKS_PER_CHUNK];
        for (i, m) in full.iter_mut().enumerate() { if i % 3 == 0 { *m = 7; } }
        assert_eq!(region_fallback(&full), UNIFORM_FLAG | COARSE_FLAG | 4, "dominant material of a full region");
        full[31] = AIR;
        assert_eq!(region_fallback(&full), UNIFORM_FLAG | COARSE_FLAG | AIR as u32, "one air chunk: no rock cube over a cave");
        let mut half = [AIR; BRICKS_PER_CHUNK];
        half[..32].fill(4);
        assert_eq!(region_fallback(&half), UNIFORM_FLAG | COARSE_FLAG | AIR as u32, "half fill is air");
        assert_ne!(region_fallback(&half), PROCEDURAL_FLAG, "never the generator");
    }

    #[test]
    fn hidden_updates_ignore_order_duplicates_and_unchanged_cells() {
        let a=IVec3::new(1,1,1);
        let b=IVec3::new(9,1,1);
        let previous=group_hidden(2,[a,b]);
        assert!(hidden_changes(&previous,&group_hidden(2,[b,a,a])).is_empty());
        let removed=hidden_changes(&previous,&group_hidden(2,[a]));
        assert_eq!(removed,vec![(0,2)],"only the changed chunk is dirty");
        assert_eq!(hidden_changes(&group_hidden(2,[a]),&previous),vec![(0,2)]);
        let moved=hidden_changes(&previous,&group_hidden(2,[a,b+IVec3::X]));
        assert_eq!(moved,vec![(0,2)],"moving inside a chunk still refreshes it");
    }

    #[test]
    fn incremental_lod_matches_rebuild_and_skips_unchanged_work() {
        let registry=vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let material=registry.require("regolith").unwrap();
        let mut data=vec![AIR;34*34*34];
        for z in -1i32..33 { for y in -1i32..16 { for x in -1i32..33 {
            data[((x+1)+(y+1)*34+(z+1)*34*34) as usize]=material;
        } } }
        let mut cache=Vec::new();
        let sample=|p:IVec3| data[((p.x+1)+(p.y+1)*34+(p.z+1)*34*34) as usize];
        update_lod(&mut cache,u64::MAX,sample,&registry);
        let count=std::cell::Cell::new(0usize);
        let changed=update_lod(&mut cache,0,|p| { count.set(count.get()+1); sample(p) },&registry);
        assert!(changed.is_empty()); assert_eq!(count.get(),0);
        // Repeated edits cross chunk boundaries. Include their one-chunk face halo.
        let mask=(1u64<<0)|(1u64<<1)|(1u64<<4)|(1u64<<16)|(1u64<<5)|(1u64<<17);
        let start=std::time::Instant::now();
        for step in 0..16 {
            let x=7+step%2;
            let i=(x+1)+(7+1)*34+(7+1)*34*34;
            data[i]=if step%3==0 { AIR } else { material };
            let changed=update_lod(&mut cache,mask,|p| {
                count.set(count.get()+1);
                data[((p.x+1)+(p.y+1)*34+(p.z+1)*34*34) as usize]
            },&registry);
            assert!(changed.len()<4681/8);
            let expected=region_lod(&data,&registry);
            let actual:Vec<_>=cache.iter().copied().flat_map(pack_lod).collect();
            for (i,(a,b)) in actual.iter().zip(&expected).enumerate() { assert_eq!(a,b,"edit {step}, word {i}"); }
        }
        assert!(count.get()<16*32768,"bounded work for four touched chunks");
        eprintln!("16 incremental edits + full-reference comparisons: {:?}; incremental sample calls: {}",start.elapsed(),count.get());
    }

    #[test]
    fn single_chunk_lod_refresh_visits_only_its_ancestors() {
        let registry = vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let rock = registry.require("basalt").unwrap();
        let mut cache = Vec::new();
        update_lod(&mut cache, u64::MAX, |_| AIR, &registry);
        for b in 0..64 {
            let origin = IVec3::new(b % 4, b / 4 % 4, b / 16) * 8;
            let changed = update_lod(&mut cache, 1u64 << b, |p| {
                if p == origin + IVec3::splat(3) { rock } else { AIR }
            }, &registry);
            assert_eq!(changed.len(), 64 + 8 + 1 + 1 + 1);
            assert_eq!(cache[LOD_CELLS - 1].count, b as u32 + 1);
            assert_eq!(cache[LOD_CELLS - 1].area, (b as u32 + 1) * 6);
        }
    }

    #[test]
    fn region_pyramid_averages_all_colors_and_excludes_internal_faces() {
        let registry = vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let a = registry.require("regolith").unwrap();
        let b = registry.require("basalt").unwrap();
        let mut data = vec![AIR;34*34*34];
        for z in 0..32 { for y in 0..32 { for x in 0..32 {
            data[(x+1)+(y+1)*34+(z+1)*34*34] = if x<16 { a } else { b };
        } } }
        let lod = region_lod(&data,&registry);
        assert_eq!(lod.len(),4681*4);
        let root = &lod[lod.len()-4..];
        assert_eq!(root[0]&65535,32768);
        assert_eq!(root[3],6*32*32,"only outer faces count");
        assert_eq!(root[2],0,"closed cube has cancelling face normals");
        let expected = (Vec3::from_array(registry.get(a).color)+Vec3::from_array(registry.get(b).color))*0.5;
        for c in 0..3 {
            let actual = ((root[1]>>(c*8))&255) as f32/255.0;
            assert!((actual-expected[c]).abs()<=1.0/255.0);
        }
        // A half-space extending through the halo has only its upward-facing surface.
        for z in -1i32..33 { for y in -1i32..33 { for x in -1i32..33 {
            data[((x+1)+(y+1)*34+(z+1)*34*34) as usize] = if y<16 { a } else { AIR };
        } } }
        let lod = region_lod(&data,&registry);
        let root = &lod[lod.len()-4..];
        assert_eq!(root[0]&65535,16384);
        assert_eq!(root[3],1024);
        assert_eq!(root[2],511<<10);
    }

    /// Level-1 cell by brute force: no chunk shortcut, every sample read.
    fn level1_cell_reference(sample: &impl Fn(IVec3) -> MaterialId, registry: &vi_core::MaterialRegistry, i: usize) -> [u32; 4] {
        let origin = IVec3::new(i as i32 % 16, i as i32 / 16 % 16, i as i32 / 256) * 2;
        let mut cell = LodCell::default();
        for z in 0..2 { for y in 0..2 { for x in 0..2 {
            let p = origin + IVec3::new(x, y, z);
            let m = sample(p);
            if m == AIR || registry.get(m).invisible { continue; }
            cell.count += 1; cell.material = m as u32;
            cell.color += Vec3::from_array(registry.get(m).color);
            for d in [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z] {
                let n = sample(p + d);
                if n == AIR || registry.get(n).invisible { cell.normal += d.as_vec3(); cell.area += 1; }
            }
        } } }
        pack_lod(cell)
    }

    /// Traversal Tree colours of edges 1, 2 and 4 must differ, and dense bricks must report the
    /// aligned 2³/4³ block they hold (generated blocks are no tree nodes). Checked on the source,
    /// since the debug view needs a GPU.
    #[test]
    fn traversal_tree_view_tells_apart_1_2_and_4_blocks() {
        let src = include_str!("shaders/world.wgsl");
        let start = src.find("fn tree_color").expect("tree_color");
        let body = &src[start..start + src[start..].find("return colors").unwrap()];
        let colors: Vec<&str> = body.split("vec3f(").skip(1).take(6).map(|c| c.split(')').next().unwrap()).collect();
        assert_eq!(colors.len(), 6);
        for i in 0..6 { for j in i + 1..6 { assert_ne!(colors[i], colors[j], "levels {i} and {j} share a colour"); } }
        assert!(src.contains("dense_block_size(chunk.word, hit.cell)"), "dense bricks must resolve 2³/4³ blocks");
    }

    /// Generated terrain has 2×2×2 blocks as its finest detail: the 2³ level-1 cells must hold
    /// whole blocks (8 or 0 voxels), match the brute-force reference and sum exactly upward.
    #[test]
    fn two_cubed_blocks_fill_level1_cells_and_sum_up_the_pyramid() {
        let registry = vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let rock = registry.require("basalt").unwrap();
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut data = vec![AIR; 34 * 34 * 34];
        let mut blocks = 0u32;
        for bz in 0..16 { for by in 0..16 { for bx in 0..16 {
            if rnd() % 3 == 0 { continue; }
            blocks += 1;
            for k in 0..8 {
                let q = IVec3::new(bx, by, bz) * 2 + IVec3::new(k & 1, k >> 1 & 1, k >> 2 & 1);
                data[pad_index(q)] = rock;
            }
        } } }
        let sample = |p: IVec3| data[pad_index(p)];
        let mut cache = Vec::new();
        update_lod(&mut cache, u64::MAX, sample, &registry);
        for i in 0..4096 {
            assert!(cache[i].count == 0 || cache[i].count == 8, "cell {i} splits a 2³ block ({} voxels)", cache[i].count);
            assert_eq!(pack_lod(cache[i]), level1_cell_reference(&sample, &registry, i), "cell {i}");
        }
        assert_eq!(cache.iter().take(4096).filter(|c| c.count == 8).count() as u32, blocks);
        // Parent levels add the 8 voxels of every block exactly; the root holds them all.
        let root = cache[4680];
        assert_eq!(root.count, blocks * 8);
        let level2: u32 = cache[4096..4096 + 512].iter().map(|c| c.count).sum();
        assert_eq!(level2, blocks * 8);
    }

    #[test]
    fn uniform_neighbourhood_shortcut_equals_brute_force_level1() {
        let registry = vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let rock = registry.require("basalt").unwrap();
        let regolith = registry.require("regolith").unwrap();
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for trial in 0..6 {
            // Large bodies with a few random voxels and a cut, so uniform and surface chunks
            // appear next to each other.
            let mut data = vec![AIR; 34 * 34 * 34];
            for z in 0..34 { for y in 0..34 { for x in 0..34 {
                let solid = match trial % 3 { 0 => y < 17, 1 => x + z < 40, _ => true };
                data[x + y * 34 + z * 34 * 34] = if solid { if x < 17 { rock } else { regolith } } else { AIR };
            } } }
            for _ in 0..40 { let k = (rnd() % data.len() as u64) as usize; data[k] = if rnd() % 2 == 0 { AIR } else { rock }; }
            let sample = |p: IVec3| data[pad_index(p)];
            let mut cache = Vec::new();
            update_lod(&mut cache, u64::MAX, sample, &registry);
            for i in 0..4096 {
                assert_eq!(pack_lod(cache[i]), level1_cell_reference(&sample, &registry, i), "trial {trial} cell {i}");
            }
        }
    }

    /// Hybrid level 1 must return every cell the dense pyramid holds, after the first build and
    /// after incremental edits; also reports the real memory.
    #[test]
    fn hybrid_level1_equals_dense_pyramid_on_world_regions_and_edits() {
        let mut world = vi_world::test_util::small_world(64);
        let n = world.dims();
        let c = world.center();
        world.prepare_region(c - Vec3::splat(70.0), c + Vec3::new(70.0, 90.0, 60.0));
        let registry = world.materials().clone();
        let color_of = |m: u32| registry.get(m as MaterialId).color;
        let hidden = HiddenCells::default();
        let halo = HaloCache::default();
        let mut pool = lod_l1::Pool::new(1 << 15);
        let (mut regions, mut kept) = (0u64, 0u64);
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let rock = registry.require("anorthosite").unwrap();
        for index in 0..(n * n * n) as usize {
            let Chunk::Bricked(bricks) = world.chunk(index) else { continue };
            let bricks = bricks.clone();
            let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n * n)) * 32;
            let block = region_block(world.chunk(index), origin, &world, &hidden, &halo, index, u64::MAX);
            let mut cache = Vec::new();
            update_lod(&mut cache, u64::MAX, |l| block[pad_index(l)], &registry);
            let page = pool.grant(|i| pack_lod(cache[i]), color_of).expect("pool has room");
            for i in 0..4096 { assert_eq!(pool.cell(page, i, color_of), pack_lod(cache[i]), "region {index} cell {i}"); }
            regions += 1;

            // Edit voxels of a copy, update the cache incrementally, restore only touched chunks.
            let mut edited_bricks = bricks.clone();
            for _ in 0..3 {
                let local = IVec3::new((rnd() % 32) as i32, (rnd() % 32) as i32, (rnd() % 32) as i32);
                let b = (local / 8).dot(IVec3::new(1, 4, 16)) as usize;
                let v = local & 7;
                let mut brick = edited_bricks[b].clone();
                brick.set((v.x + v.y * 8 + v.z * 64) as usize, if rnd() % 2 == 0 { AIR } else { rock });
                std::sync::Arc::make_mut(&mut edited_bricks)[b] = brick;
                let edited = Chunk::Bricked(edited_bricks.clone());
                // Dirty mask: the chunk and its 26 neighbours (cell normals look across borders).
                let mut mask = 0u64;
                let cb = local / 8;
                for dz in -1..=1 { for dy in -1..=1 { for dx in -1..=1 {
                    let q = cb + IVec3::new(dx, dy, dz);
                    if q.cmplt(IVec3::ZERO).any() || q.cmpgt(IVec3::splat(3)).any() { continue; }
                    mask |= 1 << (q.x + q.y * 4 + q.z * 16);
                } } }
                let block = region_block(&edited, origin, &world, &hidden, &halo, index, u64::MAX);
                let changed = update_lod(&mut cache, mask, |l| block[pad_index(l)], &registry);
                let mut chunks = 0u64;
                for i in changed { if i < 4096 { chunks |= 1 << lod_l1::locate(i).0; } }
                let mut left = chunks;
                while left != 0 {
                    let chunk = left.trailing_zeros() as usize;
                    left &= left - 1;
                    pool.update_chunk(page, chunk, &|i| pack_lod(cache[i]), &color_of).expect("pool has room");
                }
                let mut fresh = Vec::new();
                update_lod(&mut fresh, u64::MAX, |l| block[pad_index(l)], &registry);
                for i in 0..4096 {
                    assert_eq!(pack_lod(cache[i]), pack_lod(fresh[i]), "incremental cache, region {index} cell {i}");
                    assert_eq!(pool.cell(page, i, color_of), pack_lod(fresh[i]), "region {index} cell {i} after edit");
                }
            }
            if regions % 2 == 0 { pool.release(page); } else { kept += 1; }
        }
        assert!(regions >= 4, "the test world holds explicit regions");
        eprintln!("level 1: {kept}/{regions} regions kept, {} KiB hybrid ({} dense chunks) vs {} KiB dense",
            pool.bytes_in_use() / 1024, pool.dense_chunks(), kept * 64);
    }

    #[test]
    fn upload_ranges_preserve_reused_page_updates_and_skip_gaps() {
        // A page clear overlaps its later cell writes; another table is independent.
        let ranges = vec![200..201, 100..612, 613..620, 612..613, 900..910, 110..111];
        assert_eq!(merged_ranges(ranges), vec![100..620, 900..910]);
        // Nearby edits join into one upload across unchanged mirror words.
        let near = vec![1000..1004, 1100..1104, 1300..1304];
        assert_eq!(merged_ranges(near), vec![1000..1304]);
    }

    #[test]
    #[ignore = "requires a native GPU; checks live lookup changes with edits and hidden voxels"]
    fn switching_svo_preserves_voxels_and_hidden_cells() {
        fn snapshot(mirror: &GpuWorld, world: &VoxelWorld) -> Vec<[u32; 64]> {
            world.resident_chunks().map(|(i, _)| {
                let e = mirror.region_entry(i);
                if e & svo::PTR_FLAG == 0 { return [e; 64]; }
                if mirror.svo_enabled {
                    std::array::from_fn(|b| mirror.svo.chunk_word(e & svo::NODE_MASK,
                        IVec3::new(b as i32 % 4, b as i32 / 4 % 4, b as i32 / 16)))
                } else {
                    let base = (e & svo::NODE_MASK) as usize * TABLE_WORDS;
                    mirror.tables[base..base + 64].try_into().unwrap()
                }
            }).collect()
        }
        let gpu = pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let p = world.center().as_ivec3() + IVec3::new(37, 5, -70);
        let material = world.materials().require("regolith").unwrap();
        world.set(p, material);
        let mut mirror = GpuWorld::new(&gpu.device, &gpu.queue, &world);
        assert!(!mirror.svo_enabled);
        mirror.set_hidden([p]);
        mirror.enable_rt_tracking(&world, false);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        let before = snapshot(&mirror, &world);
        let generation = mirror.generation;
        mirror.set_svo_enabled(&gpu.device, &gpu.queue, &world, true);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(mirror.generation > generation);
        assert!(mirror.rt_track && !mirror.rt_coarse);
        assert_eq!(mirror.hidden, group_hidden(mirror.dims, [p]));
        // Dense-slot numbers may change during a rebuild. This region is masked uniform air,
        // so validate its actual word rather than allocator identity across the whole world.
        let index = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        let coords = mirror.region_coords(index);
        let e = mirror.region_entry(index);
        let b = (p - coords * 32) / 8;
        let word = if e & svo::PTR_FLAG == 0 { e } else { mirror.svo.chunk_word(e & svo::NODE_MASK, b) };
        let flat_word = before[world.resident_chunks().position(|(i, _)| i == index).unwrap()][(b.x+b.y*4+b.z*16) as usize];
        assert_eq!(word, flat_word);
        world.set(p + IVec3::X, material);
        mirror.set_hidden([]);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        let before = snapshot(&mirror, &world);
        mirror.set_svo_enabled(&gpu.device, &gpu.queue, &world, false);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        let after = snapshot(&mirror, &world);
        for (a, b) in before.iter().zip(&after) {
            for (&a, &b) in a.iter().zip(b) {
                if a & (UNIFORM_FLAG | PROCEDURAL_FLAG) != 0 { assert_eq!(a, b); }
            }
        }
        assert!(mirror.hidden.is_empty());
        assert!(!mirror.svo_enabled);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    #[ignore = "requires a native GPU; validates sparse LOD uploads and RT invalidation"]
    fn unchanged_lod_refresh_uploads_nothing_and_does_not_rebuild_rt() {
        let gpu=pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(),None)).unwrap();
        let mut world=vi_world::test_util::small_world(64);
        let mut p=world.center().as_ivec3()+IVec3::new(37,5,-70);
        p.x=(p.x & !31)+31;
        let material=world.materials().require("regolith").unwrap();
        world.set(p,AIR);
        world.set(p+IVec3::X,material);
        world.set(p,material);
        let mut mirror=GpuWorld::new(&gpu.device,&gpu.queue,&world);
        mirror.enable_rt_tracking(&world, true);
        mirror.sync(&gpu.device,&gpu.queue,&mut world);
        mirror.take_rt_changes();
        let index=world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        mirror.stats.upload_bytes=0;
        mirror.update_chunk(&gpu.device,&gpu.queue,&world,index,0);
        mirror.flush_uploads(&gpu.queue);
        assert_eq!(mirror.stats.upload_bytes,0);
        assert!(mirror.take_rt_changes().is_empty());
        let neighbor=world.chunk_index(VoxelWorld::chunk_of(p+IVec3::X)).unwrap();
        let normal=mirror.lod_cache[&neighbor].last().unwrap().normal;
        world.set(p,AIR);
        mirror.sync(&gpu.device,&gpu.queue,&mut world);
        assert_ne!(normal,mirror.lod_cache[&neighbor].last().unwrap().normal,"adjacent region normal must refresh");
        let changes=mirror.take_rt_changes();
        assert!(changes.iter().all(|(i,_)| *i != neighbor),"normal-only change must not rebuild neighbor RT");
        assert!(mirror.stats.upload_bytes<20_000,"one edit uploaded {} bytes",mirror.stats.upload_bytes);
        eprintln!("one voxel edit: {} bytes uploaded",mirror.stats.upload_bytes);
    }

    /// Pyramid of region `index` built synchronously from the current world, packed.
    fn reference_pyramid(mirror: &GpuWorld, world: &VoxelWorld, index: usize) -> Vec<[u32; 4]> {
        let n = world.dims();
        let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n * n)) * 32;
        let block = region_block(world.chunk(index), origin, world, &mirror.hidden, &mirror.halo_cache, index, u64::MAX);
        let mut cache = Vec::new();
        update_lod(&mut cache, u64::MAX, |l| block[pad_index(l)], world.materials());
        cache.into_iter().map(pack_lod).collect()
    }

    #[test]
    #[ignore = "requires a native GPU device for the mirrored buffers"]
    fn streamed_pyramid_builds_async_and_edits_cancel_it() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let settle_all = |mirror: &mut GpuWorld, world: &mut VoxelWorld| {
            for _ in 0..2000 {
                mirror.sync(&gpu.device, &gpu.queue, world);
                if mirror.pyramid_jobs.is_empty() && mirror.pyramid_ready.is_empty() && mirror.pending.is_empty() && mirror.deferred_stream.is_empty() { return; }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("asynchronous pyramids never settled");
        };
        let mut mirror = GpuWorld::new(&gpu.device, &gpu.queue, &world);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        // Edited regions stay synchronous: stream in a pristine generated one.
        let n = world.dims();
        let index = (0..(n * n * n) as usize).find(|&i| {
            if !matches!(world.chunk(i), Chunk::Procedural) { return false; }
            world.materialize(i);
            matches!(world.chunk(i), Chunk::Bricked(_)) && !world.is_modified(i)
        }).expect("a procedural region with mixed voxels");
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        settle_all(&mut mirror, &mut world);
        let p = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n * n)) * 32 + IVec3::splat(16);
        let entry = mirror.region_entry(index);
        let slot = mirror.chunk_slot[&index] as usize;
        assert_eq!(mirror.tables[slot * TABLE_WORDS + LOD_HEADER + 1], 0,
            "a generated resident shell must retain unedited provenance");

        // Whole-region stream: queued on a worker, the GPU entry stays until the commit.
        world.mark_dirty(index, u64::MAX);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(mirror.pyramid_jobs.contains_key(&index), "a streamed region builds its pyramid on a worker");
        assert!(mirror.region_unsettled(&world, index));
        assert_eq!(mirror.region_entry(index), entry, "the previous level stays until the result");
        settle_all(&mut mirror, &mut world);
        let packed: Vec<_> = mirror.lod_cache[&index].iter().copied().map(pack_lod).collect();
        assert!(packed == reference_pyramid(&mirror, &world, index), "async pyramid differs from the synchronous one");

        // An edit during the job cancels it and is applied in the same sync.
        world.mark_dirty(index, u64::MAX);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        let material = world.materials().require("regolith").unwrap();
        world.set(p, if world.get(p) == AIR { material } else { AIR });
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(!mirror.pyramid_jobs.contains_key(&index), "an edit must not wait for a worker");
        let slot = mirror.chunk_slot[&index] as usize;
        assert_eq!(mirror.tables[slot * TABLE_WORDS + LOD_HEADER + 1], 1,
            "the shader must never project through the edited region");
        let packed: Vec<_> = mirror.lod_cache[&index].iter().copied().map(pack_lod).collect();
        assert!(packed == reference_pyramid(&mirror, &world, index), "edit not applied synchronously");
        settle_all(&mut mirror, &mut world);
        let packed: Vec<_> = mirror.lod_cache[&index].iter().copied().map(pack_lod).collect();
        assert!(packed == reference_pyramid(&mirror, &world, index));
    }

    #[test]
    #[ignore = "requires a native GPU device for the mirrored buffers"]
    fn partial_update_after_coarse_proxy_rebuilds_every_chunk_entry() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let p = world.center().as_ivec3() + glam::IVec3::Y * 40;
        let i = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        let mut gpu_world = GpuWorld::new_with_svo(&gpu.device, &gpu.queue, &world, true);
        world.apply_simulation_updates(vec![(i as u32, u64::MAX, Chunk::Coarse(Box::new([AIR; BRICKS_PER_CHUNK])), true)]);
        gpu_world.sync(&gpu.device, &gpu.queue, &mut world);
        world.materialize(i);
        world.drain_dirty();
        // Only one chunk is marked dirty, as a simulation edit relative to its own copy would be.
        gpu_world.update_chunk(&gpu.device, &gpu.queue, &world, i, 1);
        let coords = gpu_world.region_coords(i);
        let entry = gpu_world.svo.get(coords);
        assert_eq!(entry & (COARSE_FLAG | UNIFORM_FLAG | PROCEDURAL_FLAG), 0);
        let node = entry & svo::NODE_MASK;
        let Chunk::Bricked(bricks) = world.chunk(i) else { panic!("expected bricked storage") };
        for (b, brick) in bricks.iter().enumerate() {
            let word = gpu_world.svo.chunk_word(node, IVec3::new(b as i32 % 4, b as i32 / 4 % 4, b as i32 / 16));
            match brick_entry(brick) {
                Ok(uniform) => assert_eq!(word, uniform, "chunk {b}"),
                Err(_) => assert_eq!(word & UNIFORM_FLAG, 0, "chunk {b}"),
            }
        }
    }

    #[test]
    fn hidden_cells_group_by_region_chunk_and_voxel() {
        let world = vi_world::test_util::small_world(64);
        let dims = world.dims() as u32;
        let p = world.center().as_ivec3() + IVec3::new(37, 5, -70);
        let grouped = group_hidden(dims, [p, IVec3::splat(-1), IVec3::splat(dims as i32 * CHUNK_SIZE)]);
        let index = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        let l = p - VoxelWorld::chunk_of(p) * CHUNK_SIZE;
        assert_eq!(grouped.len(), 1, "cells outside the world are dropped");
        assert_eq!(grouped[&index], vec![(brick_index(l.x, l.y, l.z) as u8, voxel_index(l.x, l.y, l.z) as u16)]);
    }

    #[test]
    fn masked_chunks_hide_only_listed_voxels() {
        assert_eq!(masked_brick_entry(&Brick::Uniform(7), &[]), Ok(UNIFORM_FLAG | 7));
        let Err(data) = masked_brick_entry(&Brick::Uniform(7), &[0, 511]) else { panic!("expected dense data") };
        assert_eq!((data[0], data[1], data[510], data[511]), (AIR, 7, 7, AIR));
        let mut dense = Box::new([AIR; BRICK_VOLUME]);
        dense[42] = 3;
        // Hiding the only solid voxel leaves a uniform air chunk.
        assert_eq!(masked_brick_entry(&Brick::Dense(dense), &[42]), Ok(UNIFORM_FLAG | AIR as u32));
    }

    #[test]
    fn lod_masks_follow_half_fill_rule() {
        let mut data = [AIR; BRICK_VOLUME];
        // Bottom half filled with material 3, one stray voxel of 5 on top.
        for z in 0..8 {
            for y in 0..4 {
                for x in 0..8 {
                    data[x + y * 8 + z * 64] = 3;
                }
            }
        }
        data[7 + 7 * 8 + 7 * 64] = 5;
        let lod = brick_lod(&data);
        let mask2 = lod[0] as u64 | (lod[1] as u64) << 32;
        // 2-cells with y-cell 0 or 1 are full, 2 and 3 empty (the stray voxel is 1 of 8).
        for i in 0..64u32 {
            let cy = (i / 4) % 4;
            assert_eq!(mask2 >> i & 1 == 1, cy < 2, "2-cell {i}");
        }
        assert_eq!(lod[2] & 0xff, 0b0011_0011, "lower 4-cells solid");
        assert_eq!((lod[2] >> 8) & 0xff, 3, "dominant material");
        assert_eq!((lod[2] >> 16) & 1, 1, "half-full brick counts as solid");
    }
}
