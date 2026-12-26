use std::collections::{HashMap, HashSet};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use anyhow::{ensure, Result};
use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::config::WorldConfig;
use vi_core::{MaterialId, MaterialRegistry, AIR};
use vi_moon::{BodyParams, MassProfile, MoonBody};

use crate::archive::Archive;
use crate::chunk::{brick_index, Brick, Chunk, BRICK_BITS, BRICK_SIZE, CHUNK_BITS, CHUNK_SIZE};
use crate::debris::{DebrisStats, Grain};
use crate::stream_order;
use crate::flight::Flight;
use crate::generator::Generator;

/// Read-only view of one 8³ brick, see [`VoxelWorld::brick_view`]. Dense data is indexed with
/// [`crate::chunk::voxel_index`].
pub enum BrickView<'a> {
    Uniform(MaterialId),
    Dense(&'a [MaterialId; crate::chunk::BRICK_VOLUME]),
    Unknown,
}

/// Why a chunk is dirty (bit flags in [`VoxelWorld::drain_dirty_tagged`]). The render world cannot tell a
/// player edit from granular simulation: both arrive from the worker as simulation updates, so
/// `EDIT` means a write applied directly to this world (scenarios, local tools).
pub struct DirtyOrigin;

impl DirtyOrigin {
    pub const STREAM: u8 = 1;
    pub const EDIT: u8 = 2;
    pub const SIM: u8 = 4;
}

/// Streaming work of one `stream_visible` call: generator jobs applied (`applied`), dropped as
/// stale (`cancelled`), started, held back by the queue cap or restore budget (`deferred`),
/// archived edits restored, and cold regions evicted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamFrameStats {
    pub applied: u32,
    pub cancelled: u32,
    pub started: u32,
    pub deferred: u32,
    pub restored: u32,
    pub evicted: u32,
}

/// Six face-neighbour offsets.
pub const FACE_NEIGHBORS: [IVec3; 6] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// Ledger blocks are about a twentieth of the moon's radius wide (512 voxels, 12.8 m, at full
/// size): mass moved inside a block never changes the field, and the number of field sources
/// stays small enough to evaluate for thousands of chunks.
fn mass_block_shift(radius_voxels: u32) -> u32 {
    (radius_voxels / 20).max(64).ilog2().clamp(6, 9)
}
/// Directions sampled to measure the intact moon's radial density.
const PROFILE_DIRECTIONS: usize = 192;
/// Archived regions restored per streaming frame, on the calling thread.
const RESTORES_PER_FRAME: usize = 16;
/// Regions within this many regions of the focus (Chebyshev) are never evicted. Wider than the
/// always-requested ring of 1, so a region leaves only after it left the request ring.
const EVICT_KEEP_RADIUS: i32 = 2;
/// Default soft cap on resident exact regions, bytes (see [`VoxelWorld::set_cache_budget_bytes`]).
/// Cold regions leave only above it: a region that left costs a generator job and a full GPU
/// re-upload when the camera turns back, which showed as frame-time spikes.
pub const DEFAULT_CACHE_BUDGET_BYTES: usize = 1 << 30;
/// Accounting cost of a resident region without voxel payload (uniform air or rock), bytes.
const REGION_OVERHEAD_BYTES: usize = 64;
/// Streaming frames a non-resident region's `last_seen` entry is kept.
const LAST_SEEN_KEEP_FRAMES: u64 = 240;
/// Cave regions within this many regions of the focus (Chebyshev) get an air-correct silhouette
/// before their exact data exists: the GPU's procedural terrain knows no cave network and draws
/// such a region as solid rock. Beyond `CAVE_PROXY_RADIUS + CAVE_PROXY_SLACK` the proxy is dropped.
const CAVE_PROXY_RADIUS: i32 = 24;
const CAVE_PROXY_SLACK: i32 = 4;
/// Silhouettes in flight at once, and the cap on live ones (a GPU table slot each).
const CAVE_PROXY_JOBS: usize = 96;
const CAVE_PROXY_MAX: usize = 4096;
/// Cave regions this close to a focus that jumped (first frame, teleport) are computed before
/// the call returns, so the player never starts inside bare-rock air.
const CAVE_PRIME_RADIUS: i32 = 4;
const CAVE_JUMP_REGIONS: i32 = 6;

/// Entries of `regions` (ascending by `x + y·dims + z·dims²`) inside the cube of half-size
/// `radius` around `center`. Binary-searches one x-run per (y, z) row instead of scanning every
/// cave region of the moon: on a full-size moon the list holds millions of entries and a
/// per-frame scan froze the game for seconds.
fn cave_regions_near(regions: &[u32], dims: i32, center: IVec3, radius: i32) -> impl Iterator<Item = u32> + '_ {
    let lo = (center - IVec3::splat(radius)).max(IVec3::ZERO);
    let hi = (center + IVec3::splat(radius)).min(IVec3::splat(dims - 1));
    let rows = (lo.z..=hi.z).flat_map(move |z| (lo.y..=hi.y).map(move |y| (y, z)));
    rows.flat_map(move |(y, z)| {
        let row = i64::from(y) * i64::from(dims) + i64::from(z) * i64::from(dims) * i64::from(dims);
        let (first, last) = (row + i64::from(lo.x), row + i64::from(hi.x));
        let start = regions.partition_point(|&i| i64::from(i) < first);
        regions[start..].iter().copied().take_while(move |&i| i64::from(i) <= last)
    })
}

#[cfg(test)]
mod cave_region_query_tests {
    use super::*;

    #[test]
    fn nearby_query_matches_a_full_scan() {
        let dims = 23;
        let regions: Vec<u32> = (0..(dims * dims * dims) as u32).filter(|i| (i.wrapping_mul(2_654_435_761) >> 7) % 5 == 0).collect();
        for center in [IVec3::new(0, 0, 0), IVec3::new(11, 11, 11), IVec3::new(22, 3, 20), IVec3::new(-4, 30, 9)] {
            for radius in [0, 1, 4, 30] {
                let fast: Vec<u32> = cave_regions_near(&regions, dims, center, radius).collect();
                let slow: Vec<u32> = regions.iter().copied().filter(|&i| {
                    let c = IVec3::new(i as i32 % dims, i as i32 / dims % dims, i as i32 / (dims * dims));
                    (c - center).abs().max_element() <= radius
                }).collect();
                assert_eq!(fast, slow, "center {center} radius {radius}");
            }
        }
    }
}

/// Startup statistics.
#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub seconds: f32,
    pub uniform_chunks: usize,
    pub procedural_chunks: usize,
    pub surface_chunks: usize,
    pub heap_bytes: usize,
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn visible_regions_fill_the_generation_queue_before_prefetch() {
        let mut world = crate::test_util::small_world(64);
        let center = IVec3::splat(3);
        let focus = (center.as_vec3() + 0.5) * CHUNK_SIZE as f32;
        let visible: Vec<_> = (0..32)
            .map(|i| world.chunk_index(IVec3::new(6, i % 8, i / 8)).unwrap() as u32)
            .collect();
        let current = world.chunk_index(center).unwrap();
        let offscreen = world.chunk_index(center + IVec3::X).unwrap();

        world.stream_visible(&visible, focus);

        assert!(world.pending.contains(&current));
        assert!(!world.pending.contains(&offscreen));
        assert_eq!(visible.iter().filter(|&&i| world.pending.contains(&(i as usize))).count(), 31);
    }

    #[test]
    fn nearby_exact_region_survives_without_camera_feedback() {
        let mut world = crate::test_util::small_world(256);
        let focus = Vec3::splat(112.0);
        let near = world.chunk_index(IVec3::splat(3)).unwrap();
        let far = world.chunk_index(IVec3::splat(6)).unwrap();
        world.put_chunk(near, Chunk::Uniform(AIR));
        world.put_chunk(far, Chunk::Uniform(AIR));
        world.set_idle_eviction(Some(240));
        for _ in 0..250 {
            world.stream_visible(&[], focus);
        }
        assert!(matches!(world.chunk(near), Chunk::Uniform(AIR)));
        assert!(!matches!(world.chunk(far), Chunk::Uniform(AIR)));
    }

    #[test]
    fn cold_regions_stay_while_the_cache_has_room() {
        let mut world = crate::test_util::small_world(256);
        let far = world.chunk_index(IVec3::splat(6)).unwrap();
        world.put_chunk(far, Chunk::Uniform(AIR));
        for _ in 0..1000 {
            world.stream_visible(&[], Vec3::ZERO);
        }
        assert!(matches!(world.chunk(far), Chunk::Uniform(AIR)), "no memory pressure, no reload churn");
        world.set_cache_budget_bytes(0);
        world.stream_visible(&[], Vec3::ZERO);
        assert!(!matches!(world.chunk(far), Chunk::Uniform(AIR)), "over budget the cold region leaves");
    }

    #[test]
    fn cache_pressure_does_not_evict_visible_regions() {
        let mut world = crate::test_util::small_world(256);
        world.set_cache_budget_bytes(4096 * REGION_OVERHEAD_BYTES);
        let visible: Vec<u32> = (0..4097).collect();
        for &i in &visible {
            world.put_chunk(i as usize, Chunk::Uniform(AIR));
        }
        world.stream_visible(&visible, Vec3::ZERO);
        assert!(
            visible
                .iter()
                .all(|&i| !matches!(world.chunk(i as usize), Chunk::Procedural)),
            "a visible region must remain resident when the cache exceeds its target"
        );
        for _ in 0..3 {
            world.stream_visible(&[], Vec3::ZERO);
        }
        assert_eq!(
            world.resident_chunks().count(),
            4097,
            "allow for asynchronous feedback gaps"
        );
        for _ in 0..8 {
            world.stream_visible(&[], Vec3::ZERO);
        }
        assert!(
            world.resident_chunks().count() < 4097,
            "offscreen regions can still be evicted"
        );
    }
}

/// The voxel world: a cube of chunks containing the moon.
///
/// Change tracking is two-fold: per-chunk dirty brick masks for the renderer and a wake list
/// for the granular simulation. Both are filled by [`VoxelWorld::set`]; consumers drain them.
/// In-flight matter (see [`Flight`]) is tracked beside the grid.
pub struct VoxelWorld {
    pub(crate) materials: Arc<MaterialRegistry>,
    generator: Arc<Generator>,
    dims: i32,
    chunks: HashMap<usize, Chunk>,
    occupied_roots: HashSet<IVec3>,
    // Immutable cold edits are shared by independent simulation snapshots.
    archives: HashMap<usize, Arc<Archive>>,
    modified: HashSet<usize>,
    network_voxel_cache: Mutex<std::collections::BTreeMap<u32,u64>>,
    simulation_edited_regions: HashSet<u32>,
    last_seen: HashMap<usize, u64>,
    /// Soft byte budget of resident exact regions; cold regions are evicted only above it.
    cache_budget_bytes: usize,
    /// Optional idle timeout, streaming frames: cold regions leave after it even with room.
    idle_evict_frames: Option<u64>,
    /// Regions streamed in so far: generator jobs and archive restores (diagnostics).
    stream_loads: u64,
    active: HashSet<usize>,
    pending: HashSet<usize>,
    /// Every region a generator cave may reach, ascending; shared with snapshots.
    cave_regions: Arc<Vec<u32>>,
    /// Regions holding a silhouette installed by the cave queue, and those being computed.
    cave_proxies: HashSet<usize>,
    /// Streaming focus region of the last call, to detect jumps; `None` before the first.
    last_focus_region: Option<IVec3>,
    /// Only the render copy streams silhouettes; the simulation snapshot has no use for them.
    cave_proxies_enabled: bool,
    proxy_pending: HashSet<usize>,
    ready_tx: mpsc::Sender<(usize, Chunk)>,
    ready_rx: Mutex<mpsc::Receiver<(usize, Chunk)>>,
    stream_frame: u64,
    /// Filtered focus velocity, voxels per second: biases the request order and set towards the
    /// direction of travel (see [`crate::stream_order`]). Set by the renderer each frame.
    stream_velocity: Vec3,
    dirty_bricks: HashMap<u32, u64>,
    dirty_list: Vec<u32>,
    /// Origin bits ([`DirtyOrigin`]) of each pending dirty chunk; read by the renderer's work ledger.
    dirty_origin: HashMap<u32, u8>,
    /// Streaming work of the last `stream_visible` call.
    stream_stats: StreamFrameStats,
    /// Same changes as `dirty_bricks`, consumed by the light field instead of the renderer.
    light_dirty: HashMap<u32, u64>,
    wake_bricks: HashMap<u32, u64>,
    wake_list: Vec<u32>,
    pub(crate) flights: Vec<Flight>,
    pub(crate) flights_version: u64,
    /// Loose matter in free flight, see `debris.rs`.
    pub(crate) grains: Vec<Grain>,
    pub(crate) sand_balls: Vec<crate::sand_ball::SandBall>,
    pub(crate) debris_stats: DebrisStats,
    /// Broken and damaged bonds of solid rock, see `fracture.rs`.
    pub(crate) cracks: crate::fracture::CrackField,
    pub(crate) fracture_ledger: crate::fracture::FractureLedger,
    /// Rigid rock pieces beside the grid, see `fragments.rs`.
    pub(crate) fragments: Vec<crate::fragments::Fragment>,
    pub(crate) next_fragment_id: u64,
    pub(crate) fragments_version: u64,
    /// Density by material id, g/cm³, for the mass ledger.
    densities: [f32; 256],
    pub(crate) body: MoonBody,
    rules: vi_core::config::WorldRules,
}

impl VoxelWorld {
    /// Builds the shared silhouette only. Fine chunks are generated on demand.
    pub fn generate(
        cfg: &WorldConfig,
        materials: Arc<MaterialRegistry>,
    ) -> Result<(Self, GenStats)> {
        let started = Instant::now();
        ensure!(cfg.rules.valid(), "Invalid world rules");
        let generator = Arc::new(Generator::new(cfg, &materials)?);
        let dims = generator.dims_chunks() as i32;
        let count = (dims as usize).checked_pow(3).unwrap_or(usize::MAX);
        ensure!(
            dims > 0 && count <= i32::MAX as usize,
            "world extent exceeds chunk address range"
        );

        let stats = GenStats {
            seconds: started.elapsed().as_secs_f32(),
            procedural_chunks: count,
            heap_bytes: generator.heap_bytes(),
            ..Default::default()
        };
        let (ready_tx, ready_rx) = mpsc::channel();
        let cave_regions = generator.cave_regions(dims);

        let mut densities = [0.0; 256];
        for m in materials.iter() {
            densities[m.id as usize] = m.density;
        }
        let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let profile = measure_profile(&generator, &materials, voxel_m);
        let body = MoonBody::new(BodyParams {
            profile,
            config: &cfg.physics,
            center: generator.center(),
            voxel_m,
            mean_radius: generator.radius(),
            size_voxels: dims * CHUNK_SIZE,
            block_shift: mass_block_shift(cfg.radius_voxels),
            earth_dir: Vec3::X,
            sun_dir: Vec3::Y,
        });

        let world = Self {
            materials,
            generator,
            dims,
            dirty_bricks: HashMap::new(),
            dirty_list: Vec::new(),
            dirty_origin: HashMap::new(),
            stream_stats: StreamFrameStats::default(),
            light_dirty: HashMap::new(),
            wake_bricks: HashMap::new(),
            wake_list: Vec::new(),
            chunks: HashMap::new(),
            occupied_roots: HashSet::new(),
            archives: HashMap::new(),
            modified: HashSet::new(),
            network_voxel_cache: Mutex::new(std::collections::BTreeMap::new()),
            simulation_edited_regions: HashSet::new(),
            last_seen: HashMap::new(),
            cache_budget_bytes: DEFAULT_CACHE_BUDGET_BYTES,
            idle_evict_frames: None,
            stream_loads: 0,
            active: HashSet::new(),
            pending: HashSet::new(),
            cave_regions: Arc::new(cave_regions),
            cave_proxies: HashSet::new(),
            last_focus_region: None,
            cave_proxies_enabled: true,
            proxy_pending: HashSet::new(),
            ready_tx,
            ready_rx: Mutex::new(ready_rx),
            stream_frame: 0,
            stream_velocity: Vec3::ZERO,
            flights: Vec::new(),
            flights_version: 0,
            grains: Vec::new(),
            sand_balls: Vec::new(),
            debris_stats: DebrisStats::default(),
            cracks: Default::default(),
            fracture_ledger: Default::default(),
            fragments: Vec::new(),
            next_fragment_id: 0,
            fragments_version: 0,
            densities,
            body,
            rules: cfg.rules,
        };
        Ok((world, stats))
    }

    pub fn materials(&self) -> &Arc<MaterialRegistry> {
        &self.materials
    }

    pub fn generator(&self) -> &Arc<Generator> {
        &self.generator
    }

    /// Chunks per axis.
    pub fn dims(&self) -> i32 {
        self.dims
    }

    /// Voxels per axis.
    pub fn size_voxels(&self) -> i32 {
        self.dims * CHUNK_SIZE
    }

    pub fn chunk_count(&self) -> usize {
        (self.dims as usize).pow(3)
    }

    /// Cached regions the generated cave network may intersect.
    pub fn cave_regions_near(&self, center: IVec3, radius: i32) -> impl Iterator<Item = usize> + '_ {
        cave_regions_near(&self.cave_regions, self.dims, center, radius).map(|i| i as usize)
    }

    /// Moon centre, world voxel coordinates.
    pub fn center(&self) -> Vec3 {
        self.generator.center()
    }

    /// Mean surface radius, voxels.
    pub fn radius(&self) -> f32 {
        self.generator.radius()
    }

    /// Distance from the moon centre, voxels, that free-moving bodies cannot pass.
    pub fn boundary_radius(&self) -> f32 {
        self.body.boundary_radius()
    }

    /// The moon as a physical body: mass ledger, gravity field, spin.
    pub fn body(&self) -> &MoonBody {
        &self.body
    }

    pub fn rules(&self) -> vi_core::config::WorldRules { self.rules }

    pub fn set_rules(&mut self, rules: vi_core::config::WorldRules) -> bool {
        if !rules.valid() { return false; }
        self.rules = rules;
        true
    }

    pub fn body_mut(&mut self) -> &mut MoonBody {
        &mut self.body
    }

    /// Field queries only: copy of the body without its mass ledger, to ship to the thread
    /// that renders and moves the player while another world is simulated.
    pub fn body_query_copy(&self) -> MoonBody {
        self.body.query_copy()
    }

    /// Installs the body copied from the simulated world (see [`Self::body_query_copy`]).
    pub fn set_body(&mut self, body: MoonBody) {
        self.body = body;
    }

    /// Unit vector against local gravity. Radial while the moon is intact; it leans towards
    /// the heavy side once mining is uneven and follows artificial gravity generators.
    pub fn up_at(&self, p: Vec3) -> Vec3 {
        self.body.up_at(p)
    }

    /// Local gravity at `p`: direction things fall and strength in m/s².
    pub fn gravity_at(&self, p: Vec3) -> Vec3 {
        self.body.gravity_at(p)
    }

    #[inline]
    fn coord_of(dims: i32, index: usize) -> IVec3 {
        let i = index as i32;
        IVec3::new(i % dims, (i / dims) % dims, i / (dims * dims))
    }

    /// Chunk coordinate for a linear chunk index.
    #[inline]
    pub fn chunk_coord(&self, index: usize) -> IVec3 {
        Self::coord_of(self.dims, index)
    }

    /// Linear index for a chunk coordinate, `None` outside the world.
    #[inline]
    pub fn chunk_index(&self, c: IVec3) -> Option<usize> {
        let d = self.dims;
        if c.x < 0 || c.y < 0 || c.z < 0 || c.x >= d || c.y >= d || c.z >= d {
            return None;
        }
        Some((c.x + c.y * d + c.z * d * d) as usize)
    }

    #[inline]
    pub fn chunk_of(p: IVec3) -> IVec3 {
        IVec3::new(p.x >> CHUNK_BITS, p.y >> CHUNK_BITS, p.z >> CHUNK_BITS)
    }

    #[inline]
    pub fn in_bounds(&self, p: IVec3) -> bool {
        let s = self.size_voxels();
        p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < s && p.y < s && p.z < s
    }

    /// Interval of a directed, bounded path that can intersect world voxels. `margin`
    /// expands the cube for a swept volume such as a drill shaft. This conservative
    /// world bound also includes player edits outside the generated moon.
    pub fn path_world_interval(&self, origin: Vec3, direction: Vec3, max_distance: f32, margin: f32) -> Option<(f32, f32)> {
        if !origin.is_finite() || !direction.is_finite() || !max_distance.is_finite() || max_distance < 0.0 || !margin.is_finite() || margin < 0.0 { return None; }
        let direction = direction.normalize_or_zero();
        if direction == Vec3::ZERO { return None; }
        let (mut enter, mut exit) = (0.0_f32, max_distance);
        let max = self.size_voxels() as f32 + margin;
        for axis in 0..3 {
            let o = origin[axis];
            let d = direction[axis];
            if d == 0.0 {
                if o < -margin || o > max { return None; }
                continue;
            }
            let a = (-margin - o) / d;
            let b = (max - o) / d;
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
            if enter > exit { return None; }
        }
        Some((enter, exit))
    }

    pub fn chunk(&self, index: usize) -> &Chunk {
        static PROCEDURAL: Chunk = Chunk::Procedural;
        self.chunks.get(&index).unwrap_or(&PROCEDURAL)
    }

    pub fn resident_chunks(&self) -> impl Iterator<Item = (usize, &Chunk)> {
        self.chunks.iter().map(|(&i, chunk)| (i, chunk))
    }

    /// Conservative material summary for machine intake/transport scans. A zero bit proves
    /// the brick has no loose matter; unknown procedural or archived matter stays eligible.
    pub fn granular_bricks(&self, index: usize) -> u64 {
        match self.chunk(index) {
            Chunk::Uniform(m) => {
                if self.materials.is_granular(*m) {
                    u64::MAX
                } else {
                    0
                }
            }
            Chunk::Bricked(bricks) => bricks.iter().enumerate().fold(0, |mask, (b, brick)| {
                let granular = match brick {
                    Brick::Uniform(m) => self.materials.is_granular(*m),
                    Brick::Dense(data) => data.iter().any(|&m| self.materials.is_granular(m)),
                };
                if granular {
                    mask | (1u64 << b)
                } else {
                    mask
                }
            }),
            Chunk::Coarse(_) | Chunk::Procedural => {
                self.archives.get(&index).map_or(u64::MAX, |archive| {
                    if archive.has_granular(&self.materials) {
                        u64::MAX
                    } else {
                        0
                    }
                })
            }
        }
    }

    /// Whether region `index` differs from the generator (edited, possibly archived).
    pub fn is_modified(&self, index: usize) -> bool {
        self.modified.contains(&index)
    }

    pub fn mark_modified(&mut self, index: usize) {
        self.modified.insert(index);
        self.simulation_edited_regions.insert(index as u32);
        self.network_voxel_cache.get_mut().unwrap_or_else(|e| e.into_inner()).remove(&(index as u32));
    }

    fn mark_resident(&mut self, index: usize) {
        self.occupied_roots.insert(self.chunk_coord(index) / 8);
    }

    /// Conservative CPU acceleration: cached edits/buildings disable macro skipping.
    pub(crate) fn air_skip_size(&self, p: IVec3) -> i32 {
        if !self.in_bounds(p) {
            return CHUNK_SIZE;
        }
        let c = Self::chunk_of(p);
        let i = self.chunk_index(c).unwrap();
        if matches!(self.chunk(i), Chunk::Uniform(AIR)) {
            return CHUNK_SIZE;
        }
        let root = c / 8;
        if self.occupied_roots.contains(&root) {
            return 1;
        }
        let min = (root * 256).as_vec3();
        let nearest = self.center().clamp(min, min + Vec3::splat(256.0));
        if nearest.distance_squared(self.center()) > self.generator.outer_bound().powi(2) {
            256
        } else {
            1
        }
    }

    pub fn protect_simulation(&mut self, chunks: &[u32]) {
        self.active = chunks.iter().map(|&i| i as usize).collect();
    }

    /// Keep exact data around the player's swept collider before the physics hot loop.
    pub fn prepare_region(&mut self, min: Vec3, max: Vec3) {
        let lo = min.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE));
        let hi = max.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    if let Some(i) = self.chunk_index(IVec3::new(x, y, z)) {
                        self.materialize(i);
                    }
                }
            }
        }
    }

    /// The region containing the focus and its immediate neighbors retain exact detail.
    pub fn is_near_stream_focus(&self, index: usize, focus: Vec3) -> bool {
        let center = focus.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE));
        (self.chunk_coord(index) - center).abs().max_element() <= 1
    }

    /// Focus velocity in voxels per second for the next [`Self::stream_visible`] calls.
    pub fn set_stream_velocity(&mut self, velocity: Vec3) {
        self.stream_velocity = velocity;
    }

    /// Whether the last [`Self::stream_visible`] asked for exact data of region `index`: it is in the
    /// camera's view feedback or next to the focus. Diagnostic for streaming latency.
    pub fn is_requested(&self, index: usize) -> bool {
        self.last_seen.get(&index) == Some(&self.stream_frame)
    }

    /// Eviction guard with hysteresis: wider than [`Self::is_near_stream_focus`].
    fn is_evict_protected(&self, index: usize, focus: Vec3) -> bool {
        let center = focus.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE));
        (self.chunk_coord(index) - center).abs().max_element() <= EVICT_KEEP_RADIUS
    }

    /// Computes the silhouettes of bare cave regions around `center` on the worker pool and
    /// waits for them (tens of milliseconds): used when the focus jumps.
    fn prime_cave_proxies(&mut self, center: IVec3) {
        let mut todo = Vec::new();
        for z in -CAVE_PRIME_RADIUS..=CAVE_PRIME_RADIUS {
            for y in -CAVE_PRIME_RADIUS..=CAVE_PRIME_RADIUS {
                for x in -CAVE_PRIME_RADIUS..=CAVE_PRIME_RADIUS {
                    let c = center + IVec3::new(x, y, z);
                    if let Some(i) = self.chunk_index(c) {
                        if matches!(self.chunk(i), Chunk::Procedural) && !self.pending.contains(&i) && self.generator.region_has_caves(c) {
                            todo.push((i, c));
                        }
                    }
                }
            }
        }
        let generator = &self.generator;
        let done: Vec<(usize, Box<[MaterialId; 64]>)> = todo.par_iter().map(|&(i, c)| (i, generator.silhouette(c))).collect();
        for (i, coarse) in done {
            self.proxy_pending.remove(&i);
            self.chunks.insert(i, Chunk::Coarse(coarse));
            self.cave_proxies.insert(i);
            self.mark_resident(i);
            self.mark_dirty(i, u64::MAX);
        }
    }

    fn refresh_cave_proxies(&mut self, center: IVec3) {
        if !self.cave_proxies_enabled {
            return;
        }
        let jumped = self.last_focus_region.is_none_or(|p| (p - center).abs().max_element() > CAVE_JUMP_REGIONS);
        self.last_focus_region = Some(center);
        if jumped {
            self.prime_cave_proxies(center);
        }
        let limit = CAVE_PROXY_RADIUS + CAVE_PROXY_SLACK;
        // Drop proxies the focus left, and those exact data replaced.
        let stale: Vec<usize> = self
            .cave_proxies
            .iter()
            .copied()
            .filter(|&i| match self.chunks.get(&i) {
                Some(Chunk::Coarse(_)) => (self.chunk_coord(i) - center).abs().max_element() > limit,
                _ => true,
            })
            .collect();
        for i in stale {
            self.cave_proxies.remove(&i);
            if matches!(self.chunks.get(&i), Some(Chunk::Coarse(_))) && !self.archives.contains_key(&i) && !self.modified.contains(&i) {
                self.chunks.remove(&i);
                self.mark_dirty(i, u64::MAX);
            }
        }
    }

    /// Keeps air-correct silhouettes on cave regions near the focus and visible ones, computed
    /// on worker threads and delivered through the ready channel.
    fn schedule_cave_proxies(&mut self, visible: &HashSet<usize>, center: IVec3) {
        if !self.cave_proxies_enabled {
            return;
        }
        let room = CAVE_PROXY_JOBS.saturating_sub(self.proxy_pending.len());
        let free = CAVE_PROXY_MAX.saturating_sub(self.cave_proxies.len() + self.proxy_pending.len());
        let take = room.min(free);
        if take == 0 {
            return;
        }
        let wanted = |w: &Self, i: usize| matches!(w.chunk(i), Chunk::Procedural) && !w.proxy_pending.contains(&i) && !w.pending.contains(&i);
        // Visible regions first, then prefetch around the focus.
        let mut candidates: Vec<_> = visible.iter().filter_map(|&i| {
            let c = self.chunk_coord(i);
            (wanted(self, i) && self.generator.region_has_caves(c))
                .then_some((false, (c - center).abs().max_element(), i))
        }).collect();
        candidates.extend(self.cave_regions_near(center, CAVE_PROXY_RADIUS).filter_map(|i| {
            (!visible.contains(&i) && wanted(self, i))
                .then(|| (true, (self.chunk_coord(i) - center).abs().max_element(), i))
        }));
        if candidates.len() > take {
            candidates.select_nth_unstable(take - 1);
            candidates.truncate(take);
        }
        candidates.sort_unstable();
        for (_, _, i) in candidates {
            if !self.proxy_pending.insert(i) {
                continue;
            }
            let generator = self.generator.clone();
            let tx = self.ready_tx.clone();
            let coord = self.chunk_coord(i);
            crate::workers::spawn_streaming(move || {
                let _ = tx.send((i, Chunk::Coarse(generator.silhouette(coord))));
            });
        }
    }

    /// GPU feedback drives an asynchronous, bounded detail cache. Sleeping edits are archived
    /// losslessly and retain a tiny silhouette; untouched chunks return to procedural storage.
    pub fn stream_visible(&mut self, visible: &[u32], focus: Vec3) {
        self.stream_frame += 1;
        self.stream_stats = StreamFrameStats::default();
        let ready: Vec<_> = self.ready_rx.lock().unwrap().try_iter().take(32 + CAVE_PROXY_JOBS).collect();
        for (i, chunk) in ready {
            self.pending.remove(&i);
            let proxy = self.proxy_pending.remove(&i);
            // A silhouette only fills a still-bare region; exact data is never replaced by it.
            let fits = if proxy { matches!(self.chunk(i), Chunk::Procedural) } else { matches!(self.chunk(i), Chunk::Procedural | Chunk::Coarse(_)) };
            if !self.modified.contains(&i) && fits {
                if proxy {
                    self.cave_proxies.insert(i);
                }
                self.chunks.insert(i, chunk);
                self.mark_resident(i);
                self.mark_dirty(i, u64::MAX);
                self.stream_stats.applied += 1;
            } else {
                self.stream_stats.cancelled += 1;
            }
        }
        let visible: HashSet<_> = visible
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| i < self.chunk_count())
            .collect();
        let mut requested: Vec<_> = visible.iter().copied().collect();
        let center = focus.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE));
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    requested.extend(self.chunk_index(center + IVec3::new(x, y, z)));
                }
            }
        }
        // Ground the focus will reach within the lookahead is requested before any ray sees it.
        let velocity = self.stream_velocity;
        let mut last_ahead = center;
        for point in stream_order::path_ahead(focus, velocity, CHUNK_SIZE as f32) {
            let c = point.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE));
            if c == last_ahead { continue; }
            last_ahead = c;
            for z in -1..=1 {
                for y in -1..=1 {
                    for x in -1..=1 {
                        requested.extend(self.chunk_index(c + IVec3::new(x, y, z)));
                    }
                }
            }
        }
        requested.sort_unstable();
        requested.dedup();
        for &i in &requested {
            self.last_seen.insert(i, self.stream_frame);
        }
        self.refresh_cave_proxies(center);
        let mut requested: Vec<_> = requested.into_iter().map(|i| {
            let coord = self.chunk_coord(i);
            let region_center = (coord.as_vec3() + Vec3::splat(0.5)) * CHUNK_SIZE as f32;
            let order = (coord != center, !visible.contains(&i), (coord - center).abs().max_element() > 1);
            (order, stream_order::priority(region_center, focus, velocity), i)
        }).collect();
        requested.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        // Archived edits restore on this thread from their own budget: queued behind generation
        // they waited while new ground kept the queue full, and a loaded save showed coarse
        // proxies for seconds.
        let mut restored = 0;
        for (_, _, i) in requested {
            if self.pending.contains(&i) { continue; }
            if !matches!(self.chunk(i), Chunk::Procedural | Chunk::Coarse(_)) {
                continue;
            }
            if self.archives.contains_key(&i) {
                if restored < RESTORES_PER_FRAME {
                    self.materialize(i);
                    restored += 1;
                    self.stream_loads += 1;
                    self.stream_stats.restored += 1;
                } else {
                    self.stream_stats.deferred += 1;
                }
                continue;
            }
            if self.pending.len() >= 32 {
                self.stream_stats.deferred += 1;
                continue;
            }
            self.pending.insert(i);
            self.stream_loads += 1;
            self.stream_stats.started += 1;
            let generator = self.generator.clone();
            let tx = self.ready_tx.clone();
            let coord = self.chunk_coord(i);
            let generate = move || {
                let _ = tx.send((i, generator.generate_chunk(coord)));
            };
            crate::workers::spawn_streaming(generate);
        }
        // Background silhouettes share the worker pool with exact generation.
        self.schedule_cave_proxies(&visible, center);
        // Every resident region counts towards the budget, protected ones included: they hold
        // memory too, they just cannot be the ones to leave.
        let mut resident_bytes = 0usize;
        let mut cold: Vec<_> = self
            .chunks
            .iter()
            .filter_map(|(&i, chunk)| {
                if matches!(chunk, Chunk::Coarse(_)) {
                    return None;
                }
                let bytes = chunk.heap_bytes() + REGION_OVERHEAD_BYTES;
                resident_bytes += bytes;
                if self.active.contains(&i)
                    || self.wake_bricks.contains_key(&(i as u32))
                    || self.is_evict_protected(i, focus)
                {
                    None
                } else {
                    Some((i, self.last_seen.get(&i).copied().unwrap_or(0), bytes))
                }
            })
            .collect();
        let mut excess = resident_bytes.saturating_sub(self.cache_budget_bytes);
        let idle_frames = self.idle_evict_frames;
        if excess == 0 && idle_frames.is_none() {
            cold.clear();
        }
        let oldest = |&(index, seen, _): &(usize, u64, usize)| (seen, index);
        if cold.len() > 32 {
            cold.select_nth_unstable_by_key(32, oldest);
            cold.truncate(32);
        }
        cold.sort_unstable_by_key(oldest);
        for (i, seen, bytes) in cold {
            let age = self.stream_frame.saturating_sub(seen);
            // The cache target is soft: never exchange details still visible to the camera
            // for their fallback proxy. GPU feedback arrives asynchronously, with gaps.
            if self.last_seen.contains_key(&i) && age <= 8 {
                continue;
            }
            if excess == 0 && !idle_frames.is_some_and(|n| age >= n) {
                continue;
            }
            excess = excess.saturating_sub(bytes);
            let chunk = self.chunks.remove(&i).unwrap();
            if self.modified.contains(&i) {
                let coarse = chunk.coarse_proxy();
                self.archives.insert(i, Arc::new(Archive::new(&chunk)));
                self.chunks.insert(i, Chunk::Coarse(coarse));
            } else if self.generator.region_has_caves(self.chunk_coord(i)) {
                // NOTE: dropping to `Procedural` would show the caves as solid rock.
                let coarse = chunk.coarse_proxy();
                self.chunks.insert(i, Chunk::Coarse(coarse));
            }
            self.last_seen.remove(&i);
            self.mark_dirty(i, u64::MAX);
            self.stream_stats.evicted += 1;
        }
        self.last_seen.retain(|i, seen| {
            self.chunks.contains_key(i) || self.stream_frame.saturating_sub(*seen) < LAST_SEEN_KEEP_FRAMES
        });
    }

    /// Soft byte budget of resident exact regions (default [`DEFAULT_CACHE_BUDGET_BYTES`]).
    /// Above it the regions unseen the longest leave first, at most 32 per streaming frame.
    pub fn set_cache_budget_bytes(&mut self, bytes: usize) {
        self.cache_budget_bytes = bytes;
    }

    /// Idle timeout in streaming frames after which a cold region leaves even below the budget;
    /// `None` (default) keeps it until memory is needed.
    pub fn set_idle_eviction(&mut self, frames: Option<u64>) {
        self.idle_evict_frames = frames;
    }

    /// Regions streamed in since creation (generator jobs plus archive restores).
    pub fn stream_loads(&self) -> u64 {
        self.stream_loads
    }

    /// Reads a voxel; outside the world is air, procedural chunks are evaluated on the fly.
    #[inline]
    pub fn get(&self, p: IVec3) -> MaterialId {
        if !self.in_bounds(p) {
            return AIR;
        }
        let c = Self::chunk_of(p);
        let index = (c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize;
        let m = CHUNK_SIZE - 1;
        let (x, y, z) = (p.x & m, p.y & m, p.z & m);
        match self.chunk(index).get(x, y, z) {
            Some(v) => v,
            None => self
                .archives
                .get(&index)
                .map_or_else(|| self.generator.voxel(p), |a| a.get(x, y, z)),
        }
    }

    /// Whether voxel `p` is read straight from the generator: its region is procedural or coarse
    /// and has no archived edits. Such voxels never change, so callers may cache them.
    pub fn is_pristine_generated(&self, p: IVec3) -> bool {
        if !self.in_bounds(p) { return false; }
        let c = Self::chunk_of(p);
        let index = (c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize;
        matches!(self.chunk(index), Chunk::Procedural | Chunk::Coarse(_)) && !self.archives.contains_key(&index)
    }

    /// Whether the 8³ brick containing `p` is known to hold only air; outside the world counts as
    /// air. `false` means "unknown or not empty": procedural and coarse chunks are not inspected.
    #[inline]
    pub fn brick_is_air(&self, p: IVec3) -> bool {
        if !self.in_bounds(p) {
            return true;
        }
        let c = Self::chunk_of(p);
        let index = (c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize;
        match self.chunk(index) {
            Chunk::Uniform(m) => *m == AIR,
            Chunk::Bricked(bricks) => {
                let m = CHUNK_SIZE - 1;
                matches!(
                    &bricks[brick_index(p.x & m, p.y & m, p.z & m)],
                    Brick::Uniform(AIR)
                )
            }
            Chunk::Procedural | Chunk::Coarse(_) => false,
        }
    }

    /// Storage of the 8³ brick containing `p`, for scans that read many voxels of one brick.
    /// Outside the world is uniform air. Unedited procedural chunks reuse the generator
    /// classifier; mixed and archived chunks are Unknown. Cold archives support bulk reads
    /// through `copy_archived_brick`; other unknown cells are read through `get`.
    #[inline]
    pub fn brick_view(&self, p: IVec3) -> BrickView<'_> {
        if !self.in_bounds(p) {
            return BrickView::Uniform(AIR);
        }
        let c = Self::chunk_of(p);
        let index = (c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize;
        match self.chunk(index) {
            Chunk::Uniform(m) => BrickView::Uniform(*m),
            Chunk::Bricked(bricks) => {
                let m = CHUNK_SIZE - 1;
                match &bricks[brick_index(p.x & m, p.y & m, p.z & m)] {
                    Brick::Uniform(m) => BrickView::Uniform(*m),
                    Brick::Dense(data) => BrickView::Dense(data),
                }
            }
            Chunk::Procedural | Chunk::Coarse(_) => {
                if self.archives.contains_key(&index) { BrickView::Unknown }
                else { self.generator.uniform_brick(p).map_or(BrickView::Unknown, BrickView::Uniform) }
            },
        }
    }

    /// Number of light-passing bricks (0..=64) in the 32³ region `c` (region coordinates), or
    /// `None` when its content is not known on the CPU (buried procedural rock). Outside the
    /// world is open. A brick is open when it is uniform air or holds at least
    /// [`crate::light::OPEN_AIR_VOXELS`] air voxels; coarse silhouettes count their air bricks.
    pub fn region_open_bricks(&self, c: IVec3) -> Option<usize> {
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(IVec3::splat(self.dims)).any() {
            return Some(crate::chunk::BRICKS_PER_CHUNK);
        }
        let index = (c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize;
        match self.chunk(index) {
            Chunk::Uniform(m) => Some(if *m == AIR { crate::chunk::BRICKS_PER_CHUNK } else { 0 }),
            Chunk::Bricked(bricks) => Some(
                bricks
                    .iter()
                    .filter(|b| match b {
                        Brick::Uniform(m) => *m == AIR,
                        Brick::Dense(data) => {
                            data.iter().filter(|&&m| m == AIR).count() >= crate::light::OPEN_AIR_VOXELS
                        }
                    })
                    .count(),
            ),
            Chunk::Coarse(proxy) => Some(proxy.iter().filter(|&&m| m == AIR).count()),
            // Untouched generator output: classify eight bricks spread over the region, each
            // standing for eight of its 64. Mixed bricks (cave walls) count as rock.
            Chunk::Procedural => {
                if self.archives.contains_key(&index) {
                    return None;
                }
                let open = (0..8)
                    .filter(|k| {
                        let offset = IVec3::new(k & 1, (k >> 1) & 1, k >> 2) * 16 + IVec3::splat(4);
                        self.generator.uniform_brick(c * CHUNK_SIZE + offset) == Some(AIR)
                    })
                    .count();
                Some(open * 8)
            }
        }
    }

    /// Writes a voxel. Records render dirtiness, wakes the simulation around it and
    /// materializes procedural neighbours that become exposed to air.
    pub fn set(&mut self, p: IVec3, value: MaterialId) -> bool {
        self.write(p, value, true)
    }

    /// Like [`Self::set`], but leaves the simulation asleep around `p`. For matter carried
    /// rigidly with its support (a pile riding a belt): waking it would let the resting heap
    /// creep and slump at every step although nothing changed under it. The caller wakes
    /// cells that really lost support.
    pub fn set_quiet(&mut self, p: IVec3, value: MaterialId) -> bool {
        self.write(p, value, false)
    }

    /// Construction-time terrain shaping over the voxel box `lo..hi`: `edit(cell, old)` returns
    /// the new material or `None` to keep it. `may_edit(centre, radius)` rejects regions and
    /// chunks by their bounding spheres (world voxels) before they are generated or read, so a
    /// curved shell costs only its own volume. Regions are generated and edited in parallel.
    /// The simulation stays asleep and mass reaches the ledger as with [`Self::set`];
    /// procedural regions next to an edit get coarse proxies.
    pub fn rewrite_quiet(
        &mut self,
        lo: IVec3,
        hi: IVec3,
        may_edit: impl Fn(Vec3, f32) -> bool + Sync,
        edit: impl Fn(IVec3, MaterialId) -> Option<MaterialId> + Sync,
    ) {
        /// Regions per parallel batch; bounds the change lists kept for the mass ledger.
        const BATCH: usize = 64;
        let region_reach = CHUNK_SIZE as f32 * 0.5 * 3f32.sqrt();
        let brick_reach = BRICK_SIZE as f32 * 0.5 * 3f32.sqrt();
        let lo = lo.max(IVec3::ZERO);
        let hi = hi.min(IVec3::splat(self.size_voxels() - 1));
        let (clo, chi) = (Self::chunk_of(lo), Self::chunk_of(hi));
        let mut regions = Vec::new();
        for cz in clo.z..=chi.z {
            for cy in clo.y..=chi.y {
                for cx in clo.x..=chi.x {
                    let c = IVec3::new(cx, cy, cz);
                    if may_edit((c * CHUNK_SIZE).as_vec3() + Vec3::splat(CHUNK_SIZE as f32 * 0.5), region_reach) {
                        regions.push((self.chunk_index(c).expect("in bounds"), c));
                    }
                }
            }
        }
        // Changed voxels of one region: local index | old << 16 | new << 24.
        let edit_region = |c: IVec3, chunk: &mut Chunk| -> (u64, Vec<u32>) {
            let origin = c * CHUNK_SIZE;
            let mut mask = 0u64;
            let mut changes = Vec::new();
            for b in 0..crate::chunk::BRICKS_PER_CHUNK as i32 {
                let bmin = origin + IVec3::new(b % 4, b / 4 % 4, b / 16) * BRICK_SIZE;
                if !may_edit(bmin.as_vec3() + Vec3::splat(BRICK_SIZE as f32 * 0.5), brick_reach) {
                    continue;
                }
                for i in 0..crate::chunk::BRICK_VOLUME as i32 {
                    let p = bmin + IVec3::new(i % 8, i / 8 % 8, i / 64);
                    if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                        continue;
                    }
                    let l = p - origin;
                    let old = chunk.get(l.x, l.y, l.z).unwrap_or(AIR);
                    let Some(value) = edit(p, old) else { continue };
                    if chunk.set(l.x, l.y, l.z, value) {
                        mask |= 1 << b;
                        changes.push((l.x | l.y << 5 | l.z << 10) as u32 | (old as u32) << 16 | (value as u32) << 24);
                    }
                }
            }
            if mask != 0 {
                chunk.compact();
            }
            (mask, changes)
        };
        let mut edited = Vec::new();
        for batch in regions.chunks(BATCH) {
            let generator = &self.generator;
            let fresh: Vec<(usize, Chunk)> = batch
                .par_iter()
                .filter(|(i, _)| {
                    matches!(self.chunk(*i), Chunk::Procedural | Chunk::Coarse(_)) && !self.archives.contains_key(i)
                })
                .map(|&(i, c)| (i, generator.generate_chunk(c)))
                .collect();
            for (i, chunk) in fresh {
                self.chunks.insert(i, chunk);
                self.mark_resident(i);
                self.mark_dirty(i, u64::MAX);
            }
            let mut taken: Vec<(usize, IVec3, Chunk)> = batch
                .iter()
                .map(|&(i, c)| {
                    // Restores archived edits; fresh regions were generated above.
                    self.materialize(i);
                    (i, c, self.chunks.remove(&i).expect("materialized"))
                })
                .collect();
            let results: Vec<(u64, Vec<u32>)> = taken.par_iter_mut().map(|(_, c, chunk)| edit_region(*c, chunk)).collect();
            for ((i, c, chunk), (mask, changes)) in taken.into_iter().zip(results) {
                self.chunks.insert(i, chunk);
                if mask == 0 {
                    continue;
                }
                for change in changes {
                    let l = IVec3::new((change & 31) as i32, (change >> 5 & 31) as i32, (change >> 10 & 31) as i32);
                    let (old, new) = ((change >> 16) as u8, (change >> 24) as u8);
                    self.body.record_voxel(c * CHUNK_SIZE + l, self.densities[old as usize], self.densities[new as usize]);
                }
                self.mark_dirty(i, mask);
                self.mark_modified(i);
                edited.push(c);
            }
        }
        for c in edited {
            for offset in FACE_NEIGHBORS {
                self.expose_region(c + offset);
            }
        }
    }

    fn write(&mut self, p: IVec3, value: MaterialId, wake: bool) -> bool {
        if !self.in_bounds(p) {
            return false;
        }
        let c = Self::chunk_of(p);
        let index = self.chunk_index(c).expect("in bounds");
        self.materialize(index);
        let m = CHUNK_SIZE - 1;
        let (x, y, z) = (p.x & m, p.y & m, p.z & m);
        let old = self.chunks[&index].get(x, y, z).unwrap_or(AIR);
        if !self.chunks.get_mut(&index).unwrap().set(x, y, z, value) {
            return false;
        }
        self.body.record_voxel(
            p,
            self.densities[old as usize],
            self.densities[value as usize],
        );
        self.mark_dirty(index, 1u64 << brick_index(x, y, z));
        self.mark_modified(index);
        // A cell that changes material keeps no bonds: a new solid starts intact.
        if old != value && !self.cracks.is_empty() {
            self.cracks.clear_cell(p);
        }
        if wake {
            self.wake_around(p);
        }
        if value == AIR {
            self.expose_neighbors(p);
        }
        true
    }

    /// Copies an exact 8³ chunk from a cold archive when its region is not resident.
    /// `false` leaves `out` untouched; callers retain their procedural fallback.
    pub fn copy_archived_brick(&self, p: IVec3, out: &mut [MaterialId; 512]) -> bool {
        let Some(index) = self.chunk_index(Self::chunk_of(p)) else {
            return false;
        };
        if !matches!(self.chunk(index), Chunk::Procedural | Chunk::Coarse(_)) {
            return false;
        }
        let Some(archive) = self.archives.get(&index) else {
            return false;
        };
        archive.copy_brick(p.to_array(), out);
        true
    }

    /// Converts a procedural chunk to explicit storage. No-op otherwise.
    pub fn materialize(&mut self, index: usize) {
        if matches!(self.chunk(index), Chunk::Procedural | Chunk::Coarse(_)) {
            let coord = self.chunk_coord(index);
            let chunk = self
                .archives
                .remove(&index)
                .map_or_else(|| self.generator.generate_chunk(coord), |a| a.restore());
            self.chunks.insert(index, chunk);
            self.mark_resident(index);
            self.mark_dirty(index, u64::MAX);
        }
        self.last_seen.insert(index, self.stream_frame);
    }

    /// Materializes procedural chunks across faces of `p` so freshly exposed rock shows its
    /// real layers instead of the GPU proxy.
    pub fn expose_neighbors(&mut self, p: IVec3) {
        let own = Self::chunk_of(p);
        for offset in FACE_NEIGHBORS {
            let c = Self::chunk_of(p + offset);
            if c != own {
                self.expose_region(c);
            }
        }
    }

    /// Newly exposed rock of a procedural region initially receives a small coarse proxy.
    fn expose_region(&mut self, c: IVec3) {
        let Some(i) = self.chunk_index(c) else { return };
        if matches!(self.chunk(i), Chunk::Procedural) {
            let origin = c * CHUNK_SIZE;
            let coarse = Box::new(std::array::from_fn(|b| {
                let b = b as i32;
                self.generator.voxel(origin + IVec3::new(b % 4, b / 4 % 4, b / 16) * 8 + IVec3::splat(4))
            }));
            self.chunks.insert(i, Chunk::Coarse(coarse));
            self.mark_resident(i);
            self.mark_dirty(i, u64::MAX);
        }
    }

    /// Marks bricks of a chunk for GPU upload.
    pub fn mark_dirty(&mut self, index: usize, bricks: u64) {
        // Whole-region marks come from streaming and eviction; partial masks are voxel writes.
        let origin = if bricks == u64::MAX { DirtyOrigin::STREAM } else { DirtyOrigin::EDIT };
        self.mark_dirty_from(index, bricks, origin);
    }

    /// As [`VoxelWorld::mark_dirty`], recording why the chunk changed (`DirtyOrigin` bits).
    pub fn mark_dirty_from(&mut self, index: usize, bricks: u64, origin: u8) {
        if bricks == 0 {
            return;
        }
        *self.dirty_origin.entry(index as u32).or_insert(0) |= origin;
        let mask = self.dirty_bricks.entry(index as u32).or_insert_with(|| {
            self.dirty_list.push(index as u32);
            0
        });
        *mask |= bricks;
        *self.light_dirty.entry(index as u32).or_insert(0) |= bricks;
    }

    /// Takes the (chunk, brick mask) pairs changed since the previous call, for the light field.
    pub fn drain_light_dirty(&mut self) -> Vec<(u32, u64)> {
        self.light_dirty.drain().collect()
    }

    /// Takes all pending (chunk, dirty brick mask) pairs.
    pub fn drain_dirty(&mut self) -> Vec<(u32, u64)> {
        self.drain_dirty_tagged().into_iter().map(|(i, mask, _)| (i, mask)).collect()
    }

    /// As [`VoxelWorld::drain_dirty`] with the origin bits ([`DirtyOrigin`]) of each chunk.
    pub fn drain_dirty_tagged(&mut self) -> Vec<(u32, u64, u8)> {
        self.simulation_edited_regions.clear();
        let list = std::mem::take(&mut self.dirty_list);
        list.into_iter()
            .map(|i| {
                let mask = self.dirty_bricks.remove(&i).expect("dirty chunk");
                (i, mask, self.dirty_origin.remove(&i).unwrap_or(0))
            })
            .collect()
    }

    /// Streaming work done by the last [`VoxelWorld::stream_visible`] call.
    pub fn stream_stats(&self) -> StreamFrameStats {
        self.stream_stats
    }

    /// Wakes a chunk for the simulation.
    pub fn request_wake(&mut self, index: usize) {
        self.request_wake_bricks(index, u64::MAX);
    }

    /// Wakes only the indicated bricks. Wake state is sparse even in a large world.
    pub fn request_wake_bricks(&mut self, index: usize, bricks: u64) {
        if bricks == 0 {
            return;
        }
        let mask = self.wake_bricks.entry(index as u32).or_insert_with(|| {
            self.wake_list.push(index as u32);
            0
        });
        *mask |= bricks;
    }

    /// Wakes the brick containing `p` and every neighbour brick that `p` touches.
    pub fn wake_around(&mut self, p: IVec3) {
        if !self.in_bounds(p) {
            return;
        }
        let m = BRICK_SIZE - 1;
        let local = IVec3::new(p.x & m, p.y & m, p.z & m);
        let lo = IVec3::select(local.cmpeq(IVec3::ZERO), IVec3::NEG_ONE, IVec3::ZERO);
        let hi = IVec3::select(local.cmpeq(IVec3::splat(m)), IVec3::ONE, IVec3::ZERO);
        let brick_origin =
            IVec3::new(p.x >> BRICK_BITS, p.y >> BRICK_BITS, p.z >> BRICK_BITS) * BRICK_SIZE;
        for dz in lo.z..=hi.z {
            for dy in lo.y..=hi.y {
                for dx in lo.x..=hi.x {
                    let q = brick_origin + IVec3::new(dx, dy, dz) * BRICK_SIZE;
                    if self.in_bounds(q) {
                        let i = self.chunk_index(Self::chunk_of(q)).expect("in bounds");
                        let local = q & IVec3::splat(CHUNK_SIZE - 1);
                        self.request_wake_bricks(i, 1u64 << brick_index(local.x, local.y, local.z));
                    }
                }
            }
        }
    }

    /// Wakes every chunk within `radius` voxels of `center` (e.g. after gravity changed there).
    pub fn wake_ball(&mut self, center: Vec3, radius: f32) {
        let reach = radius + CHUNK_SIZE as f32 * 0.87;
        let lo = Self::chunk_of((center - Vec3::splat(radius)).floor().as_ivec3());
        let hi = Self::chunk_of((center + Vec3::splat(radius)).floor().as_ivec3());
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let c = IVec3::new(x, y, z);
                    let chunk_center =
                        (c * CHUNK_SIZE).as_vec3() + Vec3::splat(CHUNK_SIZE as f32 * 0.5);
                    if chunk_center.distance(center) <= reach {
                        if let Some(i) = self.chunk_index(c) {
                            self.request_wake(i);
                        }
                    }
                }
            }
        }
    }

    /// Takes all pending wake requests.
    pub fn drain_wake(&mut self) -> Vec<u32> {
        self.drain_wake_bricks()
            .into_iter()
            .map(|(i, _)| i)
            .collect()
    }

    /// Takes pending wake requests with their brick masks.
    pub fn drain_wake_bricks(&mut self) -> Vec<(u32, u64)> {
        std::mem::take(&mut self.wake_list)
            .into_iter()
            .map(|i| (i, self.wake_bricks.remove(&i).expect("queued wake")))
            .collect()
    }

    /// Moves a chunk out for exclusive processing, leaving a placeholder.
    ///
    /// Callers must not read the placeholder: the simulation only takes chunks of one
    /// checkerboard parity, whose neighbourhoods never overlap each other.
    pub fn take_chunk(&mut self, index: usize) -> Chunk {
        self.materialize(index);
        self.chunks.insert(index, Chunk::Uniform(AIR)).unwrap()
    }

    /// Returns a chunk taken with [`Self::take_chunk`].
    pub fn put_chunk(&mut self, index: usize, chunk: Chunk) {
        self.chunks.insert(index, chunk);
        self.mark_resident(index);
    }

    /// Independent simulation state. Only resident chunks and edited archives are copied;
    /// the generator and materials stay shared. Streaming jobs belong to their own world.
    pub fn simulation_snapshot(&self) -> Self {
        let (ready_tx, ready_rx) = mpsc::channel();
        Self {
            materials: self.materials.clone(),
            generator: self.generator.clone(),
            dims: self.dims,
            chunks: self.chunks.clone(),
            occupied_roots: self.occupied_roots.clone(),
            archives: self.archives.clone(),
            modified: self.modified.clone(),
            network_voxel_cache: Mutex::new(self.network_voxel_cache.lock().unwrap_or_else(|e| e.into_inner()).clone()),
            simulation_edited_regions: HashSet::new(),
            last_seen: self.last_seen.clone(),
            cache_budget_bytes: self.cache_budget_bytes,
            idle_evict_frames: self.idle_evict_frames,
            stream_loads: 0,
            active: self.active.clone(),
            pending: HashSet::new(),
            cave_regions: self.cave_regions.clone(),
            cave_proxies: HashSet::new(),
            last_focus_region: None,
            cave_proxies_enabled: false,
            proxy_pending: HashSet::new(),
            ready_tx,
            ready_rx: Mutex::new(ready_rx),
            stream_frame: self.stream_frame,
            stream_velocity: Vec3::ZERO,
            dirty_bricks: HashMap::new(),
            dirty_list: Vec::new(),
            dirty_origin: HashMap::new(),
            stream_stats: StreamFrameStats::default(),
            light_dirty: HashMap::new(),
            wake_bricks: self.wake_bricks.clone(),
            wake_list: self.wake_list.clone(),
            flights: self.flights.clone(),
            flights_version: self.flights_version,
            grains: self.grains.clone(),
            sand_balls: self.sand_balls.clone(),
            debris_stats: self.debris_stats,
            cracks: self.cracks.clone(),
            fracture_ledger: self.fracture_ledger,
            fragments: self.fragments.clone(),
            next_fragment_id: self.next_fragment_id,
            fragments_version: self.fragments_version,
            densities: self.densities,
            body: self.body.clone(),
            rules: self.rules,
        }
    }

    /// Exact changed chunks for another world snapshot. Archived edits are restored here so
    /// collision queries in the receiving world keep the same voxels as the simulation.
    pub fn drain_simulation_updates(&mut self) -> Vec<(u32, u64, Chunk, bool)> {
        self.drain_simulation_updates_inner(false)
    }

    /// Network presentation owns its own stream cache. Avoid copying pristine
    /// prefetched/evicted regions from the simulation worker into every view.
    pub fn drain_network_updates(&mut self) -> Vec<(u32,u64,Chunk,bool)> {
        self.drain_simulation_updates_inner(true)
    }

    fn drain_simulation_updates_inner(&mut self, edits_only: bool) -> Vec<(u32,u64,Chunk,bool)> {
        let edited=std::mem::take(&mut self.simulation_edited_regions);
        self.drain_dirty()
            .into_iter()
            .filter(|(index,_)| !edits_only || edited.contains(index))
            .map(|(i, mask)| {
                let index = i as usize;
                let chunk = self
                    .archives
                    .get(&index)
                    .map_or_else(|| self.chunk(index).clone(), |archive| archive.restore());
                (i, mask, chunk, self.modified.contains(&index))
            })
            .collect()
    }

    /// Full replacement of a region for reconciliation, including pristine
    /// procedural or archived data. The renderer must discard speculative
    /// bricks even when the authoritative region was never edited.
    pub fn reconciliation_update(&self, index: u32) -> (u32, u64, Chunk, bool) {
        let i = index as usize;
        let chunk = self.archives.get(&i).map_or_else(|| self.chunk(i).clone(), |archive| archive.restore());
        (index, u64::MAX, chunk, self.modified.contains(&i))
    }

    /// Correction against an already displayed speculative snapshot. Shared
    /// cold archives are identical by construction, so do not restore or
    /// decompress them merely to verify nothing changed.
    pub fn reconciliation_delta(&self, previous: &Self, index: u32) -> Option<(u32,u64,Chunk,bool)> {
        let i = index as usize;
        let modified = self.modified.contains(&i);
        if modified != previous.modified.contains(&i) { return Some(self.reconciliation_update(index)); }
        match (self.archives.get(&i), previous.archives.get(&i)) {
            (Some(current), Some(old)) if Arc::ptr_eq(current,old) => None,
            (None,None) => {
                let mask = self.chunk(i).changed_bricks(previous.chunk(i));
                (mask != 0).then(|| (index,mask,self.chunk(i).clone(),modified))
            }
            _ => {
                let mut update = self.reconciliation_update(index);
                let old = previous.reconciliation_update(index);
                update.1 = update.2.changed_bricks(&old.2);
                (update.1 != 0).then_some(update)
            }
        }
    }

    /// Two-level deterministic network digest. Only actual voxel writes
    /// invalidate cached regions; cache residency and restores do not.
    pub fn network_voxel_digest(&self) -> (u64, usize) {
        use vi_core::determinism::StateHasher;
        let mut cache=self.network_voxel_cache.lock().unwrap_or_else(|e|e.into_inner());
        cache.retain(|i,_|self.modified.contains(&(*i as usize)));
        let mut recomputed=0;
        // determinism: ok — independent region digests are combined in sorted BTreeMap order.
        for &i in &self.modified {
            cache.entry(i as u32).or_insert_with(|| {
                let mut h=StateHasher::new();
                let raw=self.chunk(i).raw_cells().unwrap_or_else(||self.archives.get(&i).map_or_else(|| {
                    let origin=self.chunk_coord(i)*CHUNK_SIZE;
                    (0..32*32*32).map(|v|self.generator.voxel(origin+IVec3::new(v%32,v/32%32,v/1024))).collect()
                }, |archive| archive.to_raw()));
                h.write_bytes(&raw);
                recomputed+=1;
                h.finish()
            });
        }
        let mut h=StateHasher::new();
        for (&index,&digest) in cache.iter() { h.write_u32(index); h.write_u64(digest); }
        (h.finish(),recomputed)
    }

    pub fn apply_simulation_updates(&mut self, updates: Vec<(u32, u64, Chunk, bool)>) {
        for (i, mask, chunk, modified) in updates {
            let index = i as usize;
            // A simulation update supersedes any asynchronous pristine detail for this chunk.
            self.archives.remove(&index);
            // The mask describes edits relative to the sender's copy. A local coarse proxy or
            // procedural silhouette never matched that copy, so every chunk has to be uploaded.
            let mask = match self.chunks.insert(index, chunk) {
                Some(Chunk::Bricked(_)) | Some(Chunk::Uniform(_)) => mask,
                _ => u64::MAX,
            };
            self.mark_resident(index);
            if modified {
                self.mark_modified(index);
            } else {
                self.modified.remove(&index);
                self.network_voxel_cache.get_mut().unwrap_or_else(|e|e.into_inner()).remove(&(index as u32));
            }
            self.mark_dirty_from(index, mask, DirtyOrigin::SIM);
        }
    }

    /// Every edited 32³ region as raw cells in x-fastest order, for a save file. Untouched
    /// regions are left out: the generator rebuilds them.
    pub fn export_edits(&self) -> Vec<(u32, Vec<MaterialId>)> {
        let mut out = Vec::with_capacity(self.modified.len());
        self.visit_edits(|index, raw| out.push((index, raw)));
        out
    }

    /// Number of edited regions included in the canonical voxel hash.
    pub fn modified_region_count(&self) -> usize { self.modified.len() }

    /// Visit the same canonical ordered byte stream as `export_edits`, one
    /// region at a time. Hashing does not need to retain a whole world's raw edits.
    pub fn visit_edits(&self, mut visit: impl FnMut(u32, Vec<MaterialId>)) {
        let mut indices: Vec<_> = self.modified.iter().copied().collect();
        indices.sort_unstable();
        for i in indices {
            let raw = self.chunk(i).raw_cells().unwrap_or_else(|| {
                match self.archives.get(&i) {
                    Some(archive) => archive.to_raw(),
                    // NOTE: an edit is never dropped without an archive; fall back to the
                    // generator so a missing archive cannot corrupt the save.
                    None => {
                        let origin = self.chunk_coord(i) * CHUNK_SIZE;
                        (0..32 * 32 * 32)
                            .map(|v| self.generator.voxel(origin + IVec3::new(v % 32, v / 32 % 32, v / 1024)))
                            .collect()
                    }
                }
            });
            visit(i as u32, raw);
        }
    }

    /// Installs regions saved by [`Self::export_edits`] as cold archives behind coarse proxies,
    /// so loading costs no meshing until they come into view. The mass ledger is not touched:
    /// it is restored separately with the moon's body. Loading is not a contact or voxel edit,
    /// so restored loose matter stays asleep until touched or edited.
    pub fn import_edits(&mut self, edits: Vec<(u32, Vec<MaterialId>)>) {
        for (i, raw) in edits {
            let index = i as usize;
            if index >= self.chunk_count() || raw.len() != 32 * 32 * 32 {
                log::warn!("skipping saved region {i}: outside this world or malformed");
                continue;
            }
            let raw: Box<[MaterialId; 32 * 32 * 32]> = raw.into_boxed_slice().try_into().expect("checked length");
            let archive = Archive::from_raw(raw);
            let restored = archive.restore();
            let coarse = restored.coarse_proxy();
            self.chunks.insert(index, Chunk::Coarse(coarse));
            self.archives.insert(index, Arc::new(archive));
            self.mark_modified(index);
            self.mark_resident(index);
            self.mark_dirty(index, u64::MAX);
        }
    }

    /// Install validated, shared disk DAG roots as cold storage. Exact Brickmap regions are
    /// restored only on demand. Spatial archives own independent roots and never mutate the DAG.
    pub fn import_svdag(&mut self, data: Arc<crate::svdag::Svdag>) -> Result<()> {
        data.validate(self.chunk_count())?;
        for &(id, root) in data.roots() {
            let index = id as usize;
            let coarse = Box::new(data.coarse(root));
            self.chunks.insert(index, Chunk::Coarse(coarse));
            self.archives.insert(
                index,
                Arc::new(Archive::Dag {
                    data: data.clone(),
                    root,
                }),
            );
            self.mark_modified(index);
            self.mark_resident(index);
            self.mark_dirty(index, u64::MAX);
        }
        Ok(())
    }

    /// Approximate memory held by chunk storage, bytes.
    pub fn heap_bytes(&self) -> usize {
        self.chunks.values().map(Chunk::heap_bytes).sum::<usize>()
            + self.chunks.capacity() * (std::mem::size_of::<Chunk>() + 16)
            + self
                .archives
                .values()
                .map(|archive| archive.heap_bytes())
                .sum::<usize>()
            + self.generator.heap_bytes()
    }
}

/// Mean density of the intact moon by radius, measured along evenly spread directions. The
/// result is the spherically symmetric reference the mass ledger deviates from.
fn measure_profile(
    generator: &Generator,
    materials: &MaterialRegistry,
    voxel_m: f32,
) -> MassProfile {
    // Shells of 4 voxels (10 cm) are far finer than any feature the ledger resolves.
    const STEP: f32 = 4.0;
    let extent = (generator.height_range_global().1 + 8.0).ceil();
    let shells = (extent / STEP) as usize;
    let center = generator.center();
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let dirs: Vec<Vec3> = (0..PROFILE_DIRECTIONS)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / PROFILE_DIRECTIONS as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let a = golden * i as f32;
            Vec3::new(a.cos() * r, y, a.sin() * r)
        })
        .collect();
    let density: Vec<f32> = (0..shells)
        .into_par_iter()
        .map(|i| {
            let r = (i as f32 + 0.5) * STEP;
            let sum: f32 = dirs
                .iter()
                .map(|&d| {
                    let p = (center + d * r).floor().as_ivec3();
                    materials.get(generator.voxel(p)).density
                })
                .sum();
            sum / dirs.len() as f32
        })
        .collect();
    MassProfile::from_shells(density, STEP, voxel_m)
}

#[cfg(test)]
mod hash_tests {
    use super::*;
    use vi_core::determinism::StateHasher;

    #[test]
    fn prediction_forks_share_cold_edits_and_correction_dirties_only_changed_bricks() {
        let mut world = crate::test_util::small_world(96);
        world.import_edits(vec![(1, vec![7;32768])]);
        let mut fork = world.simulation_snapshot();
        assert!(Arc::ptr_eq(&world.archives[&1], &fork.archives[&1]));
        assert!(fork.reconciliation_delta(&world,1).is_none());
        fork.materialize(1);
        assert!(fork.reconciliation_delta(&world,1).is_none());
        fork.chunks.get_mut(&1).unwrap().set(9,17,25,1);
        let (_,mask,chunk,modified) = fork.reconciliation_delta(&world,1).unwrap();
        assert_eq!(mask, 1u64 << crate::chunk::brick_index(9,17,25));
        assert!(modified);
        assert_eq!(chunk.get(9,17,25),Some(1));
        assert_eq!(world.archives[&1].get(9,17,25),7);
        assert_eq!(world.export_edits()[0].1,vec![7;32768]);
    }

    #[test]
    fn dense_cave_drill_fork_preserves_exact_edits_mass_wake_hash_and_archive() {
        let mut world=crate::test_util::small_world(96);
        let rock=world.materials().require("breccia").unwrap();
        let sand=world.materials().require("regolith").unwrap();
        let index=1usize;
        let origin=world.chunk_coord(index)*CHUNK_SIZE;
        let cells=[IVec3::new(10,11,12),IVec3::new(18,11,12)];
        let mut raw:Vec<_>=(0..32768).map(|i|if i%3==0{sand}else{rock}).collect();
        for c in cells {raw[(c.x+c.y*32+c.z*1024) as usize]=rock;}
        let prepare=|world:&mut VoxelWorld| {
            world.import_edits(vec![(index as u32,raw.clone())]);world.materialize(index);
            world.drain_dirty();world.drain_wake_bricks();world.network_voxel_digest().0
        };
        let initial_hash=prepare(&mut world);
        let initial_mass=world.body.ledger().mass();
        let mut fork=world.simulation_snapshot();
        let mut independent=crate::test_util::small_world(96);
        assert_eq!(prepare(&mut independent),initial_hash);
        assert_eq!(fork.network_voxel_digest(),(initial_hash,0));
        let launches=[(origin+cells[0],Vec3::Y*2.0),(origin+cells[1],Vec3::X*2.0)];
        let a=fork.spawn_granular_from_voxels(&launches,2);
        let b=independent.spawn_granular_from_voxels(&launches,2);
        assert_eq!(a.voxels(),2);
        assert_eq!((a.grains,a.batched,a.in_place,a.source_kg.to_bits()),(b.grains,b.batched,b.in_place,b.source_kg.to_bits()));
        assert_eq!(fork.export_grains(),independent.export_grains());
        assert_eq!(fork.export_edits(),independent.export_edits());
        assert_eq!(fork.body.ledger().mass().to_bits(),independent.body.ledger().mass().to_bits());
        assert!(fork.body.ledger().mass()<initial_mass);
        assert_eq!(world.body.ledger().mass().to_bits(),initial_mass.to_bits());
        let mask=cells.into_iter().fold(0u64,|m,c|m|(1<<crate::chunk::brick_index(c.x,c.y,c.z)));
        assert_eq!(fork.drain_dirty(),vec![(index as u32,mask)]);
        assert_eq!(independent.drain_dirty(),vec![(index as u32,mask)]);
        assert_eq!(fork.drain_wake_bricks(),independent.drain_wake_bricks());
        let delta=fork.reconciliation_delta(&world,index as u32).unwrap();
        assert_eq!(delta.1,mask);assert!(delta.3);
        assert_eq!(world.export_edits(),vec![(index as u32,raw)]);
        assert_eq!(world.network_voxel_digest(),(initial_hash,0));
        let digest=fork.network_voxel_digest();
        assert_eq!(digest.1,1);
        assert_eq!(digest,independent.network_voxel_digest());
        let edits=fork.export_edits();
        let mut restored=crate::test_util::small_world(96);
        restored.import_edits(edits.clone());
        assert_eq!(restored.export_edits(),edits);
        assert_eq!(restored.network_voxel_digest().0,digest.0);
        restored.materialize(index);
        assert_eq!(restored.export_edits(),edits);
        assert_eq!(restored.network_voxel_digest().0,digest.0);
        assert_eq!(fork.chunk(index).changed_bricks(restored.chunk(index)),0);
    }

    #[test]
    fn streamed_edits_preserve_the_old_order_and_hash_for_resident_and_cold_regions() {
        let mut world = crate::test_util::small_world(96);
        let mut chunk = Chunk::Uniform(3);
        chunk.set(7, 8, 9, 2);
        chunk.set(31, 31, 31, 1);
        let expected = vec![(1, vec![7; 32768]), (3, Archive::new(&chunk).to_raw())];
        world.chunks.insert(3, chunk);
        world.modified.insert(3);
        world.import_edits(vec![expected[0].clone()]);
        // The cold path must still read the authoritative archive, never the
        // coarse proxy or the procedural base.
        assert!(matches!(world.chunk(1), Chunk::Coarse(_)));
        assert_eq!(world.export_edits(), expected);
        let mut old = StateHasher::new();
        for (index, raw) in expected {
            old.write_u32(index);
            old.write_bytes(&raw);
        }
        let mut streamed = StateHasher::new();
        world.visit_edits(|index, raw| {
            streamed.write_u32(index);
            streamed.write_bytes(&raw);
        });
        assert_eq!(old.finish(), streamed.finish());
    }
}
