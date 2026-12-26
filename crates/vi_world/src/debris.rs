//! Loose matter in free flight: ejecta of blasts and anything else thrown off the ground.
//!
//! A flying grain is not in the voxel grid: it moves under the moon's gravity field and is drawn
//! by the renderer as a cube (see `flight.rs`). It settles back into the pile where it lands. As
//! the moon loses mass its pull weakens, so the same blast throws rock farther and higher, orbits
//! widen and the fastest grains leave the moon for good. The mass of grains in the air is cargo
//! of the moon's ledger ([`VoxelWorld::debris_cargo`]).

use std::collections::{HashMap, HashSet};

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::{MaterialId, OrientedCapsule, AIR};
use vi_moon::{Cargo, MassProfile, Orbit};

use crate::{BrickView, Flight, VoxelWorld, BRICK_SIZE};

/// Largest displacement per collision check, voxels.
const MAX_SUBSTEP: f32 = 0.5;
/// How far above the impact point a grain looks for room to settle, voxels.
const SETTLE_REACH: i32 = 6;
/// Rings of neighbouring columns tried when the impact column is full, voxels.
const SETTLE_SPREAD: i32 = 4;
const SETTLE_RETRY_TICKS: u16 = 6;
const SETTLE_CANDIDATES: usize =
    ((2 * SETTLE_SPREAD + 1) * (2 * SETTLE_SPREAD + 1) * (SETTLE_REACH + 1)) as usize;
/// Search order in the local gravity frame, shared by all impact cells.
const SETTLE_OFFSETS: [IVec3; SETTLE_CANDIDATES] = {
    let mut offsets = [IVec3::ZERO; SETTLE_CANDIDATES];
    let mut i = 0;
    let mut ring = 0i32;
    while ring <= SETTLE_SPREAD {
        let mut a = -ring;
        while a <= ring {
            let mut b = -ring;
            while b <= ring {
                if a.abs() == ring || b.abs() == ring {
                    let mut k = 0;
                    while k <= SETTLE_REACH {
                        offsets[i] = IVec3::new(a, k, b);
                        i += 1;
                        k += 1;
                    }
                }
                b += 1;
            }
            a += 1;
        }
        ring += 1;
    }
    offsets
};
/// Edge of the cells that share one evaluation of the slowly varying gravity, voxels.
const FIELD_CELL_SHIFT: i32 = 6;
/// Edge of the cells that merge grains into one cargo entry, voxels.
const CARGO_CELL_SHIFT: i32 = 8;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Grain {
    /// Render metadata. Physics and save data do not depend on shading normals.
    pub(crate) source_normal: Vec3,
    /// World voxel coordinates of the grain's centre.
    pos: Vec3,
    /// Voxels per second.
    vel: Vec3,
    /// Granular material the grain turns back into.
    material: MaterialId,
    /// Retry phase while waiting for room to settle, modulo SETTLE_RETRY_TICKS.
    waited: u16,
}

/// A tick only fills cells, so candidates already found occupied cannot become free until
/// the next automaton step. Resume each impact cell's search instead of repeating it per grain.
/// Rebuilt every tick so new free space and changes in the dynamic gravity field are observed.
struct SettleSearch {
    origin: Vec3,
    basis: Option<[Vec3; 3]>,
    cursor: usize,
}

impl SettleSearch {
    fn new(cell: IVec3) -> Self {
        Self { origin: cell.as_vec3() + Vec3::splat(0.5), basis: None, cursor: 0 }
    }
}

/// Tick-local vacancy masks. Landing only fills cells, so each mask stays exact after claims.
/// One storage tile serves many neighbouring impact searches, including their empty interiors.
#[derive(Default)]
struct SettleSpace {
    obstacles: Vec<vi_core::CollisionShape>,
    air: HashMap<IVec3, [u64; 8]>,
}

impl SettleSpace {
    fn tile(&mut self, world: &VoxelWorld, tile: IVec3) -> &[u64; 8] {
        let obstacles = &self.obstacles;
        self.air.entry(tile).or_insert_with(|| {
            let origin = tile * BRICK_SIZE;
            let center = origin.as_vec3() + Vec3::splat(BRICK_SIZE as f32 * 0.5);
            let blockers: Vec<_> = obstacles.iter().filter(|s|
                (s.center() - center).abs().cmple(s.aabb_half() + Vec3::splat(BRICK_SIZE as f32 * 0.5)).all()).collect();
            match world.brick_view(origin) {
                BrickView::Uniform(AIR) if blockers.is_empty() => [u64::MAX; 8],
                BrickView::Uniform(m) if m != AIR => [0; 8],
                view => {
                    let mut mask = [0; 8];
                    for z in 0..8 {
                        for y in 0..8 {
                            for x in 0..8 {
                                let material = match view {
                                    BrickView::Dense(data) => data[(x + y * 8 + z * 64) as usize],
                                    _ => world.get(origin + IVec3::new(x, y, z)),
                                };
                                if material == AIR && !blockers.iter().any(|s| s.overlaps_cell(origin + IVec3::new(x, y, z))) {
                                    mask[z as usize] |= 1 << (x + y * 8);
                                }
                            }
                        }
                    }
                    mask
                }
            }
        })
    }

    fn is_air(&mut self, world: &VoxelWorld, cell: IVec3) -> bool {
        let local = cell & IVec3::splat(7);
        self.tile(world, cell.div_euclid(IVec3::splat(8)))[local.z as usize]
            & (1 << (local.x + local.y * 8)) != 0
    }

    fn claim(&mut self, cell: IVec3) {
        let local = cell & IVec3::splat(7);
        if let Some(mask) = self.air.get_mut(&cell.div_euclid(IVec3::splat(8))) {
            mask[local.z as usize] &= !(1 << (local.x + local.y * 8));
        }
    }

    /// Enumerate a small vacancy set; dense space is cheaper to search in candidate order.
    fn free_cells(&mut self, world: &VoxelWorld, lo: IVec3, hi: IVec3, cells: &mut [IVec3; 16]) -> Option<usize> {
        let mut count = 0;
        let lo = lo.max(IVec3::ZERO);
        let hi = hi.min(IVec3::splat(world.size_voxels() - 1));
        let first = lo.div_euclid(IVec3::splat(8));
        let last = hi.div_euclid(IVec3::splat(8));
        for z in first.z..=last.z {
            for y in first.y..=last.y {
                for x in first.x..=last.x {
                    let tile = IVec3::new(x, y, z);
                    let a = (lo - tile * 8).max(IVec3::ZERO);
                    let b = (hi - tile * 8).min(IVec3::splat(7));
                    let row = ((1u64 << (b.x - a.x + 1)) - 1) << a.x;
                    let mask = self.tile(world, tile);
                    for iz in a.z..=b.z {
                        for iy in a.y..=b.y {
                            let mut bits = mask[iz as usize] & (row << (iy * 8));
                            while bits != 0 {
                                if count == cells.len() {
                                    return None;
                                }
                                let bit = bits.trailing_zeros() as i32;
                                bits &= bits - 1;
                                cells[count] = tile * 8 + IVec3::new(bit % 8, bit / 8, iz);
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        Some(count)
    }
}

/// Index in SETTLE_OFFSETS without scanning all preceding square rings.
fn settle_rank(a: i32, k: i32, b: i32) -> usize {
    let ring = a.abs().max(b.abs());
    let column = if ring == 0 {
        0
    } else {
        let before = (2 * ring - 1).pow(2);
        let perimeter = if a == -ring {
            b + ring
        } else if a == ring {
            6 * ring - 1 + b + ring
        } else {
            2 * ring + 1 + 2 * (a + ring - 1) + i32::from(b == ring)
        };
        before + perimeter
    };
    (column * (SETTLE_REACH + 1) + k) as usize
}

/// Counters for the HUD and tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct DebrisStats {
    pub flying: usize,
    pub landed: u64,
    /// Grains that left the world box and with it the moon's gravity.
    pub escaped: u64,
    /// Legacy counter for discarded grains. Congested grains now keep waiting instead.
    pub lost: u64,
}

/// What happened to a grain during one step.
/// An independent ballistic query. Gravity is sampled by the existing CPU world field;
/// the accelerator integrates velocity and sweeps against a 24³ exact occupancy tile.
#[derive(Clone, Copy, Debug)]
pub struct GrainFlightQuery {
    pub position: [f32; 4], // xyz, dt
    pub velocity: [f32; 4],
    pub velocity_delta: [f32; 4], // xyz, world size
    pub tile: [i32; 4], // xyz origin, index into packed occupancy
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrainFlightFate { Flying, Land, Escape }

#[derive(Clone, Copy, Debug)]
pub struct GrainFlightAnswer {
    pub position: Vec3,
    pub velocity: Vec3,
    pub fate: GrainFlightFate,
}

/// Accelerator may return None for any query or the entire batch. The CPU
/// commits no world or grain changes until a complete, validated reply arrives.
pub trait GrainFlightAccelerator {
    fn available(&self)->bool { true }
    /// A bounded rotating range avoids scanning every particle merely to decide
    /// whether the optional GPU path is useful this tick.
    fn candidate_range(&mut self, total: usize) -> std::ops::Range<usize> { 0..total.min(GPU_MAX_GRAINS) }
    fn observe_preparation(&mut self, _elapsed: std::time::Duration, _scanned: usize, _grains: usize, _tiles: usize) {}
    fn integrate(&mut self, queries: &[GrainFlightQuery], occupancy: &[u32]) -> Option<Vec<Option<GrainFlightAnswer>>>;
}

const GPU_TILE_WORDS: usize = 27 * 16;
const GPU_MIN_GRAINS: usize = 1024;
const GPU_MAX_GRAINS: usize = 32768;
const GPU_MAX_TILES: usize = 128;

fn pack_grain_tile(world: &VoxelWorld, origin: IVec3, packed: &mut Vec<u32>) -> bool {
    let begin=packed.len();
    for z in 0..3 { for y in 0..3 { for x in 0..3 {
        let start = origin + IVec3::new(x,y,z)*8;
        let mut words = [0u32;16];
        match world.brick_view(start) {
            BrickView::Uniform(AIR) => {},
            BrickView::Uniform(_) => words.fill(u32::MAX),
            BrickView::Dense(cells) => {
                for (i,&material) in cells.iter().enumerate() {
                    if material != AIR { words[i/32] |= 1 << (i%32); }
                }
            }
            // Do not force cold procedural/archive detail into a GPU batch.
            // CPU collision reads those exact voxels on demand instead.
            BrickView::Unknown => { packed.truncate(begin); return false; }
        }
        packed.extend(words);
    } } }
    true
}

#[derive(Debug, PartialEq)]
enum Fate {
    Flying,
    SuitHit(f32),
    /// Hit something at `pos`; settle into the pile there.
    Land,
    /// Left the world box.
    Escape,
}

/// Integrate one exact CPU trajectory against immutable terrain/colliders.
/// Once a substep entered a clear cell, later substeps in that same cell
/// cannot encounter new terrain or enter a suit collider. Keep repeated float
/// additions exactly as before; only the redundant occupancy query is skipped.
fn integrate_grain_cpu(world: &VoxelWorld, grain: &mut Grain, velocity_delta: Vec3, dt: f32,
    voxel_m: f32, grain_obstacles: &[vi_core::CollisionShape], buildings: &[vi_core::CollisionShape],
    mut blocked: impl FnMut(IVec3) -> bool) -> Fate {
    grain.vel += velocity_delta;
    let travel = grain.vel * dt;
    let steps = (travel.length() / MAX_SUBSTEP).ceil().max(1.0) as u32;
    let sub = travel / steps as f32;
    let mut last_clear = None;
    for _ in 0..steps {
        let next = grain.pos + sub;
        let cell = next.floor().as_ivec3();
        if last_clear == Some(cell) {
            grain.pos = next;
            continue;
        }
        if !world.in_bounds(cell) { return Fate::Escape; }
        if grain_obstacles.iter().any(|shape| shape.overlaps_cell(cell)
            && !shape.overlaps_cell(grain.pos.floor().as_ivec3())) {
            let mass = world.materials().get(grain.material).density * 1000.0 * voxel_m.powi(3);
            let speed_squared = (grain.vel * voxel_m).length_squared();
            // Slow soil from footsteps and digging is a rustle, not a suit strike.
            let energy = if speed_squared >= 4.0 {
                0.5 * mass * speed_squared * (1.0 - 0.25_f32.powi(2))
            } else { 0.0 };
            grain.vel *= -0.25;
            return Fate::SuitHit(energy);
        }
        if blocked(cell) || buildings.iter().any(|s| s.overlaps_cell(cell)) { return Fate::Land; }
        last_clear = Some(cell);
        grain.pos = next;
    }
    Fate::Flying
}

impl VoxelWorld {
    /// Throws a grain of granular `material` from `cell` at `velocity` m/s (relative to the
    /// ground). The caller has already emptied the cell, so the grain's mass is cargo.
    pub fn launch_grain(&mut self, cell: IVec3, material: MaterialId, velocity: Vec3) {
        self.launch_grain_with_normal(cell, material, velocity, Vec3::ZERO);
    }

    /// Shade the grain with a world-space normal sampled before its source was removed.
    pub fn launch_grain_with_normal(&mut self, cell: IVec3, material: MaterialId, velocity: Vec3, source_normal: Vec3) {
        let voxel_m = self.body.voxel_m();
        self.grains.push(Grain { pos: cell.as_vec3() + Vec3::splat(0.5), vel: velocity / voxel_m, material, waited: 0, source_normal });
        self.debris_stats.flying = self.grain_count();
    }

    /// Estimate the outward normal from the solid-to-air boundary around a source voxel.
    /// Use the caller's outward direction if no boundary is resolved.
    pub fn grain_source_normal(&self, cell: IVec3, fallback: Vec3) -> Vec3 {
        let gradient = [IVec3::X, IVec3::Y, IVec3::Z].map(|axis| {
            ((self.get(cell - axis) != AIR) as i32 - (self.get(cell + axis) != AIR) as i32) as f32
        });
        Vec3::from_array(gradient).normalize_or(fallback.normalize_or_zero())
    }

    /// Launches grains from distinct empty cells, skipping cells occupied by matter already
    /// flying or launched by this batch. Returns whether each grain entered flight.
    pub fn launch_grains(&mut self, grains: impl IntoIterator<Item = (IVec3, MaterialId, Vec3)>) -> Vec<bool> {
        let mut occupied: HashSet<IVec3> = self.grains.iter().map(|grain| grain.pos.floor().as_ivec3()).collect();
        let mut launched = Vec::new();
        for (cell, material, velocity) in grains {
            if !self.in_bounds(cell) || self.get(cell) != AIR || !occupied.insert(cell) {
                launched.push(false);
                continue;
            }
            let voxel_m = self.body.voxel_m();
            self.grains.push(Grain { pos: cell.as_vec3() + Vec3::splat(0.5), vel: velocity / voxel_m, material, waited: 0, source_normal: Vec3::ZERO });
            launched.push(true);
        }
        self.debris_stats.flying = self.grain_count();
        launched
    }

    /// Launches up to `limit` grains, trying later cells when earlier ones are occupied.
    pub fn launch_grains_up_to(&mut self, grains: impl IntoIterator<Item = (IVec3, MaterialId, Vec3)>, limit: usize) -> usize {
        let mut occupied: HashSet<IVec3> = self.grains.iter().map(|grain| grain.pos.floor().as_ivec3()).collect();
        let voxel_m = self.body.voxel_m();
        let mut launched = 0;
        for (cell, material, velocity) in grains {
            if launched == limit { break; }
            if !self.in_bounds(cell) || self.get(cell) != AIR || !occupied.insert(cell) { continue; }
            self.grains.push(Grain { pos: cell.as_vec3() + Vec3::splat(0.5), vel: velocity / voxel_m, material, waited: 0, source_normal: Vec3::ZERO });
            launched += 1;
        }
        self.debris_stats.flying = self.grain_count();
        launched
    }

    /// Takes the grains in flight within `radius` voxels of `center` out of the air and returns
    /// their materials. Their mass stays cargo: the caller holds it now.
    pub fn catch_grains(&mut self, center: Vec3, radius: f32) -> Vec<MaterialId> {
        self.catch_grains_with_positions(center, radius)
            .into_iter()
            .map(|(_, material)| material)
            .collect()
    }

    /// Takes nearby grains out of the air and returns their positions and materials, so a
    /// receiving machine can draw their last visible flight into its intake.
    pub fn catch_grains_with_positions(
        &mut self,
        center: Vec3,
        radius: f32,
    ) -> Vec<(Vec3, MaterialId)> {
        let r2 = radius * radius;
        self.catch_grains_where(usize::MAX, |pos| pos.distance_squared(center) <= r2)
    }

    /// Takes at most `limit` grains within an intake, retaining the rest in flight.
    /// The caller takes ownership of their mass, just like a spherical intake above.
    pub fn catch_grains_where(
        &mut self,
        limit: usize,
        inside: impl Fn(Vec3) -> bool,
    ) -> Vec<(Vec3, MaterialId)> {
        self.catch_grains_matching(limit, |position, _| inside(position))
    }

    /// Only accepted grains leave the world; permits per-resource intake limits.
    pub fn catch_grains_matching(&mut self, limit: usize, mut accepts: impl FnMut(Vec3, MaterialId) -> bool) -> Vec<(Vec3, MaterialId)> {
        let mut caught = self.catch_sand_balls(limit, &mut accepts);
        self.grains.retain(|g| {
            let near = caught.len() < limit && accepts(g.pos, g.material);
            if near {
                caught.push((g.pos, g.material));
            }
            !near
        });
        self.debris_stats.flying = self.grain_count();
        caught
    }

    /// Vacuum-specific airborne intake. Test visibility once per coherent
    /// portion, then reserve actual material units before shrinking it. The
    /// intake visuals can start at its centre; the physical lattice need not
    /// be generated and sorted just to take a few units. Individual grains
    /// retain their own exact positions. Solid rigid fragments are separate.
    /// A reservation rejection must be monotonic within this operation.
    pub fn catch_airborne_intake(&mut self, limit: usize,
        mut visible: impl FnMut(&Self, Vec3) -> bool,
        mut reserve: impl FnMut(MaterialId) -> bool) -> Vec<(Vec3, MaterialId)> {
        if limit == 0 { return Vec::new(); }
        let mut caught = Vec::new();
        // Intake reservations only consume capacity, so once a material is
        // refused it cannot become available later in the same operation.
        // Skip expensive visibility rays for that material in a dense cloud.
        let mut refused = [false; 256];
        let mut balls = std::mem::take(&mut self.sand_balls);
        for ball in &mut balls {
            if caught.len() == limit { break; }
            if ball.count == 0 || refused[ball.material as usize] || !self.materials.is_granular(ball.material) || !visible(self,ball.pos) { continue; }
            let before = caught.len();
            // No lattice expansion for intake: reserve each exact voxel of
            // cargo, then change the count and radius once for the portion.
            let room = (limit-caught.len()).min(ball.count as usize);
            for _ in 0..room {
                if !reserve(ball.material) { refused[ball.material as usize] = true; break; }
                caught.push((ball.pos,ball.material));
            }
            let removed = (caught.len()-before) as u32;
            if removed != 0 {
                ball.count -= removed;
                if ball.count != 0 { ball.retarget(); }
            }
        }
        balls.retain(|b| b.count != 0);
        self.sand_balls = balls;
        if caught.len() < limit {
            let mut grains = std::mem::take(&mut self.grains);
            grains.retain(|grain| {
                if caught.len() >= limit || refused[grain.material as usize] || !self.materials.is_granular(grain.material)
                    || !visible(self,grain.pos) { return true; }
                if !reserve(grain.material) { refused[grain.material as usize] = true; return true; }
                caught.push((grain.pos,grain.material));
                false
            });
            self.grains = grains;
        }
        self.debris_stats.flying = self.grain_count();
        caught
    }

    /// Grains in flight.
    pub fn grain_count(&self) -> usize {
        self.grains.len() + self.sand_balls.iter().map(|b| b.count as usize).sum::<usize>()
    }

    /// Counts of hashed debris objects, without exporting their contents.
    pub fn debris_profile_counts(&self) -> (usize,usize) {
        (self.grains.len(), self.sand_balls.len())
    }

    /// Diagnostics in SI units: mass, kinetic energy, sum of scalar grain momenta.
    /// Evaluated on demand, outside the normal simulation tick.
    pub fn debris_kinetics(&self) -> (f64, f64, f64) {
        let voxel_m = self.body.voxel_m() as f64;
        self.grains.iter().fold(self.sand_ball_kinetics(), |(mass, energy, momentum), grain| {
            let kg = self.materials().get(grain.material).density as f64 * 1000.0 * voxel_m.powi(3);
            let speed = grain.vel.length() as f64 * voxel_m;
            (mass + kg, energy + 0.5 * kg * speed * speed, momentum + kg * speed)
        })
    }

    pub fn debris_stats(&self) -> DebrisStats {
        self.debris_stats
    }

    /// Advances every grain by `dt` seconds and records each one's motion as a one-tick flight
    /// for the renderer.
    pub fn step_debris(&mut self, dt: f32) {
        self.step_debris_with_obstacles(dt, &[]);
    }

    /// Bounce debris off suit colliders; return the strongest audible hit in joules.
    /// Grains remain in flight and keep their material and mass.
    pub fn step_debris_with_obstacles(&mut self, dt: f32, obstacles: &[vi_core::CollisionShape]) -> f32 {
        self.step_debris_with_contacts(dt, obstacles, &[])
    }

    /// Machine colliders stop matter without producing a suit-hit sound.
    pub fn step_debris_with_contacts(&mut self, dt: f32, obstacles: &[vi_core::CollisionShape],
        buildings: &[vi_core::CollisionShape]) -> f32 {
        self.step_debris_with_collision_sets(dt, obstacles, obstacles, buildings)
    }

    /// Player capsules are deliberately non-colliding for all loose matter. Kept for
    /// callers that already supply a single player capsule.
    pub fn step_debris_with_ball_contacts(&mut self, dt: f32, player: Option<OrientedCapsule>,
        buildings: &[vi_core::CollisionShape]) -> f32 {
        self.step_debris_with_all_ball_contacts(dt, player.as_slice(), buildings)
    }

    /// Terrain and building impacts are identical regardless of active player capsules.
    /// Neither coherent portions nor individual grains collide with players.
    pub fn step_debris_with_all_ball_contacts(&mut self, dt: f32, _players: &[OrientedCapsule],
        buildings: &[vi_core::CollisionShape]) -> f32 {
        self.step_debris_with_collision_sets(dt, &[], &[], buildings)
    }

    pub fn step_debris_accelerated(&mut self, dt: f32, buildings: &[vi_core::CollisionShape], accelerator: &mut dyn GrainFlightAccelerator) -> f32 {
        self.step_debris_impl(dt, &[], &[], buildings, Some(accelerator))
    }

    fn step_debris_with_collision_sets(&mut self, dt: f32,
        grain_obstacles: &[vi_core::CollisionShape], ball_obstacles: &[vi_core::CollisionShape],
        buildings: &[vi_core::CollisionShape]) -> f32 {
        self.step_debris_impl(dt, grain_obstacles, ball_obstacles, buildings, None)
    }

    fn step_debris_impl(&mut self, dt: f32,
        grain_obstacles: &[vi_core::CollisionShape], ball_obstacles: &[vi_core::CollisionShape],
        buildings: &[vi_core::CollisionShape], accelerator: Option<&mut dyn GrainFlightAccelerator>) -> f32 {
        if self.grains.is_empty() {
            self.step_sand_balls(dt, ball_obstacles, buildings);
            self.debris_stats.flying = self.grain_count();
            return 0.0;
        }
        let voxel_m = self.body.voxel_m();
        let mut grains = std::mem::take(&mut self.grains);

        // The slowly varying part of gravity is evaluated once per cell of grains.
        let key = |p: Vec3| p.floor().as_ivec3() >> FIELD_CELL_SHIFT;
        let mut cells: Vec<IVec3> = grains.iter().map(|g| key(g.pos)).collect();
        cells.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        cells.dedup();
        let deviation: HashMap<IVec3, Vec3> = {
            let body = &self.body;
            let half = (1 << (FIELD_CELL_SHIFT - 1)) as f32;
            cells
                .par_iter()
                .map(|&c| (c, body.deviation_at((c << FIELD_CELL_SHIFT).as_vec3() + Vec3::splat(half))))
                .collect()
        };

        // Shared broad phase: never scan every building for every grain/substep.
        let travel_reach = grains.iter().map(|g| g.vel.length() * dt).fold(0.0_f32, f32::max)
            + 1.0 + self.body.reference_gravity() / voxel_m * dt * dt;
        let gather_buildings = |&c: &IVec3| {
            let half = (1 << (FIELD_CELL_SHIFT - 1)) as f32;
            let center = (c << FIELD_CELL_SHIFT).as_vec3() + Vec3::splat(half);
            let shapes = buildings.iter().copied().filter(|shape|
                (shape.center() - center).abs().cmple(shape.aabb_half() + Vec3::splat(half + travel_reach)).all()).collect();
            (c, shapes)
        };
        // Independent spatial bins can be prepared concurrently; their map is
        // looked up by key, never used to order authoritative writes.
        let building_cells: HashMap<IVec3,Vec<vi_core::CollisionShape>>=if cells.len()>=16 { cells.par_iter().map(gather_buildings).collect() } else {cells.iter().map(gather_buildings).collect()};
        let before: Vec<Vec3> = grains.iter().map(|g| g.pos).collect();
        let world: &VoxelWorld = self;
        let gravity_delta = |grain: &Grain| {
            let g = world.body.sphere_gravity().at(world.body.center(), grain.pos)
                + deviation[&key(grain.pos)] + world.body.artificial_at(grain.pos);
            g / voxel_m * dt
        };
        // Only dense, short swept paths without building/suit colliders belong to
        // the GPU slice. Packing tiles is bounded and avoids expanding the whole moon.
        let mut gpu_answers = Vec::new();
        if let Some(accelerator) = accelerator.filter(|a| a.available() && grain_obstacles.is_empty() && grains.len() >= GPU_MIN_GRAINS) {
            // determinism: ok — only opt-in local GPU, unreachable during multiplayer/replay.
            let pack_started=std::time::Instant::now();
            let range = accelerator.candidate_range(grains.len());
            let start = range.start.min(grains.len());
            let end = range.end.clamp(start, grains.len()).min(start.saturating_add(GPU_MAX_GRAINS));
            let candidates: Vec<_> = grains[start..end].par_iter().enumerate().filter_map(|(offset,grain)| {
                let cell = grain.pos.floor().as_ivec3();
                if !building_cells[&key(grain.pos)].is_empty() || !world.in_bounds(cell) { return None; }
                let origin = cell.div_euclid(IVec3::splat(8))*8-IVec3::splat(8);
                Some((start+offset,origin))
            }).collect();
            let mut counts = HashMap::<IVec3,usize>::new();
            for &(_,origin) in &candidates { *counts.entry(origin).or_default() += 1; }
            // determinism: ok — exact integer sum independent of iteration order.
            let dense_count:usize=counts.values().filter(|&&count|count>=64).sum();
            let mut packed=Vec::new(); let mut queries=Vec::new(); let mut indices=Vec::new();
            let mut tiles=HashMap::<IVec3,i32>::new();
            // A GPU probe may not consume the tick before dispatch; this is an
            // experimental single-player-only wall-clock choice, not protocol state.
            for (attempt,(index,origin)) in candidates.into_iter().enumerate() {
                if dense_count < GPU_MIN_GRAINS || (!cfg!(test) && attempt % 32 == 0 && pack_started.elapsed()>=std::time::Duration::from_millis(2)) { break; }
                if queries.len() == GPU_MAX_GRAINS { break; }
                if counts[&origin] < 64 { continue; }
                // Calculate expensive gravity only for dense candidate tiles.
                let grain = &grains[index];
                let dv = gravity_delta(grain);
                let travel = (grain.vel + dv)*dt;
                if !travel.is_finite() || travel.length() > 7.0 { continue; }
                let tile = if let Some(&tile)=tiles.get(&origin) { tile } else {
                    let tile=(packed.len()/GPU_TILE_WORDS) as i32;
                    if tile as usize == GPU_MAX_TILES { continue; }
                    let tile=if pack_grain_tile(world,origin,&mut packed) {tile} else {-1};
                    tiles.insert(origin,tile); tile
                };
                if tile<0 {continue;}
                queries.push(GrainFlightQuery { position:grain.pos.extend(dt).to_array(), velocity:grain.vel.extend(0.0).to_array(),
                    velocity_delta:dv.extend(world.size_voxels() as f32).to_array(), tile:[origin.x,origin.y,origin.z,tile] });
                indices.push(index);
            }
            debug_assert_eq!(packed.len()%GPU_TILE_WORDS,0);
            accelerator.observe_preparation(pack_started.elapsed(),end-start,queries.len(),packed.len()/GPU_TILE_WORDS);
            if accelerator.available() && queries.len() >= GPU_MIN_GRAINS {
                if let Some(answers)=accelerator.integrate(&queries,&packed).filter(|a| a.len()==queries.len()) {
                    gpu_answers.resize(grains.len(),None);
                    for (index,answer) in indices.into_iter().zip(answers) {
                        gpu_answers[index]=answer.filter(|a| a.position.is_finite() && a.velocity.is_finite() && world.in_bounds(a.position.floor().as_ivec3()));
                    }
                }
            }
        }
        // Integrate grains independently: collisions are against world/buildings only, never
        // against every other fragment, so the fragment pass stays linear in voxel count.
        let fates: Vec<Fate> = grains
            .par_iter_mut()
            .enumerate()
            .map(|(index,grain)| {
                if let Some(Some(answer))=gpu_answers.get(index) {
                    grain.pos=answer.position; grain.vel=answer.velocity;
                    return match answer.fate { GrainFlightFate::Flying=>Fate::Flying, GrainFlightFate::Land=>Fate::Land, GrainFlightFate::Escape=>Fate::Escape };
                }
                let buildings = &building_cells[&key(grain.pos)];
                let delta = gravity_delta(grain);
                integrate_grain_cpu(world, grain, delta, dt, voxel_m, grain_obstacles, buildings,
                    |cell| blocks(world, cell))
            })
            .collect();

        let mut impact_energy = 0.0_f32;
        let mut stats = self.debris_stats;
        let mut settling = HashMap::new();
        let mut space = SettleSpace { obstacles: buildings.to_vec(), ..Default::default() };
        let flight_start = self.flights.len();
        let mut outcomes = fates.into_iter().zip(before);
        // The integration pass already mutates each grain independently. Reuse
        // that very allocation, retaining survivors in the original order;
        // no duplicate full Grain results array or extra flying array. Ordered
        // settlement still sees precisely the prior grain's terrain writes.
        grains.retain_mut(|grain| {
            let (fate, before) = outcomes.next().expect("one fate per grain");
            match fate {
                Fate::SuitHit(energy) => {
                    impact_energy = impact_energy.max(energy);
                    self.push_airborne_flight(before - Vec3::splat(0.5), grain.pos - Vec3::splat(0.5), grain.material, grain.source_normal);
                    true
                }
                Fate::Flying => {
                    self.push_airborne_flight(before - Vec3::splat(0.5), grain.pos - Vec3::splat(0.5), grain.material, grain.source_normal);
                    true
                }
                // A waiting grain retries only every few ticks: the search is the costly part,
                // and the pile needs a few automaton steps to make room anyway.
                Fate::Land if grain.waited != 0 => {
                    grain.vel = Vec3::ZERO;
                    grain.waited = (grain.waited + 1) % SETTLE_RETRY_TICKS;
                    true
                }
                Fate::Land => {
                    let cell = grain.pos.floor().as_ivec3();
                    // The usual impact still has its last free cell. Avoid allocating search
                    // state and decoding a whole vacancy tile for this single write.
                    if self.in_bounds(cell) && self.get(cell) == AIR
                        && !building_cells[&key(before)].iter().any(|s| s.overlaps_cell(cell))
                        && self.set(cell, grain.material) {
                        space.claim(cell);
                        stats.landed += 1;
                        return false;
                    }
                    let search = settling.entry(cell).or_insert_with(|| SettleSearch::new(cell));
                    if self.settle(grain.material, search, &mut space) {
                        stats.landed += 1;
                        false
                    } else {
                        // Waiting material remains cargo until it can rejoin the pile.
                        grain.vel = Vec3::ZERO;
                        grain.waited = 1;
                        true
                    }
                }
                Fate::Escape => {
                    self.escape(grain, voxel_m);
                    stats.escaped += 1;
                    false
                }
            }
        });
        debug_assert!(outcomes.next().is_none());
        stats.flying = grains.len() + self.sand_balls.iter().map(|b| b.count as usize).sum::<usize>();
        self.debris_stats = stats;
        self.grains = grains;
        if self.flights.len() != flight_start { self.flights_version += 1; }
        self.step_sand_balls(dt, ball_obstacles, buildings);
        self.debris_stats.flying = self.grain_count();
        impact_energy
    }

    #[inline]
    fn push_airborne_flight(&mut self, from: Vec3, to: Vec3, material: MaterialId, source_normal: Vec3) {
        self.flights.push(Flight { from, to, material, age: 0, duration: 1,
            hides_destination: false, tag: 0, radius: 0.0, source_normal });
    }

    /// Transfer a coherent portion's exact ordered lattice directly into the
    /// grain and flight buffers. No intermediate fragments or import tuple
    /// arrays are required at the moment a large portion bursts.
    pub(crate) fn import_grain_burst(&mut self, material: MaterialId, count: usize, dt: f32,
        samples: impl Iterator<Item=(Vec3,Vec3)>) {
        self.grains.reserve(count);
        self.flights.reserve(count);
        let flight_start = self.flights.len();
        for (pos, vel) in samples {
            let corner = pos - Vec3::splat(0.5);
            self.push_airborne_flight(corner, corner + vel * dt, material, Vec3::ZERO);
            self.grains.push(Grain { pos, vel, material, waited: 0, source_normal: Vec3::ZERO });
        }
        debug_assert_eq!(self.flights.len() - flight_start,count);
        if self.flights.len() != flight_start { self.flights_version += 1; }
        self.debris_stats.flying = self.grain_count();
    }

    /// Grains in flight as (centre, velocity voxels/s, material), for a save file.
    pub fn export_individual_grains(&self) -> Vec<(Vec3, Vec3, MaterialId)> {
        self.grains.iter().map(|g| (g.pos, g.vel, g.material)).collect()
    }

    /// Expanded material census, including coherent portions.
    pub fn export_grains(&self) -> Vec<(Vec3, Vec3, MaterialId)> {
        self.grains.iter().map(|g| (g.pos, g.vel, g.material))
            .chain(self.export_ball_grains()).collect()
    }

    /// Puts saved grains back in flight; see [`Self::export_grains`].
    pub fn import_grains(&mut self, grains: &[(Vec3, Vec3, MaterialId)]) {
        self.grains.extend(grains.iter().map(|&(pos, vel, material)| Grain { pos, vel, material, waited: 0, source_normal: Vec3::ZERO }));
        self.debris_stats.flying = self.grain_count();
    }

    /// Drops every grain in flight straight along the local gravity onto the ground below it
    /// and settles it there at once, so a save does not have to keep matter in the air.
    /// Grains with no ground under them (or no room in the pile) stay in flight. Returns the
    /// number that settled. Coherent portions keep flying until collision.
    pub fn settle_grains_now(&mut self) -> usize {
        /// Longest drop searched, voxels.
        const MAX_DROP: i32 = 4096;
        let grains = std::mem::take(&mut self.grains);
        let mut flying = Vec::new();
        let mut settling = HashMap::new();
        let mut space = SettleSpace::default();
        let mut landed = 0;
        for grain in grains {
            let down = -self.up_at(grain.pos);
            let mut pos = grain.pos;
            let mut ground = None;
            for _ in 0..MAX_DROP * 2 {
                let next = pos + down * MAX_SUBSTEP;
                let cell = next.floor().as_ivec3();
                if !self.in_bounds(cell) {
                    break;
                }
                if blocks(self, cell) {
                    ground = Some(pos.floor().as_ivec3());
                    break;
                }
                pos = next;
            }
            let Some(cell) = ground else {
                flying.push(grain);
                continue;
            };
            if self.get(cell) == AIR && self.set(cell, grain.material) {
                space.claim(cell);
                landed += 1;
                continue;
            }
            let search = settling.entry(cell).or_insert_with(|| SettleSearch::new(cell));
            if self.settle(grain.material, search, &mut space) {
                landed += 1;
            } else {
                flying.push(grain);
            }
        }
        self.debris_stats.landed += landed as u64;
        self.debris_stats.flying = flying.len();
        self.grains = flying;
        landed
    }

    /// Orbit the grain at `index` is on under the moon's gravity as it is now.
    pub fn grain_orbit(&self, index: usize) -> Option<Orbit> {
        let g = self.grains.get(index)?;
        Some(self.body.orbit_of(g.pos, g.vel * self.body.voxel_m()))
    }

    /// Mass of the grains in the air, which the ledger cannot see (they are not in the grid), as
    /// cargo. Grains are merged per cell of the world, so the list stays short.
    pub fn debris_cargo(&self) -> Vec<Cargo> {
        let voxel = (self.body.voxel_m() as f64).powi(3);
        let mut merged: HashMap<IVec3, (f64, Vec3)> = HashMap::new();
        for g in &self.grains {
            let kg = MassProfile::kg(voxel, self.materials.get(g.material).density);
            let entry = merged.entry(g.pos.floor().as_ivec3() >> CARGO_CELL_SHIFT).or_insert((0.0, Vec3::ZERO));
            entry.0 += kg;
            entry.1 += g.pos * kg as f32;
        }
        let mut cargo: Vec<Cargo> = merged
            .into_values()
            .filter(|&(kg, _)| kg > 0.0)
            .map(|(kg, sum)| Cargo { position: sum / kg as f32, mass_kg: kg })
            .collect();
        cargo.extend(self.sand_ball_cargo());
        cargo.extend(self.fragment_cargo());
        cargo.sort_by(|a, b| a.position.to_array().partial_cmp(&b.position.to_array()).unwrap_or(std::cmp::Ordering::Equal));
        cargo
    }

    /// Puts the grain back into the pile at the last free cell of its path, or just above it.
    /// A dense stream lands hundreds of grains on one spot within a tick, before the automaton
    /// spreads the pile, so when that column is full the neighbouring columns take the grain.
    fn settle(&mut self, material: MaterialId, search: &mut SettleSearch, space: &mut SettleSpace) -> bool {
        if search.cursor == SETTLE_CANDIDATES {
            return false;
        }
        let center = search.origin.floor().as_ivec3();
        if search.cursor == 0 {
            search.cursor = 1;
            if self.in_bounds(center) && space.is_air(self, center) && self.set(center, material) {
                space.claim(center);
                return true;
            }
        }
        let [side, up, side2] = *search.basis.get_or_insert_with(|| {
            let up = self.up_at(search.origin);
            let side = up.any_orthonormal_vector();
            [side, up, up.cross(side)]
        });
        // Bound the actual upward search prism. A symmetric box also includes air beneath
        // the pile, defeating early rejection of impacts buried just above an empty region.
        let extent = (side.abs() + side2.abs()) * SETTLE_SPREAD as f32;
        let rise = up * SETTLE_REACH as f32;
        let lo = (search.origin - extent + rise.min(Vec3::ZERO)).floor().as_ivec3();
        let hi = (search.origin + extent + rise.max(Vec3::ZERO)).floor().as_ivec3();
        let mut free = [IVec3::ZERO; 16];
        if let Some(count) = space.free_cells(self, lo, hi, &mut free) {
            let mut best = SETTLE_CANDIDATES;
            let mut destination = IVec3::ZERO;
            for &cell in &free[..count] {
                let delta = cell.as_vec3() + Vec3::splat(0.5) - search.origin;
                let a0 = delta.dot(side).round() as i32;
                let k0 = delta.dot(up).round() as i32;
                let b0 = delta.dot(side2).round() as i32;
                // Rotating a cell's rounding error changes each local coordinate by < 1.
                // These integer neighbours include every offset that could floor to `cell`.
                for a in (a0 - 1).max(-SETTLE_SPREAD)..=(a0 + 1).min(SETTLE_SPREAD) {
                    for b in (b0 - 1).max(-SETTLE_SPREAD)..=(b0 + 1).min(SETTLE_SPREAD) {
                        for k in (k0 - 1).max(0)..=(k0 + 1).min(SETTLE_REACH) {
                            let rank = settle_rank(a, k, b);
                            if rank < search.cursor || rank >= best {
                                continue;
                            }
                            let position = search.origin + side * a as f32 + side2 * b as f32
                                + up * k as f32;
                            if position.floor().as_ivec3() == cell {
                                best = rank;
                                destination = cell;
                            }
                        }
                    }
                }
            }
            if best != SETTLE_CANDIDATES && self.set(destination, material) {
                space.claim(destination);
                search.cursor = best + 1;
                return true;
            }
            search.cursor = SETTLE_CANDIDATES;
            return false;
        }
        while search.cursor < SETTLE_CANDIDATES {
            let offset = SETTLE_OFFSETS[search.cursor];
            search.cursor += 1;
            let position = search.origin + side * offset.x as f32 + side2 * offset.z as f32
                + up * offset.y as f32;
            let cell = position.floor().as_ivec3();
            if self.in_bounds(cell) && space.is_air(self, cell) && self.set(cell, material) {
                space.claim(cell);
                return true;
            }
        }
        false
    }

    /// The grain flies out of the world box: its mass and motion leave the moon.
    fn escape(&mut self, grain: &Grain, voxel_m: f32) {
        let voxel = (voxel_m as f64).powi(3);
        let kg = MassProfile::kg(voxel, self.materials.get(grain.material).density);
        self.body.ship(Cargo { position: grain.pos, mass_kg: kg }, grain.vel * voxel_m);
    }
}

/// Whether a flying grain stops in `cell`: rock, rubble and machines stop it.
fn blocks(world: &VoxelWorld, cell: IVec3) -> bool {
    world.get(cell) != AIR
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::moon_world;

    // Previous substep implementation; independent of the optimized clear-cell
    // cache, including initial overlap, suit entry, and repeated float adds.
    fn reference_grain_step(world:&VoxelWorld,grain:&mut Grain,dv:Vec3,dt:f32,voxel:f32,
        obstacle:&[vi_core::CollisionShape],buildings:&[vi_core::CollisionShape],queries:&mut usize) -> Fate {
        grain.vel += dv;
        let travel=grain.vel*dt;
        let steps=(travel.length()/MAX_SUBSTEP).ceil().max(1.0) as u32;
        let sub=travel/steps as f32;
        for _ in 0..steps {
            let next=grain.pos+sub;let cell=next.floor().as_ivec3();
            if !world.in_bounds(cell){return Fate::Escape;}
            if obstacle.iter().any(|s|s.overlaps_cell(cell)&&!s.overlaps_cell(grain.pos.floor().as_ivec3())) {
                let mass=world.materials().get(grain.material).density*1000.0*voxel.powi(3);
                let speed_squared=(grain.vel*voxel).length_squared();
                let energy=if speed_squared>=4.0{0.5*mass*speed_squared*(1.0-0.25_f32.powi(2))}else{0.0};
                grain.vel*=-0.25;return Fate::SuitHit(energy);
            }
            *queries+=1;
            if blocks(world,cell)||buildings.iter().any(|s|s.overlaps_cell(cell)){return Fate::Land;}
            grain.pos=next;
        }
        Fate::Flying
    }

    #[test]
    fn repeated_cell_sweep_is_bit_exact_and_reduces_queries_for_large_shower() {
        let mut world=moon_world(96);
        let center=(launch_cell(&world)+IVec3::Y*25).as_vec3()+Vec3::splat(0.5);
        let sand=world.materials().require("regolith").unwrap();
        let rock=world.materials().require("breccia").unwrap();
        let wall=(center+Vec3::X*8.0).floor().as_ivec3();
        world.set(wall,rock);
        let collider=vi_core::CollisionShape::Box(vi_core::OrientedBox {center:center+Vec3::X*4.0,axes:[Vec3::X,Vec3::Y,Vec3::Z],half:Vec3::ONE});
        let voxel=world.body().voxel_m();let dt=1.0/30.0;let dv=Vec3::new(0.003,-0.5,0.015);
        let make=|pos,vel|Grain {pos,vel,material:sand,waited:0,source_normal:Vec3::Y};
        let scenarios=[
            (make(center,Vec3::X*40.0),false,false),
            (make(center,Vec3::X*300.0),false,false),
            (make(center,Vec3::X*300.0),true,false),
            (make(center,Vec3::X*300.0),false,true),
            (make(wall.as_vec3()+Vec3::splat(0.5),Vec3::ZERO),false,false),
            (make(Vec3::splat(world.size_voxels() as f32-0.1),Vec3::X*40.0),false,false),
            (make(center,-Vec3::X*300.0),false,false),
        ];
        let bits=|v:Vec3|v.to_array().map(f32::to_bits);
        for (start,suit,building) in scenarios {
            let mut a=start;let mut b=start;let mut old=0;let mut new=0;
            let ob=if suit{std::slice::from_ref(&collider)}else{&[]};
            let bu=if building{std::slice::from_ref(&collider)}else{&[]};
            let f=reference_grain_step(&world,&mut a,dv,dt,voxel,ob,bu,&mut old);
            let g=integrate_grain_cpu(&world,&mut b,dv,dt,voxel,ob,bu,|p|{new+=1;blocks(&world,p)});
            assert_eq!(f,g);assert_eq!(bits(a.pos),bits(b.pos));assert_eq!(bits(a.vel),bits(b.vel));assert!(new<=old);
        }
        // Controlled airborne burst, no renderer or settlement. Use exact
        // procedural reads too: repeated substeps cannot re-query the same cell.
        let initial:Vec<_>=(0..8192).map(|i|make(center+Vec3::new(0.0,(i%7) as f32*0.1,((i/7)%7) as f32*0.1),Vec3::new(48.0+(i%4) as f32*20.0,1.0,0.3))).collect();
        let mut a=initial.clone();let mut b=initial;let mut old=0;let mut new=0;
        let begin=std::time::Instant::now();let f:Vec<_>=a.iter_mut().map(|g|reference_grain_step(&world,g,dv,dt,voxel,&[],&[],&mut old)).collect();let old_ms=begin.elapsed().as_secs_f64()*1000.0;
        let begin=std::time::Instant::now();let g:Vec<_>=b.iter_mut().map(|g|integrate_grain_cpu(&world,g,dv,dt,voxel,&[],&[],|p|{new+=1;blocks(&world,p)})).collect();let new_ms=begin.elapsed().as_secs_f64()*1000.0;
        assert_eq!(f,g);for (a,b) in a.iter().zip(&b){assert_eq!(bits(a.pos),bits(b.pos));assert_eq!(bits(a.vel),bits(b.vel));}
        assert!(new<old);
        eprintln!("8192 airborne CPU sweeps: exact terrain queries {old}->{new}, {old_ms:.2}->{new_ms:.2} ms (isolated serial kernel, not live TPS)");
    }

    #[test]
    fn failed_grain_acceleration_keeps_original_cpu_step() {
        struct Failed { calls: usize }
        impl GrainFlightAccelerator for Failed {
            fn integrate(&mut self, q:&[GrainFlightQuery], occupancy:&[u32])->Option<Vec<Option<GrainFlightAnswer>>>{
                self.calls+=1; assert!(q.len()>=GPU_MIN_GRAINS); assert_eq!(occupancy.len()%GPU_TILE_WORDS,0); None
            }
        }
        let mut cpu=moon_world(96);
        let cell=launch_cell(&cpu);
        let origin=cell.div_euclid(IVec3::splat(8))*8-IVec3::splat(8);
        cpu.prepare_region(origin.as_vec3(),(origin+IVec3::splat(23)).as_vec3());
        let sand=cpu.materials().require("regolith").unwrap();
        for _ in 0..GPU_MIN_GRAINS {cpu.launch_grain(cell,sand,Vec3::ZERO);}
        let mut gpu=cpu.simulation_snapshot(); let mut mock=Failed{calls:0};
        cpu.step_debris(1.0/30.0); gpu.step_debris_accelerated(1.0/30.0,&[],&mut mock);
        assert_eq!(mock.calls,1); assert_eq!(cpu.export_individual_grains(),gpu.export_individual_grains());
        assert_eq!(cpu.export_edits(),gpu.export_edits()); assert_eq!(cpu.grain_count(),gpu.grain_count());
    }

    #[test]
    fn completed_grain_queries_are_applied_without_extra_grains() {
        struct Completed;
        impl GrainFlightAccelerator for Completed {
            fn integrate(&mut self,q:&[GrainFlightQuery],_:&[u32])->Option<Vec<Option<GrainFlightAnswer>>>{
                Some(q.iter().map(|query|Some(GrainFlightAnswer {position:Vec3::new(query.position[0]+0.25,query.position[1],query.position[2]),velocity:Vec3::X,fate:GrainFlightFate::Flying})).collect())
            }
        }
        let mut world=moon_world(96);let cell=launch_cell(&world);
        let origin=cell.div_euclid(IVec3::splat(8))*8-IVec3::splat(8);
        world.prepare_region(origin.as_vec3(),(origin+IVec3::splat(23)).as_vec3());
        let sand=world.materials().require("regolith").unwrap();
        for _ in 0..GPU_MIN_GRAINS {world.launch_grain(cell,sand,Vec3::ZERO);}
        world.step_debris_accelerated(1.0/30.0,&[],&mut Completed);
        assert_eq!(world.grain_count(),GPU_MIN_GRAINS);
        assert!(world.export_individual_grains().iter().all(|(p,v,m)| *p==cell.as_vec3()+Vec3::new(0.75,0.5,0.5) && *v==Vec3::X && *m==sand));
    }

    #[test]
    fn bounded_gpu_window_reconciles_only_its_original_grain_indices() {
        struct Offset;
        impl GrainFlightAccelerator for Offset {
            fn candidate_range(&mut self, _:usize)->std::ops::Range<usize> {
                GPU_MIN_GRAINS..2*GPU_MIN_GRAINS
            }
            fn integrate(&mut self,q:&[GrainFlightQuery],_:&[u32])->Option<Vec<Option<GrainFlightAnswer>>>{
                assert_eq!(q.len(),GPU_MIN_GRAINS);
                Some(q.iter().map(|query|Some(GrainFlightAnswer {
                    position:Vec3::new(query.position[0]+0.25,query.position[1],query.position[2]),
                    velocity:Vec3::X,fate:GrainFlightFate::Flying
                })).collect())
            }
        }
        let mut cpu=moon_world(96);
        let cell=launch_cell(&cpu);
        let origin=cell.div_euclid(IVec3::splat(8))*8-IVec3::splat(8);
        cpu.prepare_region(origin.as_vec3(),(origin+IVec3::splat(23)).as_vec3());
        let sand=cpu.materials().require("regolith").unwrap();
        for _ in 0..3*GPU_MIN_GRAINS {cpu.launch_grain(cell,sand,Vec3::ZERO);}
        let mut gpu=cpu.simulation_snapshot();
        cpu.step_debris(1.0/30.0);
        gpu.step_debris_accelerated(1.0/30.0,&[],&mut Offset);
        let expected=cpu.export_individual_grains();
        let actual=gpu.export_individual_grains();
        assert_eq!(actual.len(),3*GPU_MIN_GRAINS);
        assert_eq!(&actual[..GPU_MIN_GRAINS],&expected[..GPU_MIN_GRAINS]);
        assert_eq!(&actual[2*GPU_MIN_GRAINS..],&expected[2*GPU_MIN_GRAINS..]);
        assert!(actual[GPU_MIN_GRAINS..2*GPU_MIN_GRAINS].iter().all(|(p,v,m)| *p==cell.as_vec3()+Vec3::new(0.75,0.5,0.5) && *v==Vec3::X && *m==sand));
    }

    #[test]
    fn bounded_intake_keeps_excess_and_outside_grains_in_flight() {
        let mut world = moon_world(96);
        let cell = launch_cell(&world);
        let sand = world.materials().require("regolith").unwrap();
        for i in 0..5 {
            world.launch_grain(cell + IVec3::X * i, sand, Vec3::Y);
        }
        assert!(world.catch_grains_where(0, |_| true).is_empty());
        let caught = world.catch_grains_where(2, |pos| pos.x < cell.x as f32 + 3.0);
        assert_eq!(caught.len(), 2);
        assert_eq!(world.grain_count(), 3);
        let remaining = world.catch_grains_where(10, |_| true);
        assert_eq!(remaining.len(), 3);
        assert!(remaining.iter().any(|(pos, _)| pos.x > cell.x as f32 + 4.0));
        assert_eq!(world.grain_count(), 0);
    }

    #[test]
    fn suit_collision_bounces_debris_without_losing_material() {
        let mut world = moon_world(96);
        let start = launch_cell(&world);
        let material = world.materials().require("regolith").unwrap();
        let collider = vi_core::CollisionShape::Box(vi_core::OrientedBox {
            center: start.as_vec3() + Vec3::new(3.5, 0.5, 0.5),
            axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::ONE,
        });
        world.launch_grain(start, material, Vec3::X * 12.0);
        let energy = world.step_debris_with_obstacles(1.0 / 30.0, &[collider]);
        assert!(energy > 0.0);
        let grains = world.export_grains();
        assert_eq!(grains.len(), 1);
        assert_eq!(grains[0].2, material);
        assert!(grains[0].1.x < 0.0, "grain should rebound from the suit");
    }

    #[test]
    fn slow_soil_collision_is_not_a_loud_suit_strike() {
        let mut world = moon_world(96);
        let start = launch_cell(&world);
        let material = world.materials().require("regolith").unwrap();
        let collider = vi_core::CollisionShape::Box(vi_core::OrientedBox {
            center: start.as_vec3() + Vec3::new(2.0, 0.5, 0.5),
            axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::splat(0.5),
        });
        world.launch_grain(start, material, Vec3::X * 0.7);
        let mut energy = 0.0;
        for _ in 0..6 { energy += world.step_debris_with_obstacles(1.0 / 30.0, &[collider]); }
        assert_eq!(energy, 0.0, "walking and hammer soil should not trigger sharp strikes");
        assert_eq!(world.grain_count(), 1);
    }

    #[test]
    fn debris_shower_uses_strongest_hit_instead_of_summing_particle_count() {
        let sample = |count| {
            let mut world = moon_world(96);
            let start = launch_cell(&world);
            let material = world.materials().require("regolith").unwrap();
            let collider = vi_core::CollisionShape::Box(vi_core::OrientedBox {
                center: start.as_vec3() + Vec3::new(3.5, 0.5, 0.5),
                axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::ONE,
            });
            for _ in 0..count { world.launch_grain(start, material, Vec3::X * 12.0); }
            let energy = world.step_debris_with_obstacles(1.0 / 30.0, &[collider]);
            assert_eq!(world.grain_count(), count);
            energy
        };
        let single = sample(1);
        assert!(single > 0.0);
        assert!((sample(64) - single).abs() < 0.001);
    }

    #[test]
    fn distant_falling_debris_cannot_trigger_suit_audio() {
        let mut world = moon_world(96);
        let start = launch_cell(&world);
        let material = world.materials().require("regolith").unwrap();
        let collider = vi_core::CollisionShape::Box(vi_core::OrientedBox {
            center: start.as_vec3(), axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::ONE,
        });
        for i in 0..64 {
            world.launch_grain(start + IVec3::new(i % 8, 20, 40 + i / 8), material, -Vec3::Y * 6.0);
        }
        for _ in 0..60 {
            assert_eq!(world.step_debris_with_obstacles(1.0 / 30.0, &[collider]), 0.0);
        }
    }

    /// Free cell a few voxels above the surface along +Y.
    fn launch_cell(world: &VoxelWorld) -> IVec3 {
        let r = world.generator().surface_radius(Vec3::Y) + 6.0;
        (world.center() + Vec3::Y * r).floor().as_ivec3()
    }

    /// Flies one grain launched straight up at `speed` m/s; returns its highest altitude above
    /// the launch cell in voxels.
    fn fly(world: &mut VoxelWorld, speed: f32, max_ticks: u32) -> f32 {
        let start = launch_cell(world);
        let regolith = world.materials().require("regolith").unwrap();
        let up = world.up_at(start.as_vec3());
        world.launch_grain(start, regolith, up * speed);
        let mut peak = 0.0f32;
        for _ in 0..max_ticks {
            world.step_debris(1.0 / 30.0);
            if let Some(g) = world.grains.first() {
                peak = peak.max((g.pos - start.as_vec3()).dot(up));
            }
            if world.grain_count() == 0 {
                break;
            }
        }
        peak
    }

    fn voxel_m() -> f32 {
        vi_core::units::WORLD_VOXEL_SIZE_M
    }

    #[test]
    fn landing_discards_launch_normal_and_uses_the_new_surface() {
        let mut world = moon_world(1200);
        let floor = launch_cell(&world);
        let rock = world.materials().require("regolith").unwrap();
        assert!(world.set(floor, rock));
        world.launch_grain_with_normal(floor + IVec3::Y * 4, rock, -Vec3::Y * 2.0, Vec3::X);
        let mut airborne = false;
        for _ in 0..60 {
            world.advance_flights();
            world.step_debris(1.0 / 30.0);
            if world.grain_count() == 0 { break; }
            assert_eq!(world.flights()[0].source_normal, Vec3::X);
            airborne = true;
        }
        assert!(airborne && world.flights().is_empty());
        assert_eq!(world.grain_count(), 0);
        let landed = floor + IVec3::Y;
        assert_eq!(world.get(landed), rock);
        assert_eq!(world.grain_source_normal(landed, Vec3::ZERO), Vec3::Y);
    }

    #[test]
    fn grain_thrown_up_falls_back_and_settles() {
        let mut world = moon_world(1200);
        let peak = fly(&mut world, 2.0, 600);
        assert_eq!(world.grain_count(), 0, "grain still flying");
        assert_eq!(world.debris_stats().landed, 1);
        // v²/2g = 1.2 m.
        let expected = 1.23 / voxel_m();
        assert!((peak - expected).abs() < expected * 0.2, "peak {peak} voxels, expected {expected}");
        let start = launch_cell(&world);
        let mut found = false;
        for z in -3..=3 {
            for y in -(expected as i32 + 8)..=2 {
                for x in -3..=3 {
                    found |= world.materials().is_granular(world.get(start + IVec3::new(x, y, z)));
                }
            }
        }
        assert!(found || world.debris_stats().lost == 0, "settled grain not found");
    }

    #[test]
    fn grain_thrown_past_escape_speed_leaves_the_moon() {
        let mut world = moon_world(1200);
        let escape = world.body().escape_speed_at(launch_cell(&world).as_vec3());
        fly(&mut world, escape * 1.5, 4000);
        assert_eq!(world.grain_count(), 0);
        assert_eq!(world.debris_stats().escaped, 1);
        assert!(world.body().shipped_kg() > 0.0);
    }

    #[test]
    fn same_throw_flies_much_higher_once_the_moon_has_lost_mass() {
        let mut world = moon_world(1200);
        let normal = fly(&mut world, 1.5, 3000);

        let mass = world.body().intact_mass_kg();
        let center = world.center();
        world.body_mut().add_mass(center, -0.9 * mass);
        world.body_mut().tick(0.0);
        let light = fly(&mut world, 1.5, 6000);
        assert!(light > normal * 3.0, "peak {light} vs {normal}");
    }

    #[test]
    fn airborne_grains_carry_their_mass_and_move_as_one_tick_flights() {
        let mut world = moon_world(1200);
        let start = launch_cell(&world);
        let regolith = world.materials().require("regolith").unwrap();
        let up = world.up_at(start.as_vec3());
        for i in 0..10 {
            world.launch_grain(start + IVec3::X * i, regolith, up * 3.0);
        }
        let kg: f64 = world.debris_cargo().iter().map(|c| c.mass_kg).sum();
        let one = MassProfile::kg((voxel_m() as f64).powi(3), world.materials().get(regolith).density);
        assert!((kg / (10.0 * one) - 1.0).abs() < 1e-9, "cargo {kg} kg");
        world.advance_flights();
        world.step_debris(1.0 / 30.0);
        assert_eq!(world.flights().len(), 10);
        assert!(world.flights().iter().all(|f| f.duration == 1 && !f.hides_destination));
    }

    #[test]
    fn congested_grains_keep_their_material_until_room_opens() {
        let mut world = moon_world(1200);
        let cell = launch_cell(&world);
        let solid = world.materials().require("anorthosite").unwrap();
        let sand = world.materials().require("anorthosite_sand").unwrap();
        for z in -12..=12 {
            for y in -12..=12 {
                for x in -12..=12 {
                    world.set(cell + IVec3::new(x, y, z), solid);
                }
            }
        }
        for _ in 0..32 {
            world.launch_grain(cell, sand, Vec3::ZERO);
        }
        for _ in 0..120 {
            world.advance_flights();
            world.step_debris(1.0 / 30.0);
        }
        assert_eq!(world.grain_count(), 32, "congestion must not delete material");
        assert_eq!(world.debris_stats().lost, 0);
        let waiting_kg: f64 = world.debris_cargo().iter().map(|c| c.mass_kg).sum();
        assert!(waiting_kg > 0.0, "waiting material must still contribute gravity");
        // Open a single slot above the impact point. Only one waiting grain may claim it.
        world.set(cell + IVec3::Y, AIR);
        for _ in 0..12 {
            world.advance_flights();
            world.step_debris(1.0 / 30.0);
        }
        assert_eq!(world.get(cell + IVec3::Y), sand);
        assert_eq!(world.debris_stats().landed, 1);
        assert_eq!(world.grain_count(), 31);
        assert_eq!(world.debris_stats().lost, 0);
    }

    #[test]
    fn settlement_uses_the_current_gravity_direction_each_tick() {
        let mut world = moon_world(1200);
        let cell = launch_cell(&world);
        let solid = world.materials().require("anorthosite").unwrap();
        let sand = world.materials().require("anorthosite_sand").unwrap();
        for p in [cell, cell - IVec3::X, cell - IVec3::Z] {
            world.set(p, solid);
        }
        for axis in [Vec3::X, Vec3::Z] {
            world.body_mut().set_generators(vec![vi_moon::GravityGenerator {
                center: cell.as_vec3(), down: -axis, radius: 100.0, strength: 1000.0,
            }]);
            world.launch_grain(cell, sand, Vec3::ZERO);
            world.step_debris(1.0 / 30.0);
            assert_eq!(world.get(cell + axis.as_ivec3()), sand,
                "landing must follow the updated field, not the previous tick's search");
            assert_eq!(world.grain_count(), 0);
        }
    }

    #[test]
    fn sparse_vacancy_search_matches_exhaustive_search_under_tilted_gravity() {
        for direction in [Vec3::Y, Vec3::X, Vec3::new(1.0, 2.0, 3.0), Vec3::new(-2.0, 1.0, -3.0)] {
            let mut world = moon_world(1200);
            let cell = launch_cell(&world);
            let solid = world.materials().require("anorthosite").unwrap();
            let sand = world.materials().require("anorthosite_sand").unwrap();
            for z in -10..=10 {
                for y in -10..=10 {
                    for x in -10..=10 {
                        let p = cell + IVec3::new(x, y, z);
                        let hole = vi_core::noise::hash3(p, 17) % 97 == 0;
                        world.set(p, if hole { AIR } else { solid });
                    }
                }
            }
            world.body_mut().set_generators(vec![vi_moon::GravityGenerator {
                center: cell.as_vec3(), down: -direction.normalize(), radius: 100.0, strength: 1000.0,
            }]);
            let origin = cell.as_vec3() + Vec3::splat(0.5);
            let up = world.up_at(origin);
            let side = up.any_orthonormal_vector();
            let side2 = up.cross(side);
            let mut reference = world.simulation_snapshot();
            let mut search = SettleSearch::new(cell);
            let mut space = SettleSpace::default();
            for _ in 0..20 {
                let expected = SETTLE_OFFSETS.iter().find_map(|o| {
                    let p = (origin + side * o.x as f32 + side2 * o.z as f32 + up * o.y as f32)
                        .floor().as_ivec3();
                    (reference.get(p) == AIR).then_some(p)
                });
                assert_eq!(world.settle(sand, &mut search, &mut space), expected.is_some());
                if let Some(p) = expected {
                    assert_eq!(world.get(p), sand, "changed landing order under {direction:?}");
                    reference.set(p, sand);
                }
            }
        }
    }
}
