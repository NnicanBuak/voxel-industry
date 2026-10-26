//! Granular cellular automaton with radial gravity.
//!
//! Active 8³ bricks are processed in parallel batches of chunks with matching coordinate
//! parity. Cross-chunk moves are applied after each batch. Activity and sleep timers are
//! sparse; a budgeted step prioritizes nearby work while aging deferred work to avoid starvation.
//!
//! Every move is also recorded in the world as a one-tick [`vi_world::Flight`], so the renderer
//! can animate it between ticks.
//!
//! Gravity comes from the moon's physical body: radial while the moon is intact, leaning and
//! weakening as it is taken apart, plus artificial generators. Grains settle more slowly in
//! weak gravity and hang in place when there is practically none.

mod gravity;

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::noise::hash3;
use vi_core::{CollisionShape, MaterialId, MaterialRegistry, OrientedBox, AIR};
use vi_moon::{GravityGenerator, MoonBody, SphereGravity};
use vi_world::{Brick, Chunk, World, CHUNK_SIZE};

pub use gravity::{FallCandidates, GravityTable, NEIGHBORS};

/// Processed ticks without movement before a brick sleeps.
pub const SLEEP_TICKS: u8 = 10;
/// Ticks between re-evaluations of the slowly varying part of a chunk's gravity.
const DEVIATION_REFRESH_TICKS: u32 = 8;
const NEVER: u32 = u32::MAX;
/// Half the diagonal of a chunk, voxels: how far a generator's reach extends past a chunk centre.
const CHUNK_REACH: f32 = CHUNK_SIZE as f32 * 0.87;
const BRICK: i32 = 8;
const BRICKS_PER_AXIS: i32 = CHUNK_SIZE / BRICK;

/// Per-tick counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimStats {
    pub active_chunks: usize,
    pub active_bricks: usize,
    pub processed_bricks: usize,
    pub deferred_bricks: usize,
    /// Saved work outside the simulation area; excluded from the tick budget and active set.
    pub frozen_bricks: usize,
    pub budget_exhausted: bool,
    pub moves: u64,
    pub tick_ms: f32,
}

/// Work and wall-clock limits for one step. A running parallel batch is always completed.
#[derive(Clone, Copy, Debug)]
pub struct SimBudget {
    pub max_bricks: usize,
    pub max_ms: f32,
}

impl Default for SimBudget {
    fn default() -> Self {
        Self {
            max_bricks: 4096,
            max_ms: 12.0,
        }
    }
}

/// Material properties flattened into arrays for the hot loop.
struct Props {
    granular: [bool; 256],
    /// `repose` scaled to the 24-bit random range.
    slide_threshold: [u32; 256],
    /// Slide threshold when buried under other matter (`repose * (1 - cohesion)`).
    buried_slide_threshold: [u32; 256],
}

impl Props {
    fn new(materials: &MaterialRegistry) -> Self {
        let mut p = Props {
            granular: [false; 256],
            slide_threshold: [0; 256],
            buried_slide_threshold: [0; 256],
        };
        for m in materials.iter() {
            let i = m.id as usize;
            p.granular[i] = materials.is_granular(m.id);
            p.slide_threshold[i] = (m.repose * 16_777_216.0) as u32;
            p.buried_slide_threshold[i] = (m.repose * (1.0 - m.cohesion) * 16_777_216.0) as u32;
        }
        p
    }
}

/// Cross-chunk move recorded during a pass; valid only if both cells are unchanged at apply time.
#[derive(Clone, Copy, Debug)]
struct Move {
    from: IVec3,
    to: IVec3,
    material: MaterialId,
    displaced: MaterialId,
}

#[derive(Default)]
struct Outcome {
    moves: u32,
    has_granular: u64,
    /// Brick masks for neighbour chunks, indexed by `(dx+1) + 3(dy+1) + 9(dz+1)`.
    wake: [u64; 27],
    dirty: u64,
    deferred: Vec<Move>,
    /// In-chunk cells on a chunk face that turned into air.
    exposed: Vec<IVec3>,
    /// In-chunk moves, for animation.
    trail: Vec<Move>,
    /// Bricks where a grain skipped its move because gravity is weak: keep them awake.
    pending: u64,
}

struct Activity {
    ttl: [u8; 64],
    mask: u64,
    allowed: u64,
    last_step: u64,
    cursor: u32,
    /// Slowly varying part of this chunk's gravity (mass changes, spin), m/s², and the tick it
    /// was computed at.
    deviation: Vec3,
    deviation_tick: u32,
}

impl Activity {
    fn new(tick: u64) -> Self {
        Self {
            ttl: [0; 64],
            mask: 0,
            allowed: u64::MAX,
            last_step: tick,
            cursor: 0,
            deviation: Vec3::ZERO,
            deviation_tick: NEVER,
        }
    }

    fn wake(&mut self, mut bricks: u64) {
        self.mask |= bricks;
        while bricks != 0 {
            let b = bricks.trailing_zeros() as usize;
            bricks &= bricks - 1;
            self.ttl[b] = SLEEP_TICKS;
        }
    }

    fn select(&mut self, limit: usize) -> u64 {
        let mut rotated = (self.mask & self.allowed).rotate_right(self.cursor);
        let mut selected = 0u64;
        for _ in 0..limit.min(rotated.count_ones() as usize) {
            let b = rotated.trailing_zeros();
            rotated &= rotated - 1;
            let original = (b + self.cursor) % 64;
            selected |= 1u64 << original;
        }
        if selected != 0 {
            // Resume after the final selected brick, including wraparound.
            let last = 63 - selected.rotate_right(self.cursor).leading_zeros();
            self.cursor = (last + self.cursor + 1) % 64;
        }
        selected
    }
}

/// Player proximity and persistent production areas are independent of wake requests.
/// Bounds and masks use the 8³ storage grid, while work is still batched by 32³ regions.
struct SimulationArea {
    center: Vec3,
    radius_squared: f32,
    bounds: Vec<(IVec3, IVec3)>,
    production: HashMap<u32, u64>,
}

impl SimulationArea {
    fn mask(&self, world: &World, index: u32) -> u64 {
        let mut mask = self.production.get(&index).copied().unwrap_or(0);
        if mask == u64::MAX {
            return mask;
        }
        let min = (world.chunk_coord(index as usize) * CHUNK_SIZE).as_vec3();
        let max = min + Vec3::splat(CHUNK_SIZE as f32);
        if self.center.clamp(min, max).distance_squared(self.center) > self.radius_squared {
            return mask;
        }
        if (min - self.center).abs().max((max - self.center).abs()).length_squared()
            <= self.radius_squared
        {
            return u64::MAX;
        }
        for b in 0..64 {
            let origin = min + IVec3::new(b % 4, b / 4 % 4, b / 16).as_vec3() * BRICK as f32;
            if self.center.clamp(origin, origin + Vec3::splat(BRICK as f32))
                .distance_squared(self.center) <= self.radius_squared
            {
                mask |= 1u64 << b;
            }
        }
        mask
    }
}

/// Inclusive local bounds on the 4³ activity grid inside a region.
fn box_mask(lo: IVec3, hi: IVec3) -> u64 {
    let row = ((1u64 << (hi.x - lo.x + 1)) - 1) << lo.x;
    let mut mask = 0;
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            mask |= row << (4 * y + 16 * z);
        }
    }
    mask
}

/// Simulation state: which chunks are awake and the shared lookup tables.
pub struct GranularSim {
    gravity: GravityTable,
    /// Radial pull of the intact moon, per voxel.
    sphere: SphereGravity,
    props: Props,
    activity: HashMap<u32, Activity>,
    active: Vec<u32>,
    area: Option<SimulationArea>,
    tick: u64,
    pub stats: SimStats,
}

impl GranularSim {
    pub fn new(world: &World) -> Self {
        Self {
            gravity: GravityTable::new(64),
            sphere: world.body().sphere_gravity().clone(),
            props: Props::new(world.materials()),
            activity: HashMap::new(),
            active: Vec::new(),
            area: None,
            tick: 0,
            stats: SimStats::default(),
        }
    }

    /// Currently awake chunk indices.
    pub fn active_chunks(&self) -> &[u32] {
        &self.active
    }

    pub fn tick_count(&self) -> u64 {
        self.tick
    }

    /// Restricts work to the player's sphere and production AABBs (world voxel coordinates).
    /// Wake masks and sleep timers outside the area are retained, including across CPU eviction.
    /// Expanding the area resumes one ordinary step, without replaying missed ticks.
    /// Production masks are rebuilt only when their 8³ bounds change; a moving player reuses them.
    pub fn set_simulation_area(
        &mut self,
        world: &World,
        center: Vec3,
        radius: f32,
        production: &[(Vec3, Vec3)],
    ) {
        let last = IVec3::splat(world.size_voxels() / BRICK - 1);
        let bounds: Vec<_> = production.iter().filter_map(|&(min, max)| {
            let lo = min.floor().as_ivec3().div_euclid(IVec3::splat(BRICK)).max(IVec3::ZERO);
            let hi = (max.ceil().as_ivec3() - IVec3::ONE)
                .div_euclid(IVec3::splat(BRICK)).min(last);
            lo.cmple(hi).all().then_some((lo, hi))
        }).collect();
        let radius_squared = radius.max(0.0).powi(2);
        if self.area.as_ref().is_some_and(|a| {
            a.center == center && a.radius_squared == radius_squared && a.bounds == bounds
        }) {
            return;
        }
        let previous = self.area.take();
        let production = if let Some(a) = previous.filter(|a| a.bounds == bounds) {
            a.production
        } else {
            let mut masks = HashMap::new();
            for &(lo, hi) in &bounds {
                for z in lo.z / 4..=hi.z / 4 {
                    for y in lo.y / 4..=hi.y / 4 {
                        for x in lo.x / 4..=hi.x / 4 {
                            let c = IVec3::new(x, y, z);
                            let local_lo = (lo - c * 4).max(IVec3::ZERO);
                            let local_hi = (hi - c * 4).min(IVec3::splat(3));
                            if let Some(i) = world.chunk_index(c) {
                                *masks.entry(i as u32).or_insert(0) |= box_mask(local_lo, local_hi);
                            }
                        }
                    }
                }
            }
            masks
        };
        let area = SimulationArea { center, radius_squared, bounds, production };
        self.active.clear();
        for (&i, a) in &mut self.activity {
            a.allowed = area.mask(world, i);
            if a.mask & a.allowed != 0 {
                self.active.push(i);
            }
        }
        self.area = Some(area);
    }

    fn wake(&mut self, world: &World, index: u32, bricks: u64) {
        if bricks == 0 {
            return;
        }
        let area = &self.area;
        let tick = self.tick;
        let activity = self.activity.entry(index).or_insert_with(|| {
            let mut activity = Activity::new(tick);
            activity.allowed = area.as_ref().map_or(u64::MAX, |a| a.mask(world, index));
            activity
        });
        let was_active = activity.mask & activity.allowed != 0;
        activity.wake(bricks);
        if !was_active && activity.mask & activity.allowed != 0 {
            self.active.push(index);
        }
    }

    /// Advances the automaton by one tick.
    pub fn step(&mut self, world: &mut World) {
        self.advance(world, None, &[]);
    }

    /// Advances the automaton while treating the supplied collision shapes as temporary solids.
    pub fn step_with_obstacles(&mut self, world: &mut World, obstacles: &[CollisionShape]) {
        self.advance(world, None, obstacles);
    }

    /// Advances a bounded amount of work around `focus` (world voxel coordinates).
    /// Deferred bricks keep their sleep timers and receive increasing scheduling priority.
    pub fn step_budgeted(&mut self, world: &mut World, focus: Vec3, budget: SimBudget) {
        self.advance(world, Some((focus, budget)), &[]);
    }

    /// Advances a bounded step while treating the supplied collision shapes as temporary solids.
    pub fn step_budgeted_with_obstacles(
        &mut self,
        world: &mut World,
        focus: Vec3,
        budget: SimBudget,
        obstacles: &[CollisionShape],
    ) {
        self.advance(world, Some((focus, budget)), obstacles);
    }

    /// Pushes a bounded number of grains out from beneath the feet after a hard landing.
    /// Pressure is measured in lunar-gravity multiples; every displaced grain is conserved.
    pub fn apply_foot_pressure(
        &self,
        world: &mut World,
        feet: &[OrientedBox; 2],
        obstacles: &[CollisionShape],
        pressure_g: f32,
    ) -> u32 {
        if pressure_g < 0.75 || !pressure_g.is_finite() {
            return 0;
        }
        let count_per_foot = (pressure_g.sqrt() * 2.0).ceil().clamp(1.0, 12.0) as usize;
        let depth = 1.0 + pressure_g.sqrt().min(3.5) * 2.0;
        let mut moved = Vec::new();

        for (foot_index, foot) in feet.iter().enumerate() {
            let press = foot.extended_down(depth);
            let bounds = press.aabb_half();
            let lo = (press.center - bounds).floor().as_ivec3();
            let hi = (press.center + bounds).floor().as_ivec3();
            let mut candidates = Vec::new();
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let cell = IVec3::new(x, y, z);
                        let material = world.get(cell);
                        if !self.props.granular[material as usize] || !press.overlaps_cell(cell) {
                            continue;
                        }
                        let below_foot =
                            (cell.as_vec3() + Vec3::splat(0.5) - foot.center).dot(foot.axes[1]);
                        if below_foot < -foot.half.y - 0.5 {
                            let priority = hash3(
                                cell,
                                self.tick as u32 ^ (foot_index as u32).wrapping_mul(0x9e37_79b9),
                            );
                            candidates.push((priority, cell, material));
                        }
                    }
                }
            }
            candidates.sort_unstable_by_key(|&(priority, _, _)| priority);

            let mut axes = [
                (Vec3::X, Vec3::X.abs().dot(foot.axes[1]).abs()),
                (Vec3::Y, Vec3::Y.abs().dot(foot.axes[1]).abs()),
                (Vec3::Z, Vec3::Z.abs().dot(foot.axes[1]).abs()),
            ];
            axes.sort_by(|a, b| a.1.total_cmp(&b.1));
            let to_cell = |axis: Vec3| {
                if axis.x != 0.0 {
                    IVec3::new(axis.x as i32, 0, 0)
                } else if axis.y != 0.0 {
                    IVec3::new(0, axis.y as i32, 0)
                } else {
                    IVec3::new(0, 0, axis.z as i32)
                }
            };
            let directions = [
                to_cell(axes[0].0),
                to_cell(-axes[0].0),
                to_cell(axes[1].0),
                to_cell(-axes[1].0),
                to_cell(axes[2].0),
                to_cell(-axes[2].0),
            ];

            let mut displaced = 0;
            for (_, from, material) in candidates {
                if displaced >= count_per_foot {
                    break;
                }
                if world.get(from) != material {
                    continue;
                }
                let destination = directions.into_iter().find_map(|direction| {
                    let axis = direction.as_vec3().abs();
                    let clearance = obstacles
                        .iter()
                        .map(|shape| shape.support_radius(axis))
                        .fold(0.0_f32, f32::max);
                    let stride = clearance.ceil() as i32 + 1;
                    (stride..=stride + 3).find_map(|distance| {
                        let to = from + direction * distance;
                        (world.in_bounds(to)
                            && world.get(to) == AIR
                            && !obstacles.iter().any(|shape| shape.overlaps_cell(to)))
                        .then_some(to)
                    })
                });
                let Some(to) = destination else { continue };
                if world.set(to, material) && world.set(from, AIR) {
                    moved.push((from, to, material));
                    displaced += 1;
                }
            }
        }

        let count = moved.len() as u32;
        world.record_moves(moved.into_iter());
        count
    }

    fn advance(
        &mut self,
        world: &mut World,
        budget: Option<(Vec3, SimBudget)>,
        obstacles: &[CollisionShape],
    ) {
        let started = Instant::now();
        for (index, mask) in world.drain_wake_bricks() {
            self.wake(world, index, mask);
        }
        // Sorted so results don't depend on wake order (keeps runs reproducible).
        self.active.sort_unstable();
        self.active.dedup();
        self.refresh_deviation(world);

        let mut ordered = self.active.clone();
        let requested_bricks: usize = ordered
            .iter()
            .map(|i| (self.activity[i].mask & self.activity[i].allowed).count_ones() as usize)
            .sum();
        if let Some((focus, _)) = budget {
            let priority = |index: u32| {
                let center = (world.chunk_coord(index as usize).as_vec3() + Vec3::splat(0.5))
                    * CHUNK_SIZE as f32;
                let distance =
                    center.distance_squared(focus) as f64 / (CHUNK_SIZE * CHUNK_SIZE) as f64;
                let age = self.tick.saturating_sub(self.activity[&index].last_step) as f64;
                distance - age * age
            };
            ordered.sort_by(|a, b| priority(*a).total_cmp(&priority(*b)).then_with(|| a.cmp(b)));
        }
        let mut groups: [VecDeque<(usize, u32)>; 8] = Default::default();
        for (rank, &index) in ordered.iter().enumerate() {
            let c = world.chunk_coord(index as usize);
            let parity = (c.x & 1) | ((c.y & 1) << 1) | ((c.z & 1) << 2);
            let rank = if budget.is_some() {
                rank
            } else {
                parity as usize
            };
            groups[parity as usize].push_back((rank, index));
        }

        let mut total_moves = 0u64;
        let mut processed_bricks = 0;
        let mut to_wake = Vec::new();
        let mut trail: Vec<Move> = Vec::new();
        let mut incoming: HashMap<u32, Vec<IVec3>> = HashMap::new();
        let max_ms = budget.map_or(f32::INFINITY, |(_, b)| b.max_ms.max(0.0));
        let mut remaining = if max_ms > 0.0 {
            budget.map_or(usize::MAX, |(_, b)| b.max_bricks)
        } else {
            0
        };
        // Smaller batches keep deadline overshoot bounded while still filling worker threads.
        let batch_chunks = if budget.is_some() { 12 } else { usize::MAX };
        loop {
            if remaining == 0
                || (processed_bricks > 0 && started.elapsed().as_secs_f32() * 1000.0 >= max_ms)
            {
                break;
            }
            let Some(group) = groups
                .iter_mut()
                .filter(|g| !g.is_empty())
                .min_by_key(|g| g[0].0)
            else {
                break;
            };
            let mut taken = Vec::new();
            for _ in 0..batch_chunks.min(group.len()) {
                if remaining == 0 {
                    break;
                }
                let (_, i) = group.pop_front().expect("nonempty group");
                let activity = self.activity.get_mut(&i).expect("awake chunk");
                let mask = activity.select(remaining);
                let count = mask.count_ones() as usize;
                remaining -= count;
                processed_bricks += count;
                activity.last_step = self.tick;
                taken.push((
                    i,
                    mask,
                    world.take_chunk(i as usize),
                    incoming.remove(&i).unwrap_or_default(),
                ));
            }
            let world_ref: &World = world;
            let outcomes: Vec<Outcome> = taken
                .par_iter_mut()
                .map(|(index, mask, chunk, moved)| {
                    self.simulate_chunk(world_ref, *index as usize, *mask, chunk, moved, obstacles)
                })
                .collect();

            for ((index, mask, chunk, _), outcome) in taken.into_iter().zip(outcomes) {
                world.put_chunk(index as usize, chunk);
                world.mark_dirty(index as usize, outcome.dirty);
                if outcome.dirty != 0 {
                    world.mark_modified(index as usize);
                }
                total_moves += outcome.moves as u64;
                let activity = self.activity.get_mut(&index).expect("processed chunk");
                for b in 0..64 {
                    let bit = 1u64 << b;
                    if mask & bit == 0 {
                        continue;
                    }
                    activity.ttl[b] = if outcome.has_granular & bit == 0 {
                        0
                    } else if outcome.pending & bit != 0 {
                        SLEEP_TICKS
                    } else {
                        activity.ttl[b].saturating_sub(1)
                    };
                    if activity.ttl[b] == 0 {
                        activity.mask &= !bit;
                    }
                }
                let c = world.chunk_coord(index as usize);
                for (bit, &mask) in outcome.wake.iter().enumerate() {
                    if mask != 0 {
                        let bit = bit as i32;
                        let offset = IVec3::new(bit % 3 - 1, (bit / 3) % 3 - 1, bit / 9 - 1);
                        if let Some(n) = world.chunk_index(c + offset) {
                            to_wake.push((n as u32, mask));
                        }
                    }
                }
                trail.extend(outcome.trail);
                for p in outcome.exposed {
                    world.expose_neighbors(p);
                }
                for mv in outcome.deferred {
                    if world.get(mv.from) == mv.material && world.get(mv.to) == mv.displaced {
                        world.set(mv.to, mv.material);
                        world.set(mv.from, mv.displaced);
                        trail.push(mv);
                        let to_index = world
                            .chunk_index(World::chunk_of(mv.to))
                            .expect("move in bounds") as u32;
                        incoming
                            .entry(to_index)
                            .or_default()
                            .push(mv.to & IVec3::splat(CHUNK_SIZE - 1));
                    } else {
                        total_moves -= 1;
                    }
                }
            }
        }

        world.record_moves(trail.iter().map(|mv| (mv.from, mv.to, mv.material)));

        for (index, mask) in to_wake {
            self.wake(world, index, mask);
        }
        for (index, mask) in world.drain_wake_bricks() {
            self.wake(world, index, mask);
        }
        self.activity.retain(|_, a| a.mask != 0);
        self.active.retain(|i| self.activity.get(i).is_some_and(|a| a.mask & a.allowed != 0));
        self.active.sort_unstable();
        self.active.dedup();
        let (active_bricks, frozen_bricks) = self
            .activity
            .values()
            .fold((0, 0), |(active, frozen), a| (
                active + (a.mask & a.allowed).count_ones() as usize,
                frozen + (a.mask & !a.allowed).count_ones() as usize,
            ));
        let deferred_bricks = requested_bricks.saturating_sub(processed_bricks);

        self.tick += 1;
        self.stats = SimStats {
            active_chunks: self.active.len(),
            active_bricks,
            processed_bricks,
            deferred_bricks,
            frozen_bricks,
            budget_exhausted: deferred_bricks > 0,
            moves: total_moves,
            tick_ms: started.elapsed().as_secs_f32() * 1000.0,
        };
    }

    /// Recomputes the position-dependent part of gravity for active chunks whose value is stale.
    fn refresh_deviation(&mut self, world: &World) {
        let tick = self.tick as u32;
        let stale: Vec<u32> = self
            .active
            .iter()
            .copied()
            .filter(|i| {
                let stamp = self.activity[i].deviation_tick;
                stamp == NEVER || tick.wrapping_sub(stamp) >= DEVIATION_REFRESH_TICKS
            })
            .collect();
        if stale.is_empty() {
            return;
        }
        let body = world.body();
        let fresh: Vec<Vec3> = stale
            .par_iter()
            .map(|&i| body.deviation_at(chunk_center(world, i as usize)))
            .collect();
        for (i, v) in stale.into_iter().zip(fresh) {
            let activity = self.activity.get_mut(&i).expect("active chunk");
            activity.deviation = v;
            activity.deviation_tick = tick;
        }
    }

    fn simulate_chunk(
        &self,
        world: &World,
        index: usize,
        mask: u64,
        chunk: &mut Chunk,
        incoming: &[IVec3],
        obstacles: &[CollisionShape],
    ) -> Outcome {
        let mut out = Outcome::default();
        match chunk {
            Chunk::Procedural | Chunk::Coarse(_) => return out,
            Chunk::Uniform(m) if !self.props.granular[*m as usize] => return out,
            _ => {}
        }
        let coord = world.chunk_coord(index);
        let origin = coord * CHUNK_SIZE;
        let center = world.center();
        let body = world.body();
        let deviation = self
            .activity
            .get(&(index as u32))
            .map_or(Vec3::ZERO, |a| a.deviation);
        let here = origin.as_vec3() + Vec3::splat(CHUNK_SIZE as f32 * 0.5);
        let generators: Vec<GravityGenerator> = body
            .generators()
            .iter()
            .filter(|gen| gen.reaches(here, CHUNK_REACH))
            .copied()
            .collect();
        // Cells nearest the centre of attraction move first, so the order follows chunk gravity.
        let g = self.sphere.at(center, here)
            + deviation
            + generators.iter().map(|gen| gen.accel(here)).sum::<Vec3>();

        // Process cells nearest to the moon centre first so falling columns move together.
        let order = |axis_g: f32| -> [i32; BRICKS_PER_AXIS as usize] {
            if axis_g < 0.0 {
                [0, 1, 2, 3]
            } else {
                [3, 2, 1, 0]
            }
        };
        let bx_order = order(g.x);
        let by_order = order(g.y);
        let bz_order = order(g.z);
        let step = IVec3::new(
            if g.x < 0.0 { 1 } else { -1 },
            if g.y < 0.0 { 1 } else { -1 },
            if g.z < 0.0 { 1 } else { -1 },
        );
        let start = IVec3::select(
            step.cmpgt(IVec3::ZERO),
            IVec3::ZERO,
            IVec3::splat(BRICK - 1),
        );

        let mut ctx = ChunkCtx {
            sim: self,
            world,
            body,
            origin,
            center,
            deviation,
            generators,
            obstacles,
            fall_line: FallLine::new(g),
            moved: [0u64; 512],
            pending: FastSet::default(),
            out: &mut out,
        };
        for &cell in incoming {
            ctx.mark_moved(cell);
        }

        for &bz in &bz_order {
            for &by in &by_order {
                for &bx in &bx_order {
                    if mask & (1u64 << (bx + by * 4 + bz * 16)) == 0 {
                        continue;
                    }
                    let skip = match &*chunk {
                        Chunk::Uniform(m) => !ctx.sim.props.granular[*m as usize],
                        Chunk::Bricked(bricks) => match &bricks[(bx + by * 4 + bz * 16) as usize] {
                            Brick::Uniform(m) => !ctx.sim.props.granular[*m as usize],
                            Brick::Dense(_) => false,
                        },
                        Chunk::Procedural | Chunk::Coarse(_) => true,
                    };
                    if skip {
                        continue;
                    }
                    let base = IVec3::new(bx, by, bz) * BRICK;
                    for iz in 0..BRICK {
                        let z = base.z + start.z + iz * step.z;
                        for iy in 0..BRICK {
                            let y = base.y + start.y + iy * step.y;
                            for ix in 0..BRICK {
                                let x = base.x + start.x + ix * step.x;
                                ctx.update_voxel(chunk, IVec3::new(x, y, z));
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

#[inline]
fn chunk_center(world: &World, index: usize) -> Vec3 {
    (world.chunk_coord(index) * CHUNK_SIZE).as_vec3() + Vec3::splat(CHUNK_SIZE as f32 * 0.5)
}

/// Lattice path of a grain falling straight along gravity.
///
/// NOTE: the nearest of the 26 neighbours alone tilts the fall up to ~22° off real gravity, and
/// the player's camera follows real gravity, so sand visibly drifts sideways at diagonal spots.
/// Each fall advances one cell along the dominant axis and steps a minor axis whenever the
/// ideal line `b = a * slope` crosses a cell boundary (Bresenham). The decision depends only on
/// the coordinate along the dominant axis, so a falling layer moves as one, and the mean path
/// is parallel to gravity. Slopes come from the chunk's gravity (it turns by well under a degree
/// across a 32³ region); per-voxel slopes would scramble the step phase between neighbours.
#[derive(Clone, Copy, Debug)]
struct FallLine {
    major: usize,
    sign: i32,
    /// Minor-axis displacement per cell along the dominant axis, |slope| ≤ 1.
    minors: [(usize, f32); 2],
}

impl FallLine {
    fn new(g: Vec3) -> Self {
        let a = g.abs();
        let major = if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 };
        let ga = if g[major] == 0.0 { -1.0 } else { g[major] };
        let minors = [(major + 1) % 3, (major + 2) % 3].map(|axis| (axis, g[axis] / ga));
        Self { major, sign: if ga < 0.0 { -1 } else { 1 }, minors }
    }

    #[inline]
    fn step(&self, p: IVec3) -> IVec3 {
        let mut step = IVec3::ZERO;
        step[self.major] = self.sign;
        let a = p[self.major] as f32;
        let next = a + self.sign as f32;
        for (axis, slope) in self.minors {
            step[axis] = (next * slope).floor() as i32 - (a * slope).floor() as i32;
        }
        step
    }
}

/// Fx-style hasher; the pending-target set is hot and needs no DoS resistance.
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_i32(&mut self, v: i32) {
        self.write_u64(v as u32 as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastSet = HashSet<IVec3, BuildHasherDefault<FastHasher>>;

struct ChunkCtx<'a> {
    sim: &'a GranularSim,
    world: &'a World,
    body: &'a MoonBody,
    origin: IVec3,
    center: Vec3,
    /// Slowly varying gravity of this chunk (mass changes, spin), m/s².
    deviation: Vec3,
    /// Artificial gravity sources that reach this chunk.
    generators: Vec<GravityGenerator>,
    /// Player collision shapes sampled at the start of this simulation tick.
    obstacles: &'a [CollisionShape],
    /// Straight-down step pattern for this chunk's gravity.
    fall_line: FallLine,
    /// One bit per chunk voxel: already moved this tick.
    moved: [u64; 512],
    /// Out-of-chunk cells claimed by deferred moves this pass.
    pending: FastSet,
    out: &'a mut Outcome,
}

/// Sentinel for cells that must be treated as occupied (outside the world, claimed by a move).
const BLOCKED: MaterialId = 255;

#[inline]
fn local_index(l: IVec3) -> usize {
    (l.x + l.y * CHUNK_SIZE + l.z * CHUNK_SIZE * CHUNK_SIZE) as usize
}

#[inline]
fn inside(l: IVec3) -> bool {
    l.cmpge(IVec3::ZERO).all() && l.cmplt(IVec3::splat(CHUNK_SIZE)).all()
}

impl ChunkCtx<'_> {
    #[inline]
    fn read(&self, chunk: &Chunk, p: IVec3) -> MaterialId {
        let l = p - self.origin;
        let material = if inside(l) {
            chunk.get(l.x, l.y, l.z).unwrap_or(BLOCKED)
        } else if !self.world.in_bounds(p) || self.pending.contains(&p) {
            BLOCKED
        } else {
            self.world.get(p)
        };
        if material == AIR && self.obstacles.iter().any(|shape| shape.overlaps_cell(p)) {
            BLOCKED
        } else {
            material
        }
    }

    #[inline]
    fn is_moved(&self, l: IVec3) -> bool {
        let i = local_index(l);
        self.moved[i >> 6] & (1 << (i & 63)) != 0
    }

    #[inline]
    fn mark_moved(&mut self, l: IVec3) {
        let i = local_index(l);
        self.moved[i >> 6] |= 1 << (i & 63);
    }

    /// Records the brick containing a change and the touching neighbour bricks.
    #[inline]
    fn touch(&mut self, l: IVec3) {
        let local = l & IVec3::splat(BRICK - 1);
        let lo = IVec3::select(local.cmpeq(IVec3::ZERO), IVec3::NEG_ONE, IVec3::ZERO);
        let hi = IVec3::select(
            local.cmpeq(IVec3::splat(BRICK - 1)),
            IVec3::ONE,
            IVec3::ZERO,
        );
        let brick = IVec3::new(l.x / BRICK, l.y / BRICK, l.z / BRICK);
        for dz in lo.z..=hi.z {
            for dy in lo.y..=hi.y {
                for dx in lo.x..=hi.x {
                    let b = brick + IVec3::new(dx, dy, dz);
                    let c = IVec3::new(b.x.div_euclid(4), b.y.div_euclid(4), b.z.div_euclid(4));
                    let local = b & IVec3::splat(3);
                    let neighbour = ((c.x + 1) + 3 * (c.y + 1) + 9 * (c.z + 1)) as usize;
                    self.out.wake[neighbour] |= 1u64 << (local.x + 4 * local.y + 16 * local.z);
                }
            }
        }
        self.out.dirty |= 1u64 << vi_world::chunk::brick_index(l.x, l.y, l.z);
    }

    fn update_voxel(&mut self, chunk: &mut Chunk, l: IVec3) {
        let props = &self.sim.props;
        let m = match chunk.get(l.x, l.y, l.z) {
            Some(m) => m,
            None => return,
        };
        if !props.granular[m as usize] {
            return;
        }
        self.out.has_granular |= 1u64 << vi_world::chunk::brick_index(l.x, l.y, l.z);
        if self.is_moved(l) {
            return;
        }
        let p = self.origin + l;
        let at = p.as_vec3() + Vec3::splat(0.5);
        let to_center = self.center - at;
        let r2 = to_center.length_squared();
        if r2 < 1.0 {
            return;
        }
        let r = r2.sqrt();
        let mut g = to_center * (self.sim.sphere.accel(r) / r) + self.deviation;
        for gen in &self.generators {
            g += gen.accel(at);
        }
        let flow = self.body.flow_factor(g.length());
        if flow <= 0.0 {
            // Practically weightless: grains hang in place until something pulls on them.
            return;
        }
        let fall = *self.sim.gravity.lookup(g);
        let h = hash3(p, self.sim.tick as u32);

        // Near a generator's base the field can turn within a region; never step against it.
        let step = Some(self.fall_line.step(p))
            .filter(|s| s.as_vec3().dot(g) > 0.0)
            .unwrap_or(NEIGHBORS[fall.down as usize]);
        let down = p + step;
        let below = self.read(chunk, down);
        // NOTE: no density swapping between granular materials. Grains don't stratify like
        // fluids, and swapping made mined rubble sink through the regolith blanket.
        if below == AIR {
            if self.may_move(p, flow) {
                self.apply(chunk, p, down, m, AIR);
            }
            return;
        }

        let roll = h >> 8;
        if roll >= props.slide_threshold[m as usize] || fall.slide_count == 0 {
            return;
        }
        let up = p - step;
        if roll >= props.buried_slide_threshold[m as usize] && self.read(chunk, up) != AIR {
            return;
        }
        // The nearest lattice direction joins the slides whenever the straight fall steps elsewhere.
        let n = fall.slide_count as u32 + 1;
        let first = (h >> 1) % n;
        for k in 0..n {
            let s = (first + k) % n;
            let offset = if s == fall.slide_count as u32 { NEIGHBORS[fall.down as usize] } else { NEIGHBORS[fall.slides[s as usize] as usize] };
            if offset == step {
                continue;
            }
            let target = p + offset;
            if self.read(chunk, target) == AIR {
                if self.may_move(p, flow) {
                    self.apply(chunk, p, target, m, AIR);
                }
                return;
            }
        }
    }

    /// In weak gravity a grain that could move only does so with probability `flow`; its brick
    /// stays awake while it waits. Grains at rest never count as waiting.
    #[inline]
    fn may_move(&mut self, p: IVec3, flow: f32) -> bool {
        if flow >= 1.0 {
            return true;
        }
        let allowed =
            ((hash3(p, self.sim.tick as u32 ^ 0x9e37_79b9) & 0xffff) as f32) < flow * 65536.0;
        if !allowed {
            let l = p - self.origin;
            self.out.pending |= 1u64 << vi_world::chunk::brick_index(l.x, l.y, l.z);
        }
        allowed
    }

    fn apply(
        &mut self,
        chunk: &mut Chunk,
        from: IVec3,
        to: IVec3,
        material: MaterialId,
        displaced: MaterialId,
    ) {
        self.out.moves += 1;
        let lf = from - self.origin;
        let lt = to - self.origin;
        self.mark_moved(lf);
        if inside(lt) {
            chunk.set(lt.x, lt.y, lt.z, material);
            chunk.set(lf.x, lf.y, lf.z, displaced);
            self.out.trail.push(Move {
                from,
                to,
                material,
                displaced,
            });
            self.mark_moved(lt);
            self.touch(lf);
            self.touch(lt);
            let m = CHUNK_SIZE - 1;
            if displaced == AIR && (lf.cmpeq(IVec3::ZERO).any() || lf.cmpeq(IVec3::splat(m)).any())
            {
                self.out.exposed.push(from);
            }
        } else {
            self.pending.insert(to);
            self.out.deferred.push(Move {
                from,
                to,
                material,
                displaced,
            });
            self.touch(lf);
        }
    }
}

#[cfg(test)]
mod tests;
