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

mod footprint;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::time::Instant;

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::noise::hash3;
use vi_core::{CollisionShape, FootPressure, MaterialId, MaterialRegistry, OrientedCapsule, AIR};
use vi_moon::{GravityGenerator, MoonBody, SphereGravity};
use vi_world::{Brick, Chunk, VoxelWorld, CHUNK_SIZE};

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

/// Work limit for one step, counted in 8³ storage bricks. Never a time limit: what a tick
/// processes and defers is a function of the world and the budget alone, so a slower machine
/// takes longer per tick instead of simulating differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimBudget {
    pub max_bricks: usize,
}

impl Default for SimBudget {
    fn default() -> Self {
        Self {
            max_bricks: 4096,
        }
    }
}

/// Material properties flattened into arrays for the hot loop.
#[derive(Clone)]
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
    production: bool,
}

#[derive(Default)]
struct Outcome {
    moves: u32,
    has_granular: u64,
    /// Brick masks for neighbour chunks, indexed by `(dx+1) + 3(dy+1) + 9(dz+1)`.
    wake: [u64; 27],
    /// Autonomous causal wakes from successful in-region production moves.
    production_wake: [u64; 27],
    dirty: u64,
    deferred: Vec<Move>,
    /// In-chunk cells on a chunk face that turned into air.
    exposed: Vec<IVec3>,
    /// In-chunk moves, for animation.
    trail: Vec<Move>,
    /// Bricks where a grain skipped its move because gravity is weak: keep them awake.
    pending: u64,
}

#[derive(Clone)]
struct Activity {
    ttl: [u8; 64],
    mask: u64,
    allowed: u64,
    /// Actual production-caused activity, retained until the brick settles.
    production: u64,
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
            production: 0,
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

    fn eligible(&self) -> u64 { self.mask & (self.allowed | self.production) }

    fn select(&mut self, limit: usize) -> u64 {
        let mut rotated = self.eligible().rotate_right(self.cursor);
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

/// Player proximity limits work but never creates wake requests.
/// Bounds and masks use the 8³ storage grid, while work is still batched by 32³ regions.
#[derive(Clone)]
struct SimulationArea {
    centers: Vec<Vec3>,
    radius_squared: f32,
}

impl SimulationArea {
    fn mask(&self, world: &VoxelWorld, index: u32) -> u64 {
        self.centers.iter().copied().fold(0, |mask, center| {
            if mask == u64::MAX { mask } else { mask | self.sphere_mask(world, index, center) }
        })
    }

    fn sphere_mask(&self, world: &VoxelWorld, index: u32, center: Vec3) -> u64 {
        let mut mask = 0;
        let min = (world.chunk_coord(index as usize) * CHUNK_SIZE).as_vec3();
        let max = min + Vec3::splat(CHUNK_SIZE as f32);
        if center.clamp(min, max).distance_squared(center) > self.radius_squared {
            return mask;
        }
        if (min - center).abs().max((max - center).abs()).length_squared()
            <= self.radius_squared
        {
            return u64::MAX;
        }
        for b in 0..64 {
            let origin = min + IVec3::new(b % 4, b / 4 % 4, b / 16).as_vec3() * BRICK as f32;
            if center.clamp(origin, origin + Vec3::splat(BRICK as f32))
                .distance_squared(center) <= self.radius_squared
            {
                mask |= 1u64 << b;
            }
        }
        mask
    }
}

/// Simulation state: which chunks are awake and the shared lookup tables.
#[derive(Clone)]
pub struct GranularSim {
    gravity: Arc<GravityTable>,
    /// Radial pull of the intact moon, per voxel.
    sphere: SphereGravity,
    props: Props,
    activity: HashMap<u32, Activity>,
    active: Vec<u32>,
    /// Machine-phase wake requests become eligible at the next granular phase.
    pending_production: Vec<(u32, u64)>,
    area: Option<SimulationArea>,
    tick: u64,
    pub stats: SimStats,
}

impl GranularSim {
    pub fn new(world: &VoxelWorld) -> Self {
        Self {
            gravity: Arc::new(GravityTable::new(64)),
            sphere: world.body().sphere_gravity().clone(),
            props: Props::new(world.materials()),
            activity: HashMap::new(),
            active: Vec::new(),
            pending_production: Vec::new(),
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

    /// Feeds what decides future steps (awake bricks, sleep timers, scheduling cursors) into `h`,
    /// in chunk-index order. Gravity caches are derived and left out.
    pub fn hash_state(&self, h: &mut vi_core::determinism::StateHasher) {
        self.hash_state_with_production(h, true);
    }

    /// Historical reference hashes predate autonomous work.
    pub fn hash_state_with_production(&self, h: &mut vi_core::determinism::StateHasher, include_production: bool) {
        h.write_u64(self.tick);
        let mut indices: Vec<u32> = self.activity.keys().copied().collect();
        indices.sort_unstable();
        h.write_u64(indices.len() as u64);
        for i in indices {
            let a = &self.activity[&i];
            h.write_u32(i);
            h.write_u64(a.mask);
            h.write_u64(a.allowed);
            if include_production { h.write_u64(a.production); }
            h.write_u64(a.last_step);
            h.write_u32(a.cursor);
            h.write_bytes(&a.ttl);
        }
        if include_production {
            h.write_u64(self.pending_production.len() as u64);
            for &(index, mask) in &self.pending_production { h.write_u32(index); h.write_u64(mask); }
        }
    }

    /// Restricts work to the player's sphere (world voxel coordinates).
    /// Moving the sphere only resumes saved activity; untouched terrain stays asleep.
    /// Wake masks and timers outside it survive detail eviction, without catch-up ticks.
    pub fn set_simulation_area(&mut self, world: &VoxelWorld, center: Vec3, radius: f32) {
        self.set_simulation_areas(world, std::slice::from_ref(&center), radius);
    }

    /// A shared world tick can activate the union of every player's sphere,
    /// while preserving one set of activity timers and one deterministic step.
    pub fn set_simulation_areas(&mut self, world: &VoxelWorld, centers: &[Vec3], radius: f32) {
        let radius_squared = radius.max(0.0).powi(2);
        if self.area.as_ref().is_some_and(|a| {
            a.centers == centers && a.radius_squared == radius_squared
        }) {
            return;
        }
        let area = SimulationArea { centers: centers.to_vec(), radius_squared };
        self.active.clear();
        // determinism: ok — the active list is sorted and deduplicated before it is used
        for (&i, a) in &mut self.activity {
            a.allowed = area.mask(world, i);
            if a.eligible() != 0 {
                self.active.push(i);
            }
        }
        self.area = Some(area);
    }

    fn wake(&mut self, world: &VoxelWorld, index: u32, bricks: u64) {
        self.wake_kind(world, index, bricks, false);
    }

    /// Immediately after machines tick, consume the exact terrain wake requests
    /// they generated. Normal player/meteor requests are drained before that phase.
    /// Do not activate the theoretical work volume of a machine.
    pub fn capture_production_wakes(&mut self, world: &mut VoxelWorld) {
        debug_assert!(self.pending_production.is_empty(), "capture once after each granular phase");
        self.pending_production = world.drain_wake_bricks();
        self.pending_production.sort_unstable_by_key(|&(index, _)| index);
    }

    fn wake_kind(&mut self, world: &VoxelWorld, index: u32, bricks: u64, production: bool) {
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
        let was_active = activity.eligible() != 0;
        activity.wake(bricks);
        if production { activity.production |= bricks; }
        if !was_active && activity.eligible() != 0 {
            self.active.push(index);
        }
    }

    /// Advances the automaton by one tick.
    pub fn step(&mut self, world: &mut VoxelWorld) {
        self.advance(world, None, &[]);
    }

    /// Advances the automaton while treating the supplied collision shapes as temporary solids.
    pub fn step_with_obstacles(&mut self, world: &mut VoxelWorld, obstacles: &[CollisionShape]) {
        self.advance(world, None, obstacles);
    }

    /// Advances a bounded amount of work around `focus` (world voxel coordinates).
    /// Deferred bricks keep their sleep timers and receive increasing scheduling priority.
    pub fn step_budgeted(&mut self, world: &mut VoxelWorld, focus: Vec3, budget: SimBudget) {
        self.advance(world, Some((std::slice::from_ref(&focus), budget)), &[]);
    }

    /// Advances a bounded step while treating the supplied collision shapes as temporary solids.
    pub fn step_budgeted_with_obstacles(
        &mut self,
        world: &mut VoxelWorld,
        focus: Vec3,
        budget: SimBudget,
        obstacles: &[CollisionShape],
    ) {
        self.step_budgeted_with_focuses(world, std::slice::from_ref(&focus), budget, obstacles);
    }

    /// One global budget; prioritize by the nearest active actor, not by the
    /// last actor processed. Logical age and chunk-index tie breaks are unchanged.
    pub fn step_budgeted_with_focuses(
        &mut self,
        world: &mut VoxelWorld,
        focuses: &[Vec3],
        budget: SimBudget,
        obstacles: &[CollisionShape],
    ) {
        self.advance(world, Some((focuses, budget)), obstacles);
    }

    /// Wakes loose matter touching the one authoritative player capsule, including its
    /// physics collision skin. Buildings activate soil through voxel edits instead.
    pub fn wake_player_contacts(&self, world: &mut VoxelWorld, mut capsule: OrientedCapsule) {
        capsule.radius += 0.02; // Physics leaves a 0.01 voxel contact gap.
        let shape = CollisionShape::Capsule(capsule);
        let lo = (shape.center() - shape.aabb_half()).floor().as_ivec3().max(IVec3::ZERO);
        let hi = (shape.center() + shape.aabb_half()).floor().as_ivec3()
            .min(IVec3::splat(world.size_voxels() - 1));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let cell = IVec3::new(x, y, z);
                    if world.materials().is_granular(world.get(cell)) && shape.overlaps_cell(cell) {
                        world.wake_around(cell);
                    }
                }
            }
        }
    }

    /// Applies supported mass through non-solid tread samples derived from the capsule bottom.
    /// Only loose soil is displaced; short ballistic motion preserves every grain and local gravity.
    pub fn apply_capsule_pressure(
        &self,
        world: &mut VoxelWorld,
        capsule: OrientedCapsule,
        look: Vec3,
        pressure: FootPressure,
    ) -> u32 {
        footprint::stamp_capsule(world, capsule, look, pressure)
    }

    fn advance(
        &mut self,
        world: &mut VoxelWorld,
        budget: Option<(&[Vec3], SimBudget)>,
        obstacles: &[CollisionShape],
    ) {
        let started = Instant::now();
        for (index, mask) in std::mem::take(&mut self.pending_production) {
            self.wake_kind(world, index, mask, true);
        }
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
            .map(|i| self.activity[i].eligible().count_ones() as usize)
            .sum();
        if let Some((focuses, _)) = budget {
            let priority = |index: u32| {
                let center = (world.chunk_coord(index as usize).as_vec3() + Vec3::splat(0.5))
                    * CHUNK_SIZE as f32;
                let distance =
                    focuses.iter().map(|&focus| center.distance_squared(focus))
                        .min_by(f32::total_cmp).unwrap_or(0.0) as f64 / (CHUNK_SIZE * CHUNK_SIZE) as f64;
                let a = &self.activity[&index];
                let age = self.tick.saturating_sub(a.last_step) as f64;
                // Out-of-radius production work competes as local work; it must not
                // wait for hundreds of age ticks just because players are far away.
                let distance = if a.mask & a.production & !a.allowed != 0 { 0.0 } else { distance };
                distance - age * age
            };
            let mut ranked: Vec<_> = ordered.iter().map(|&index| (index, priority(index))).collect();
            ranked.sort_unstable_by(|(a, pa), (b, pb)| pa.total_cmp(pb).then_with(|| a.cmp(b)));
            ordered.clear();
            ordered.extend(ranked.into_iter().map(|(index, _)| index));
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
        let mut production_wakes = BTreeMap::<u32, u64>::new();
        let mut trail: Vec<Move> = Vec::new();
        let mut incoming: HashMap<u32, Vec<IVec3>> = HashMap::new();
        let mut remaining = budget.map_or(usize::MAX, |(_, b)| b.max_bricks);
        // Fixed batch size: the order in which chunks see each other's moves is part of the rules.
        let batch_chunks = if budget.is_some() { 12 } else { usize::MAX };
        loop {
            if remaining == 0 {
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
            let world_ref: &VoxelWorld = world;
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
                        activity.production &= !bit;
                    }
                }
                let c = world.chunk_coord(index as usize);
                for (bit, &mask) in outcome.wake.iter().enumerate() {
                    if mask != 0 {
                        let bit = bit as i32;
                        let offset = IVec3::new(bit % 3 - 1, (bit / 3) % 3 - 1, bit / 9 - 1);
                        if let Some(n) = world.chunk_index(c + offset) {
                            to_wake.push((n as u32, mask));
                            let autonomous = outcome.production_wake[bit as usize];
                            if autonomous != 0 { *production_wakes.entry(n as u32).or_default() |= autonomous; }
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
                        if mv.production {
                            production_wake_around(world, mv.from, &mut production_wakes);
                            production_wake_around(world, mv.to, &mut production_wakes);
                        }
                        trail.push(mv);
                        let to_index = world
                            .chunk_index(VoxelWorld::chunk_of(mv.to))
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
        for (index, mask) in production_wakes { self.wake_kind(world, index, mask, true); }
        self.activity.retain(|_, a| a.mask != 0);
        self.active.retain(|i| self.activity.get(i).is_some_and(|a| a.eligible() != 0));
        self.active.sort_unstable();
        self.active.dedup();
        let (active_bricks, frozen_bricks) = self
            .activity
            .values()
            .fold((0, 0), |(active, frozen), a| (
                active + a.eligible().count_ones() as usize,
                frozen + (a.mask & !(a.allowed | a.production)).count_ones() as usize,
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
    fn refresh_deviation(&mut self, world: &VoxelWorld) {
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
        world: &VoxelWorld,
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
        // Falls and diagonal clearance read one cell past the region boundary.
        let obstacles: Vec<_> = obstacles.iter().copied()
            .filter(|shape| obstacle_reaches_chunk(*shape, here))
            .collect();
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

        let production_mask = self.activity.get(&(index as u32)).map_or(0, |a| a.production);
        let mut ctx = ChunkCtx {
            sim: self,
            world,
            body,
            origin,
            center,
            deviation,
            generators,
            obstacles: &obstacles,
            fall_line: FallLine::new(g),
            moved: [0u64; 512],
            production: false,
            pending: FastSet::default(),
            out: &mut out,
        };
        // determinism: ok — a per-chunk Vec filled in canonical processing order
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
                    ctx.production = production_mask & (1u64 << (bx + by * 4 + bz * 16)) != 0;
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
fn obstacle_reaches_chunk(shape: CollisionShape, center: Vec3) -> bool {
    let half = shape.aabb_half() + Vec3::splat(CHUNK_SIZE as f32 * 0.5 + 1.0);
    (shape.center() - center).abs().cmple(half).all()
}

#[inline]
fn chunk_center(world: &VoxelWorld, index: usize) -> Vec3 {
    (world.chunk_coord(index) * CHUNK_SIZE).as_vec3() + Vec3::splat(CHUNK_SIZE as f32 * 0.5)
}

/// Authoritative wake footprint of a successful cross-region move.
fn production_wake_around(world: &VoxelWorld, p: IVec3, wakes: &mut BTreeMap<u32, u64>) {
    let brick = p.div_euclid(IVec3::splat(BRICK));
    let local = p & IVec3::splat(BRICK - 1);
    let lo = IVec3::select(local.cmpeq(IVec3::ZERO), IVec3::NEG_ONE, IVec3::ZERO);
    let hi = IVec3::select(local.cmpeq(IVec3::splat(BRICK - 1)), IVec3::ONE, IVec3::ZERO);
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let q = (brick + IVec3::new(x, y, z)) * BRICK;
                if !world.in_bounds(q) { continue; }
                let index = world.chunk_index(VoxelWorld::chunk_of(q)).expect("in bounds") as u32;
                let local = q & IVec3::splat(CHUNK_SIZE - 1);
                *wakes.entry(index).or_default() |= 1u64 << vi_world::chunk::brick_index(local.x, local.y, local.z);
            }
        }
    }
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
    world: &'a VoxelWorld,
    body: &'a MoonBody,
    origin: IVec3,
    center: Vec3,
    /// Slowly varying gravity of this chunk (mass changes, spin), m/s².
    deviation: Vec3,
    /// Artificial gravity sources that reach this chunk.
    generators: Vec<GravityGenerator>,
    /// Collision shapes that can affect reads in this region.
    obstacles: &'a [CollisionShape],
    /// Straight-down step pattern for this chunk's gravity.
    fall_line: FallLine,
    /// One bit per chunk voxel: already moved this tick.
    moved: [u64; 512],
    production: bool,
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
    fn touch(&mut self, l: IVec3, production: bool) {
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
                    let bit = 1u64 << (local.x + 4 * local.y + 16 * local.z);
                    self.out.wake[neighbour] |= bit;
                    if production { self.out.production_wake[neighbour] |= bit; }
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
        // Near a generator's base the field can turn within a region; never step against it.
        let step = Some(self.fall_line.step(p))
            .filter(|s| s.as_vec3().dot(g) > 0.0)
            .unwrap_or(NEIGHBORS[fall.down as usize]);
        let down = p + step;
        let below = self.read(chunk, down);
        // NOTE: no density swapping between granular materials. Grains don't stratify like
        // fluids, and swapping made mined rubble sink through the regolith blanket.
        if below == AIR && self.clear_step(chunk, p, down) {
            if self.may_move(p, flow) {
                self.apply(chunk, p, down, m, AIR);
            }
            return;
        }

        let h = hash3(p, self.sim.tick as u32);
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
            if self.read(chunk, target) == AIR && self.clear_step(chunk, p, target) {
                if self.may_move(p, flow) {
                    self.apply(chunk, p, target, m, AIR);
                }
                return;
            }
        }
    }

    fn clear_step(&self, chunk: &Chunk, from: IVec3, to: IVec3) -> bool {
        vi_world::clear_diagonal_step(from, to, |cell| {
            let m = self.read(chunk, cell);
            m != AIR && !self.sim.props.granular[m as usize]
        })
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
                production: self.production,
            });
            self.mark_moved(lt);
            self.touch(lf, self.production);
            self.touch(lt, self.production);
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
                production: self.production,
            });
            self.touch(lf, false);
        }
    }
}

#[cfg(test)]
mod tests;
