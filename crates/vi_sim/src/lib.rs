//! Granular cellular automaton with radial gravity.
//!
//! Each tick every active chunk is processed in eight checkerboard passes (chunk coordinate
//! parity). A voxel moves at most one cell per tick, so chunks of equal parity never touch the
//! same voxels and run in parallel. Moves that cross into a neighbour chunk are deferred and
//! applied serially after the pass. Chunks without movement fall asleep after a few ticks.
//!
//! Gravity comes from the moon's physical body: radial while the moon is intact, leaning and
//! weakening as it is taken apart, plus artificial generators. Grains settle more slowly in
//! weak gravity and hang in place when there is practically none.

mod gravity;

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::noise::hash3;
use vi_core::{MaterialId, MaterialRegistry, AIR};
use vi_moon::{GravityGenerator, MoonBody, SphereGravity};
use vi_world::{Brick, Chunk, World, CHUNK_SIZE};

pub use gravity::{FallCandidates, GravityTable, NEIGHBORS};

/// Ticks without movement before a chunk sleeps.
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
    pub moves: u64,
    pub tick_ms: f32,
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
    has_granular: bool,
    /// Bit `(dx+1) + 3(dy+1) + 9(dz+1)` set for each neighbour chunk to wake.
    wake: u32,
    dirty: u64,
    deferred: Vec<Move>,
    /// In-chunk cells on a chunk face that turned into air.
    exposed: Vec<IVec3>,
    /// Some grain skipped its move because gravity is weak: keep the chunk awake.
    pending: bool,
}

/// Simulation state: which chunks are awake and the shared lookup tables.
pub struct GranularSim {
    gravity: GravityTable,
    /// Radial pull of the intact moon, per voxel.
    sphere: SphereGravity,
    /// Slowly varying part of gravity per chunk (m/s²) and the tick it was computed at.
    deviation: Vec<(Vec3, u32)>,
    props: Props,
    ttl: Vec<u8>,
    active: Vec<u32>,
    tick: u64,
    pub stats: SimStats,
}

impl GranularSim {
    pub fn new(world: &World) -> Self {
        Self {
            gravity: GravityTable::new(64),
            sphere: world.body().sphere_gravity().clone(),
            deviation: vec![(Vec3::ZERO, NEVER); world.chunk_count()],
            props: Props::new(world.materials()),
            ttl: vec![0; world.chunk_count()],
            active: Vec::new(),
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

    fn wake(&mut self, index: usize) {
        if self.ttl[index] == 0 {
            self.active.push(index as u32);
        }
        self.ttl[index] = SLEEP_TICKS;
    }

    /// Advances the automaton by one tick.
    pub fn step(&mut self, world: &mut World) {
        let started = Instant::now();
        for index in world.drain_wake() {
            self.wake(index as usize);
        }
        // Sorted so results don't depend on wake order (keeps runs reproducible).
        self.active.sort_unstable();
        self.active.dedup();
        self.refresh_deviation(world);

        let mut groups: [Vec<u32>; 8] = Default::default();
        for &index in &self.active {
            let c = world.chunk_coord(index as usize);
            let parity = (c.x & 1) | ((c.y & 1) << 1) | ((c.z & 1) << 2);
            groups[parity as usize].push(index);
        }

        let mut total_moves = 0u64;
        let mut processed: Vec<(u32, u32, bool, bool)> = Vec::with_capacity(self.active.len());
        let mut to_wake: Vec<usize> = Vec::new();
        for group in &groups {
            if group.is_empty() {
                continue;
            }
            let mut taken: Vec<(u32, Chunk)> = group.iter().map(|&i| (i, world.take_chunk(i as usize))).collect();
            let world_ref: &World = world;
            let outcomes: Vec<Outcome> = taken
                .par_iter_mut()
                .map(|(index, chunk)| self.simulate_chunk(world_ref, *index as usize, chunk))
                .collect();

            for ((index, chunk), outcome) in taken.into_iter().zip(outcomes) {
                let index = index as usize;
                world.put_chunk(index, chunk);
                world.mark_dirty(index, outcome.dirty);
                total_moves += outcome.moves as u64;
                processed.push((index as u32, outcome.moves, outcome.has_granular, outcome.pending));
                if outcome.wake != 0 {
                    let c = world.chunk_coord(index);
                    for bit in 0..27 {
                        if outcome.wake & (1 << bit) != 0 {
                            let offset = IVec3::new(bit % 3 - 1, (bit / 3) % 3 - 1, bit / 9 - 1);
                            if let Some(n) = world.chunk_index(c + offset) {
                                to_wake.push(n);
                            }
                        }
                    }
                }
                for p in outcome.exposed {
                    world.expose_neighbors(p);
                }
                for mv in outcome.deferred {
                    if world.get(mv.from) == mv.material && world.get(mv.to) == mv.displaced {
                        world.set(mv.to, mv.material);
                        world.set(mv.from, mv.displaced);
                    }
                }
            }
        }

        for (index, moves, has_granular, pending) in processed {
            let ttl = &mut self.ttl[index as usize];
            if moves > 0 || pending {
                *ttl = SLEEP_TICKS;
            } else if !has_granular {
                *ttl = 0;
            } else {
                *ttl = ttl.saturating_sub(1);
            }
        }
        for index in to_wake {
            self.wake(index);
        }
        for index in world.drain_wake() {
            self.wake(index as usize);
        }
        let ttl = &self.ttl;
        self.active.retain(|&i| ttl[i as usize] > 0);

        self.tick += 1;
        self.stats = SimStats {
            active_chunks: self.active.len(),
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
            .filter(|&i| {
                let stamp = self.deviation[i as usize].1;
                stamp == NEVER || tick.wrapping_sub(stamp) >= DEVIATION_REFRESH_TICKS
            })
            .collect();
        if stale.is_empty() {
            return;
        }
        let body = world.body();
        let fresh: Vec<Vec3> = stale.par_iter().map(|&i| body.deviation_at(chunk_center(world, i as usize))).collect();
        for (&i, v) in stale.iter().zip(fresh) {
            self.deviation[i as usize] = (v, tick);
        }
    }

    fn simulate_chunk(&self, world: &World, index: usize, chunk: &mut Chunk) -> Outcome {
        let mut out = Outcome::default();
        match chunk {
            Chunk::Procedural => return out,
            Chunk::Uniform(m) if !self.props.granular[*m as usize] => return out,
            _ => {}
        }
        let coord = world.chunk_coord(index);
        let origin = coord * CHUNK_SIZE;
        let center = world.center();
        let body = world.body();
        let deviation = self.deviation[index].0;
        let here = origin.as_vec3() + Vec3::splat(CHUNK_SIZE as f32 * 0.5);
        let generators: Vec<GravityGenerator> =
            body.generators().iter().filter(|gen| gen.reaches(here, CHUNK_REACH)).copied().collect();
        // Cells nearest the centre of attraction move first, so the order follows chunk gravity.
        let g = self.sphere.at(center, here) + deviation + generators.iter().map(|gen| gen.accel(here)).sum::<Vec3>();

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
        let step = IVec3::new(if g.x < 0.0 { 1 } else { -1 }, if g.y < 0.0 { 1 } else { -1 }, if g.z < 0.0 { 1 } else { -1 });
        let start = IVec3::select(step.cmpgt(IVec3::ZERO), IVec3::ZERO, IVec3::splat(BRICK - 1));

        let mut ctx = ChunkCtx {
            sim: self,
            world,
            origin,
            center,
            body,
            deviation,
            generators,
            moved: [0u64; 512],
            pending: FastSet::default(),
            out: &mut out,
        };

        for &bz in &bz_order {
            for &by in &by_order {
                for &bx in &bx_order {
                    let skip = match &*chunk {
                        Chunk::Uniform(m) => !ctx.sim.props.granular[*m as usize],
                        Chunk::Bricked(bricks) => match &bricks[(bx + by * 4 + bz * 16) as usize] {
                            Brick::Uniform(m) => !ctx.sim.props.granular[*m as usize],
                            Brick::Dense(_) => false,
                        },
                        Chunk::Procedural => true,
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
        if inside(l) {
            return chunk.get(l.x, l.y, l.z).unwrap_or(BLOCKED);
        }
        if !self.world.in_bounds(p) || self.pending.contains(&p) {
            return BLOCKED;
        }
        self.world.get(p)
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

    /// Records which neighbour chunks a change at local `l` can affect.
    #[inline]
    fn touch(&mut self, l: IVec3) {
        let m = CHUNK_SIZE - 1;
        let lo = IVec3::select(l.cmpeq(IVec3::ZERO), IVec3::NEG_ONE, IVec3::ZERO);
        let hi = IVec3::select(l.cmpeq(IVec3::splat(m)), IVec3::ONE, IVec3::ZERO);
        for dz in lo.z..=hi.z {
            for dy in lo.y..=hi.y {
                for dx in lo.x..=hi.x {
                    self.out.wake |= 1 << ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1));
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
        self.out.has_granular = true;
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
        let strength = g.length();
        let flow = self.body.flow_factor(strength);
        if flow <= 0.0 {
            // Practically weightless: grains hang in place until something pulls on them.
            return;
        }
        let h = hash3(p, self.sim.tick as u32);
        let fall = *self.sim.gravity.lookup(g);

        let down = p + NEIGHBORS[fall.down as usize];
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
        let up = p - NEIGHBORS[fall.down as usize];
        if roll >= props.buried_slide_threshold[m as usize] && self.read(chunk, up) != AIR {
            return;
        }
        let n = fall.slide_count as u32;
        let first = (h >> 1) % n;
        for k in 0..n {
            let s = fall.slides[((first + k) % n) as usize];
            let target = p + NEIGHBORS[s as usize];
            if self.read(chunk, target) == AIR {
                if self.may_move(p, flow) {
                    self.apply(chunk, p, target, m, AIR);
                }
                return;
            }
        }
    }

    /// In weak gravity a grain that could move only does so with probability `flow`; the chunk
    /// stays awake while it waits. Grains at rest never count as waiting.
    #[inline]
    fn may_move(&mut self, p: IVec3, flow: f32) -> bool {
        if flow >= 1.0 {
            return true;
        }
        let allowed = ((hash3(p, self.sim.tick as u32 ^ 0x9e37_79b9) & 0xffff) as f32) < flow * 65536.0;
        if !allowed {
            self.out.pending = true;
        }
        allowed
    }

    fn apply(&mut self, chunk: &mut Chunk, from: IVec3, to: IVec3, material: MaterialId, displaced: MaterialId) {
        self.out.moves += 1;
        let lf = from - self.origin;
        let lt = to - self.origin;
        self.mark_moved(lf);
        if inside(lt) {
            chunk.set(lt.x, lt.y, lt.z, material);
            chunk.set(lf.x, lf.y, lf.z, displaced);
            self.mark_moved(lt);
            self.touch(lf);
            self.touch(lt);
            let m = CHUNK_SIZE - 1;
            if displaced == AIR && (lf.cmpeq(IVec3::ZERO).any() || lf.cmpeq(IVec3::splat(m)).any()) {
                self.out.exposed.push(from);
            }
        } else {
            self.pending.insert(to);
            self.out.deferred.push(Move { from, to, material, displaced });
            self.touch(lf);
        }
    }
}

#[cfg(test)]
mod tests;
