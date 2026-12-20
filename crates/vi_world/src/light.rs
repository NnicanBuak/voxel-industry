//! Volumetric light on the 8³ brick grid (a "chunk" for the player, 0.8 m).
//!
//! Minecraft-style propagation, one level per brick:
//! * sky light (0..=15) starts above the highest terrain and descends through open bricks
//!   without loss along the local "down"; every sideways or upward step costs one level, so a
//!   sealed cave stays at 0 and a cave mouth fades with distance from the entrance;
//! * block light (0..=15) comes from emitters (the player's lamp, machines) and loses one
//!   level per brick through open space.
//!
//! Storage is a dense toroidal window of `size³` bricks around the camera, one byte per brick
//! (sky in the low nibble, block light in the high nibble) plus a one-byte brick class.
//! Updates are incremental: a changed brick queues a removal flood (old light is erased where it
//! could have come from the brick) followed by an addition flood from the surviving
//! neighbours. All work is bounded by an operation budget so it can run in the frame's slack.
//!
//! The engine knows nothing about [`crate::World`]: it queries a [`LightSource`].
//! [`WorldLight`] adapts the voxel world.

use glam::{IVec3, Vec3};
use std::collections::VecDeque;

use crate::chunk::BRICK_SIZE;
use crate::world::{BrickView, VoxelWorld};

/// Block light of an open brick holding glowing ore (a neighbour of one gets two levels less).
const GLOW_LEVEL: u8 = 13;
/// Ore voxels that make a brick shine; single stray voxels do not light a room.
const GLOW_MIN_VOXELS: usize = 6;
const BRICK_VOLUME: usize = (BRICK_SIZE * BRICK_SIZE * BRICK_SIZE) as usize;

/// Highest light level.
pub const MAX_LIGHT: u8 = 15;

/// GPU sample of a brick that is not classified yet (bit above the sky, block and glow nibbles).
/// The shader never reads it as light: the brick window defers to the far cascade there and the
/// far cascade reads it as dark, so a freshly shifted window edge never flashes bright.
pub const UNKNOWN_SAMPLE: u32 = 1 << 12;

/// Share of a brick's voxels that must be air for light to pass through it. A brick that is
/// mostly rock blocks light: thin walls under 0.8 m are below the resolution of the field.
pub const OPEN_AIR_VOXELS: usize = 128;

const DIRS: [IVec3; 6] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// A brick either lets light through or stops it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrickKind {
    Opaque,
    Open,
}

/// World knowledge the light field needs.
pub trait LightSource {
    /// Whether light passes through `brick` (brick coordinates).
    fn kind(&self, brick: IVec3) -> BrickKind;
    /// Bricks above the highest possible terrain: always full sky light.
    fn sky_exposed(&self, brick: IVec3) -> bool;
    /// Unit vector pointing away from the ground at `brick`.
    fn up(&self, brick: IVec3) -> Vec3;
    /// Block light (0..=15) that an open `brick` emits on its own, e.g. next to glowing ore.
    fn glow(&self, _brick: IVec3) -> u8 {
        0
    }
}

/// Light levels lost when an opaque brick borrows light from an opaque neighbour's open neighbour.
const BORROW_FALL_OFF: u8 = 2;
const UNKNOWN: u8 = 0;
const OPAQUE: u8 = 1;
const OPEN: u8 = 2;

const SKY: usize = 0;
const BLOCK: usize = 1;
/// Light of glowing ore: its own channel so the shader can tint it with the ore colour.
const GLOW: usize = 2;
const GREEN: usize = 3;
const CHANNELS: [usize; 4] = [SKY, BLOCK, GLOW, GREEN];

struct FillJob {
    lo: IVec3,
    hi: IVec3,
    next: IVec3,
}

/// Counters of the last [`LightField::update`] calls, for the F3 panel and tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct LightStats {
    /// Flood steps, brick classifications and refreshes done since the last reset.
    pub ops: u64,
    /// Bricks still waiting in any queue.
    pub pending: usize,
}

/// Dense toroidal window of light levels, see the module docs.
pub struct LightField {
    n: i32,
    mask: i32,
    origin: IVec3,
    kind: Vec<u8>,
    level: [Vec<u8>; 4],
    /// Static block-light emission of an open brick, from `LightSource::glow`.
    glow: Vec<u8>,
    /// Number of bricks with a non-zero `glow`; lets the renderer skip the glow channel.
    glowing: usize,
    emitters: Vec<(IVec3, u8)>,
    green_emitters: Vec<(IVec3, u8)>,
    removals: [VecDeque<(IVec3, u8)>; 4],
    additions: [VecDeque<IVec3>; 4],
    refresh: Vec<IVec3>,
    refresh_queued: Vec<bool>,
    fills: Vec<FillJob>,
    dirty_slabs: Vec<bool>,
    any_dirty: bool,
    total_ops: u64,
    placed: bool,
}

impl LightField {
    /// Window of `size`³ bricks; `size` must be a power of two and a multiple of 4.
    pub fn new(size: i32) -> Self {
        assert!(size >= 4 && (size & (size - 1)) == 0, "light window must be a power of two");
        let volume = (size as usize).pow(3);
        Self {
            n: size,
            mask: size - 1,
            origin: IVec3::ZERO,
            kind: vec![UNKNOWN; volume],
            level: [vec![0; volume], vec![0; volume], vec![0; volume], vec![0; volume]],
            glow: vec![0; volume],
            glowing: 0,
            emitters: Vec::new(),
            green_emitters: Vec::new(),
            removals: [VecDeque::new(), VecDeque::new(), VecDeque::new(), VecDeque::new()],
            additions: [VecDeque::new(), VecDeque::new(), VecDeque::new(), VecDeque::new()],
            refresh: Vec::new(),
            refresh_queued: vec![false; volume],
            fills: Vec::new(),
            dirty_slabs: vec![false; size as usize],
            any_dirty: false,
            total_ops: 0,
            placed: false,
        }
    }

    /// Window edge, bricks.
    pub fn size(&self) -> i32 {
        self.n
    }

    /// Lowest brick coordinate inside the window.
    pub fn origin(&self) -> IVec3 {
        self.origin
    }

    #[inline]
    pub fn contains(&self, b: IVec3) -> bool {
        let d = b - self.origin;
        d.x >= 0 && d.y >= 0 && d.z >= 0 && d.x < self.n && d.y < self.n && d.z < self.n
    }

    #[inline]
    fn index(&self, b: IVec3) -> usize {
        let m = self.mask;
        ((b.x & m) + (b.y & m) * self.n + (b.z & m) * self.n * self.n) as usize
    }

    #[inline]
    fn mark(&mut self, b: IVec3) {
        // slab_samples reads direct neighbours and borrowed_light reads two hops away.
        for dz in -1..=1 {
            self.dirty_slabs[((b.z + dz) & self.mask) as usize] = true;
        }
        for dz in [-1, 1] {
            let wall = b + IVec3::Z * dz;
            if self.contains(wall) && self.kind[self.index(wall)] == OPAQUE {
                self.dirty_slabs[((b.z + 2 * dz) & self.mask) as usize] = true;
            }
        }
        self.any_dirty = true;
    }

    /// Sky light of a brick inside the window.
    pub fn sky(&self, b: IVec3) -> Option<u8> {
        self.contains(b).then(|| self.level[SKY][self.index(b)])
    }

    /// Block light of a brick inside the window.
    pub fn block(&self, b: IVec3) -> Option<u8> {
        self.contains(b).then(|| self.level[BLOCK][self.index(b)])
    }

    /// Brightest of both channels, `None` outside the window.
    pub fn max_level(&self, b: IVec3) -> Option<u8> {
        Some(self.sky(b)?.max(self.block(b)?))
    }

    /// Whether `b` is classified as open (false for unknown bricks and outside the window).
    pub fn is_open(&self, b: IVec3) -> bool {
        self.contains(b) && self.kind[self.index(b)] == OPEN
    }

    /// Whether every queue is empty and the whole window is classified.
    pub fn is_settled(&self) -> bool {
        self.fills.is_empty()
            && self.refresh.is_empty()
            && self.removals.iter().all(VecDeque::is_empty)
            && self.additions.iter().all(VecDeque::is_empty)
    }

    pub fn stats(&self) -> LightStats {
        LightStats {
            ops: self.total_ops,
            pending: self.refresh.len()
                + self.removals.iter().map(VecDeque::len).sum::<usize>()
                + self.additions.iter().map(VecDeque::len).sum::<usize>()
                + self.fills.iter().map(|f| ((f.hi - f.lo).element_product().max(0)) as usize).sum::<usize>(),
        }
    }

    /// Moves the window so that it is centred on `center` (brick coordinates). The window only
    /// shifts once the centre drifted `size / 8` bricks, which keeps it still while walking.
    pub fn recenter(&mut self, center: IVec3) {
        let first = !self.placed;
        self.placed = true;
        let want = center - IVec3::splat(self.n / 2);
        let step = (self.n / 8).max(1);
        let mut target = self.origin;
        for a in 0..3 {
            if first || (want[a] - self.origin[a]).abs() >= step {
                target[a] = want[a];
            }
        }
        if first {
            self.origin = target;
            self.fills.push(FillJob {
                lo: target,
                hi: target + IVec3::splat(self.n),
                next: target,
            });
            return;
        }
        let mut cur = self.origin;
        for a in 0..3 {
            if target[a] == cur[a] {
                continue;
            }
            let mut next = cur;
            next[a] = target[a];
            let d = target[a] - cur[a];
            let (lo_a, hi_a) = if d.abs() >= self.n {
                (next[a], next[a] + self.n)
            } else if d > 0 {
                (cur[a] + self.n, next[a] + self.n)
            } else {
                (next[a], cur[a])
            };
            let mut lo = next;
            let mut hi = next + IVec3::splat(self.n);
            lo[a] = lo_a;
            hi[a] = hi_a;
            self.clear_box(lo, hi);
            self.fills.push(FillJob { lo, hi, next: lo });
            cur = next;
        }
        self.origin = target;
    }

    fn clear_box(&mut self, lo: IVec3, hi: IVec3) {
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let i = self.index(IVec3::new(x, y, z));
                    self.kind[i] = UNKNOWN;
                    self.level[SKY][i] = 0;
                    self.level[BLOCK][i] = 0;
                    self.level[GLOW][i] = 0;
                    self.level[GREEN][i] = 0;
                    self.set_glow(i, 0);
                    self.refresh_queued[i] = false;
                }
            }
            // Clearing a whole slice can remove donors on either side of the wrap.
            for dz in -2..=2 {
                self.dirty_slabs[((z + dz) & self.mask) as usize] = true;
            }
        }
        self.any_dirty = true;
    }

    /// Reports that the voxels of `brick` changed; its class is re-evaluated on the next update.
    pub fn invalidate(&mut self, brick: IVec3) {
        if !self.contains(brick) {
            return;
        }
        let i = self.index(brick);
        if !self.refresh_queued[i] {
            self.refresh_queued[i] = true;
            self.refresh.push(brick);
        }
    }

    /// Replaces the set of dynamic emitters (brick, level 1..=15). Unchanged emitters cost nothing.
    pub fn set_emitters(&mut self, emitters: &[(IVec3, u8)]) {
        self.set_channel_emitters(BLOCK, emitters);
    }

    pub fn set_green_emitters(&mut self, emitters: &[(IVec3, u8)]) {
        self.set_channel_emitters(GREEN, emitters);
    }

    fn set_channel_emitters(&mut self, channel: usize, emitters: &[(IVec3, u8)]) {
        let old = if channel == BLOCK { std::mem::take(&mut self.emitters) } else { std::mem::take(&mut self.green_emitters) };
        let wanted: Vec<(IVec3, u8)> = emitters.iter().map(|&(b, l)| (b, l.min(MAX_LIGHT))).filter(|&(_, l)| l > 0).collect();
        for &(b, l) in &old {
            if wanted.contains(&(b, l)) || !self.contains(b) { continue; }
            let i = self.index(b);
            let current = self.level[channel][i];
            if current > 0 {
                self.level[channel][i] = 0;
                self.mark(b);
                self.removals[channel].push_back((b, current));
            }
        }
        for &(b, l) in &wanted {
            if !self.contains(b) || old.contains(&(b, l)) { continue; }
            let i = self.index(b);
            if self.level[channel][i] < l {
                self.level[channel][i] = l;
                self.mark(b);
                self.additions[channel].push_back(b);
            }
        }
        if channel == BLOCK { self.emitters = wanted; } else { self.green_emitters = wanted; }
    }

    fn set_glow(&mut self, i: usize, glow: u8) {
        self.glowing = self.glowing + usize::from(glow > 0) - usize::from(self.glow[i] > 0);
        self.glow[i] = glow;
    }

    /// True while any brick of the window emits ore glow.
    pub fn has_glow(&self) -> bool {
        self.glowing > 0
    }

    fn emitter_at(&self, b: IVec3) -> u8 {
        self.emitters.iter().filter(|e| e.0 == b).map(|e| e.1).max().unwrap_or(0)
    }

    fn source_level(&self, ch: usize, b: IVec3, src: &dyn LightSource) -> u8 {
        if ch == SKY {
            if src.sky_exposed(b) { MAX_LIGHT } else { 0 }
        } else if ch == BLOCK {
            self.emitter_at(b)
        } else if ch == GREEN {
            self.green_emitters.iter().filter(|e| e.0 == b).map(|e| e.1).max().unwrap_or(0)
        } else {
            self.glow[self.index(b)]
        }
    }

    /// Level that a neighbour of `from` receives from it when moving along `dir`.
    #[inline]
    fn carried(&self, ch: usize, from: IVec3, level: u8, dir: IVec3, src: &dyn LightSource) -> u8 {
        if level == 0 {
            return 0;
        }
        if ch == SKY && level == MAX_LIGHT && src.up(from).dot(-dir.as_vec3()) >= 0.5 {
            return MAX_LIGHT;
        }
        level - 1
    }

    fn set_level(&mut self, ch: usize, b: IVec3, value: u8) {
        let i = self.index(b);
        if self.level[ch][i] != value {
            self.level[ch][i] = value;
            self.mark(b);
        }
    }

    /// Classifies a brick seen for the first time (or turned open) and seeds its light.
    fn open_brick(&mut self, b: IVec3, src: &dyn LightSource) {
        for ch in CHANNELS {
            let mut best = self.source_level(ch, b, src);
            for d in DIRS {
                let n = b + d;
                if !self.contains(n) || self.kind[self.index(n)] == UNKNOWN {
                    continue;
                }
                let l = self.level[ch][self.index(n)];
                best = best.max(self.carried(ch, n, l, -d, src));
            }
            if best != self.level[ch][self.index(b)] {
                self.set_level(ch, b, best);
            }
            if best > 0 {
                self.additions[ch].push_back(b);
            }
        }
    }

    fn classify(&mut self, b: IVec3, src: &dyn LightSource) {
        let new = match src.kind(b) {
            BrickKind::Open => OPEN,
            BrickKind::Opaque => OPAQUE,
        };
        let i = self.index(b);
        let old = self.kind[i];
        let glow = if new == OPEN { src.glow(b).min(MAX_LIGHT) } else { 0 };
        if old == new {
            if glow != self.glow[i] {
                self.change_glow(b, glow);
            }
            return;
        }
        self.kind[i] = new;
        self.set_glow(i, glow);
        self.mark(b);
        if new == OPEN {
            self.open_brick(b, src);
        } else {
            for ch in CHANNELS {
                let l = self.level[ch][i];
                if l > 0 {
                    self.level[ch][i] = 0;
                    self.removals[ch].push_back((b, l));
                }
            }
            let green = self.source_level(GREEN, b, src);
            if green > 0 { self.level[GREEN][i] = green; self.additions[GREEN].push_back(b); }
            let e = self.emitter_at(b);
            if e > 0 {
                self.level[BLOCK][i] = e;
                self.additions[BLOCK].push_back(b);
            }
        }
    }

    /// Applies a changed static emission of an open brick (ore mined away or uncovered).
    fn change_glow(&mut self, b: IVec3, glow: u8) {
        let i = self.index(b);
        let old = self.glow[i];
        self.set_glow(i, glow);
        if glow > old {
            if self.level[GLOW][i] < glow {
                self.set_level(GLOW, b, glow);
                self.additions[GLOW].push_back(b);
            }
        } else if self.level[GLOW][i] > 0 {
            let current = self.level[GLOW][i];
            self.set_level(GLOW, b, glow);
            self.removals[GLOW].push_back((b, current));
            if glow > 0 {
                self.additions[GLOW].push_back(b);
            }
        }
    }

    fn pop_removal(&mut self, src: &dyn LightSource) -> bool {
        for ch in CHANNELS {
            let Some((p, old)) = self.removals[ch].pop_front() else { continue };
            for d in DIRS {
                let n = p + d;
                if !self.contains(n) {
                    continue;
                }
                let ni = self.index(n);
                if self.kind[ni] != OPEN {
                    continue;
                }
                let ln = self.level[ch][ni];
                if ln == 0 {
                    continue;
                }
                let given = self.carried(ch, p, old, d, src);
                if ln <= given {
                    let own = self.source_level(ch, n, src);
                    self.set_level(ch, n, own);
                    self.removals[ch].push_back((n, ln));
                    if own > 0 {
                        self.additions[ch].push_back(n);
                    }
                } else {
                    self.additions[ch].push_back(n);
                }
            }
            return true;
        }
        false
    }

    fn pop_addition(&mut self, src: &dyn LightSource) -> bool {
        for ch in CHANNELS {
            let Some(p) = self.additions[ch].pop_front() else { continue };
            if !self.contains(p) {
                return true;
            }
            let level = self.level[ch][self.index(p)];
            if level == 0 {
                return true;
            }
            for d in DIRS {
                let n = p + d;
                if !self.contains(n) {
                    continue;
                }
                let ni = self.index(n);
                if self.kind[ni] != OPEN {
                    continue;
                }
                let given = self.carried(ch, p, level, d, src);
                if given > self.level[ch][ni] {
                    self.set_level(ch, n, given);
                    self.additions[ch].push_back(n);
                }
            }
            return true;
        }
        false
    }

    fn fill_some(&mut self, src: &dyn LightSource, budget: &mut usize) {
        while *budget > 0 {
            let Some(job) = self.fills.last_mut() else { return };
            if job.next.z >= job.hi.z || job.lo.x >= job.hi.x || job.lo.y >= job.hi.y {
                self.fills.pop();
                continue;
            }
            let b = job.next;
            job.next.x += 1;
            if job.next.x >= job.hi.x {
                job.next.x = job.lo.x;
                job.next.y += 1;
                if job.next.y >= job.hi.y {
                    job.next.y = job.lo.y;
                    job.next.z += 1;
                }
            }
            *budget -= 1;
            self.total_ops += 1;
            if self.contains(b) && self.kind[self.index(b)] == UNKNOWN {
                self.classify(b, src);
            }
        }
    }

    /// Runs queued work for at most `max_ops` steps; returns the steps done. A step is one flood
    /// expansion, one brick classification or one refresh.
    pub fn update(&mut self, src: &dyn LightSource, max_ops: usize) -> usize {
        let mut left = max_ops;
        while left > 0 {
            if self.pop_removal(src) || self.pop_addition(src) {
                left -= 1;
                self.total_ops += 1;
                continue;
            }
            if let Some(b) = self.refresh.pop() {
                let i = self.index(b);
                if self.refresh_queued[i] {
                    self.refresh_queued[i] = false;
                    if self.contains(b) {
                        self.classify(b, src);
                    }
                }
                left -= 1;
                self.total_ops += 1;
                continue;
            }
            if self.fills.is_empty() {
                break;
            }
            let before = left;
            self.fill_some(src, &mut left);
            if left == before {
                break;
            }
        }
        max_ops - left
    }

    /// Slabs (toroidal z index) whose bytes changed since the last call.
    pub fn take_dirty_slabs(&mut self) -> Vec<usize> {
        if !self.any_dirty {
            return Vec::new();
        }
        self.any_dirty = false;
        let list = (0..self.n as usize).filter(|&z| self.dirty_slabs[z]).collect();
        self.dirty_slabs.iter_mut().for_each(|d| *d = false);
        list
    }

    /// Writes the sampling values of toroidal slab `z` (n² values, index `x + y·n` in toroidal
    /// coordinates) as `sky | block << 4 | glow << 8` for the GPU. Opaque bricks take the brightest light
    /// of their open neighbours so interpolation next to a wall does not darken the surface;
    /// bricks not classified yet are [`UNKNOWN_SAMPLE`], never light.
    pub fn slab_samples(&self, z: usize, out: &mut Vec<f32>) {
        out.clear();
        let n = self.n;
        let z_abs = self.origin.z + (z as i32 - self.origin.z).rem_euclid(n);
        for ty in 0..n {
            let y = self.origin.y + (ty - self.origin.y).rem_euclid(n);
            for tx in 0..n {
                let x = self.origin.x + (tx - self.origin.x).rem_euclid(n);
                let b = IVec3::new(x, y, z_abs);
                let i = self.index(b);
                let packed: u32 = match self.kind[i] {
                    UNKNOWN => UNKNOWN_SAMPLE,
                    OPEN => self.level[SKY][i] as u32 | (self.level[BLOCK][i] as u32) << 4 | (self.level[GLOW][i] as u32) << 8 | (self.level[GREEN][i] as u32) << 13,
                    _ => {
                        let (mut sky, mut block, mut glow) = (self.level[SKY][i], self.level[BLOCK][i], self.level[GLOW][i]);
                        let mut green = self.level[GREEN][i];
                        let mut touches_open = false;
                        for d in DIRS {
                            let m = b + d;
                            if self.contains(m) && self.kind[self.index(m)] == OPEN {
                                touches_open = true;
                                sky = sky.max(self.level[SKY][self.index(m)]);
                                block = block.max(self.level[BLOCK][self.index(m)]);
                                glow = glow.max(self.level[GLOW][self.index(m)]);
                                green = green.max(self.level[GREEN][self.index(m)]);
                            }
                        }
                        if !touches_open {
                            // Not loaded yet (reads as opaque) or deep rock: borrow the dimmed light
                            // of opaque neighbours that touch open air, so unloaded cave chunks
                            // blend into the surrounding cave shading instead of going black.
                            // Deep rock stays unseen, so it costs nothing visible.
                            let (s, bl, g, gr) = self.borrowed_light(b);
                            green = green.max(gr);
                            sky = sky.max(s);
                            block = block.max(bl);
                            glow = glow.max(g);
                        }
                        sky as u32 | (block as u32) << 4 | (glow as u32) << 8 | (green as u32) << 13
                    }
                };
                out.push(packed as f32);
            }
        }
    }

    /// Brightest (sky, block, glow) light, each reduced by `BORROW_FALL_OFF`, that opaque
    /// neighbours of `b` receive from open bricks next to them.
    fn borrowed_light(&self, b: IVec3) -> (u8, u8, u8, u8) {
        let mut best = (0u8, 0u8, 0u8, 0u8);
        for d in DIRS {
            let m = b + d;
            if !self.contains(m) || self.kind[self.index(m)] != OPAQUE {
                continue;
            }
            for e in DIRS {
                let o = m + e;
                if o == b || !self.contains(o) || self.kind[self.index(o)] != OPEN {
                    continue;
                }
                let j = self.index(o);
                best.0 = best.0.max(self.level[SKY][j].saturating_sub(BORROW_FALL_OFF));
                best.1 = best.1.max(self.level[BLOCK][j].saturating_sub(BORROW_FALL_OFF));
                best.2 = best.2.max(self.level[GLOW][j].saturating_sub(BORROW_FALL_OFF));
                best.3 = best.3.max(self.level[GREEN][j].saturating_sub(BORROW_FALL_OFF));
            }
        }
        best
    }
}

/// [`LightSource`] over the voxel world.
pub struct WorldLight<'a> {
    world: &'a VoxelWorld,
    glowing: [bool; 256],
    has_glow_ore: bool,
    center: Vec3,
    top_radius_sq: f32,
}

impl<'a> WorldLight<'a> {
    /// `top_radius`: voxel radius above which nothing solid exists (highest terrain plus margin).
    pub fn new(world: &'a VoxelWorld, top_radius: f32) -> Self {
        let mut glowing = [false; 256];
        for m in world.materials().iter() {
            glowing[m.id as usize] = m.look == vi_core::SurfaceLook::GlowOre || m.name == "light_cube_green";
        }
        let has_glow_ore = glowing.iter().any(|&g| g);
        Self { world, glowing, has_glow_ore, center: world.center(), top_radius_sq: top_radius * top_radius }
    }

    fn brick_center(b: IVec3) -> Vec3 {
        (b * BRICK_SIZE).as_vec3() + Vec3::splat(BRICK_SIZE as f32 * 0.5)
    }
}

impl LightSource for WorldLight<'_> {
    fn kind(&self, brick: IVec3) -> BrickKind {
        let p = brick * BRICK_SIZE;
        match self.world.brick_view(p) {
            BrickView::Uniform(m) => {
                if m == vi_core::AIR { BrickKind::Open } else { BrickKind::Opaque }
            }
            BrickView::Dense(data) => {
                let air = data.iter().filter(|&&m| m == vi_core::AIR).count();
                if air >= OPEN_AIR_VOXELS { BrickKind::Open } else { BrickKind::Opaque }
            }
            BrickView::Unknown => BrickKind::Opaque,
        }
    }

    fn sky_exposed(&self, brick: IVec3) -> bool {
        (Self::brick_center(brick) - self.center).length_squared() > self.top_radius_sq
    }

    fn up(&self, brick: IVec3) -> Vec3 {
        (Self::brick_center(brick) - self.center).try_normalize().unwrap_or(Vec3::Y)
    }

    /// Open bricks that contain glowing ore or touch a brick that does shine at a fixed level.
    /// Only surface bricks (dense data) are scanned, so the cost stays at the terrain skin.
    fn glow(&self, brick: IVec3) -> u8 {
        if !self.has_glow_ore {
            return 0;
        }
        let ore = |b: IVec3| match self.world.brick_view(b * BRICK_SIZE) {
            BrickView::Dense(data) => data.iter().filter(|&&m| self.glowing[m as usize]).count(),
            BrickView::Uniform(m) => if self.glowing[m as usize] { BRICK_VOLUME } else { 0 },
            BrickView::Unknown => 0,
        };
        // Open air far from any surface is by far the most common brick: skip its neighbours.
        if matches!(self.world.brick_view(brick * BRICK_SIZE), BrickView::Uniform(_)) {
            return 0;
        }
        let own = ore(brick);
        if own >= GLOW_MIN_VOXELS {
            return GLOW_LEVEL;
        }
        let near: usize = DIRS.iter().map(|&d| ore(brick + d)).sum();
        if own + near >= GLOW_MIN_VOXELS { GLOW_LEVEL - 2 } else { 0 }
    }
}

/// Open bricks a 32³ region needs before the far light field lets light through it. Thinner
/// passages (under ~6 % of the region) are below the far field's resolution and read as rock,
/// so the far field errs towards darkness, never towards leaking sky into sealed caves.
pub const REGION_OPEN_BRICKS: usize = 4;

/// [`LightSource`] over whole 32³ regions (3.2 m): the coarse "far" cascade. Its cells are region
/// coordinates, so one cell covers 4³ bricks and a window of 64 cells spans 205 m for the cost of
/// a 64³ field. Unlike the brick field it also knows regions that only exist as coarse
/// silhouettes, which is what keeps caves beyond the brick window dark.
pub struct RegionLight<'a> {
    world: &'a VoxelWorld,
    center: Vec3,
    top_radius_sq: f32,
}

impl<'a> RegionLight<'a> {
    /// `top_radius`: voxel radius above which nothing solid exists (highest terrain plus margin).
    pub fn new(world: &'a VoxelWorld, top_radius: f32) -> Self {
        Self { world, center: world.center(), top_radius_sq: top_radius * top_radius }
    }

    fn region_center(r: IVec3) -> Vec3 {
        (r * crate::chunk::CHUNK_SIZE).as_vec3() + Vec3::splat(crate::chunk::CHUNK_SIZE as f32 * 0.5)
    }
}

impl LightSource for RegionLight<'_> {
    fn kind(&self, region: IVec3) -> BrickKind {
        match self.world.region_open_bricks(region) {
            Some(open) if open >= REGION_OPEN_BRICKS => BrickKind::Open,
            _ => BrickKind::Opaque,
        }
    }

    fn sky_exposed(&self, region: IVec3) -> bool {
        // The nearest corner is above the terrain ceiling: the whole region is open sky.
        (Self::region_center(region) - self.center).length() - crate::chunk::CHUNK_SIZE as f32 * 0.87
            > self.top_radius_sq.sqrt()
    }

    fn up(&self, region: IVec3) -> Vec3 {
        (Self::region_center(region) - self.center).try_normalize().unwrap_or(Vec3::Y)
    }
}

/// Region (32³ chunk) containing voxel `p`.
#[inline]
pub fn region_of_voxel(p: IVec3) -> IVec3 {
    IVec3::new(p.x >> 5, p.y >> 5, p.z >> 5)
}

/// Brick containing voxel `p`.
#[inline]
pub fn brick_of_voxel(p: IVec3) -> IVec3 {
    IVec3::new(p.x >> 3, p.y >> 3, p.z >> 3)
}

#[cfg(test)]
mod tests;
