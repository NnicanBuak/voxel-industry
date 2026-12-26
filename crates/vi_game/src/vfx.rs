//! CPU logic of action effects: dust, shards, sparks, flashes, shock rings and light pulses.
//!
//! Render-independent. Positions are world voxels, velocities voxels/s, time seconds, colours
//! linear HDR RGB. The GPU pass reads [`VfxSystem::particles`] and [`VfxSystem::lights`].
//!
//! Particles do not collide with the world: they fly ballistically until their life ends.
use std::collections::VecDeque;

use glam::Vec3;
use vi_core::{MaterialId, MaterialRegistry, MaterialState, SurfaceLook, AIR};

use crate::game::Game;
use crate::tools::{Tool, ToolContact};

/// Particle pool size; on overflow the oldest particles are evicted.
pub const POOL_CAPACITY: usize = 4096;
/// Most light sources handed to the renderer per frame.
pub const MAX_LIGHTS: usize = 4;
/// Live light pulses kept before the dimmest is replaced.
const LIGHT_SLOTS: usize = 16;

/// Velocity damping of `Dust` only, 1/s.
const DUST_DRAG_PER_S: f32 = 2.5;
/// Search depth for the ground material under an event, voxels.
const GROUND_SEARCH_VOXELS: i32 = 6;
/// Distance at which a light loses half of its selection score, metres.
const LIGHT_NEAR_M: f32 = 20.0;

// Tool hits: counts are per hit, see `VfxProfile`.
const DRILL_HITS_PER_S: f32 = 24.0;
const DRILL_HIT_SCALE: f32 = 0.35;
const SHOVEL_HIT_SCALE: f32 = 0.6;
const GLOW_LIGHT_RADIUS_M: f32 = 3.0;
const GLOW_LIGHT_LIFE_S: f32 = 0.18;

// Explosions (dynamite, meteor). Scale = sqrt(energy / 100 kJ), clamped.
const BLAST_REF_ENERGY_J: f32 = 100_000.0;
const BLAST_SCALE_MIN: f32 = 0.4;
const BLAST_SCALE_MAX: f32 = 4.0;
const BLAST_FLASH_RADIUS_M: f32 = 2.5;
const BLAST_FLASH_LIFE_S: f32 = 0.16;
const BLAST_SHELL_DUST: f32 = 56.0;
const BLAST_SHELL_SPEED_M_S: (f32, f32) = (3.0, 9.0);
const BLAST_GROUND_DUST: f32 = 24.0;
const BLAST_SHARDS: f32 = 22.0;
const BLAST_SPARKS: f32 = 30.0;
const BLAST_RING_RADIUS_M: f32 = 5.0;
const BLAST_RING_LIFE_S: f32 = 0.8;
const BLAST_LIGHT_RADIUS_M: f32 = 12.0;
const BLAST_LIGHT_LIFE_S: f32 = 0.7;
const METEOR_SCALE_BOOST: f32 = 1.4;

// Movement.
const JUMP_DUST: f32 = 10.0;
const LANDING_DUST_BASE: f32 = 6.0;
const LANDING_DUST_PER_STRENGTH: f32 = 16.0;
const JET_GLOW_PER_S: f32 = 70.0;
const JET_SPARKS_PER_S: f32 = 18.0;
const JET_SPEED_M_S: f32 = 9.0;
const SUIT_HIT_SPARKS_BASE: f32 = 6.0;
const SUIT_HIT_SPARKS_PER_STRENGTH: f32 = 14.0;

// Building.
const SCAN_SPARKS_PER_S: f32 = 140.0;
const SCAN_COLOR: Vec3 = Vec3::new(0.5, 2.2, 3.2);
const COMPLETE_RING_LIFE_S: f32 = 0.9;
const COMPLETE_LIGHT_LIFE_S: f32 = 0.6;
const COMPLETE_SPARKS: f32 = 40.0;

const SPARK_HOT: Vec3 = Vec3::new(4.0, 2.2, 0.8);
const ICE_GLINT: Vec3 = Vec3::new(0.35, 1.9, 2.1);
const METAL_SPARK: Vec3 = Vec3::new(3.0, 2.6, 2.0);
const BLAST_FLASH_COLOR: Vec3 = Vec3::new(9.0, 6.5, 3.5);
const BLAST_RING_COLOR: Vec3 = Vec3::new(3.0, 2.3, 1.5);
const JET_GLOW_COLOR: Vec3 = Vec3::new(3.0, 1.6, 0.6);
const SUIT_SPARK_COLOR: Vec3 = Vec3::new(1.8, 2.6, 3.4);
const FALLBACK_DUST: Vec3 = Vec3::new(0.35, 0.37, 0.4);

/// Particle class; the renderer picks sprite and blending by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfxKind {
    /// Soft dust puff: gravity plus drag.
    Dust,
    /// Rock chip: gravity only.
    Shard,
    /// Hot glint: gravity only, bright HDR colour.
    Spark,
    /// Instant bright burst; `size` is its radius. Does not fall.
    Flash,
    /// Flat shock ring on the ground; `size` is the final radius, radius = size * age / life,
    /// plane perpendicular to local up. Does not move.
    Ring,
    /// Glowing blob (exhaust, scan marks): drifts with `vel`, no gravity.
    Glow,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxParticle {
    /// World voxels.
    pub pos: Vec3,
    /// Voxels per second.
    pub vel: Vec3,
    /// Diameter in voxels (see [`VfxKind`] for `Flash` and `Ring`).
    pub size: f32,
    /// Linear HDR RGB.
    pub color: Vec3,
    /// Seconds since spawn.
    pub age: f32,
    /// Seconds to live.
    pub life: f32,
    pub kind: VfxKind,
}

/// Point light; `color` is linear HDR RGB already faded by the light's age.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxLight {
    /// World voxels.
    pub pos: Vec3,
    /// Voxels.
    pub radius: f32,
    pub color: Vec3,
}

/// Effect counts and colours of one tool hit on a material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxProfile {
    /// Particles per hit.
    pub dust: f32,
    pub shards: f32,
    pub sparks: f32,
    pub dust_color: Vec3,
    pub shard_color: Vec3,
    pub spark_color: Vec3,
    /// Light tint (linear HDR) and radius in metres for glowing materials.
    pub light: Option<(Vec3, f32)>,
}

impl VfxProfile {
    const NONE: Self = Self {
        dust: 0.0, shards: 0.0, sparks: 0.0,
        dust_color: FALLBACK_DUST, shard_color: FALLBACK_DUST, spark_color: SPARK_HOT, light: None,
    };

    /// Loose matter: much dust of its own colour. Solid rock: sparks and chips. Ice: turquoise
    /// glints. Glowing ore: sparks and light in its own tint.
    pub fn for_material(materials: &MaterialRegistry, id: MaterialId) -> Self {
        if id == AIR || usize::from(id) >= materials.len() { return Self::NONE; }
        let m = materials.get(id);
        if m.invisible { return Self::NONE; }
        let base = Vec3::from(m.color);
        let mut p = Self { dust_color: base, shard_color: base, ..Self::NONE };
        let glow = m.look == SurfaceLook::GlowOre || matches!(m.name.as_str(), "kreep_ore_grit" | "glow" | "spark" | "tool_marker");
        if glow {
            let tint = base / base.max_element().max(1e-3);
            p.dust = 4.0; p.shards = 8.0; p.sparks = 14.0;
            p.spark_color = tint * 4.5;
            p.light = Some((tint * 2.5, GLOW_LIGHT_RADIUS_M));
            return p;
        }
        match (m.state, m.look) {
            (MaterialState::Granular, _) => { p.dust = 28.0; p.shards = 2.0; }
            (MaterialState::Solid, SurfaceLook::Ice) => {
                p.dust = 3.0; p.shards = 8.0; p.sparks = 14.0; p.spark_color = ICE_GLINT;
            }
            (MaterialState::Solid, _) => { p.dust = 6.0; p.shards = 10.0; p.sparks = 8.0; }
            (MaterialState::Machine, _) => { p.shards = 2.0; p.sparks = 4.0; p.spark_color = METAL_SPARK; }
            (MaterialState::Empty, _) => {}
        }
        p
    }
}

/// Something that happened in the world. Positions are world voxels, `up` and `normal` unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VfxEvent {
    PickaxeHit { pos: Vec3, normal: Vec3, material: MaterialId },
    ShovelHit { pos: Vec3, normal: Vec3, material: MaterialId },
    /// Hand drill biting; call every frame while it works.
    DrillBite { pos: Vec3, normal: Vec3, material: MaterialId, dt: f32 },
    Blast { pos: Vec3, up: Vec3, energy_j: f32, material: MaterialId },
    MeteorImpact { pos: Vec3, up: Vec3, energy_j: f32, material: MaterialId },
    Jump { pos: Vec3, up: Vec3, material: MaterialId },
    Landing { pos: Vec3, up: Vec3, material: MaterialId, speed_m_s: f32 },
    /// Jetpack exhaust; `dir` is the unit exhaust direction. Call every frame while thrusting.
    JetExhaust { pos: Vec3, dir: Vec3, dt: f32 },
    SuitHit { pos: Vec3, energy_j: f32 },
    /// Scan plane sweeping a building footprint, `progress` 0..1. Footprint is `size.x` along
    /// `right` by `size.z` along `right x up`, height `size.y` along `up` (voxels).
    BuildScan { center: Vec3, size: Vec3, up: Vec3, right: Vec3, progress: f32, dt: f32 },
    BuildComplete { center: Vec3, size: Vec3, up: Vec3, right: Vec3 },
}

/// Deterministic SplitMix64; the state advances only with draws, never with wall time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VfxRng(u64);

impl VfxRng {
    pub fn new(seed: u64) -> Self { Self(seed) }
    pub fn state(&self) -> u64 { self.0 }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 { (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 }
    fn range(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.unit() }
    fn sphere(&mut self) -> Vec3 {
        let z = self.range(-1.0, 1.0);
        let phi = self.range(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * phi.cos(), r * phi.sin(), z)
    }
    /// Direction around `axis`; larger `spread` widens the cone.
    fn cone(&mut self, axis: Vec3, spread: f32) -> Vec3 {
        (axis + self.sphere() * spread).normalize_or(axis)
    }
}

#[derive(Clone, Copy)]
struct LightSlot { light: VfxLight, age: f32, life: f32 }

impl LightSlot {
    fn fade(&self) -> f32 { (1.0 - self.age / self.life).max(0.0).powi(2) }
}

/// Fixed-capacity effect pool.
pub struct VfxSystem {
    particles: VecDeque<VfxParticle>,
    slots: Vec<LightSlot>,
    picked: [VfxLight; MAX_LIGHTS],
    picked_len: usize,
    rng: VfxRng,
    voxel_m: f32,
    camera: Vec3,
}

impl VfxSystem {
    /// `voxel_m` is the voxel edge in metres, used to turn the metre constants into voxels.
    pub fn new(seed: u64, voxel_m: f32) -> Self {
        let none = VfxLight { pos: Vec3::ZERO, radius: 0.0, color: Vec3::ZERO };
        Self {
            particles: VecDeque::with_capacity(POOL_CAPACITY),
            slots: Vec::with_capacity(LIGHT_SLOTS),
            picked: [none; MAX_LIGHTS],
            picked_len: 0,
            rng: VfxRng::new(seed),
            voxel_m: voxel_m.max(1e-4),
            camera: Vec3::ZERO,
        }
    }

    pub fn rng_state(&self) -> u64 { self.rng.state() }
    pub fn len(&self) -> usize { self.particles.len() }
    pub fn is_empty(&self) -> bool { self.particles.is_empty() }
    pub fn set_camera(&mut self, pos: Vec3) { self.camera = pos; }

    pub fn clear(&mut self) {
        self.particles.clear();
        self.slots.clear();
        self.picked_len = 0;
    }

    /// Live particles, oldest first.
    pub fn particles(&mut self) -> &[VfxParticle] { self.particles.make_contiguous() }

    /// At most [`MAX_LIGHTS`] sources, chosen by brightness and closeness to the camera.
    pub fn lights(&self) -> &[VfxLight] { &self.picked[..self.picked_len] }

    /// Adds a particle, evicting the oldest one when the pool is full.
    pub fn push_particle(&mut self, p: VfxParticle) {
        if self.particles.len() >= POOL_CAPACITY { self.particles.pop_front(); }
        self.particles.push_back(p);
    }

    /// Advances by `dt` seconds. `gravity_at` returns acceleration in voxels/s² at a point.
    pub fn update(&mut self, dt: f32, mut gravity_at: impl FnMut(Vec3) -> Vec3) {
        let dt = dt.max(0.0);
        let drag = (-DUST_DRAG_PER_S * dt).exp();
        for p in self.particles.iter_mut() {
            p.age += dt;
            match p.kind {
                VfxKind::Dust | VfxKind::Shard | VfxKind::Spark => {
                    // Velocity Verlet: exact for constant acceleration at any frame rate.
                    let a = gravity_at(p.pos);
                    p.pos += p.vel * dt + 0.5 * a * dt * dt;
                    p.vel += a * dt;
                    if p.kind == VfxKind::Dust { p.vel *= drag; }
                }
                _ => p.pos += p.vel * dt,
            }
        }
        self.particles.retain(|p| p.age < p.life);
        for s in &mut self.slots { s.age += dt; }
        self.slots.retain(|s| s.age < s.life);
        self.pick_lights();
    }

    fn pick_lights(&mut self) {
        let mut best = [(0.0_f32, usize::MAX); MAX_LIGHTS];
        for (i, s) in self.slots.iter().enumerate() {
            let c = s.light.color * s.fade();
            let lum = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
            let d_m = s.light.pos.distance(self.camera) * self.voxel_m;
            let score = lum * s.light.radius / (1.0 + (d_m / LIGHT_NEAR_M).powi(2));
            if score <= 0.0 { continue; }
            // Insert into the descending top list.
            let mut at = MAX_LIGHTS;
            for (k, b) in best.iter().enumerate() {
                if score > b.0 { at = k; break; }
            }
            if at < MAX_LIGHTS {
                for k in (at + 1..MAX_LIGHTS).rev() { best[k] = best[k - 1]; }
                best[at] = (score, i);
            }
        }
        self.picked_len = 0;
        for (_, i) in best {
            if i == usize::MAX { continue; }
            let s = &self.slots[i];
            self.picked[self.picked_len] = VfxLight { color: s.light.color * s.fade(), ..s.light };
            self.picked_len += 1;
        }
    }

    fn add_light(&mut self, pos: Vec3, radius_m: f32, color: Vec3, life: f32) {
        let slot = LightSlot { light: VfxLight { pos, radius: self.m(radius_m), color }, age: 0.0, life: life.max(1e-3) };
        if self.slots.len() < LIGHT_SLOTS {
            self.slots.push(slot);
        } else if let Some(i) = (0..self.slots.len()).min_by(|&a, &b| {
            let w = |s: &LightSlot| s.light.color.max_element() * s.fade();
            w(&self.slots[a]).total_cmp(&w(&self.slots[b]))
        }) {
            self.slots[i] = slot;
        }
        self.pick_lights();
    }

    /// Metres to voxels.
    fn m(&self, meters: f32) -> f32 { meters / self.voxel_m }

    /// Rounds `x` up or down at random so the expected count equals `x`.
    fn count(&mut self, x: f32) -> u32 {
        let x = x.max(0.0);
        let n = x.floor();
        n as u32 + u32::from(self.rng.unit() < x - n)
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(&mut self, kind: VfxKind, pos: Vec3, vel_m_s: Vec3, size_m: f32, color: Vec3, life: f32) {
        let p = VfxParticle { pos, vel: vel_m_s / self.voxel_m, size: self.m(size_m), color, age: 0.0, life, kind };
        self.push_particle(p);
    }

    /// Turns an event into particles and lights.
    pub fn emit(&mut self, event: VfxEvent, materials: &MaterialRegistry) {
        match event {
            VfxEvent::PickaxeHit { pos, normal, material } => {
                let profile = VfxProfile::for_material(materials, material);
                self.hit(pos, normal, &profile, 1.0);
            }
            VfxEvent::ShovelHit { pos, normal, material } => {
                let profile = VfxProfile::for_material(materials, material);
                self.hit(pos, normal, &profile, SHOVEL_HIT_SCALE);
            }
            VfxEvent::DrillBite { pos, normal, material, dt } => {
                let profile = VfxProfile::for_material(materials, material);
                self.hit(pos, normal, &profile, DRILL_HITS_PER_S * dt.max(0.0) * DRILL_HIT_SCALE);
            }
            VfxEvent::Blast { pos, up, energy_j, material } => {
                let profile = VfxProfile::for_material(materials, material);
                self.explosion(pos, up, energy_j, &profile, 1.0);
            }
            VfxEvent::MeteorImpact { pos, up, energy_j, material } => {
                let profile = VfxProfile::for_material(materials, material);
                self.explosion(pos, up, energy_j, &profile, METEOR_SCALE_BOOST);
            }
            VfxEvent::Jump { pos, up, material } => {
                let profile = VfxProfile::for_material(materials, material);
                self.puff(pos, up, profile.dust_color, JUMP_DUST, 1.4);
            }
            VfxEvent::Landing { pos, up, material, speed_m_s } => {
                let strength = ((speed_m_s - 0.6).max(0.0) / 6.0).sqrt().clamp(0.0, 1.0);
                if strength <= 0.0 { return; }
                let profile = VfxProfile::for_material(materials, material);
                let n = LANDING_DUST_BASE + LANDING_DUST_PER_STRENGTH * strength;
                self.puff(pos, up, profile.dust_color, n, 1.0 + 2.0 * strength);
            }
            VfxEvent::JetExhaust { pos, dir, dt } => self.exhaust(pos, dir, dt.max(0.0)),
            VfxEvent::SuitHit { pos, energy_j } => {
                let strength = ((energy_j.max(0.0) / 10.0).ln_1p() / 41.0_f32.ln()).min(1.0);
                let n = self.count(SUIT_HIT_SPARKS_BASE + SUIT_HIT_SPARKS_PER_STRENGTH * strength);
                for _ in 0..n {
                    let dir = self.rng.sphere();
                    let speed = self.rng.range(1.5, 5.0);
                    let life = self.rng.range(0.2, 0.5);
                    self.spawn(VfxKind::Spark, pos, dir * speed, 0.05, SUIT_SPARK_COLOR, life);
                }
            }
            VfxEvent::BuildScan { center, size, up, right, progress, dt } => self.scan(center, size, up, right, progress, dt.max(0.0)),
            VfxEvent::BuildComplete { center, size, up, right } => self.complete(center, size, up, right),
        }
    }

    fn hit(&mut self, pos: Vec3, normal: Vec3, p: &VfxProfile, scale: f32) {
        let n = normal.normalize_or(Vec3::Y);
        let origin = pos + n * 0.3;
        for _ in 0..self.count(p.dust * scale) {
            let dir = self.rng.cone(n, 0.9);
            let speed = self.rng.range(0.6, 2.2);
            let size = self.rng.range(0.12, 0.3);
            let life = self.rng.range(0.9, 1.8);
            self.spawn(VfxKind::Dust, origin, dir * speed, size, p.dust_color, life);
        }
        for _ in 0..self.count(p.shards * scale) {
            let dir = self.rng.cone(n, 0.7);
            let speed = self.rng.range(1.5, 4.5);
            let size = self.rng.range(0.03, 0.08);
            let life = self.rng.range(0.6, 1.2);
            self.spawn(VfxKind::Shard, origin, dir * speed, size, p.shard_color, life);
        }
        for _ in 0..self.count(p.sparks * scale) {
            let dir = self.rng.cone(n, 1.0);
            let speed = self.rng.range(2.0, 6.0);
            let life = self.rng.range(0.25, 0.6);
            self.spawn(VfxKind::Spark, origin, dir * speed, 0.04, p.spark_color, life);
        }
        if let Some((color, radius_m)) = p.light {
            if self.rng.unit() < scale.min(1.0) {
                self.add_light(origin, radius_m, color, GLOW_LIGHT_LIFE_S);
            }
        }
    }

    fn explosion(&mut self, pos: Vec3, up: Vec3, energy_j: f32, p: &VfxProfile, boost: f32) {
        let up = up.normalize_or(Vec3::Y);
        let s = ((energy_j.max(0.0) / BLAST_REF_ENERGY_J).sqrt() * boost).clamp(BLAST_SCALE_MIN, BLAST_SCALE_MAX);
        self.spawn(VfxKind::Flash, pos, Vec3::ZERO, BLAST_FLASH_RADIUS_M * s, BLAST_FLASH_COLOR, BLAST_FLASH_LIFE_S);
        self.spawn(VfxKind::Ring, pos, Vec3::ZERO, BLAST_RING_RADIUS_M * s, BLAST_RING_COLOR, BLAST_RING_LIFE_S);
        for _ in 0..self.count((BLAST_SHELL_DUST * s).min(160.0)) {
            // Expanding shell: every grain leaves the centre along its own direction.
            let dir = self.rng.sphere();
            let speed = self.rng.range(BLAST_SHELL_SPEED_M_S.0, BLAST_SHELL_SPEED_M_S.1) * s.sqrt();
            let size = self.rng.range(0.3, 0.9);
            let life = self.rng.range(1.2, 2.4);
            self.spawn(VfxKind::Dust, pos, dir * speed, size, p.dust_color, life);
        }
        let (t1, t2) = up.any_orthonormal_pair();
        for _ in 0..self.count(BLAST_GROUND_DUST * s) {
            let phi = self.rng.range(0.0, std::f32::consts::TAU);
            let dir = (t1 * phi.cos() + t2 * phi.sin() + up * 0.15).normalize_or(up);
            let speed = self.rng.range(2.0, 6.0) * s.sqrt();
            let size = self.rng.range(0.3, 0.7);
            let life = self.rng.range(1.0, 2.0);
            self.spawn(VfxKind::Dust, pos, dir * speed, size, p.dust_color, life);
        }
        for _ in 0..self.count((BLAST_SHARDS * s).min(80.0)) {
            let dir = self.rng.cone(up, 1.2);
            let speed = self.rng.range(4.0, 12.0) * s.sqrt();
            let size = self.rng.range(0.05, 0.15);
            let life = self.rng.range(0.8, 1.6);
            self.spawn(VfxKind::Shard, pos, dir * speed, size, p.shard_color, life);
        }
        for _ in 0..self.count((BLAST_SPARKS * s).min(100.0)) {
            let dir = self.rng.sphere();
            let speed = self.rng.range(5.0, 14.0) * s.sqrt();
            let life = self.rng.range(0.3, 0.8);
            self.spawn(VfxKind::Spark, pos, dir * speed, 0.05, SPARK_HOT, life);
        }
        self.add_light(pos, BLAST_LIGHT_RADIUS_M * s, Vec3::new(7.0, 4.6, 2.4), BLAST_LIGHT_LIFE_S);
    }

    /// Dust thrown outward from `pos` in the ground plane.
    fn puff(&mut self, pos: Vec3, up: Vec3, color: Vec3, count: f32, speed_m_s: f32) {
        let up = up.normalize_or(Vec3::Y);
        let (t1, t2) = up.any_orthonormal_pair();
        for _ in 0..self.count(count) {
            let phi = self.rng.range(0.0, std::f32::consts::TAU);
            let dir = (t1 * phi.cos() + t2 * phi.sin() + up * self.rng.range(0.1, 0.5)).normalize_or(up);
            let speed = self.rng.range(0.4, 1.0) * speed_m_s;
            let size = self.rng.range(0.12, 0.3);
            let life = self.rng.range(0.8, 1.6);
            self.spawn(VfxKind::Dust, pos, dir * speed, size, color, life);
        }
    }

    fn exhaust(&mut self, pos: Vec3, dir: Vec3, dt: f32) {
        let dir = dir.normalize_or(Vec3::NEG_Y);
        for _ in 0..self.count(JET_GLOW_PER_S * dt) {
            let d = self.rng.cone(dir, 0.18);
            let speed = self.rng.range(0.6, 1.0) * JET_SPEED_M_S;
            let size = self.rng.range(0.12, 0.25);
            let life = self.rng.range(0.15, 0.35);
            self.spawn(VfxKind::Glow, pos, d * speed, size, JET_GLOW_COLOR, life);
        }
        for _ in 0..self.count(JET_SPARKS_PER_S * dt) {
            let d = self.rng.cone(dir, 0.4);
            let speed = self.rng.range(0.5, 1.2) * JET_SPEED_M_S;
            let life = self.rng.range(0.2, 0.5);
            self.spawn(VfxKind::Spark, pos, d * speed, 0.04, SPARK_HOT, life);
        }
    }

    fn scan(&mut self, center: Vec3, size: Vec3, up: Vec3, right: Vec3, progress: f32, dt: f32) {
        let (up, right, fwd) = frame(up, right);
        let (w, h, d) = (size.x, size.y, size.z);
        let plane = center + up * (h * (progress.clamp(0.0, 1.0) - 0.5));
        let perimeter = 2.0 * (w + d);
        if perimeter <= 0.0 { return; }
        for _ in 0..self.count(SCAN_SPARKS_PER_S * dt) {
            let t = self.rng.range(0.0, perimeter);
            let (x, z) = if t < w { (t - w * 0.5, -d * 0.5) }
                else if t < w + d { (w * 0.5, t - w - d * 0.5) }
                else if t < 2.0 * w + d { (w * 0.5 - (t - w - d), d * 0.5) }
                else { (-w * 0.5, d * 0.5 - (t - 2.0 * w - d)) };
            let pos = plane + right * x + fwd * z;
            let vel = up * self.rng.range(0.4, 1.4) + self.rng.sphere() * 0.3;
            let life = self.rng.range(0.3, 0.6);
            self.spawn(VfxKind::Spark, pos, vel, 0.04, SCAN_COLOR, life);
        }
    }

    fn complete(&mut self, center: Vec3, size: Vec3, up: Vec3, right: Vec3) {
        let (up, right, fwd) = frame(up, right);
        let base = center - up * (size.y * 0.5);
        let radius_m = size.x.max(size.z) * self.voxel_m * 0.75 + 1.0;
        self.spawn(VfxKind::Ring, base, Vec3::ZERO, radius_m * 2.0, SCAN_COLOR, COMPLETE_RING_LIFE_S);
        for _ in 0..self.count(COMPLETE_SPARKS) {
            let pos = base + right * self.rng.range(-0.5, 0.5) * size.x + fwd * self.rng.range(-0.5, 0.5) * size.z;
            let vel = up * self.rng.range(1.5, 4.0) + self.rng.sphere() * 0.8;
            let life = self.rng.range(0.4, 0.9);
            self.spawn(VfxKind::Spark, pos, vel, 0.04, SCAN_COLOR, life);
        }
        self.add_light(center, radius_m + 4.0, SCAN_COLOR, COMPLETE_LIGHT_LIFE_S);
    }
}

/// Orthonormal (up, right, forward) from a hint pair.
fn frame(up: Vec3, right: Vec3) -> (Vec3, Vec3, Vec3) {
    let up = up.normalize_or(Vec3::Y);
    let right = (right - up * right.dot(up)).normalize_or(up.any_orthonormal_vector());
    (up, right, right.cross(up))
}

/// First non-empty material at `pos`, searching down against `up` then the six neighbours.
pub fn ground_material(world: &vi_world::VoxelWorld, pos: Vec3, up: Vec3) -> MaterialId {
    let up = up.normalize_or(Vec3::Y);
    for step in 0..=GROUND_SEARCH_VOXELS {
        let m = world.get((pos - up * step as f32).floor().as_ivec3());
        if m != AIR { return m; }
    }
    for d in [glam::IVec3::X, glam::IVec3::NEG_X, glam::IVec3::Y, glam::IVec3::NEG_Y, glam::IVec3::Z, glam::IVec3::NEG_Z] {
        let m = world.get(pos.floor().as_ivec3() + d * 2);
        if m != AIR { return m; }
    }
    AIR
}

/// Counters and last-event data read from the game once per frame.
#[derive(Clone, Copy, Debug)]
pub struct VfxCounters {
    pub tool_contact_count: u64,
    pub tool_contact_kind: Tool,
    pub tool_contact: Option<ToolContact>,
    pub blast_count: u64,
    pub last_blast: Option<(Vec3, f32)>,
    pub blast_material: MaterialId,
    pub meteor_impacts: u64,
    pub last_meteor: Option<(Vec3, f32)>,
    pub meteor_material: MaterialId,
    pub jump_count: u64,
    pub landing_count: u64,
    pub landing_speed_m_s: f32,
    pub suit_hit_count: u64,
    pub suit_hit_energy_j: f32,
    pub feet: Vec3,
    pub eye: Vec3,
    pub up: Vec3,
    pub ground_material: MaterialId,
    pub noclip: bool,
    /// Hand drill working on a target: point, normal, material.
    pub drilling: Option<(Vec3, Vec3, MaterialId)>,
    pub jetting: bool,
}

impl VfxCounters {
    pub fn idle() -> Self {
        Self {
            tool_contact_count: 0, tool_contact_kind: Tool::Empty, tool_contact: None,
            blast_count: 0, last_blast: None, blast_material: AIR,
            meteor_impacts: 0, last_meteor: None, meteor_material: AIR,
            jump_count: 0, landing_count: 0, landing_speed_m_s: 0.0,
            suit_hit_count: 0, suit_hit_energy_j: 0.0,
            feet: Vec3::ZERO, eye: Vec3::ZERO, up: Vec3::Y, ground_material: AIR,
            noclip: false, drilling: None, jetting: false,
        }
    }

    /// Reads the game; world lookups for materials run only when the matching counter moved.
    fn capture(game: &Game, prev: &VfxCounters, primary: bool, secondary: bool) -> Self {
        let world = &game.world;
        let up = world.up_at(game.player.feet);
        let mut c = Self::idle();
        c.tool_contact_count = game.tools.tool_contact_count;
        c.tool_contact_kind = game.tools.tool_contact_kind;
        c.tool_contact = game.tools.last_tool_contact;
        c.blast_count = game.tools.blast_count;
        c.last_blast = game.tools.last_blast;
        c.meteor_impacts = game.meteors.impacts;
        c.last_meteor = game.meteors.last_impact;
        c.jump_count = game.player.jump_count;
        c.landing_count = game.player.landing_count;
        c.landing_speed_m_s = game.player.last_landing_speed_m_s;
        c.suit_hit_count = game.tools.suit_hit_count;
        c.suit_hit_energy_j = game.tools.suit_hit_energy;
        c.feet = game.player.feet;
        c.eye = game.player.eye(world);
        c.up = up;
        c.noclip = game.player.noclip;
        c.jetting = game.player.jetting();
        c.blast_material = prev.blast_material;
        c.meteor_material = prev.meteor_material;
        c.ground_material = prev.ground_material;
        if c.blast_count != prev.blast_count {
            if let Some((p, _)) = c.last_blast { c.blast_material = ground_material(world, p, up); }
        }
        if c.meteor_impacts != prev.meteor_impacts {
            if let Some((p, _)) = c.last_meteor { c.meteor_material = ground_material(world, p, up); }
        }
        if c.jump_count != prev.jump_count || c.landing_count != prev.landing_count {
            c.ground_material = ground_material(world, c.feet, up);
        }
        if (game.tools.tool == Tool::HandDrill && (primary || secondary)) || (game.tools.tool == Tool::DrillVacuum && primary
            && game.target.as_ref().is_some_and(|hit| world.materials().get(hit.material).state == vi_core::MaterialState::Solid)) {
            if let Some(hit) = &game.target {
                c.drilling = Some((hit.point, hit.normal.as_vec3(), hit.material));
            }
        }
        c
    }
}

/// Turns counter changes into events, like `vibrations::Tracker`.
#[derive(Default)]
pub struct VfxTracker {
    prev: Option<VfxCounters>,
}

impl VfxTracker {
    /// Reads `game` and appends new events to `out`.
    pub fn sample(&mut self, game: &Game, primary: bool, secondary: bool, dt: f32, out: &mut Vec<VfxEvent>) {
        let prev = self.prev.unwrap_or_else(VfxCounters::idle);
        let now = VfxCounters::capture(game, &prev, primary, secondary);
        self.step(now, dt, out);
    }

    /// First call only records the baseline, so loading a save does not replay old events.
    pub fn step(&mut self, now: VfxCounters, dt: f32, out: &mut Vec<VfxEvent>) {
        let Some(prev) = self.prev.replace(now) else { return };
        if now.noclip { return; }
        if now.tool_contact_count != prev.tool_contact_count {
            if let Some(c) = now.tool_contact {
                match now.tool_contact_kind {
                    Tool::Pickaxe => out.push(VfxEvent::PickaxeHit { pos: c.point, normal: c.normal, material: c.material }),
                    Tool::Shovel => out.push(VfxEvent::ShovelHit { pos: c.point, normal: c.normal, material: c.material }),
                    _ => {}
                }
            }
        }
        if now.blast_count != prev.blast_count {
            if let Some((pos, energy_j)) = now.last_blast {
                out.push(VfxEvent::Blast { pos, up: now.up, energy_j, material: now.blast_material });
            }
        }
        if now.meteor_impacts != prev.meteor_impacts {
            if let Some((pos, energy_j)) = now.last_meteor {
                out.push(VfxEvent::MeteorImpact { pos, up: now.up, energy_j, material: now.meteor_material });
            }
        }
        if now.jump_count != prev.jump_count {
            out.push(VfxEvent::Jump { pos: now.feet, up: now.up, material: now.ground_material });
        }
        if now.landing_count != prev.landing_count {
            out.push(VfxEvent::Landing { pos: now.feet, up: now.up, material: now.ground_material, speed_m_s: now.landing_speed_m_s });
        }
        if now.suit_hit_count != prev.suit_hit_count {
            out.push(VfxEvent::SuitHit { pos: now.eye, energy_j: now.suit_hit_energy_j });
        }
        if let Some((pos, normal, material)) = now.drilling {
            out.push(VfxEvent::DrillBite { pos, normal, material, dt });
        }
        if now.jetting {
            out.push(VfxEvent::JetExhaust { pos: now.feet, dir: -now.up, dt });
        }
    }
}

/// A building under construction this frame. Sizes are voxels, `up` and `right` unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildSite {
    pub id: u32,
    pub center: Vec3,
    pub size: Vec3,
    pub up: Vec3,
    pub right: Vec3,
    /// Construction progress 0..1.
    pub progress: f32,
}

impl BuildSite {
    fn new(b: &vi_machines::BuildingInProgress, voxel_m: f32) -> Self {
        Self { id: b.id, center: b.center, size: b.size_m / voxel_m, up: b.rotation * Vec3::Y, right: b.rotation * Vec3::X, progress: b.progress }
    }
}

/// Follows buildings under construction by id: sparks on the scan plane every frame, one burst
/// when a building leaves the list while still standing.
#[derive(Default)]
pub struct BuildTracker {
    prev: Vec<BuildSite>,
}

impl BuildTracker {
    /// `exists` tells a finished building from a removed one.
    pub fn step(&mut self, now: &[BuildSite], exists: impl Fn(u32) -> bool, dt: f32, out: &mut Vec<VfxEvent>) {
        for s in now {
            // Sparks ride the plane drawn by the model shader, which reaches the roof early.
            let progress = (s.progress / vi_render::BuildFx::SCAN_END).min(1.0);
            out.push(VfxEvent::BuildScan { center: s.center, size: s.size, up: s.up, right: s.right, progress, dt });
        }
        for s in &self.prev {
            if now.iter().all(|n| n.id != s.id) && exists(s.id) {
                out.push(VfxEvent::BuildComplete { center: s.center, size: s.size, up: s.up, right: s.right });
            }
        }
        self.prev.clear();
        self.prev.extend_from_slice(now);
    }
}

/// Effects owned by the application: trackers, pool and reusable buffers.
pub struct Vfx {
    pub system: VfxSystem,
    tracker: VfxTracker,
    builds: BuildTracker,
    sites: Vec<BuildSite>,
    events: Vec<VfxEvent>,
}

impl Vfx {
    pub fn new(seed: u64, voxel_m: f32) -> Self {
        Self { system: VfxSystem::new(seed, voxel_m), tracker: VfxTracker::default(), builds: BuildTracker::default(), sites: Vec::new(), events: Vec::with_capacity(32) }
    }

    /// Once per frame: reads counters, emits events, advances the pool.
    pub fn update(&mut self, game: &Game, primary: bool, secondary: bool, dt: f32) {
        let world = &game.world;
        let voxel_m = world.body().voxel_m();
        self.system.voxel_m = voxel_m.max(1e-4);
        self.events.clear();
        self.tracker.sample(game, primary, secondary, dt, &mut self.events);
        self.sites.clear();
        self.sites.extend(game.machines.buildings_in_progress(game.tick_alpha()).map(|b| BuildSite::new(&b, voxel_m.max(1e-4))));
        self.builds.step(&self.sites, |id| game.machines.exists(id), dt, &mut self.events);
        for event in self.events.drain(..) {
            self.system.emit(event, world.materials());
        }
        self.system.set_camera(game.player.eye(world));
        self.system.update(dt, |p| world.gravity_at(p) / voxel_m);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/materials.ron")).unwrap()
    }

    fn count(sys: &mut VfxSystem, kind: VfxKind) -> usize {
        sys.particles().iter().filter(|p| p.kind == kind).count()
    }

    fn particle(kind: VfxKind, life: f32) -> VfxParticle {
        VfxParticle { pos: Vec3::ZERO, vel: Vec3::ZERO, size: 1.0, color: Vec3::ONE, age: 0.0, life, kind }
    }

    #[test]
    fn pool_is_capped_and_evicts_oldest() {
        let mut sys = VfxSystem::new(1, 0.1);
        for i in 0..POOL_CAPACITY + 10 {
            let mut p = particle(VfxKind::Spark, 10.0);
            p.size = i as f32;
            sys.push_particle(p);
        }
        assert_eq!(sys.len(), POOL_CAPACITY);
        assert_eq!(sys.particles()[0].size, 10.0, "first ten were evicted");
    }

    #[test]
    fn particle_dies_after_life() {
        let mut sys = VfxSystem::new(1, 0.1);
        sys.push_particle(particle(VfxKind::Shard, 0.5));
        sys.update(0.4, |_| Vec3::ZERO);
        assert_eq!(sys.len(), 1);
        sys.update(0.11, |_| Vec3::ZERO);
        assert_eq!(sys.len(), 0);
    }

    #[test]
    fn gravity_moves_towards_centre_and_dust_drags() {
        let centre = Vec3::new(0.0, -1000.0, 0.0);
        let g = 16.2_f32;
        let field = move |p: Vec3| (centre - p).normalize() * g;
        let mut sys = VfxSystem::new(1, 0.1);
        sys.push_particle(particle(VfxKind::Spark, 5.0));
        sys.push_particle(particle(VfxKind::Dust, 5.0));
        for _ in 0..60 { sys.update(1.0 / 60.0, field); }
        let ps = sys.particles().to_vec();
        let fall = -ps[0].pos.y;
        assert!((fall - g / 2.0).abs() < g / 2.0 * 0.01, "spark fell {fall}");
        assert!(-ps[1].pos.y < fall * 0.9, "dust must be slower");
    }

    #[test]
    fn profiles_match_material_class() {
        let reg = registry();
        let id = |n: &str| reg.id(n).unwrap();
        let sand = VfxProfile::for_material(&reg, id("regolith"));
        assert!(sand.dust > sand.sparks + sand.shards);
        assert_eq!(sand.dust_color, Vec3::from(reg.get(id("regolith")).color));
        let rock = VfxProfile::for_material(&reg, id("basalt"));
        assert!(rock.sparks + rock.shards > rock.dust);
        let ice = VfxProfile::for_material(&reg, id("ice"));
        assert!(ice.spark_color.z > ice.spark_color.x * 3.0, "turquoise");
        let ore = VfxProfile::for_material(&reg, id("kreep_ore"));
        let (light, _) = ore.light.expect("glowing ore lights");
        let tint = Vec3::from(reg.get(id("kreep_ore")).color).normalize();
        assert!(light.normalize().distance(tint) < 1e-3);
        assert!(VfxProfile::for_material(&reg, AIR).light.is_none());
    }

    #[test]
    fn glowing_hit_emits_tinted_light() {
        let reg = registry();
        let mut sys = VfxSystem::new(3, 0.1);
        sys.emit(VfxEvent::PickaxeHit { pos: Vec3::ZERO, normal: Vec3::Y, material: reg.id("kreep_ore").unwrap() }, &reg);
        // The light fires with probability `scale`, which is 1 for a pickaxe blow.
        assert_eq!(sys.lights().len(), 1);
    }

    #[test]
    fn same_state_same_particles() {
        let reg = registry();
        let ev = VfxEvent::PickaxeHit { pos: Vec3::new(5.0, 6.0, 7.0), normal: Vec3::Y, material: reg.id("basalt").unwrap() };
        let mut a = VfxSystem::new(42, 0.1);
        let mut b = VfxSystem::new(42, 0.1);
        a.emit(ev, &reg);
        b.emit(ev, &reg);
        assert!(a.len() > 0);
        assert_eq!(a.particles(), b.particles());
        assert_eq!(a.rng_state(), b.rng_state());
    }

    #[test]
    fn blast_has_one_flash_ring_and_light() {
        let reg = registry();
        let mut sys = VfxSystem::new(9, 0.1);
        let ev = VfxEvent::Blast { pos: Vec3::ZERO, up: Vec3::Y, energy_j: 100_000.0, material: reg.id("regolith").unwrap() };
        sys.emit(ev, &reg);
        assert_eq!(count(&mut sys, VfxKind::Flash), 1);
        assert!(count(&mut sys, VfxKind::Ring) >= 1);
        assert!(count(&mut sys, VfxKind::Dust) > 0);
        assert_eq!(sys.lights().len(), 1);
    }

    #[test]
    fn lights_are_limited_to_four_nearest_brightest() {
        let reg = registry();
        let mut sys = VfxSystem::new(9, 0.1);
        for i in 0..10 {
            let pos = Vec3::new(i as f32 * 100.0, 0.0, 0.0);
            sys.emit(VfxEvent::Blast { pos, up: Vec3::Y, energy_j: 100_000.0, material: AIR }, &reg);
        }
        assert_eq!(sys.lights().len(), MAX_LIGHTS);
        assert!(sys.lights().iter().all(|l| l.pos.x <= 300.0), "closest to the camera at the origin win");
        sys.update(5.0, |_| Vec3::ZERO);
        assert!(sys.lights().is_empty(), "pulses fade out");
    }

    #[test]
    fn build_events_emit_sparks_ring_and_light() {
        let reg = registry();
        let mut sys = VfxSystem::new(5, 0.1);
        sys.emit(VfxEvent::BuildScan { center: Vec3::ZERO, size: Vec3::new(20.0, 10.0, 20.0), up: Vec3::Y, right: Vec3::X, progress: 0.5, dt: 0.5 }, &reg);
        assert!(count(&mut sys, VfxKind::Spark) > 20);
        sys.emit(VfxEvent::BuildComplete { center: Vec3::ZERO, size: Vec3::new(20.0, 10.0, 20.0), up: Vec3::Y, right: Vec3::X }, &reg);
        assert_eq!(count(&mut sys, VfxKind::Ring), 1);
        assert_eq!(sys.lights().len(), 1);
    }

    #[test]
    fn build_tracker_sparks_every_frame_and_bursts_once_on_completion() {
        let reg = registry();
        let mut sys = VfxSystem::new(9, 0.1);
        let mut tracker = BuildTracker::default();
        let mut out = Vec::new();
        let site = |id, progress| BuildSite { id, center: Vec3::new(5.0, 6.0, 7.0), size: Vec3::new(20.0, 10.0, 20.0), up: Vec3::Y, right: Vec3::X, progress };
        let mut run = |tracker: &mut BuildTracker, sys: &mut VfxSystem, now: &[BuildSite], standing: &[u32]| {
            out.clear();
            tracker.step(now, |id| standing.contains(&id), 0.1, &mut out);
            let before = (count(sys, VfxKind::Spark), count(sys, VfxKind::Ring), sys.lights().len());
            for &e in &out { sys.emit(e, &reg); }
            let scans = out.iter().filter(|e| matches!(e, VfxEvent::BuildScan { .. })).count();
            let done = out.iter().filter(|e| matches!(e, VfxEvent::BuildComplete { .. })).count();
            (scans, done, count(sys, VfxKind::Spark) - before.0, count(sys, VfxKind::Ring) - before.1, sys.lights().len() - before.2)
        };
        // Under construction: sparks on every frame, no burst.
        for frame in 0..5 {
            let (scans, done, sparks, rings, lights) = run(&mut tracker, &mut sys, &[site(1, 0.1 * frame as f32), site(2, 0.5)], &[1, 2]);
            assert_eq!((scans, done, rings, lights), (2, 0, 0, 0));
            assert!(sparks > 0, "frame {frame} gave no sparks");
        }
        // Building 1 finishes, building 2 is removed mid-build: exactly one ring and one light.
        let (scans, done, sparks, rings, lights) = run(&mut tracker, &mut sys, &[], &[1]);
        assert_eq!((scans, done, rings, lights), (0, 1, 1, 1));
        assert!(sparks > 0);
        // The next frame repeats nothing.
        assert_eq!(run(&mut tracker, &mut sys, &[], &[1]), (0, 0, 0, 0, 0));
    }

    #[test]
    fn scan_sparks_follow_the_shader_plane() {
        let mut tracker = BuildTracker::default();
        let mut out = Vec::new();
        let site = BuildSite { id: 1, center: Vec3::ZERO, size: Vec3::splat(10.0), up: Vec3::Y, right: Vec3::X, progress: 0.45 };
        tracker.step(&[site], |_| true, 0.1, &mut out);
        let VfxEvent::BuildScan { progress, .. } = out[0] else { panic!("scan expected") };
        assert!((progress - 0.5).abs() < 1e-6);
    }

    #[test]
    fn tracker_emits_blast_once() {
        let mut tracker = VfxTracker::default();
        let mut out = Vec::new();
        let mut c = VfxCounters::idle();
        tracker.step(c, 0.016, &mut out);
        assert!(out.is_empty(), "baseline only");
        c.blast_count = 1;
        c.last_blast = Some((Vec3::new(1.0, 2.0, 3.0), 100_000.0));
        tracker.step(c, 0.016, &mut out);
        assert_eq!(out.len(), 1);
        assert!(matches!(out[0], VfxEvent::Blast { .. }));
        out.clear();
        tracker.step(c, 0.016, &mut out);
        assert!(out.is_empty(), "no change, no event");
    }
}
