//! SI-unit, reduced-order impact model. Fracture is an energy-based plane model,
//! not a calibrated continuum stress solver. All trajectories are integrated before play.
use std::collections::HashMap;

use anyhow::{ensure, Result};
use glam::{DMat3, DQuat, DVec3, IVec3, Vec3};
use vi_core::{MaterialState, AIR};
use vi_world::VoxelWorld;

use super::VoxelSource;

pub const DT: f64 = 1.0 / 120.0;
pub const DURATION: f64 = 8.0;
// Explicit game assumptions: hardness is not a measured fracture toughness.
pub(super) const FRACTURE_J_M2: f64 = 500.0;
const YOUNG_PA: f64 = 20.0e9;
const TENSILE_PA: f64 = 1.0e6;
const MAX_CUT_DEPTH: usize = 4;

pub fn impact_direction() -> DVec3 { DVec3::new(-0.92, 0.25, 0.3).normalize() }

#[derive(Clone, Copy, Debug)]
pub struct Moments {
    pub mass: f64,
    pub first: DVec3,
    pub second: DMat3,
    pub voxels: u64,
}

impl Default for Moments {
    fn default() -> Self { Self { mass: 0.0, first: DVec3::ZERO, second: DMat3::ZERO, voxels: 0 } }
}

fn outer(v: DVec3) -> DMat3 { DMat3::from_cols(v * v.x, v * v.y, v * v.z) }

impl Moments {
    pub fn add_box(&mut self, center: DVec3, half: DVec3, mass: f64, voxels: u64) {
        self.mass += mass;
        self.first += center * mass;
        self.second += (outer(center) + DMat3::from_diagonal(half * half / 3.0)) * mass;
        self.voxels += voxels;
    }
    pub fn merge(&mut self, other: Self) {
        self.mass += other.mass;
        self.first += other.first;
        self.second += other.second;
        self.voxels += other.voxels;
    }
    pub fn center(self) -> DVec3 { self.first / self.mass.max(1e-30) }
    pub fn inertia(self) -> DMat3 {
        let s = self.second - outer(self.center()) * self.mass;
        DMat3::IDENTITY * (s.x_axis.x + s.y_axis.y + s.z_axis.z) - s
    }
}

enum Cut {
    Leaf(usize),
    Plane { normal: Vec3, offset: f32, amplitude: f32, scale: f32, seed: u32, left: Box<Cut>, right: Box<Cut> },
}

fn distance(p: Vec3, normal: Vec3, offset: f32, amplitude: f32, scale: f32, seed: u32) -> f32 {
    let tangent = p - normal * p.dot(normal);
    p.dot(normal) - offset + amplitude * vi_core::noise::fbm(tangent / scale, 3, seed).clamp(-1.0, 1.0)
}

struct Sample { p: Vec3, mass: f64, hardness: f64 }

pub struct Plan {
    root: Cut,
    pub pieces: usize,
    pub fracture_j: f64,
    pub impact_j: f64,
    pub meteor_mass: f64,
    pub meteor_speed: f64,
    pub impact_m: DVec3,
    pub playback_rate: f64,
    pub contacts: Vec<(Vec3, usize)>,
    pub contact_step_m: f64,
}

impl Plan {
    pub fn dispersion_energy(&self, has_sand: bool) -> f64 {
        if has_sand { self.impact_j * 0.025 } else { 0.0 }
    }
    pub fn new(world: &VoxelWorld, source: &VoxelSource) -> Self {
        let voxel_m = world.body().voxel_m() as f64;
        let radius_m = world.radius() as f64 * voxel_m;
        let meteor_radius = 0.18 * radius_m;
        let meteor_mass = 4.0 / 3.0 * std::f64::consts::PI * meteor_radius.powi(3) * 3000.0;
        let binding_j = 0.6 * world.body().g_const() * world.body().mass_kg().powi(2) / radius_m;
        // Select a catastrophic impact, rather than secretly prescribing fragment speeds.
        let impact_j = (8.0 * binding_j + 64.0 * FRACTURE_J_M2 * radius_m.powi(2)).max(1.0);
        let meteor_speed = (2.0 * impact_j / meteor_mass).sqrt();
        let normal = Vec3::new(-0.85, 0.3, 0.42).normalize();
        let surface = world.generator().surface_radius(normal);
        let impact_m = (normal * surface).as_dvec3() * voxel_m;
        let step = (world.radius() * 2.0 / 28.0).max(1.0);
        let mut samples = Vec::new();
        let cheese = world.materials().require("cheese").unwrap();
        let bound = source.bound;
        let side = ((bound * 2) as f32 / step).ceil() as i32;
        for z in 0..side { for y in 0..side { for x in 0..side {
            let p = (Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5)) * step - Vec3::splat(bound as f32);
            let mat = source.get((world.center() + p).floor().as_ivec3());
            if mat == AIR || mat == cheese { continue; }
            let material = world.materials().get(mat);
            if material.state != MaterialState::Solid { continue; }
            samples.push(Sample { p, mass: material.density as f64 * 1000.0 * (step as f64 * voxel_m).powi(3),
                hardness: material.hardness as f64 });
        } } }
        let mut pieces = 1; // Owner zero is always the entire protected cheese body.
        let mut fracture_j = 0.0;
        let root = split(&samples, (0..samples.len()).collect(), 0, impact_j * 0.15,
            step, voxel_m, &mut pieces, &mut fracture_j, impact_direction().as_vec3());
        let mut plan = Self { root, pieces, fracture_j, impact_j, meteor_mass, meteor_speed,
            impact_m, playback_rate: (0.42 * radius_m / meteor_speed).clamp(0.005, 1.0),
            contacts: Vec::new(), contact_step_m: step as f64 * voxel_m };
        for s in &samples { plan.contacts.push((s.p, plan.owner(s.p))); }
        // The protected core participates in collisions, too.
        for z in 0..side { for y in 0..side { for x in 0..side {
            let p = (Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5)) * step - Vec3::splat(bound as f32);
            if source.get((world.center() + p).floor().as_ivec3()) == cheese { plan.contacts.push((p, 0)); }
        } } }
        plan
    }

    pub fn owner(&self, p: Vec3) -> usize {
        let mut cut = &self.root;
        loop { match cut {
            Cut::Leaf(id) => return *id,
            Cut::Plane { normal, offset, amplitude, scale, seed, left, right } => {
                let base = p.dot(*normal) - *offset;
                // The perturbation is bounded; deep interiors need no noise sampling.
                let d = if base.abs() > *amplitude { base }
                    else { distance(p, *normal, *offset, *amplitude, *scale, *seed) };
                cut = if d < 0.0 { left } else { right };
            }
        } }
    }

    /// Classify a whole region only when no possible rough fracture crosses it.
    pub fn uniform_owner(&self, center: Vec3, half: f32) -> Option<usize> {
        let mut cut = &self.root;
        loop { match cut {
            Cut::Leaf(id) => return Some(*id),
            Cut::Plane { normal, offset, amplitude, left, right, .. } => {
                let d = center.dot(*normal) - *offset;
                let bound = half * (normal.x.abs() + normal.y.abs() + normal.z.abs()) + amplitude.abs();
                cut = if d < -bound { left } else if d > bound { right } else { return None };
            }
        } }
    }
}

fn split(samples: &[Sample], ids: Vec<usize>, depth: usize, budget: f64, step: f32,
    voxel_m: f64, pieces: &mut usize, spent: &mut f64, preferred: Vec3) -> Cut {
    let leaf = |pieces: &mut usize| { let id = *pieces; *pieces += 1; Cut::Leaf(id) };
    if ids.len() < 16 || depth >= MAX_CUT_DEPTH { return leaf(pieces); }
    let mass: f64 = ids.iter().map(|&i| samples[i].mass).sum();
    let com = ids.iter().map(|&i| samples[i].p.as_dvec3() * samples[i].mass).sum::<DVec3>() / mass;
    let covariance = ids.iter().fold(DMat3::ZERO, |s, &i| s + outer(samples[i].p.as_dvec3() - com) * samples[i].mass);
    // A principal extension plane; the impact direction breaks spherical degeneracy.
    let mut normal = preferred.as_dvec3();
    for _ in 0..16 { normal = (covariance * normal).normalize_or(DVec3::Y); }
    let normal = normal.as_vec3();
    let offset = com.as_vec3().dot(normal);
    let amplitude = step * 1.3;
    let scale = step * 1.8;
    let seed = 0x8c51_12a7u32.wrapping_add(depth as u32 * 0x19a3);
    let signed = |p| distance(p, normal, offset, amplitude, scale, seed);
    let (left, right): (Vec<_>, Vec<_>) = ids.iter().copied().partition(|&i| signed(samples[i].p) < 0.0);
    if left.len() < 4 || right.len() < 4 { return leaf(pieces); }
    let volume = ids.len() as f64 * (step as f64 * voxel_m).powi(3);
    let hardness = ids.iter().map(|&i| samples[i].hardness).sum::<f64>() / ids.len() as f64;
    let stress = (2.0 * YOUNG_PA * budget / volume).sqrt();
    // Thickness-normalized quadrature of fracture work Gc * area.
    let work = ids.iter().filter(|&&i| signed(samples[i].p).abs() <= step * 0.5)
        .map(|&i| FRACTURE_J_M2 * samples[i].hardness.max(0.1) * (step as f64 * voxel_m).powi(2)).sum::<f64>();
    if stress < TENSILE_PA * hardness || work >= budget { return leaf(pieces); }
    *spent += work;
    let left_fraction = left.iter().map(|&i| samples[i].mass).sum::<f64>() / mass;
    let direction = normal.any_orthonormal_vector();
    Cut::Plane { normal, offset, amplitude, scale, seed,
        left: Box::new(split(samples, left, depth + 1, (budget - work) * left_fraction, step, voxel_m, pieces, spent, direction)),
        right: Box::new(split(samples, right, depth + 1, (budget - work) * (1.0 - left_fraction), step, voxel_m, pieces, spent, direction)) }
}

pub struct Body {
    pub moments: Moments,
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub angular: DVec3,
    inertia: DMat3,
    inv_inertia: DMat3,
    pub contacts: Vec<DVec3>,
    pub contact_radius: f64,
}

impl Body {
    pub fn new(moments: Moments, voxel_m: f64) -> Self {
        let inertia = moments.inertia() + DMat3::IDENTITY * (moments.mass * voxel_m.powi(2) * 1e-8);
        Self { position: moments.center(), moments, rotation: DQuat::IDENTITY, velocity: DVec3::ZERO,
            angular: DVec3::ZERO, inertia, inv_inertia: inertia.inverse(), contacts: Vec::new(), contact_radius: 0.0 }
    }
    fn inverse_world(&self) -> DMat3 {
        let r = DMat3::from_quat(self.rotation);
        r * self.inv_inertia * r.transpose()
    }
    fn omega(&self) -> DVec3 { self.inverse_world() * self.angular }
    fn kinetic(&self) -> f64 { 0.5 * self.moments.mass * self.velocity.length_squared() + 0.5 * self.angular.dot(self.omega()) }
}

pub struct Grain {
    pub moments: Moments,
    pub position: DVec3,
    pub velocity: DVec3,
}

#[derive(Clone, Copy)]
pub struct Pose { pub position: Vec3, pub rotation: glam::Quat }

pub struct Trajectory {
    pub frames: Vec<Vec<Pose>>,
    pub grains: Vec<Vec<Vec3>>,
    pub initial_kinetic_j: f64,
    pub heat_j: f64,
    pub momentum_error: f64,
    pub angular_error: f64,
    pub energy_error: f64,
    pub collision_loss_j: f64,
}

fn momentum(bodies: &[Body], grains: &[Grain]) -> (DVec3, DVec3) {
    let mut p = DVec3::ZERO;
    let mut l = DVec3::ZERO;
    for b in bodies { let mv = b.velocity * b.moments.mass; p += mv; l += b.position.cross(mv) + b.angular; }
    for b in grains { let mv = b.velocity * b.moments.mass; p += mv; l += b.position.cross(mv); }
    (p, l)
}

fn kinetic(bodies: &[Body], grains: &[Grain]) -> f64 {
    bodies.iter().map(Body::kinetic).sum::<f64>() + grains.iter().map(|g| 0.5 * g.moments.mass * g.velocity.length_squared()).sum::<f64>()
}

/// Conservative softened monopoles for rocks; grain parcels have two-way gravity
/// with every rock. Grain-grain gravity uses a COM-centered smooth cloud potential.
fn forces(bodies: &[Body], grains: &[Grain], g: f64, soften: f64) -> (Vec<DVec3>, Vec<DVec3>, f64) {
    let mut a = vec![DVec3::ZERO; bodies.len()];
    let mut b = vec![DVec3::ZERO; grains.len()];
    let mut potential = 0.0;
    for i in 0..bodies.len() { for j in i + 1..bodies.len() {
        let delta = bodies[j].position - bodies[i].position;
        let r2 = delta.length_squared() + soften * soften;
        let gm = g * bodies[i].moments.mass * bodies[j].moments.mass;
        let force = delta * (gm / (r2 * r2.sqrt()));
        a[i] += force; a[j] -= force;
        potential -= gm / r2.sqrt();
    } }
    let grain_mass: f64 = grains.iter().map(|p| p.moments.mass).sum();
    let com = grains.iter().map(|p| p.position * p.moments.mass).sum::<DVec3>() / grain_mass.max(1e-30);
    let mut cloud_sum = DVec3::ZERO;
    for (k, grain) in grains.iter().enumerate() {
        for (i, body) in bodies.iter().enumerate() {
            let delta = grain.position - body.position;
            let r2 = delta.length_squared() + soften * soften;
            let gm = g * body.moments.mass * grain.moments.mass;
            let force = delta * (gm / (r2 * r2.sqrt()));
            a[i] += force; b[k] -= force;
            potential -= gm / r2.sqrt();
        }
        let delta = grain.position - com;
        let r2 = delta.length_squared() + soften * soften * 16.0;
        let gm = g * grain_mass * grain.moments.mass;
        let force = -delta * (gm / (r2 * r2.sqrt()));
        b[k] += force; cloud_sum += force;
        potential -= gm / r2.sqrt();
    }
    // Derivative of the moving cloud centre; preserves net force and torque.
    for (i, grain) in grains.iter().enumerate() { b[i] -= cloud_sum * (grain.moments.mass / grain_mass.max(1e-30)); }
    (a, b, potential)
}

pub fn initialize(plan: &Plan, bodies: &mut [Body], grains: &mut [Grain]) -> Result<(f64, f64)> {
    ensure!(!bodies.is_empty(), "impact requires at least one solid body");
    let mut sum = Moments::default();
    for b in bodies.iter() { sum.merge(b.moments); }
    for b in grains.iter() {
        // A parcel is a point mass in the dynamics; its visual extent carries no spin.
        let mut point = b.moments;
        point.second = outer(b.position) * point.mass;
        sum.merge(point);
    }
    let center = sum.center();
    let inv_total = sum.inertia().inverse();
    let impulse = -impact_direction() * (plan.meteor_mass * plan.meteor_speed);
    let target_l = (plan.impact_m - center).cross(impulse);
    let bulk_v = impulse / sum.mass;
    let bulk_w = inv_total * target_l;
    let minimum = 0.5 * sum.mass * bulk_v.length_squared() + 0.5 * target_l.dot(bulk_w);
    let dispersion_j = plan.dispersion_energy(!grains.is_empty());
    let target_k = plan.impact_j * 0.65 - plan.fracture_j - dispersion_j;
    ensure!(target_k > minimum, "impact energy cannot supply the requested momentum and fracture work");
    let shock = |p: DVec3| {
        let delta = p - plan.impact_m;
        let radius = plan.impact_m.length().max(plan.contact_step_m);
        // Lowest-order radial expansion mode of the released elastic energy,
        // attenuated away from the impact. Bounded at the impact prevents an
        // arbitrarily small parcel from taking almost the entire energy budget.
        (p - center) / radius * (2.0 / (1.0 + delta.length_squared() / radius.powi(2)))
    };
    for b in bodies.iter_mut() { b.velocity = shock(b.position); }
    for b in grains.iter_mut() { b.velocity = shock(b.position) * 1.35; }
    let (p, _) = momentum(bodies, grains);
    let mean = p / sum.mass;
    for b in bodies.iter_mut() { b.velocity -= mean; }
    for b in grains.iter_mut() { b.velocity -= mean; }
    let (_, l) = momentum(bodies, grains);
    let correction = inv_total * l;
    for b in bodies.iter_mut() {
        b.velocity -= correction.cross(b.position - center);
        b.angular = -(b.inertia * correction);
    }
    for b in grains.iter_mut() { b.velocity -= correction.cross(b.position - center); }
    let scale = ((target_k - minimum) / kinetic(bodies, grains).max(1e-30)).sqrt();
    for b in bodies.iter_mut() {
        b.velocity = b.velocity * scale + bulk_v + bulk_w.cross(b.position - center);
        b.angular = b.angular * scale + b.inertia * bulk_w;
    }
    for b in grains.iter_mut() { b.velocity = b.velocity * scale + bulk_v + bulk_w.cross(b.position - center); }
    let (p, l) = momentum(bodies, grains);
    ensure!((p - impulse).length() / impulse.length().max(1.0) < 1e-8,
        "initial impact momentum does not equal meteor momentum");
    let orbital_l = plan.impact_m.cross(impulse);
    ensure!((l - orbital_l).length() / orbital_l.length().max(1.0) < 1e-8,
        "initial impact angular momentum does not equal meteor angular momentum");
    ensure!((kinetic(bodies, grains) - target_k).abs() / plan.impact_j < 1e-8,
        "initial impact kinetic energy does not match the budget");
    Ok((kinetic(bodies, grains), plan.impact_j - target_k - plan.fracture_j - dispersion_j))
}

// Contact proxies are disjoint material samples of the original planet, not overlapping
// bounding spheres of whole fragments. Impulses use the full inertia tensor.
fn collisions(bodies: &mut [Body], grains: &mut [Grain], h: f64) -> f64 {
    let before = kinetic(bodies, grains);
    let radius = h * 0.44;
    let mut grid: HashMap<IVec3, Vec<(usize, DVec3)>> = HashMap::new();
    for (i, body) in bodies.iter().enumerate() {
        for &point in &body.contacts {
            let p = body.position + body.rotation * point;
            grid.entry((p / h).floor().as_ivec3()).or_default().push((i, p));
        }
    }
    let mut contacts = Vec::new();
    for (&cell, entries) in &grid {
        for &(i, p) in entries {
            for z in -1..=1 { for y in -1..=1 { for x in -1..=1 {
                if let Some(others) = grid.get(&(cell + IVec3::new(x, y, z))) {
                    for &(j, q) in others {
                        if i >= j { continue; }
                        let d = q - p;
                        if d.length_squared() < (2.0 * radius).powi(2) && d.length_squared() > 1e-16 {
                            contacts.push((i, j, (p + q) * 0.5, d.normalize()));
                        }
                    }
                }
            } } }
        }
    }
    // Stable order makes repeat and different hash seeds reproduce the same impact.
    contacts.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then_with(|| a.2.x.total_cmp(&b.2.x))
        .then_with(|| a.2.y.total_cmp(&b.2.y)).then_with(|| a.2.z.total_cmp(&b.2.z))
        .then_with(|| a.3.x.total_cmp(&b.3.x)).then_with(|| a.3.y.total_cmp(&b.3.y))
        .then_with(|| a.3.z.total_cmp(&b.3.z)));
    for (i, j, point, n) in contacts {
        let ra = point - bodies[i].position;
        let rb = point - bodies[j].position;
        let relative = bodies[j].velocity + bodies[j].omega().cross(rb) - bodies[i].velocity - bodies[i].omega().cross(ra);
        let vn = relative.dot(n);
        if vn >= 0.0 { continue; }
        let ia = bodies[i].inverse_world();
        let ib = bodies[j].inverse_world();
        let effective = 1.0 / bodies[i].moments.mass + 1.0 / bodies[j].moments.mass
            + n.dot((ia * ra.cross(n)).cross(ra) + (ib * rb.cross(n)).cross(rb));
        let impulse = n * (-1.15 * vn / effective);
        bodies[i].velocity -= impulse / bodies[i].moments.mass;
        bodies[i].angular -= ra.cross(impulse);
        bodies[j].velocity += impulse / bodies[j].moments.mass;
        bodies[j].angular += rb.cross(impulse);
    }
    for grain in grains.iter_mut() {
        let cell = (grain.position / h).floor().as_ivec3();
        for z in -1..=1 { for y in -1..=1 { for x in -1..=1 {
            if let Some(points) = grid.get(&(cell + IVec3::new(x, y, z))) {
                for &(i, p) in points {
                    let d = grain.position - p;
                    if d.length_squared() >= (radius * 1.4).powi(2) || d.length_squared() < 1e-16 { continue; }
                    let n = d.normalize();
                    let r = grain.position - bodies[i].position;
                    let vn = (grain.velocity - bodies[i].velocity - bodies[i].omega().cross(r)).dot(n);
                    if vn >= 0.0 { continue; }
                    let effective = 1.0 / grain.moments.mass + 1.0 / bodies[i].moments.mass
                        + n.dot((bodies[i].inverse_world() * r.cross(n)).cross(r));
                    let impulse = n * (-1.1 * vn / effective);
                    grain.velocity += impulse / grain.moments.mass;
                    bodies[i].velocity -= impulse / bodies[i].moments.mass;
                    bodies[i].angular -= r.cross(impulse);
                }
            }
        } } }
    }
    // Kept in the ledger as heat, never added back to the blast.
    (before - kinetic(bodies, grains)).max(0.0)
}

pub fn precompute(plan: &Plan, bodies: &mut [Body], grains: &mut [Grain], g: f64,
    progress: Option<&std::sync::atomic::AtomicU32>) -> Result<Trajectory> {
    let (bulk_kinetic_j, heat_j) = initialize(plan, bodies, grains)?;
    // Balanced internal expansion of each mass packet is ballistic in the
    // reduced model. Its energy is reserved before scaling the resolved motion.
    let dispersion_j = plan.dispersion_energy(!grains.is_empty());
    let initial_kinetic_j = bulk_kinetic_j + dispersion_j;
    let (initial_p, initial_l) = momentum(bodies, grains);
    let softening = plan.contact_step_m * 1.5;
    let (mut f, mut fg, initial_u) = forces(bodies, grains, g, softening);
    let initial_energy = initial_kinetic_j + initial_u;
    let mut result = Trajectory { frames: Vec::new(), grains: Vec::new(), initial_kinetic_j, heat_j,
        momentum_error: 0.0, angular_error: 0.0, energy_error: 0.0, collision_loss_j: 0.0 };
    let steps = (DURATION / DT).round() as usize;
    for step in 0..=steps {
        if let Some(p) = progress { p.store(55 + (40 * step / steps) as u32, std::sync::atomic::Ordering::Relaxed); }
        result.frames.push(bodies.iter().map(|b| Pose { position: b.position.as_vec3(), rotation: b.rotation.as_quat() }).collect());
        result.grains.push(grains.iter().map(|b| b.position.as_vec3()).collect());
        if step == steps { break; }
        for (i, body) in bodies.iter_mut().enumerate() {
            body.velocity += f[i] * (0.5 * DT / body.moments.mass);
            body.position += body.velocity * DT;
            // Midpoint free rigid rotation, with world angular momentum held constant.
            let half = (DQuat::from_scaled_axis(body.omega() * (DT * 0.5)) * body.rotation).normalize();
            let r = DMat3::from_quat(half);
            let omega = r * body.inv_inertia * r.transpose() * body.angular;
            body.rotation = (DQuat::from_scaled_axis(omega * DT) * body.rotation).normalize();
        }
        for (i, grain) in grains.iter_mut().enumerate() {
            grain.velocity += fg[i] * (0.5 * DT / grain.moments.mass);
            grain.position += grain.velocity * DT;
        }
        let (next_f, next_fg, u) = forces(bodies, grains, g, softening);
        f = next_f; fg = next_fg;
        for (i, body) in bodies.iter_mut().enumerate() { body.velocity += f[i] * (0.5 * DT / body.moments.mass); }
        for (i, grain) in grains.iter_mut().enumerate() { grain.velocity += fg[i] * (0.5 * DT / grain.moments.mass); }
        result.collision_loss_j += collisions(bodies, grains, plan.contact_step_m);
        let (p, l) = momentum(bodies, grains);
        result.momentum_error = result.momentum_error.max((p - initial_p).length() / initial_p.length().max(1.0));
        result.angular_error = result.angular_error.max((l - initial_l).length() / initial_l.length().max(1.0));
        result.energy_error = result.energy_error.max((kinetic(bodies, grains) + dispersion_j + u + result.collision_loss_j - initial_energy).abs()
            / plan.impact_j.max(1.0));
        ensure!(bodies.iter().all(|b| b.position.is_finite() && b.rotation.is_finite())
            && grains.iter().all(|p| p.position.is_finite()), "impact precomputation diverged at step {step}");
    }
    ensure!(result.momentum_error < 1e-6 && result.angular_error < 1e-5 && result.energy_error < 0.03,
        "impact precomputation failed conservation checks: momentum {:.3e}, angular {:.3e}, energy {:.3e}",
        result.momentum_error, result.angular_error, result.energy_error);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fracture_surface_is_rough_and_region_culling_is_conservative() {
        let root = Cut::Plane { normal: Vec3::X, offset: 0.0, amplitude: 5.0, scale: 12.0, seed: 42,
            left: Box::new(Cut::Leaf(1)), right: Box::new(Cut::Leaf(2)) };
        let plan = Plan { root, pieces: 3, fracture_j: 0.0, impact_j: 1.0, meteor_mass: 1.0,
            meteor_speed: 1.0, impact_m: DVec3::X, playback_rate: 1.0, contacts: Vec::new(), contact_step_m: 1.0 };
        let owners: Vec<_> = (0..200).map(|y| plan.owner(Vec3::new(0.0, y as f32, 7.0))).collect();
        assert!(owners.contains(&1) && owners.contains(&2));
        assert_eq!(plan.uniform_owner(Vec3::ZERO, 16.0), None);
        assert_eq!(plan.uniform_owner(Vec3::X * 100.0, 16.0), Some(2));
    }
    #[test]
    fn fracture_depends_on_available_energy_and_material_strength() {
        let run = |hardness: f64, budget: f64| {
            let mut samples = Vec::new();
            for z in -1..=1 { for y in -1..=1 { for x in -1..=1 {
                samples.push(Sample { p: Vec3::new(x as f32, y as f32, z as f32), mass: 1.0, hardness });
            } } }
            let mut pieces = 0;
            let mut spent = 0.0;
            split(&samples, (0..samples.len()).collect(), 0, budget, 1.0, 1.0, &mut pieces, &mut spent, Vec3::X);
            (pieces, spent)
        };
        assert_eq!(run(1.0, 0.0), (1, 0.0));
        let weak = run(1.0, 100_000.0);
        let strong = run(100.0, 100_000.0);
        assert!(weak.0 > strong.0 && weak.1 > 0.0);
        assert_eq!(strong, (1, 0.0));
    }

    #[test]
    fn box_moments_include_internal_inertia() {
        let mut m = Moments::default();
        m.add_box(DVec3::new(3.0, 4.0, 5.0), DVec3::splat(1.0), 12.0, 8);
        assert!((m.center() - DVec3::new(3.0, 4.0, 5.0)).length() < 1e-12);
        assert!((m.inertia() - DMat3::IDENTITY * 8.0).abs_diff_eq(DMat3::ZERO, 1e-10));
    }

    #[test]
    fn contact_impulses_preserve_linear_and_angular_momentum_and_dissipate_energy() {
        let mut m = Moments::default();
        m.add_box(DVec3::ZERO, DVec3::splat(0.2), 2.0, 1);
        let mut bodies = vec![Body::new(m, 0.1), Body::new(m, 0.1)];
        bodies[0].position = DVec3::new(-0.2, 0.0, 0.0);
        bodies[1].position = DVec3::new(0.2, 0.1, 0.0);
        bodies[0].contacts.push(DVec3::ZERO);
        bodies[1].contacts.push(DVec3::ZERO);
        bodies[0].velocity = DVec3::X;
        bodies[1].velocity = -DVec3::X;
        let before = momentum(&bodies, &[]);
        let energy = kinetic(&bodies, &[]);
        let loss = collisions(&mut bodies, &mut [], 1.0);
        let after = momentum(&bodies, &[]);
        assert!((before.0 - after.0).length() < 1e-12);
        assert!((before.1 - after.1).length() < 1e-12);
        assert!(loss > 0.0 && kinetic(&bodies, &[]) < energy);
    }
}
