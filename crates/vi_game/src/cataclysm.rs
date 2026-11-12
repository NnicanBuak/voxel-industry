//! Precomputed impact: exact terrain geometry, energy-based fracture, rigid-body
//! gravity/contact dynamics, separate granular parcels and one unbreakable cheese body.
use std::sync::Arc;
use std::time::Instant;

use anyhow::{ensure, Result};
use glam::{DVec3, IVec3, Mat4, Quat, Vec3};
use vi_render::{Camera, ModelAsset, ModelInstance, ObjectInstance};
use vi_world::VoxelWorld;

use crate::game::FrameInput;
mod geometry;
mod physics;
use geometry::VoxelSource;
use physics::{Body, Grain, Plan, Trajectory};

pub const IMPACT_S: f32 = 6.0;
pub const DEFAULT_RADIUS: u32 = 512;

pub struct Cataclysm {
    fragments: Vec<Arc<ModelAsset>>,
    grain_visuals: Vec<SandVisual>,
    trajectory: Trajectory,
    meteor: Arc<ModelAsset>,
    flare: Arc<ModelAsset>,
    pub elapsed: f32,
    center: Vec3,
    radius: f32,
    voxel_m: f32,
    playback_rate: f32,
    impact: Vec3,
    voxels: u64,
    pub cheese_voxels: u64,
    pub sand_voxels: u64,
    yaw: f32,
    pitch: f32,
    zoom: f32,
}

mod sand;
use sand::SandVisual;

fn instance(asset: Arc<ModelAsset>, position: Vec3, rotation: Quat, scale: f32) -> ModelInstance {
    ModelInstance { asset, transform: Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, position),
        animation: None, time: 0.0, looping: false, shadow_only: false, layer: vi_render::ModelLayer::World, lod: vi_render::ModelLodPolicy::MeshOnly, build: None, pose_tweak: None }
}

#[derive(Default)]
struct Mesh {
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
}

impl Mesh {
    fn quad(&mut self, center: Vec3, u: Vec3, v: Vec3, color: [f32; 3]) {
        let corners = [center - u - v, center + u - v, center + u + v, center - u + v];
        for i in [0, 1, 2, 0, 2, 3] {
            self.positions.push(corners[i].to_array());
            self.colors.push([color[0], color[1], color[2], 1.0]);
        }
    }
    fn face(&mut self, center: Vec3, half: f32, normal: Vec3, color: [f32; 3]) {
        let u = normal.any_orthonormal_vector();
        self.quad(center, u * half, normal.cross(u) * half, color);
    }
    fn finish(mut self, pivot: Vec3, emissive: bool) -> Result<Arc<ModelAsset>> {
        for p in &mut self.positions { *p = (Vec3::from_array(*p) - pivot).to_array(); }
        Ok(Arc::new(ModelAsset::colored_triangles(&self.positions, &self.colors, emissive)?))
    }
}

fn rock(emissive: bool) -> Result<Arc<ModelAsset>> {
    let mut mesh = Mesh::default();
    for z in -3..=3 {
        for y in -3..=3 {
            for x in -3..=3 {
                let p = IVec3::new(x, y, z);
                if p.as_vec3().length() > 3.3 { continue; }
                for n in vi_world::FACE_NEIGHBORS {
                    if (p + n).as_vec3().length() <= 3.3 { continue; }
                    let color = if emissive { [1.0, 0.48, 0.10] }
                        else { let t = 0.20 + ((x * 13 + y * 7 + z * 3).rem_euclid(7)) as f32 * 0.025; [t, t * 0.7, t * 0.5] };
                    mesh.face(p.as_vec3() / 3.5 + n.as_vec3() / 7.0, 1.0 / 7.0, n.as_vec3(), color);
                }
            }
        }
    }
    mesh.finish(Vec3::ZERO, emissive)
}


impl Cataclysm {
    #[cfg(test)]
    pub fn new(world: &VoxelWorld) -> Result<Self> {
        Self::new_with_progress(world, None)
    }

    pub fn new_with_progress(world: &VoxelWorld, progress: Option<&std::sync::atomic::AtomicU32>) -> Result<Self> {
        let report = |value| { if let Some(p) = progress { p.store(value, std::sync::atomic::Ordering::Relaxed); } };
        let started = Instant::now();
        report(10);
        log::info!("cataclysm: caching original terrain regions, R={}", world.radius());
        let source = VoxelSource::new(world);
        report(25);
        let mut plan = Plan::new(world, &source);
        report(35);
        log::info!("cataclysm: fracture energy {:.6e} J of impact {:.6e} J; {} candidate solid bodies; meteor {:.3e} kg at {:.2} m/s",
            plan.fracture_j, plan.impact_j, plan.pieces, plan.meteor_mass, plan.meteor_speed);
        let geometry = geometry::build(world, &source, &plan);
        // The plane model selects cracks by quadrature. Charge the actual voxel
        // interface area, including the unbroken core's interface and sand cohesion.
        plan.fracture_j = geometry.fracture_j;
        ensure!(plan.fracture_j < plan.impact_j * 0.15, "exact fracture work exceeds the allocated impact budget");
        log::info!("cataclysm: exact interface separation work {:.9e} J (rock, cheese boundary, granular cohesion)", plan.fracture_j);
        drop(source);
        let voxel_m = world.body().voxel_m();
        let voxels = geometry.voxels;
        let cheese_voxels = geometry.moments[0].voxels;
        let sand_voxels = geometry.sand.iter().map(|(_, m)| m.voxels).sum();
        let mut moments = geometry.moments;
        // Perfectly inelastic capture of the meteor. Its mass and impulse remain in
        // the system, instead of vanishing at the impact flash.
        let receiver = (1..moments.len()).filter(|&i| moments[i].mass > 0.0)
            .min_by(|&a, &b| moments[a].center().distance_squared(plan.impact_m)
                .total_cmp(&moments[b].center().distance_squared(plan.impact_m)))
            .or_else(|| moments.iter().position(|m| m.mass > 0.0));
        let Some(receiver) = receiver else { anyhow::bail!("cataclysm needs a solid planet"); };
        let meteor_radius_m = world.radius() as f64 * voxel_m as f64 * 0.18;
        // A box with half-edge sqrt(3/5) r has the inertia of a uniform sphere.
        moments[receiver].add_box(plan.impact_m + physics::impact_direction() * meteor_radius_m,
            DVec3::splat(meteor_radius_m * (3.0f64 / 5.0).sqrt()), plan.meteor_mass, 0);
        let mut remap = vec![usize::MAX; moments.len()];
        let mut bodies = Vec::new();
        for (i, m) in moments.into_iter().enumerate() {
            if m.mass <= 0.0 { continue; }
            remap[i] = bodies.len();
            bodies.push(Body::new(m, voxel_m as f64));
        }
        for &(p, owner) in &plan.contacts {
            if remap[owner] == usize::MAX { continue; }
            let body = &mut bodies[remap[owner]];
            body.contacts.push(p.as_dvec3() * voxel_m as f64 - body.position);
            body.contact_radius = plan.contact_step_m * 0.44;
        }
        let mut fragments = Vec::new();
        for (i, mesh) in geometry.meshes.into_iter().enumerate() {
            if remap[i] == usize::MAX { continue; }
            ensure!(!mesh.positions.is_empty(), "solid body {i} has no surface");
            fragments.push(mesh.finish((bodies[remap[i]].position / voxel_m as f64).as_vec3(), false)?);
        }
        let mut grain_visuals = Vec::new();
        let mut grains: Vec<Grain> = geometry.sand.into_iter().map(|(material, moments)| {
            grain_visuals.push(SandVisual::new(material, moments, grain_visuals.len() as u32, voxel_m));
            Grain { position: moments.center(), velocity: DVec3::ZERO, moments }
        }).collect();
        sand::normalize_dispersion(&mut grain_visuals, &grains, plan.dispersion_energy(!grains.is_empty()), voxel_m);
        log::info!("cataclysm: {} original voxels, {} solid bodies (cheese {} voxels, one body), sand {} voxels / {} parcels; geometry ready in {:.2}s",
            voxels, bodies.len(), cheese_voxels, sand_voxels, grains.len(), started.elapsed().as_secs_f32());
        let total_mass: f64 = bodies.iter().map(|b| b.moments.mass).sum::<f64>() + grains.iter().map(|p| p.moments.mass).sum::<f64>();
        report(55);
        let trajectory = physics::precompute(&plan, &mut bodies, &mut grains, world.body().g_const(), progress)?;
        report(95);
        log::info!("cataclysm precomputed: {:.2}s physical time, dt {:.8}s, display rate {:.5}, {} frames, {:.2}s preparation | mass {:.9e} kg (includes meteor) | K {:.9e} J, fracture {:.9e} J, heat {:.9e} J, contact heat {:.9e} J | maximum relative drift P {:.3e}, L {:.3e}, energy {:.3e}",
            physics::DURATION, physics::DT, plan.playback_rate, trajectory.frames.len(), started.elapsed().as_secs_f32(),
            total_mass, trajectory.initial_kinetic_j, plan.fracture_j, trajectory.heat_j, trajectory.collision_loss_j,
            trajectory.momentum_error, trajectory.angular_error, trajectory.energy_error);
        Ok(Self { fragments, grain_visuals, trajectory, meteor: rock(false)?, flare: rock(true)?, elapsed: 0.0,
            center: world.center(), radius: world.radius(), voxel_m, playback_rate: plan.playback_rate as f32,
            impact: world.center() + (plan.impact_m / voxel_m as f64).as_vec3(), voxels, cheese_voxels, sand_voxels,
            yaw: 0.25, pitch: 0.28, zoom: 1.0 })
    }

    pub fn intact(&self) -> bool { self.elapsed < IMPACT_S }
    pub fn voxel_count(&self) -> usize { self.voxels as usize }
    pub fn fragment_count(&self) -> usize { self.fragments.len() }
    pub fn restart(&mut self) { self.elapsed = 0.0; }
    pub fn physical_age(&self) -> f32 { (self.elapsed - IMPACT_S).max(0.0) * self.playback_rate }
    fn frame(&self) -> (usize, usize, f32) {
        let t = self.physical_age() / physics::DT as f32;
        let a = (t.floor() as usize).min(self.trajectory.frames.len() - 1);
        let b = (a + 1).min(self.trajectory.frames.len() - 1);
        (a, b, t.fract())
    }
    pub fn zoom(&mut self, steps: f32) { self.zoom = (self.zoom * (-steps * 0.12).exp()).clamp(0.35, 8.0); }
    pub fn update(&mut self, dt: f32, input: &FrameInput, paused: bool) {
        self.yaw += input.movement.look.x + input.movement.right * dt * 0.7;
        self.pitch = (self.pitch - input.movement.look.y + input.movement.forward * dt * 0.7).clamp(-1.45, 1.45);
        self.zoom(input.movement.up * dt * 3.0);
        if !paused { self.elapsed = (self.elapsed + dt).min(IMPACT_S + physics::DURATION as f32 / self.playback_rate); }
    }
    pub fn camera(&self) -> Camera {
        let (a, _, _) = self.frame();
        let extent = self.trajectory.frames[a].iter().map(|p| p.position.length() / self.voxel_m + self.radius)
            .fold(self.radius, f32::max);
        let distance = (self.radius * 4.2).max(extent * 2.8) * self.zoom;
        let offset = Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), self.yaw.cos() * self.pitch.cos());
        Camera { position: self.center + offset * distance, forward: -offset, up: Vec3::Y, fov_y: 55f32.to_radians() }
    }
    pub fn models(&self) -> Vec<ModelInstance> {
        let (a, b, t) = self.frame();
        let mut models = Vec::with_capacity(self.fragments.len() + 10);
        // Keep the same asset list during approach/impact/replay, so all GPU uploads
        // happen in the loading worker, never on the first collision frame.
        for (i, asset) in self.fragments.iter().enumerate() {
            let p = self.trajectory.frames[a][i];
            let q = self.trajectory.frames[b][i];
            let position = if self.intact() { self.center } else { self.center + p.position.lerp(q.position, t) / self.voxel_m };
            models.push(instance(asset.clone(), position, p.rotation.slerp(q.rotation, t), if self.intact() { 0.0001 } else { 1.0 }));
        }
        let approach = physics::impact_direction().as_vec3();
        let position = self.impact + approach * self.radius * (0.18 + (IMPACT_S - self.elapsed).max(0.0) * 0.42);
        models.push(instance(self.meteor.clone(), if self.intact() { position } else { self.center },
            Quat::from_rotation_y(self.elapsed * 0.45), if self.intact() { self.radius * 0.18 } else { 0.0001 }));
        for i in 1..=9 {
            let t = i as f32 / 9.0;
            let (p, scale) = if self.intact() {
                (position + approach * self.radius * t * 0.65, self.radius * 0.13 * (1.0 - t * 0.85))
            } else if i == 1 && self.elapsed - IMPACT_S < 1.5 {
                let age = self.elapsed - IMPACT_S;
                (self.impact, self.radius * (0.16 + age * 0.65) * (1.0 - age / 1.5))
            } else { (self.center, 0.0001) };
            models.push(instance(self.flare.clone(), p, Quat::IDENTITY, scale.max(0.0001)));
        }
        models
    }
    pub fn sand_instances(&self) -> Vec<ObjectInstance> {
        if self.intact() { return Vec::new(); }
        let (a, b, t) = self.frame();
        let mut result = Vec::with_capacity(self.grain_visuals.len() * sand::SAMPLES);
        for (i, visual) in self.grain_visuals.iter().enumerate() {
            let center = self.center + self.trajectory.grains[a][i].lerp(self.trajectory.grains[b][i], t) / self.voxel_m;
            visual.append(&mut result, center, self.physical_age());
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_world::test_util::{load_config, load_materials};

    #[test]
    fn impact_is_precomputed_conservative_and_replayable_with_a_separate_intact_core() {
        let (world, _) = VoxelWorld::generate(&load_config(48), load_materials()).unwrap();
        let mut scene = Cataclysm::new(&world).unwrap();
        assert!(scene.cheese_voxels > 0 && scene.sand_voxels > 0);
        assert!(scene.fragment_count() > 2);
        assert_eq!(scene.trajectory.frames[0].len(), scene.fragment_count());
        assert!(!scene.trajectory.grains[0].is_empty());
        assert!(scene.trajectory.momentum_error < 1e-6);
        assert!(scene.trajectory.angular_error < 1e-5);
        assert!(scene.trajectory.energy_error < 0.03);
        let before_models = scene.models();
        let before = before_models[0].transform;
        scene.elapsed = IMPACT_S + 8.0;
        assert!(!scene.sand_instances().is_empty());
        assert!(scene.models().iter().all(|m| m.transform.is_finite()));
        let after_models = scene.models();
        assert_eq!(before_models.len(), after_models.len());
        assert!(before_models.iter().zip(&after_models).all(|(a, b)| Arc::ptr_eq(&a.asset, &b.asset)));
        assert!(scene.trajectory.grains[0].iter().zip(&scene.trajectory.grains[120]).any(|(p, q)| p.distance(*q) > 0.1));
        scene.restart();
        assert!(scene.intact());
        assert_eq!(scene.models()[0].transform, before);
        scene.elapsed = IMPACT_S + 8.0;
        let replay = scene.models();
        assert!(after_models.iter().zip(&replay).all(|(a, b)| a.transform == b.transform && Arc::ptr_eq(&a.asset, &b.asset)));
        scene.restart();
        assert!(scene.sand_instances().is_empty());
        let camera = scene.camera();
        let mut input = FrameInput::default();
        input.movement.look = glam::Vec2::new(0.5, 0.2);
        scene.update(0.1, &input, true);
        assert_eq!(scene.elapsed, 0.0);
        assert!(scene.camera().position.distance(camera.position) > 1.0);
    }
}
