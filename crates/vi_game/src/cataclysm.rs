//! Deterministic cinematic: original terrain voxels splits into rigid Voronoi fragments.
//! This is a visual scenario, separate from granular simulation and the mass ledger.
use std::sync::Arc;

use anyhow::Result;
use glam::{IVec3, Mat4, Quat, Vec3};
use vi_core::AIR;
use vi_render::{Camera, ModelAsset, ModelInstance};
use vi_world::World;

use crate::game::FrameInput;

pub const IMPACT_S: f32 = 6.0;
const PIECES: usize = 15;
pub const DEFAULT_RADIUS: u32 = 256;

struct Fragment {
    mesh: Arc<ModelAsset>,
    pivot: Vec3,
    velocity: Vec3,
    axis: Vec3,
    spin: f32,
    voxel_count: usize,
}

pub struct Cataclysm {
    fragments: Vec<Fragment>,
    meteor: Arc<ModelAsset>,
    flare: Arc<ModelAsset>,
    pub elapsed: f32,
    center: Vec3,
    radius: f32,
    yaw: f32,
    pitch: f32,
    zoom: f32,
}

fn instance(asset: Arc<ModelAsset>, position: Vec3, rotation: Quat, scale: f32) -> ModelInstance {
    ModelInstance { asset, transform: Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, position),
        animation: None, time: 0.0, looping: false }
}

#[derive(Default)]
struct Mesh {
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
}

impl Mesh {
    fn face(&mut self, center: Vec3, half: f32, normal: Vec3, color: [f32; 3]) {
        let u = normal.any_orthonormal_vector();
        let v = normal.cross(u);
        let corners = [center + (-u - v) * half, center + (u - v) * half,
            center + (u + v) * half, center + (-u + v) * half];
        for i in [0, 1, 2, 0, 2, 3] {
            self.positions.push(corners[i].to_array());
            self.colors.push([color[0], color[1], color[2], 1.0]);
        }
    }

    fn finish(self, emissive: bool) -> Result<Arc<ModelAsset>> {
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
    mesh.finish(emissive)
}

impl Cataclysm {
    pub fn new(world: &World) -> Result<Self> {
        let radius = world.radius();
        let center = world.center();
        // Keep the original integer voxel grid, including craters, boulders and cavities.
        // Only the scenario's default world radius is smaller; no resampling is performed.
        let bound = world.generator().outer_bound().ceil() as i32 + 1;
        let origin = center.floor().as_ivec3() - IVec3::splat(bound);
        let grid = bound * 2;
        let local = |p: IVec3| (origin + p).as_vec3() + Vec3::splat(0.5) - center;
        let seeds: Vec<Vec3> = (0..PIECES).map(|i| {
            if i == 0 { return Vec3::ZERO; }
            let y = 1.0 - 2.0 * (i as f32 - 0.5) / (PIECES - 1) as f32;
            let angle = i as f32 * 2.399963;
            Vec3::new((1.0 - y * y).sqrt() * angle.cos(), y,
                (1.0 - y * y).sqrt() * angle.sin()) * radius * 0.64
        }).collect();
        let index = |p: IVec3| (p.x + grid * (p.y + grid * p.z)) as usize;
        let mut cells = vec![(AIR, 0u8); grid.pow(3) as usize];
        let mut pivots = [Vec3::ZERO; PIECES];
        let mut counts = [0usize; PIECES];
        for z in 0..grid { for y in 0..grid { for x in 0..grid {
            let p = IVec3::new(x, y, z);
            let pos = local(p);
            let material = world.get(origin + p);
            if material == AIR { continue; }
            let shard = (0..PIECES).min_by(|&a, &b|
                pos.distance_squared(seeds[a]).total_cmp(&pos.distance_squared(seeds[b]))).unwrap();
            cells[index(p)] = (material, shard as u8);
            pivots[shard] += pos;
            counts[shard] += 1;
        } } }
        for i in 0..PIECES { if counts[i] > 0 { pivots[i] /= counts[i] as f32; } }
        let mut meshes: Vec<Mesh> = (0..PIECES).map(|_| Mesh::default()).collect();
        for z in 0..grid { for y in 0..grid { for x in 0..grid {
            let p = IVec3::new(x, y, z);
            let (material, shard) = cells[index(p)];
            let shard = shard as usize;
            if material == AIR { continue; }
            for n in vi_world::FACE_NEIGHBORS {
                let q = p + n;
                let neighbor = if q.cmpge(IVec3::ZERO).all() && q.cmplt(IVec3::splat(grid)).all() {
                    cells[index(q)]
                } else { (AIR, 0) };
                if neighbor.0 != AIR && neighbor.1 as usize == shard { continue; }
                let color = world.materials().get(material).color;
                meshes[shard].face(local(p) - pivots[shard] + n.as_vec3() * 0.5,
                    0.5, n.as_vec3(), color);
            }
        } } }
        let mut fragments = Vec::new();
        for (i, mesh) in meshes.into_iter().enumerate() {
            if counts[i] == 0 { continue; }
            let direction = (pivots[i] / radius + Vec3::new(-0.15, 0.08, -0.06)).normalize_or(Vec3::Y);
            fragments.push(Fragment { mesh: mesh.finish(false)?, pivot: pivots[i],
                velocity: direction * radius * (0.12 + (i % 4) as f32 * 0.018),
                axis: Vec3::new(i as f32 * 0.37 + 0.1, 0.8, -0.4).normalize(),
                spin: if i % 2 == 0 { 0.09 } else { -0.07 }, voxel_count: counts[i] });
        }
        Ok(Self { fragments, meteor: rock(false)?, flare: rock(true)?, elapsed: 0.0,
            center, radius, yaw: 0.25, pitch: 0.28, zoom: 1.0 })
    }

    pub fn intact(&self) -> bool { self.elapsed < IMPACT_S }

    pub fn voxel_count(&self) -> usize { self.fragments.iter().map(|f| f.voxel_count).sum() }

    pub fn restart(&mut self) { self.elapsed = 0.0; }

    pub fn zoom(&mut self, steps: f32) {
        self.zoom = (self.zoom * (-steps * 0.12).exp()).clamp(0.35, 8.0);
    }

    pub fn update(&mut self, dt: f32, input: &FrameInput, paused: bool) {
        self.yaw += input.movement.look.x + input.movement.right * dt * 0.7;
        self.pitch = (self.pitch - input.movement.look.y + input.movement.forward * dt * 0.7).clamp(-1.45, 1.45);
        self.zoom(input.movement.up * dt * 3.0);
        if !paused { self.elapsed += dt; }
    }

    pub fn camera(&self) -> Camera {
        let age = (self.elapsed - IMPACT_S).max(0.0);
        // Ease to a wide view after impact; manual zoom remains available throughout.
        let distance = self.radius * (4.2 + age * 0.32) * self.zoom;
        let offset = Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), self.yaw.cos() * self.pitch.cos());
        Camera { position: self.center + offset * distance, forward: -offset,
            up: Vec3::Y, fov_y: 55f32.to_radians() }
    }

    pub fn models(&self) -> Vec<ModelInstance> {
        let age = (self.elapsed - IMPACT_S).max(0.0);
        // The first second is the shock crossing the planet; acceleration avoids a cut.
        let travel = age - (1.0 - (-age).exp());
        let mut models: Vec<_> = if self.intact() { Vec::new() } else {
            self.fragments.iter().map(|f| instance(f.mesh.clone(),
                self.center + f.pivot + f.velocity * travel,
                Quat::from_axis_angle(f.axis, f.spin * travel), 1.0)).collect()
        };
        let impact = self.center + Vec3::new(-0.85, 0.3, 0.42).normalize() * self.radius;
        let approach = Vec3::new(-0.92, 0.25, 0.3).normalize();
        if self.elapsed < IMPACT_S {
            let remaining = IMPACT_S - self.elapsed;
            let position = impact + approach * self.radius * (0.18 + remaining * 0.42);
            models.push(instance(self.meteor.clone(), position,
                Quat::from_rotation_y(self.elapsed * 0.45), self.radius * 0.18));
            for i in 1..=9 {
                let t = i as f32 / 9.0;
                models.push(instance(self.flare.clone(), position + approach * self.radius * t * 0.65,
                    Quat::IDENTITY, self.radius * 0.13 * (1.0 - t * 0.85)));
            }
        } else if age < 1.5 {
            let scale = self.radius * (0.16 + age * 0.65) * (1.0 - age / 1.5);
            models.push(instance(self.flare.clone(), impact, Quat::IDENTITY, scale.max(0.001)));
        }
        models
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_world::test_util::{load_config, load_materials};

    #[test]
    fn fragments_keep_small_voxel_features_without_resampling() {
        let (mut world, _) = World::generate(&load_config(32), load_materials()).unwrap();
        // A known 2 x 3 x 4 shape, including a one-voxel notch and a detached voxel.
        // The old coarse sample grid could omit these individual cells entirely.
        let bound = world.generator().outer_bound().ceil() as i32 + 2;
        let center = world.center().as_ivec3();
        let lo = (center - IVec3::splat(bound)).div_euclid(IVec3::splat(32));
        let hi = (center + IVec3::splat(bound)).div_euclid(IVec3::splat(32));
        for z in lo.z..=hi.z { for y in lo.y..=hi.y { for x in lo.x..=hi.x {
            if let Some(index) = world.chunk_index(IVec3::new(x, y, z)) {
                world.put_chunk(index, vi_world::Chunk::Uniform(AIR));
            }
        } } }
        let material = world.materials().require("basalt").unwrap();
        for z in 0..4 { for y in 0..3 { for x in 0..2 {
            world.set_quiet(center + IVec3::new(x, y, z), material);
        } } }
        world.set_quiet(center, AIR);
        world.set_quiet(center + IVec3::new(5, 2, 1), material);
        let scene = Cataclysm::new(&world).unwrap();
        assert_eq!(scene.voxel_count(), 24);
    }

    #[test]
    fn impact_separates_pieces_and_restart_restores_them() {
        let (world, _) = World::generate(&load_config(48), load_materials()).unwrap();
        let mut scene = Cataclysm::new(&world).unwrap();
        assert_eq!(scene.fragments.len(), PIECES);
        assert!(scene.intact());
        let approach = scene.models();
        scene.elapsed = IMPACT_S;
        let before = scene.models();
        assert!(!scene.intact());
        scene.elapsed = IMPACT_S + 5.0;
        let after = scene.models();
        assert_eq!(after.len(), PIECES);
        for i in 0..PIECES {
            assert!(after[i].transform.is_finite());
            assert!(after[i].transform.w_axis.truncate().distance(before[i].transform.w_axis.truncate()) > 1.0);
        }
        scene.restart();
        assert!(scene.intact());
        assert_eq!(scene.models()[0].transform, approach[0].transform);
    }

    #[test]
    fn pause_and_camera_controls_are_independent() {
        let (world, _) = World::generate(&load_config(48), load_materials()).unwrap();
        let mut scene = Cataclysm::new(&world).unwrap();
        let before = scene.camera();
        let mut input = FrameInput::default();
        input.movement.look = glam::Vec2::new(0.5, 0.2);
        scene.update(0.1, &input, true);
        assert_eq!(scene.elapsed, 0.0);
        assert!(scene.camera().position.distance(before.position) > 1.0);
        let camera = scene.camera();
        assert!((world.center() - camera.position).normalize().dot(camera.forward) > 0.999);
        assert!(world.radius() / camera.position.distance(world.center()) < (camera.fov_y * 0.5).sin());
        scene.zoom(10000.0);
        assert!(scene.camera().position.is_finite());
        scene.update(0.1, &FrameInput::default(), false);
        assert!(scene.elapsed > 0.0);
    }
}
