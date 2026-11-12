//! Companion state, owned by the simulation alongside the toolbelt.
use std::collections::{BTreeMap, BTreeSet};
use glam::{IVec3, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialState, AIR};
use vi_world::VoxelWorld;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Drone {
    pub position: Option<Vec3>,
    pub inventory: BTreeMap<MaterialId, u32>,
    pub allowed: BTreeSet<MaterialId>,
    #[serde(default)]
    target: Option<IVec3>,
    #[serde(default)]
    scan_tick: u32,
    #[serde(default)]
    drill_work: f32,
}

impl Drone {
    pub fn capacity(storage_level: u8) -> u32 { 100 * (1u32 << storage_level.min(4)) }

    pub fn tick(&mut self, world: &mut VoxelWorld, eye: Vec3, look: Vec3, dt: f32, suction: u8, storage: u8, drill: u8) {
        if self.position.is_none() { self.follow(world, eye, look, dt); }
        let Some(position) = self.position else { return };
        let full = self.inventory.values().map(|&n| n as u64).sum::<u64>() >= Self::capacity(storage) as u64;
        if suction == 0 || self.allowed.is_empty() || full {
            self.target = None;
            self.follow(world, eye, look, dt);
            return;
        }
        let eligible = |world: &VoxelWorld, id: MaterialId| {
            let material = world.materials().get(id);
            (world.materials().is_granular(id) && self.allowed.contains(&id))
                || (drill > 0 && material.state == MaterialState::Solid && self.allowed.contains(&material.fracture_product)
                    && world.materials().is_granular(material.fracture_product)
                    && material.hardness <= vi_machines::progression::MINING_HARDNESS[(drill.min(4) - 1) as usize])
        };
        if self.target.is_some_and(|cell| !eligible(world, world.get(cell))) { self.target = None; self.drill_work = 0.0; }
        self.scan_tick = self.scan_tick.wrapping_add(1);
        if self.target.is_none() && self.scan_tick % 8 == 0 {
            let up = world.up_at(eye);
            let right = look.cross(up).normalize_or(Vec3::X);
            let forward = up.cross(right).normalize_or(Vec3::Z);
            let offsets = [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)];
            let (x, z) = offsets[((self.scan_tick / 8) as usize) % offsets.len()];
            let scale = vi_core::units::VOXELS_PER_METRE;
            let start = eye + (right * x + forward * z) * scale;
            if let Some(hit) = vi_world::raycast(world, start, -up, 3.5 * scale) {
                if eligible(world, hit.material) { self.target = Some(hit.cell); }
            }
        }
        if let Some(cell) = self.target {
            let up = world.up_at(cell.as_vec3());
            let destination = cell.as_vec3() + Vec3::splat(0.5) + up * (0.5 * vi_core::units::VOXELS_PER_METRE);
            if position.distance(destination) <= 0.35 * vi_core::units::VOXELS_PER_METRE {
                let material = world.get(cell);
                if self.allowed.contains(&material) && world.materials().is_granular(material) && world.set(cell, AIR) {
                    *self.inventory.entry(material).or_default() += 1;
                    self.target = None;
                } else if drill > 0 {
                    let hardness = world.materials().get(material).hardness;
                    self.drill_work += dt * drill as f32;
                    if self.drill_work >= hardness {
                        vi_machines::fracture(world, cell);
                        self.drill_work = 0.0;
                    }
                }
            } else { self.move_towards(world, destination, dt, up); }
        } else { self.follow(world, eye, look, dt); }
    }

    /// Follow at a bounded speed without passing through solid terrain.
    pub fn follow(&mut self, world: &VoxelWorld, eye: Vec3, look: Vec3, dt: f32) {
        let scale = vi_core::units::VOXELS_PER_METRE;
        let up = world.up_at(eye);
        let right = look.cross(up).normalize_or(Vec3::X);
        let desired = eye + right * (1.3 * scale) + up * (0.25 * scale);
        self.position.get_or_insert_with(|| {
            let half = 0.2 * scale;
            let free = [-1.0, 1.0].into_iter().all(|x| [-1.0, 1.0].into_iter().all(|y| [-1.0, 1.0].into_iter().all(|z|
                world.get((desired + Vec3::new(x, y, z) * half).floor().as_ivec3()) == AIR)));
            if free { desired } else { eye }
        });
        self.move_towards(world, desired, dt, up);
    }

    fn move_towards(&mut self, world: &VoxelWorld, desired: Vec3, dt: f32, up: Vec3) {
        let Some(position) = self.position else { return };
        let scale = vi_core::units::VOXELS_PER_METRE;
        let right = up.cross(desired - position).normalize_or(Vec3::X);
        let delta = desired - position;
        if delta.length_squared() < (0.1 * scale).powi(2) { return; }
        let distance = delta.length().min(2.5 * scale * dt);
        let direction = delta.normalize_or_zero();
        let side = up.cross(direction).normalize_or(right) * (0.2 * scale);
        let vertical = up * (0.2 * scale);
        let clear = [Vec3::ZERO, side, -side, vertical, -vertical, side + vertical, side - vertical, -side + vertical, -side - vertical].into_iter().all(|offset| {
            let start = position + offset;
            world.get(start.floor().as_ivec3()) == AIR
                && vi_world::raycast(world, start, direction, distance + 0.05 * scale).is_none()
        });
        if clear { self.position = Some(position + direction * distance); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follower_moves_towards_player_without_crossing_a_wall() {
        let mut world = vi_world::test_util::small_world(96);
        let eye = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0);
        let mut drone = Drone { position: Some(eye - Vec3::X * 20.0), ..Default::default() };
        let initial = drone.position.unwrap();
        drone.follow(&world, eye, Vec3::Z, 0.1);
        assert!(drone.position.unwrap().distance(eye) < initial.distance(eye));
        let rock = world.materials().require("breccia").unwrap();
        let start = drone.position.unwrap();
        let wall_x = start.x.floor() as i32 + 4;
        for y in -8..=8 { for z in -8..=8 {
            world.set(glam::IVec3::new(wall_x, start.y.floor() as i32 + y, start.z.floor() as i32 + z), rock);
        } }
        for _ in 0..30 { drone.follow(&world, eye, Vec3::Z, 0.1); }
        assert!(drone.position.unwrap().x < wall_x as f32);
    }

    #[test]
    fn suction_collects_only_allowed_sand_and_respects_capacity() {
        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let material = world.materials().require("regolith").unwrap();
        let eye = cell.as_vec3() + Vec3::Y * 20.0;
        let position = cell.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 5.0;
        let mut drone = Drone { position: Some(position), target: Some(cell), ..Default::default() };
        world.set(cell, material);
        drone.tick(&mut world, eye, Vec3::Z, 1.0 / 30.0, 1, 0, 0);
        assert_eq!(world.get(cell), material, "filter rejects unselected material");
        drone.allowed.insert(material);
        drone.target = Some(cell);
        drone.tick(&mut world, eye, Vec3::Z, 1.0 / 30.0, 1, 0, 0);
        assert_eq!(world.get(cell), AIR);
        assert_eq!(drone.inventory[&material], 1);
        world.set(cell, material);
        drone.inventory.insert(material, Drone::capacity(0));
        drone.target = Some(cell);
        drone.tick(&mut world, eye, Vec3::Z, 1.0 / 30.0, 1, 0, 0);
        assert_eq!(world.get(cell), material, "a full drone cannot remove material");
        assert!(Drone::capacity(1) > Drone::capacity(0));
    }

    #[test]
    fn drill_level_limits_hard_rock_and_converts_it_before_collection() {
        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let ore = world.materials().require("olivine_ore").unwrap();
        let product = world.materials().get(ore).fracture_product;
        let eye = cell.as_vec3() + Vec3::Y * 20.0;
        let position = cell.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 5.0;
        let mut drone = Drone { position: Some(position), target: Some(cell), ..Default::default() };
        drone.allowed.insert(product);
        world.set(cell, ore);
        drone.tick(&mut world, eye, Vec3::Z, 0.1, 1, 0, 1);
        assert_eq!(world.get(cell), ore);
        drone.target = Some(cell);
        drone.tick(&mut world, eye, Vec3::Z, 10.0, 1, 0, 2);
        assert_eq!(world.get(cell), product);
        drone.tick(&mut world, eye, Vec3::Z, 0.1, 1, 0, 2);
        assert_eq!(world.get(cell), AIR);
        assert_eq!(drone.inventory[&product], 1);
    }
}
