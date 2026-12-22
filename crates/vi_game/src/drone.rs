//! Companion state, owned by the simulation alongside the toolbelt.
use std::collections::{BTreeMap, BTreeSet};
use glam::{IVec3, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry, MaterialState, AIR};
use vi_world::VoxelWorld;

/// The authored model's rest bounds, rounded out to the nearest millimetre.
pub(crate) const BODY_HALF_EXTENTS_M: Vec3 = Vec3::new(0.455, 0.407, 0.413);
/// Horizontal envelope at any heading.
pub(crate) const BODY_RADIUS_M: f32 = 0.615;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DroneMotion {
    #[default]
    Idle,
    Move,
    Suction,
    Drill,
}

const SUCTION_CLIP_S: f32 = 1.0;
const RETURN_DISTANCE_M: f32 = 40.0;
const DELIVERY_DISTANCE_M: f32 = 2.0;
const FOLLOW_SPEED_M_S: f32 = 2.5;
const RETURN_SPEED_M_S: f32 = 10.0;
/// Reach from the drone centre to exposed loose matter; keep the hull clear.
const COLLECTION_REACH_M: f32 = 1.35;
const COLLECTION_HOVER_M: f32 = 0.85;
const COLLECTION_SAMPLE_SPACING_M: f32 = 0.25;
const SEARCH_OFFSETS: [(f32, f32); 9] = [
    (0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0),
    (-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0),
];

impl DroneMotion {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 4] = [Self::Idle, Self::Move, Self::Suction, Self::Drill];

    pub(crate) fn clip(self) -> &'static str {
        match self {
            Self::Idle => "Дрон_Idle",
            Self::Move => "Дрон_Move",
            Self::Suction => "Дрон_Sosat",
            Self::Drill => "Дрон_Drill",
        }
    }
}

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
    #[serde(default)]
    filters_initialized: bool,
    #[serde(default)]
    returning: bool,
    #[serde(skip)]
    motion: DroneMotion,
    #[serde(skip)]
    suction_visual_s: f32,
}

impl Drone {
    pub(crate) fn animation(&self, time: f32) -> (DroneMotion, f32) {
        if self.motion != DroneMotion::Drill && self.suction_visual_s > 0.0 {
            (DroneMotion::Suction, SUCTION_CLIP_S - self.suction_visual_s)
        } else {
            (self.motion, time)
        }
    }

    pub fn capacity(storage_level: u8) -> u32 { 500 * (1u32 << storage_level.min(4)) }

    pub(crate) fn initialize_filters(&mut self, materials: &MaterialRegistry) {
        if self.filters_initialized {
            return;
        }
        if self.allowed.is_empty() {
            self.allowed.extend(materials.iter().map(|m| m.id).filter(|&id| materials.is_granular(id)));
        }
        self.filters_initialized = true;
    }

    pub(crate) fn hash_state(&self, h: &mut vi_core::determinism::StateHasher) {
        // Keep the historical representation for locked drones in replay fixtures.
        let legacy = (&self.position, &self.inventory, &self.allowed, &self.target, self.scan_tick, self.drill_work);
        h.write_bytes(&bincode::serialize(&legacy).unwrap_or_default());
        if self.filters_initialized || self.returning {
            h.write_bool(self.filters_initialized);
            h.write_bool(self.returning);
        }
    }

    pub(crate) fn finish_delivery(&mut self) {
        self.returning = !self.inventory.is_empty();
    }

    /// Returns whether the drone reached its operator for delivery this tick.
    pub fn tick(&mut self, world: &mut VoxelWorld, eye: Vec3, look: Vec3, dt: f32, suction: u8, storage: u8, drill: u8) -> bool {
        self.motion = DroneMotion::Idle;
        self.suction_visual_s = (self.suction_visual_s - dt).max(0.0);
        if self.position.is_none() { self.follow(world, eye, look, dt); }
        let Some(position) = self.position else { return false };
        let scale = vi_core::units::VOXELS_PER_METRE;
        let full = self.inventory.values().map(|&n| n as u64).sum::<u64>() >= Self::capacity(storage) as u64;
        self.returning |= full || position.distance_squared(eye) >= (RETURN_DISTANCE_M * scale).powi(2);
        if self.returning {
            self.target = None;
            self.drill_work = 0.0;
            self.suction_visual_s = 0.0;
            self.follow_at_speed(world, eye, look, dt, RETURN_SPEED_M_S);
            let current = self.position.unwrap_or(position);
            let delta = eye - current;
            let range = delta.length();
            if range <= DELIVERY_DISTANCE_M * scale
                && (range <= f32::EPSILON || vi_world::raycast(world, current, delta / range, range).is_none())
            {
                return true;
            }
            if current == position {
                let up = world.up_at(current);
                self.move_towards(world, current + up * scale, dt, up, RETURN_SPEED_M_S);
            }
            return false;
        }
        if self.allowed.is_empty() {
            self.target = None;
            self.drill_work = 0.0;
            self.follow(world, eye, look, dt);
            return false;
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
        let scan_interval = 8 - u32::from(suction.min(4));
        if self.target.is_none() && self.scan_tick % scan_interval == 0 {
            let up = world.up_at(eye);
            let right = look.cross(up).normalize_or(Vec3::X);
            let forward = up.cross(right).normalize_or(Vec3::Z);
            // Rotate the starting point so an unreachable candidate can never
            // monopolize the search. Check all nearby rays in a stable order.
            const RADII_M: [f32; 3] = [0.4, 0.8, 1.2];
            const RAY_COUNT: usize = 1 + (SEARCH_OFFSETS.len() - 1) * RADII_M.len();
            let first = (self.scan_tick / scan_interval) as usize % RAY_COUNT;
            for i in 0..RAY_COUNT {
                let ray = (first + i) % RAY_COUNT;
                let (x, z, radius) = if ray == 0 { (0.0, 0.0, 0.0) } else {
                    let (x, z) = SEARCH_OFFSETS[1 + (ray - 1) % (SEARCH_OFFSETS.len() - 1)];
                    (x, z, RADII_M[(ray - 1) / (SEARCH_OFFSETS.len() - 1)])
                };
                let start = eye + (right * x + forward * z) * (radius * scale);
                if let Some(hit) = vi_world::raycast(world, start, -up, 3.5 * scale) {
                    if eligible(world, hit.material) {
                        self.target = Some(hit.cell);
                        break;
                    }
                }
            }
        }
        if let Some(cell) = self.target {
            let center = cell.as_vec3() + Vec3::splat(0.5);
            let up = world.up_at(center);
            let material = world.get(cell);
            let granular = world.materials().is_granular(material) && self.allowed.contains(&material);
            let delta = center - position;
            let range = delta.length();
            if granular && range <= COLLECTION_REACH_M * scale {
                // Take a small batch of exposed cells from the pile directly.
                // No need to fit the wide hull over every individual voxel.
                let remaining = Self::capacity(storage).saturating_sub(self.inventory.values().copied().sum());
                if self.collect_visible_pile(world, position, center, up, remaining) > 0 {
                    self.suction_visual_s = SUCTION_CLIP_S;
                    self.target = None;
                    self.drill_work = 0.0;
                    return false;
                }
            } else if !granular && drill > 0 && range <= scale
                && vi_world::raycast(world, position, delta, range + 0.1).is_some_and(|hit| hit.cell == cell)
            {
                self.motion = DroneMotion::Drill;
                let hardness = world.materials().get(material).hardness;
                self.drill_work += dt * drill as f32;
                if self.drill_work >= hardness {
                    vi_machines::fracture(world, cell);
                    self.drill_work = 0.0;
                }
                return false;
            }
            let destination = center + up * (COLLECTION_HOVER_M * scale);
            if !self.move_towards(world, destination, dt, up, FOLLOW_SPEED_M_S) {
                // Terrain may obstruct the direct approach. Release the target
                // and try rising into free space before scanning again.
                self.target = None;
                self.drill_work = 0.0;
                self.move_towards(world, position + up * scale, dt, up, FOLLOW_SPEED_M_S);
            }
        } else { self.follow(world, eye, look, dt); }
        false
    }

    /// Collect exposed, allowed cells in a bounded deterministic footprint.
    /// A ray stops on any material, including rejected material or a wall.
    fn collect_visible_pile(&mut self, world: &mut VoxelWorld, position: Vec3,
        center: Vec3, up: Vec3, remaining: u32) -> u32 {
        let scale = vi_core::units::VOXELS_PER_METRE;
        let right = up.any_orthonormal_vector();
        let forward = up.cross(right);
        let mut taken = 0;
        for (x, z) in SEARCH_OFFSETS {
            if taken >= remaining { break; }
            let delta = center + (right * x + forward * z) * (COLLECTION_SAMPLE_SPACING_M * scale) - position;
            let range = delta.length().min(COLLECTION_REACH_M * scale);
            if let Some(hit) = vi_world::raycast(world, position, delta, range) {
                if self.allowed.contains(&hit.material) && world.materials().is_granular(hit.material)
                    && world.set(hit.cell, AIR)
                {
                    *self.inventory.entry(hit.material).or_default() += 1;
                    taken += 1;
                }
            }
        }
        taken
    }

    /// Follow at a bounded speed without passing through solid terrain.
    pub fn follow(&mut self, world: &VoxelWorld, eye: Vec3, look: Vec3, dt: f32) {
        self.follow_at_speed(world, eye, look, dt, FOLLOW_SPEED_M_S);
    }

    fn follow_at_speed(&mut self, world: &VoxelWorld, eye: Vec3, look: Vec3, dt: f32, speed: f32) {
        let scale = vi_core::units::VOXELS_PER_METRE;
        let up = world.up_at(eye);
        let right = look.cross(up).normalize_or(Vec3::X);
        let desired = eye + right * (1.3 * scale) + up * (0.25 * scale);
        self.position.get_or_insert_with(|| {
            let forward = up.cross(right);
            let free = [-1.0, 1.0].into_iter().all(|x| [-1.0, 1.0].into_iter().all(|y| [-1.0, 1.0].into_iter().all(|z|
                world.get((desired + (right * (x * BODY_HALF_EXTENTS_M.x)
                    + up * (y * BODY_HALF_EXTENTS_M.y) + forward * (z * BODY_HALF_EXTENTS_M.z))
                    * scale).floor().as_ivec3()) == AIR)));
            if free { desired } else { eye }
        });
        self.move_towards(world, desired, dt, up, speed);
    }

    fn move_towards(&mut self, world: &VoxelWorld, desired: Vec3, dt: f32, up: Vec3, speed: f32) -> bool {
        let Some(position) = self.position else { return false };
        let scale = vi_core::units::VOXELS_PER_METRE;
        let delta = desired - position;
        if delta.length_squared() < (0.1 * scale).powi(2) { return false; }
        let distance = delta.length().min(speed * scale * dt);
        let direction = delta.normalize_or_zero();
        let right = up.cross(direction).normalize_or(up.any_orthonormal_vector());
        let side = right * (BODY_RADIUS_M * scale);
        let forward = right.cross(up) * (BODY_RADIUS_M * scale);
        let vertical = up * (BODY_HALF_EXTENTS_M.y * scale);
        let diagonal = std::f32::consts::FRAC_1_SQRT_2;
        let across = [
            Vec3::ZERO, side, -side, forward, -forward,
            (side + forward) * diagonal, (side - forward) * diagonal,
            (-side + forward) * diagonal, (-side - forward) * diagonal,
        ];
        let clear = across.into_iter().all(|lateral| {
            [Vec3::ZERO, vertical, -vertical].into_iter().all(|height| {
                let start = position + lateral + height;
                world.get(start.floor().as_ivec3()) == AIR
                    && vi_world::raycast(world, start, direction, distance).is_none()
            })
        });
        if clear {
            self.position = Some(position + direction * distance);
            self.motion = DroneMotion::Move;
        }
        clear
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
        assert_eq!(drone.animation(0.1), (DroneMotion::Move, 0.1));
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
        assert_eq!(drone.animation(10.0), (DroneMotion::Suction, 0.0));
        world.set(cell, material);
        drone.inventory.insert(material, Drone::capacity(0));
        drone.target = Some(cell);
        drone.tick(&mut world, eye, Vec3::Z, 1.0 / 30.0, 1, 0, 0);
        assert_eq!(world.get(cell), material, "a full drone cannot remove material");
        assert!(Drone::capacity(1) > Drone::capacity(0));
    }

    #[test]
    fn drone_descends_to_a_grain_without_its_body_crossing_the_ground() {
        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let sand = world.materials().require("regolith").unwrap();
        let rock = world.materials().require("breccia").unwrap();
        for z in -8..=8 {
            for x in -8..=8 {
                world.set(cell + IVec3::new(x, -1, z), rock);
            }
        }
        world.set(cell, sand);
        let eye = cell.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 25.0;
        let mut drone = Drone { position: Some(eye), target: Some(cell), ..Default::default() };
        drone.allowed.insert(sand);
        for _ in 0..60 {
            drone.tick(&mut world, eye, Vec3::Z, 1.0 / 30.0, 1, 0, 0);
            if world.get(cell) == AIR {
                break;
            }
        }
        assert_eq!(drone.inventory.get(&sand), Some(&1));
        assert!(drone.position.unwrap().y - BODY_HALF_EXTENTS_M.y * vi_core::units::VOXELS_PER_METRE > cell.y as f32);
    }

    #[test]
    fn base_drone_collects_a_pile_repeatedly_without_a_manual_target() {
        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let sand = world.materials().require("regolith").unwrap();
        let rock = world.materials().require("breccia").unwrap();
        let mut pile = Vec::new();
        for z in -6..=6 { for x in -6..=6 {
            world.set(cell + IVec3::new(x, -1, z), rock);
            for y in 0..=2 {
                let p = cell + IVec3::new(x, y, z);
                assert!(world.set(p, sand));
                pile.push(p);
            }
        } }
        let eye = cell.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 20.0;
        let mut drone = Drone { position: Some(eye + Vec3::X * 5.0), ..Default::default() };
        drone.initialize_filters(world.materials());
        for _ in 0..240 {
            drone.tick(&mut world, eye, Vec3::Z, 1.0 / 30.0, 0, 0, 0);
        }
        let collected = drone.inventory.get(&sand).copied().unwrap_or(0);
        assert!(collected >= 20, "base drone stalled after {collected} units");
        assert_eq!(pile.iter().filter(|&&p| world.get(p) == AIR).count() as u32, collected);
        assert!(collected <= Drone::capacity(0));
    }

    #[test]
    fn blocked_target_is_released_and_other_resources_are_collected() {
        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let sand = world.materials().require("regolith").unwrap();
        let rock = world.materials().require("breccia").unwrap();
        let eye = cell.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 20.0;
        let target = cell + IVec3::new(20, 0, 0);
        world.set(target, sand);
        for z in -10..=10 { for y in -2..=28 {
            world.set(cell + IVec3::new(8, y, z), rock);
        } }
        for z in -5..=5 { for x in -5..=2 {
            world.set(cell + IVec3::new(x, -1, z), rock);
            world.set(cell + IVec3::new(x, 0, z), sand);
        } }
        let mut drone = Drone { position: Some(eye), target: Some(target), ..Default::default() };
        drone.initialize_filters(world.materials());
        drone.tick(&mut world, eye, Vec3::Z, 0.25, 0, 0, 0);
        assert_ne!(drone.target, Some(target), "blocked target must not be held indefinitely");
        for _ in 0..240 {
            drone.tick(&mut world, eye, Vec3::Z, 1.0 / 30.0, 0, 0, 0);
        }
        assert!(drone.inventory.get(&sand).copied().unwrap_or(0) > 1);
        assert_eq!(world.get(target), sand, "wall blocks collection");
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
        assert_eq!(drone.animation(0.1), (DroneMotion::Drill, 0.1));
        drone.tick(&mut world, eye, Vec3::Z, 0.1, 1, 0, 2);
        assert_eq!(world.get(cell), AIR);
        assert_eq!(drone.inventory[&product], 1);
    }
}
