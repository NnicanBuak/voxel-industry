//! Player-built machines and rock breaking.
//!
//! Buildings are assembled from 0.5 m blocks in their own grid with a free position and
//! orientation. They are drawn as smooth boxes; the planet's voxel grid only receives an
//! invisible hull of their shape, so the granular simulation, the player and sunlight still
//! collide with them. Everything they move is real voxels: drills turn rock into rubble and
//! suck it up, covered belts push loose voxels along their channel, elevators lift them out of
//! pits and hoppers store them for sale.

pub mod machines;
pub mod mining;
pub mod placement;

pub use machines::{
    BeltSpec, DrillStatus, MachineBudget, MachineKind, MachineStats, MachineSystem, Obb, PlaceError, Placement, Port, Visual, BELT_FLOOR_HEIGHT_M, BLOCK_M,
};
pub use mining::{explode, fracture, MineOutcome, Miner};
pub use placement::{basis_rotation, dominant_axis, gravity_rotation, rotate_local, RotateAxis};

#[cfg(test)]
mod tests {
    use glam::{IVec3, Quat, Vec3};
    use vi_core::AIR;
    use vi_world::test_util::small_world;
    use vi_world::World;

    use super::*;

    fn voxel_m() -> f32 {
        vi_core::units::WORLD_VOXEL_SIZE_M
    }

    fn system(world: &World) -> MachineSystem {
        MachineSystem::new(world.materials()).unwrap()
    }

    /// Ground point (top face centre of the highest solid voxel) straight up from the centre.
    fn ground_point(world: &World, offset_xz: IVec3) -> Vec3 {
        let column = world.center().as_ivec3() + offset_xz;
        let mut y = world.size_voxels() - 1;
        while y > 0 && world.get(IVec3::new(column.x, y, column.z)) == AIR {
            y -= 1;
        }
        Vec3::new(column.x as f32 + 0.5, (y + 1) as f32, column.z as f32 + 0.5)
    }

    /// Voxels covering `metres`.
    fn vox(metres: f32) -> f32 {
        metres / voxel_m()
    }

    fn belt(start: Vec3, end: Vec3, source: Option<u32>, sink: Option<u32>) -> Placement {
        Placement::belt(BeltSpec { start, end, source, sink })
    }

    fn count_in_box(world: &World, lo: IVec3, hi: IVec3, pred: impl Fn(vi_core::MaterialId) -> bool) -> usize {
        let mut n = 0;
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    if pred(world.get(IVec3::new(x, y, z))) {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    /// Drops loose material into a metre of channel just inside the intake at `start`
    /// (running +Z); returns how many voxels were placed.
    fn load_channel(world: &mut World, start: Vec3, material: vi_core::MaterialId) -> usize {
        let mut placed = 0;
        // Stay behind the intake lip so gravity cannot spill the fixture out of the entrance.
        for z in 1..=vox(1.0) as i32 {
            let c = (start + Vec3::new(0.0, 0.5, vox(BLOCK_M * 0.5) + z as f32)).floor().as_ivec3();
            if world.get(c) == AIR {
                world.set(c, material);
                placed += 1;
            }
        }
        placed
    }

    #[test]
    fn mining_turns_rock_into_its_rubble() {
        let mut world = small_world(640);
        let p = (world.center() + Vec3::Y * 40.0).as_ivec3();
        let before = world.get(p);
        let material = world.materials().get(before).clone();
        assert_eq!(material.state, vi_core::MaterialState::Solid);
        assert!(fracture(&mut world, p));
        assert_eq!(world.get(p), material.fracture_product);
        assert!(world.materials().is_granular(world.get(p)));
    }

    #[test]
    fn miner_respects_hardness_limit() {
        let mut world = small_world(640);
        let cheese = world.materials().require("cheese").unwrap();
        let core = world.center().as_ivec3();
        let mut target = core;
        // Find solid cheese (the very centre may be a hole).
        'find: for z in -3..=3 {
            for x in -3..=3 {
                if world.get(core + IVec3::new(x, 0, z)) == cheese {
                    target = core + IVec3::new(x, 0, z);
                    break 'find;
                }
            }
        }
        let mut weak = Miner::new(100.0, 5.0);
        let out = weak.mine(&mut world, target, 0, 1.0);
        assert_eq!(out.broken, 0);
        assert!(out.too_hard);
        let mut strong = Miner::new(100.0, 20.0);
        assert_eq!(strong.mine(&mut world, target, 0, 1.0).broken, 1);
    }

    #[test]
    fn rotated_building_stamps_invisible_hull_and_draws_blocks() {
        let mut world = small_world(640);
        let hull = world.materials().require("machine_hull").unwrap();
        let mut machines = system(&world);
        let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
        let rotation = Quat::from_rotation_y(30f32.to_radians()) * Quat::from_rotation_x(15f32.to_radians());
        let placement = Placement::new(MachineKind::Drill, origin, rotation);
        machines.place(&mut world, placement).unwrap();

        let r = vox(3.0) as i32;
        let c = origin.as_ivec3();
        let hull_cells = |w: &World| count_in_box(w, c - IVec3::splat(r), c + IVec3::splat(r), |m| m == hull);
        // Base, body and cap are 1.5 m cubes: several hundred voxels at 1/6 m.
        assert!(hull_cells(&world) > 300, "only {} hull cells", hull_cells(&world));
        assert!(world.materials().get(hull).invisible);

        let visuals = machines.visuals();
        assert!(visuals.len() >= 5, "expected one box per block part");
        assert!(visuals.iter().all(|v| (v.obb.rotation.dot(rotation)).abs() > 0.999), "blocks keep the building rotation");

        assert_eq!(machines.place(&mut world, placement), Err(PlaceError::Overlap));
        let body = (origin + rotation * Vec3::Y * vox(0.75)).floor().as_ivec3();
        assert!(machines.remove_at(&mut world, body));
        assert_eq!(hull_cells(&world), 0);
        assert!(machines.visuals().is_empty());
    }

    #[test]
    fn new_building_snaps_to_neighbour_block_grid() {
        let mut world = small_world(640);
        let mut machines = system(&world);
        let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
        let rotation = Quat::from_rotation_y(20f32.to_radians());
        machines.place(&mut world, Placement::new(MachineKind::Hopper, origin, rotation)).unwrap();
        // Aim at the pad top somewhere off-grid.
        let aim = origin + rotation * Vec3::new(vox(0.37), vox(0.5), vox(-0.61));
        let cell = (aim - rotation * Vec3::Y * 0.5).floor().as_ivec3();
        let (snapped, rot) = machines.snap_to_building(cell, aim).expect("aimed at the hopper");
        assert!((rot.dot(rotation)).abs() > 0.9999);
        let local = rotation.inverse() * (snapped - origin) * voxel_m();
        for v in [local.x, local.y, local.z] {
            let blocks = v / BLOCK_M;
            assert!((blocks - blocks.round()).abs() < 1e-3, "not on the block grid: {local}");
        }
    }

    #[test]
    fn belt_is_built_of_blocks_with_a_voxel_surface() {
        let mut world = small_world(640);
        let belt_mat = world.materials().require("belt").unwrap();
        let mut machines = system(&world);
        let start = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(BELT_FLOOR_HEIGHT_M + 1.0);
        let end = start + Vec3::Z * vox(3.0);
        machines.place(&mut world, belt(start, end, None, None)).unwrap();
        // Base, two walls and a roof, all drawn as block boxes.
        let visuals = machines.visuals();
        assert_eq!(visuals.len(), 4);
        assert!(visuals.iter().all(|v| v.block > 0.0));
        // The surface the sand rides on is visible belt voxels right under the channel floor.
        let under = (start + Vec3::new(0.0, -0.5, vox(1.5))).floor().as_ivec3();
        assert_eq!(world.get(under), belt_mat);
    }

    #[test]
    fn belt_carries_voxels_into_a_hopper() {
        let mut world = small_world(640);
        let regolith = world.materials().require("regolith").unwrap();
        let mut machines = system(&world);
        let ground = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
        let hopper_origin = ground + Vec3::Z * vox(5.0);
        let hopper = machines.place(&mut world, Placement::new(MachineKind::Hopper, hopper_origin, Quat::IDENTITY)).unwrap();
        let input = machines
            .ports(false)
            .into_iter()
            .filter(|p| p.machine == hopper)
            .min_by(|a, b| a.position.z.total_cmp(&b.position.z))
            .expect("hopper input");
        let start = Vec3::new(ground.x, input.position.y, ground.z);
        machines.place(&mut world, belt(start, input.position, None, Some(hopper))).unwrap();

        let loaded = load_channel(&mut world, start, regolith);
        assert!(loaded > 0);
        for _ in 0..300 {
            machines.tick(&mut world);
        }
        assert_eq!(machines.hopper_contents().get(&regolith).copied(), Some(loaded as u32), "voxels lost or duplicated");
    }

    #[test]
    fn open_belt_end_spills_voxels() {
        let mut world = small_world(640);
        // This material does not occur in the terrain, so the census isolates the load.
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let mut machines = system(&world);
        // Belt hangs above the ground so gravity can clear the open end.
        let start = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(2.0);
        let end = start + Vec3::Z * vox(2.0);
        machines.place(&mut world, belt(start, end, None, None)).unwrap();
        // An inert catch bin keeps grains from rolling back across the exit after landing.
        let hull = world.materials().require("machine_hull").unwrap();
        let floor = start.y.floor() as i32 - vox(1.0) as i32;
        let top = start.y.floor() as i32 - 1;
        let back = end.z.floor() as i32 - 1;
        let front = back + vox(1.5) as i32;
        let left = start.x.floor() as i32 - vox(0.75) as i32;
        let right = start.x.floor() as i32 + vox(0.75) as i32;
        for z in back..=front {
            for y in floor..=top {
                for x in left..=right {
                    if y == floor || z == back || z == front || x == left || x == right {
                        world.set(IVec3::new(x, y, z), hull);
                    }
                }
            }
        }
        let s = start.floor().as_ivec3();
        let lo = IVec3::new(left - 2, floor - 2, s.z - 3);
        let hi = IVec3::new(right + 2, s.y + 8, front + 2);
        assert_eq!(count_in_box(&world, lo, hi, |m| m == sand), 0, "test region already contains load material");
        let loaded = load_channel(&mut world, start, sand);
        assert!(loaded > 0);
        // Gravity clears the cell past the end so the next voxel can follow.
        let mut sim = vi_sim::GranularSim::new(&world);
        for _ in 0..200 {
            sim.step(&mut world);
            machines.tick(&mut world);
        }
        assert_eq!(count_in_box(&world, lo, hi, |m| m == sand), loaded, "voxels lost or duplicated");
        let spilled = count_in_box(&world, IVec3::new(lo.x, lo.y, end.z.floor() as i32), hi, |m| m == sand);
        assert_eq!(spilled, loaded, "voxels should be pushed out of the far end");
    }

    #[test]
    fn machine_budget_prioritizes_nearby_hoppers_without_starving_distant_ones() {
        let mut world = small_world(640);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let mut machines = system(&world);
        let near = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
        let far = near + Vec3::Z * vox(8.0);
        for origin in [near, far] {
            machines.place(&mut world, Placement::new(MachineKind::Hopper, origin, Quat::IDENTITY)).unwrap();
            world.set((origin + Vec3::Y * vox(0.75)).floor().as_ivec3(), sand);
        }
        let near_feed = (near + Vec3::Y * vox(0.75)).floor().as_ivec3();
        let far_feed = (far + Vec3::Y * vox(0.75)).floor().as_ivec3();
        let budget = MachineBudget { max_machines: 1, max_ms: f32::INFINITY };
        machines.tick_budgeted(&mut world, near, budget);
        assert_eq!(world.get(near_feed), AIR);
        assert_eq!(world.get(far_feed), sand);
        assert_eq!(machines.stats.processed, 1);
        assert_eq!(machines.stats.deferred, 1);
        for _ in 0..20 {
            machines.tick_budgeted(&mut world, near, budget);
            assert!(machines.stats.processed <= 1);
        }
        assert_eq!(world.get(far_feed), AIR, "distant hopper starved");
        assert_eq!(machines.hopper_contents().get(&sand), Some(&2), "budgeting lost or duplicated material");
    }

    #[test]
    fn machine_snapshots_keep_inventory_and_geometry_independent() {
        let mut world = small_world(640);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let mut machines = system(&world);
        let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
        machines.place(&mut world, Placement::new(MachineKind::Hopper, origin, Quat::IDENTITY)).unwrap();
        world.set((origin + Vec3::Y * vox(0.75)).floor().as_ivec3(), sand);
        machines.tick(&mut world);
        let mut snapshot = machines.clone();
        snapshot.sell_hoppers(world.materials());
        assert_eq!(machines.hopper_contents().get(&sand), Some(&1));
        assert!(snapshot.hopper_contents().is_empty());
        let hull_cell = (origin + Vec3::Y * vox(0.25)).floor().as_ivec3();
        let mut other_world = world.simulation_snapshot();
        assert!(snapshot.remove_at(&mut other_world, hull_cell));
        assert!(snapshot.describe(&other_world, hull_cell).is_none());
        assert!(machines.describe(&world, hull_cell).is_some(), "snapshot removal changed the source ownership");
    }

    #[test]
    fn tilted_drill_does_not_block_on_its_own_voxel_hull() {
        let mut world = small_world(640);
        let mut machines = system(&world);
        let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.25);
        let rotation = Quat::from_rotation_y(30f32.to_radians()) * Quat::from_rotation_x(15f32.to_radians());
        let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, rotation)).unwrap();
        let port = machines.ports(true).into_iter().find(|p| p.machine == drill).unwrap();
        let center = port.position.floor().as_ivec3();
        let extent = IVec3::splat(vox(0.4) as i32);
        let granular = |world: &World| count_in_box(world, center - extent, center + extent, |m| world.materials().is_granular(m));
        assert_eq!(granular(&world), 0);
        for _ in 0..30 { machines.tick(&mut world); }
        assert!(granular(&world) > 0, "tilted drill did not emit material");
    }

    #[test]
    fn elevator_lifts_loose_matter_to_its_top_port() {
        let mut world = small_world(640);
        let regolith = world.materials().require("regolith").unwrap();
        let mut machines = system(&world);
        let origin = ground_point(&world, IVec3::ZERO);
        let height = 3.0;
        let mut placement = Placement::new(MachineKind::Elevator, origin, Quat::IDENTITY);
        placement.length_m = height;
        machines.place(&mut world, placement).unwrap();
        let feed = (origin + Vec3::new(vox(0.6), 0.5, 0.0)).floor().as_ivec3();
        world.set(feed, regolith);
        let o = origin.floor().as_ivec3();
        let lo = IVec3::new(o.x - 3, o.y + vox(height) as i32 - 2, o.z);
        let hi = IVec3::new(o.x + 3, o.y + vox(height + 0.6) as i32, o.z + vox(1.0) as i32);
        let mut delivered = false;
        for _ in 0..120 {
            machines.tick(&mut world);
            if count_in_box(&world, lo, hi, |m| m == regolith) > 0 {
                delivered = true;
                break;
            }
        }
        assert_eq!(world.get(feed), AIR, "intake did not consume");
        assert!(delivered, "nothing reached the elevator port");
    }

    #[test]
    fn drill_belt_hopper_chain_collects_material() {
        let mut world = small_world(640);
        let mut sim = vi_sim::GranularSim::new(&world);
        let mut machines = system(&world);
        let rot = Quat::IDENTITY;

        let drill_origin = ground_point(&world, IVec3::ZERO);
        let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, drill_origin, rot)).unwrap();
        let hopper_origin = drill_origin + Vec3::new(0.0, -1.0, vox(5.0));
        let hopper = machines.place(&mut world, Placement::new(MachineKind::Hopper, hopper_origin, rot)).unwrap();

        let out = machines.ports(true).into_iter().find(|p| p.machine == drill).expect("drill output");
        let input = machines
            .ports(false)
            .into_iter()
            .filter(|p| p.machine == hopper)
            .min_by(|a, b| a.position.z.total_cmp(&b.position.z))
            .expect("hopper input");
        machines.place(&mut world, belt(out.position, input.position, Some(drill), Some(hopper))).unwrap();

        for _ in 0..600 {
            sim.step(&mut world);
            machines.tick(&mut world);
        }
        let collected: u32 = machines.hopper_contents().values().sum();
        assert!(collected > 500, "hopper collected only {collected}");
        assert!(machines.sell_hoppers(world.materials()) > 0.0);
    }
}
