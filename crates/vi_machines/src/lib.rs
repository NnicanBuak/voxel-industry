//! Player-built machines and rock breaking.
//!
//! Machines are stamped into the world as voxels of machine materials, so the granular
//! simulation sees them as obstacles. Their shapes are defined in metres and voxelized with
//! any orientation; the anchor stays on the voxel grid. Drills turn rock into rubble and suck it
//! up, belts carry it as items between machine ports (Satisfactory-style), elevators lift it out
//! of pits and hoppers store it for sale.

pub mod machines;
pub mod mining;
pub mod placement;

pub use machines::{BeltSpec, DrillStatus, MachineKind, MachineSystem, Obb, PlaceError, Placement, Port};
pub use mining::{explode, fracture, MineOutcome, Miner};
pub use placement::{basis_rotation, dominant_axis, gravity_rotation, rotate_local, RotateAxis};

#[cfg(test)]
mod tests {
    use glam::{IVec3, Quat, Vec3};
    use vi_core::AIR;
    use vi_world::test_util::{load_config, small_world};
    use vi_world::World;

    use super::*;

    fn voxel_m() -> f32 {
        load_config(96).voxel_size_m
    }

    fn system(world: &World) -> MachineSystem {
        MachineSystem::new(world.materials(), voxel_m()).unwrap()
    }

    /// Air cell resting on the surface straight up from the centre.
    fn ground_cell(world: &World, offset_xz: IVec3) -> IVec3 {
        let column = world.center().as_ivec3() + offset_xz;
        let mut y = world.size_voxels() - 1;
        while y > 0 && world.get(IVec3::new(column.x, y, column.z)) == AIR {
            y -= 1;
        }
        IVec3::new(column.x, y + 1, column.z)
    }

    /// Voxels covering `metres`.
    fn vox(metres: f32) -> i32 {
        (metres / voxel_m()).round() as i32
    }

    fn straight_belt(start: Vec3, end: Vec3, source: Option<u32>, sink: Option<u32>) -> Placement {
        let dir = (end - start).normalize();
        Placement::belt(BeltSpec { start, start_dir: dir, end, end_dir: dir, source, sink })
    }

    #[test]
    fn mining_turns_rock_into_its_rubble() {
        let mut world = small_world(96);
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
        let mut world = small_world(96);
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
    fn rotated_placement_voxelizes_and_removes_cleanly() {
        let mut world = small_world(96);
        let mut machines = system(&world);
        let anchor = ground_cell(&world, IVec3::ZERO) + IVec3::Y * vox(2.0);
        let rotation = Quat::from_rotation_y(30f32.to_radians()) * Quat::from_rotation_x(15f32.to_radians());
        let placement = Placement::new(MachineKind::Drill, anchor, rotation);
        machines.place(&mut world, placement).unwrap();
        let machine_cells = |w: &World| {
            let mut n = 0;
            let r = vox(3.0);
            for z in -r..=r {
                for y in -r..=r {
                    for x in -r..=r {
                        if w.materials().is_machine(w.get(anchor + IVec3::new(x, y, z))) {
                            n += 1;
                        }
                    }
                }
            }
            n
        };
        // Body ~1.5 × 1.5 × 1.45 m plus mast: hundreds of voxels at 1/6 m.
        assert!(machine_cells(&world) > 300, "only {} cells", machine_cells(&world));
        assert_eq!(machines.place(&mut world, placement), Err(PlaceError::Overlap));
        assert!(machines.remove_at(&mut world, anchor));
        assert_eq!(machine_cells(&world), 0);
    }

    #[test]
    fn belt_picks_up_loose_voxels_and_delivers_to_hopper() {
        let mut world = small_world(96);
        let regolith = world.materials().require("regolith").unwrap();
        let mut machines = system(&world);
        let ground = ground_cell(&world, IVec3::ZERO) + IVec3::Y * vox(1.0);

        let hopper_anchor = ground + IVec3::new(0, 0, vox(5.0));
        let hopper = machines.place(&mut world, Placement::new(MachineKind::Hopper, hopper_anchor, Quat::IDENTITY)).unwrap();
        let input = machines
            .ports(false)
            .into_iter()
            .filter(|p| p.machine == hopper)
            .min_by(|a, b| a.position.z.total_cmp(&b.position.z))
            .expect("hopper input");
        let start = ground.as_vec3() + Vec3::new(0.5, 1.5, 0.5);
        let belt = straight_belt(start, input.position, None, Some(hopper));
        machines.place(&mut world, belt).unwrap();

        // Drop loose regolith right onto the ride line near the start.
        for z in 0..3 {
            world.set((start + Vec3::new(0.0, 0.0, z as f32)).floor().as_ivec3(), regolith);
        }
        for _ in 0..200 {
            machines.tick(&mut world);
        }
        assert_eq!(machines.hopper_contents().get(&regolith).copied(), Some(3), "items lost or duplicated");
    }

    #[test]
    fn open_belt_end_spills_items_as_loose_matter() {
        let mut world = small_world(96);
        let regolith = world.materials().require("regolith").unwrap();
        let mut machines = system(&world);
        // Belt hangs 1 m above the ground so spilled voxels are easy to tell from regolith.
        let ground = ground_cell(&world, IVec3::ZERO) + IVec3::Y * vox(1.0);
        let start = ground.as_vec3() + Vec3::new(0.5, 1.5, 0.5);
        let end = start + Vec3::Z * vox(2.0) as f32;
        machines.place(&mut world, straight_belt(start, end, None, None)).unwrap();
        for z in 0..3 {
            world.set((start + Vec3::Z * z as f32).floor().as_ivec3(), regolith);
        }
        for _ in 0..100 {
            machines.tick(&mut world);
        }
        let carried = world.materials().carried(regolith);
        let (mut loose, mut riding, mut past_end) = (0, 0, 0);
        for z in -2..vox(2.0) + 6 {
            for y in -3..4 {
                for x in -4..=4 {
                    let c = start.floor().as_ivec3() + IVec3::new(x, y, z);
                    match world.get(c) {
                        m if m == regolith => {
                            loose += 1;
                            if c.z as f32 >= end.z {
                                past_end += 1;
                            }
                        }
                        m if m == carried => riding += 1,
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(riding, 0, "items still on the belt");
        assert_eq!(loose, 3, "spilled voxels lost or duplicated");
        assert_eq!(past_end, 3, "voxels should land beyond the belt end");
    }

    #[test]
    fn elevator_lifts_loose_matter_to_its_top_port() {
        let mut world = small_world(96);
        let regolith = world.materials().require("regolith").unwrap();
        let mut machines = system(&world);
        let anchor = ground_cell(&world, IVec3::ZERO);
        let height = 3.0;
        let mut placement = Placement::new(MachineKind::Elevator, anchor, Quat::IDENTITY);
        placement.length_m = height;
        machines.place(&mut world, placement).unwrap();
        let feed = anchor + IVec3::new(vox(0.6), 0, 0);
        world.set(feed, regolith);
        let top = anchor.y + vox(height) - 2;
        let mut delivered = false;
        for _ in 0..120 {
            machines.tick(&mut world);
            for z in 0..vox(1.2) {
                for y in top..top + vox(0.8) {
                    for x in -2..=2 {
                        if world.get(IVec3::new(anchor.x + x, y, anchor.z + z)) == regolith {
                            delivered = true;
                        }
                    }
                }
            }
            if delivered {
                break;
            }
        }
        assert_eq!(world.get(feed), AIR, "intake did not consume");
        assert!(delivered, "nothing reached the elevator port");
    }

    #[test]
    fn drill_belt_hopper_chain_collects_material() {
        let mut world = small_world(96);
        let mut sim = vi_sim::GranularSim::new(&world);
        let mut machines = system(&world);
        let rot = Quat::IDENTITY;

        let drill_anchor = ground_cell(&world, IVec3::ZERO);
        let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, drill_anchor, rot)).unwrap();
        let hopper_anchor = drill_anchor + IVec3::new(0, -1, vox(5.0));
        let hopper = machines.place(&mut world, Placement::new(MachineKind::Hopper, hopper_anchor, rot)).unwrap();

        let out = machines.ports(true).into_iter().find(|p| p.machine == drill).expect("drill output");
        let input = machines.snap_port(hopper_anchor.as_vec3() + Vec3::new(0.0, 3.0, -vox(1.45) as f32), false).expect("hopper input");
        assert_eq!(input.machine, hopper);
        let spec = BeltSpec {
            start: out.position,
            start_dir: out.direction,
            end: input.position,
            end_dir: input.direction,
            source: Some(drill),
            sink: Some(hopper),
        };
        machines.place(&mut world, Placement::belt(spec)).unwrap();

        for _ in 0..600 {
            sim.step(&mut world);
            machines.tick(&mut world);
        }
        let collected: u32 = machines.hopper_contents().values().sum();
        assert!(collected > 500, "hopper collected only {collected}");
        assert!(machines.sell_hoppers(world.materials()) > 0.0);
    }
}
