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

pub use machines::{
    BeltSpec, DrillStatus, MachineKind, MachineSystem, Obb, PlaceError, Placement, Port, GENERATOR_RADIUS_M, GENERATOR_STRENGTH,
    HOVER_DRILL_EFFICIENCY,
};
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

    /// Removes the moon's whole pull (as far as the ledger's block softening allows).
    fn hollow_out(world: &mut World) {
        let mass = world.body().intact_mass_kg();
        let center = world.center();
        world.body_mut().add_mass(center, -mass);
        world.body_mut().tick(0.0);
    }

    #[test]
    fn ground_rigs_lose_their_grip_as_gravity_fades_but_hover_rigs_and_generators_do_not() {
        let mut world = small_world(96);
        let mut machines = system(&world);
        let anchor = ground_cell(&world, IVec3::ZERO);
        let full = machines.drill_efficiency(&world, MachineKind::Drill, anchor);
        assert!((full - 1.0).abs() < 0.05, "intact moon: grip {full}");

        hollow_out(&mut world);
        let weak = machines.drill_efficiency(&world, MachineKind::Drill, anchor);
        assert!(weak < 0.3, "weak gravity should cost grip, got {weak}");
        assert_eq!(machines.drill_efficiency(&world, MachineKind::FlyingDrill, anchor), HOVER_DRILL_EFFICIENCY);
        assert!(HOVER_DRILL_EFFICIENCY > weak, "hover rig should win once the moon is light");

        let pad = anchor + IVec3::new(vox(6.0), 0, 0);
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, pad, Quat::IDENTITY)).unwrap();
        let sources = machines.gravity_sources();
        assert_eq!(sources.len(), 1);
        world.body_mut().set_generators(sources);
        let restored = machines.drill_efficiency(&world, MachineKind::Drill, anchor);
        assert!(restored > 0.8, "generator should restore grip, got {restored}");
    }

    #[test]
    fn generator_pulls_along_its_down_axis_and_reports_changes() {
        let mut world = small_world(96);
        let mut machines = system(&world);
        let rev = machines.generator_revision();
        let anchor = ground_cell(&world, IVec3::ZERO);
        // Lying on its side: down points along -X.
        let rotation = Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, anchor, rotation)).unwrap();
        assert_ne!(machines.generator_revision(), rev);
        let sources = machines.gravity_sources();
        assert!(sources[0].down.x < -0.99, "down was {:?}", sources[0].down);
        assert!((sources[0].radius * voxel_m() - GENERATOR_RADIUS_M).abs() < 0.01);
        let owned = (-6..=6)
            .flat_map(|y| (-6..=6).map(move |x| anchor + IVec3::new(x, y, 0)))
            .find(|&c| machines.describe(&world, c).is_some())
            .expect("generator cells");
        let rev = machines.generator_revision();
        assert!(machines.remove_at(&mut world, owned));
        assert_ne!(machines.generator_revision(), rev);
        assert!(machines.gravity_sources().is_empty());
    }

    /// Solid voxels in the column under `anchor`.
    fn rock_below(w: &World, anchor: IVec3) -> u32 {
        let mut n = 0;
        for z in -4..=4 {
            for y in -60..=0 {
                for x in -4..=4 {
                    if w.materials().get(w.get(anchor + IVec3::new(x, y, z))).state == vi_core::MaterialState::Solid {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    /// Strips the loose regolith around the top of the column and returns the air cell resting
    /// directly on bare rock, so drills grind from the first tick.
    fn bare_rock_cell(world: &mut World) -> IVec3 {
        let top = ground_cell(world, IVec3::ZERO);
        let mut floor = top.y;
        while floor > 0 && world.materials().get(world.get(IVec3::new(top.x, floor - 1, top.z))).state != vi_core::MaterialState::Solid {
            floor -= 1;
        }
        for y in floor..=top.y {
            for z in -8..=8 {
                for x in -8..=8 {
                    let c = IVec3::new(top.x + x, y, top.z + z);
                    if world.materials().is_granular(world.get(c)) {
                        world.set(c, AIR);
                    }
                }
            }
        }
        IVec3::new(top.x, floor, top.z)
    }

    #[test]
    fn hover_rig_outdrills_a_ground_rig_once_gravity_is_weak() {
        let progress = |kind: MachineKind, hollow: bool| {
            let mut world = small_world(96);
            if hollow {
                hollow_out(&mut world);
            }
            let mut machines = system(&world);
            let anchor = bare_rock_cell(&mut world);
            machines.place(&mut world, Placement::new(kind, anchor, Quat::IDENTITY)).unwrap();
            let before = rock_below(&world, anchor);
            // Short run: the drill buffer fills (and backs up) within about 40 ticks.
            for _ in 0..25 {
                machines.tick(&mut world);
            }
            before - rock_below(&world, anchor)
        };
        let (rig_full, hover_full) = (progress(MachineKind::Drill, false), progress(MachineKind::FlyingDrill, false));
        assert!(rig_full > hover_full && hover_full > 0, "full gravity: ground rig {rig_full} should beat hover rig {hover_full}");
        let (rig_weak, hover_weak) = (progress(MachineKind::Drill, true), progress(MachineKind::FlyingDrill, true));
        assert!(hover_weak > rig_weak, "weak gravity: hover rig {hover_weak} should beat ground rig {rig_weak}");
        assert!(rig_weak < rig_full, "ground rig should slow down with gravity");
    }

    #[test]
    fn ground_rig_is_helpless_without_weight() {
        let mut world = small_world(96);
        let mut machines = system(&world);
        let anchor = bare_rock_cell(&mut world);
        machines.place(&mut world, Placement::new(MachineKind::Drill, anchor, Quat::IDENTITY)).unwrap();
        // A generator pulling against the moon cancels its gravity at the rig.
        let at = anchor.as_vec3() + Vec3::splat(0.5);
        let pull = world.gravity_at(at);
        world.body_mut().set_generators(vec![vi_moon::GravityGenerator {
            center: at,
            down: -pull.normalize(),
            radius: 200.0,
            strength: pull.length(),
        }]);
        assert!(machines.drill_efficiency(&world, MachineKind::Drill, anchor) < 0.01);
        let before = rock_below(&world, anchor);
        for _ in 0..200 {
            machines.tick(&mut world);
        }
        assert_eq!(rock_below(&world, anchor), before, "rock was ground without any weight on the bit");
        let text = machines.describe(&world, anchor).unwrap();
        assert!(text.contains("NoGrip"), "{text}");
    }

    #[test]
    fn cargo_stays_on_the_moon_until_it_is_sold() {
        let mut world = small_world(96);
        let regolith = world.materials().require("regolith").unwrap();
        let mut machines = system(&world);
        let ground = ground_cell(&world, IVec3::ZERO);
        machines.place(&mut world, Placement::new(MachineKind::Hopper, ground + IVec3::Y * vox(0.5), Quat::IDENTITY)).unwrap();
        for z in -3..=3 {
            for x in -3..=3 {
                world.set(ground + IVec3::new(x, vox(0.9), z), regolith);
            }
        }
        for _ in 0..30 {
            machines.tick(&mut world);
        }
        let held: u32 = machines.hopper_contents().values().sum();
        assert!(held > 20, "hopper took only {held}");
        let cargo = machines.cargo(world.materials());
        let kg: f64 = cargo.iter().map(|c| c.mass_kg).sum();
        let voxel = (voxel_m() as f64).powi(3);
        assert!((kg / (held as f64 * voxel * 1500.0) - 1.0).abs() < 1e-6, "cargo {kg} kg for {held} voxels");

        world.body_mut().tick(0.0);
        let without = world.body().mass_kg();
        world.body_mut().set_cargo(cargo);
        world.body_mut().tick(0.0);
        let counted = world.body().mass_kg() - without;
        assert!((counted / kg - 1.0).abs() < 1e-6, "hopper contents must still count: {counted} of {kg} kg");

        let (credits, shipped) = machines.take_hopper_cargo(world.materials());
        assert!(credits > 0.0 && shipped.len() == 1);
        assert!((shipped[0].mass_kg - kg).abs() < 1e-6);
        assert!(machines.cargo(world.materials()).is_empty());
    }

    #[test]
    fn blast_debris_lands_nearby_on_the_intact_moon_and_escapes_from_a_hollow_one() {
        let blast = |hollow: bool, ticks: u32| {
            let mut world = small_world(96);
            if hollow {
                hollow_out(&mut world);
            }
            let mut sim = vi_sim::GranularSim::new(&world);
            let mut debris = vi_world::DebrisCloud::new();
            let center = ground_cell(&world, IVec3::ZERO);
            let broken = explode(&mut world, &mut debris, center, 10.0, 6.0);
            assert!(broken > 500);
            let thrown = debris.len();
            assert!(thrown > 100, "only {thrown} grains thrown");
            for _ in 0..ticks {
                debris.step(&mut world, 1.0 / 30.0);
                // Only the flight matters in the hollow case; settling rubble there is slow and
                // keeps hundreds of chunks busy.
                if !hollow {
                    sim.step(&mut world);
                }
            }
            (thrown, debris.stats, debris.len())
        };
        let (thrown, stats, flying) = blast(false, 600);
        assert_eq!(flying, 0, "grains still flying after 20 s");
        assert_eq!(stats.escaped, 0);
        assert!(stats.landed as usize + stats.lost as usize == thrown);
        assert!(stats.lost as usize <= thrown / 20, "too many grains lost: {stats:?}");

        let (thrown, stats, _) = blast(true, 1500);
        assert!(stats.escaped as usize > thrown / 5, "only {} of {thrown} grains escaped", stats.escaped);
    }
}
