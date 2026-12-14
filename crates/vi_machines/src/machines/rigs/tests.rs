use super::*;
use vi_world::test_util::{load_config, load_materials};

fn scene(kind: MachineKind) -> (VoxelWorld, MachineSystem, Vec3, u32) {
    let mut config = load_config(96);
    config.margin_voxels = 520;
    config.physics.flow_gravity_fraction = 0.0;
    config.physics.float_gravity_fraction = 0.0;
    let mut world = VoxelWorld::generate(&config, load_materials()).unwrap().0;
    let mut machines = MachineSystem::new(world.materials()).unwrap();
    let origin = world.center() + Vec3::Y * 140.0;
    let p = Placement::new(kind, origin, Quat::IDENTITY);
    let id = machines.place(&mut world, p).unwrap();
    assert_eq!(machines.place(&mut world, p), Err(PlaceError::Overlap));
    assert!(machines
        .model_colliders()
        .any(|b| b.center == machines.bounds(&p).center));
    assert!(machines
        .rail_ports()
        .iter()
        .any(|port| port.machine == id && port.kind == PortKind::Output));
    (world, machines, origin, id)
}

fn support(world: &mut VoxelWorld, origin: Vec3, z_range: std::ops::RangeInclusive<i32>) {
    let rock = world.materials().id("breccia").unwrap();
    for z in z_range {
        world.set(origin.as_ivec3() + IVec3::new(0, -1, z), rock);
    }
}

#[test]
fn excavator_digs_under_manual_control_and_preserves_cargo() {
    let (mut world, mut m, origin, id) = scene(MachineKind::Excavator);
    let outer = m.rig_pose(id).unwrap().radius_m;
    let cell = origin.as_ivec3() + IVec3::new(0, -1, -(outer / m.rates.voxel_m).round() as i32);
    let rock = world.materials().id("breccia").unwrap();
    let rubble = world.materials().id("breccia_rubble").unwrap();
    world.set(cell, rock);
    assert_eq!(
        m.rig_at_ray(origin + Vec3::Y * 15.0 + Vec3::Z * 68.0, Vec3::NEG_Z, 30.0),
        Some(id)
    );
    assert!(m.control_rig(
        id,
        RigControl {
            turn: 1,
            ..Default::default()
        }
    ));
    m.tick(&mut world);
    assert!(m.rig_pose(id).unwrap().yaw > 0.0);
    assert_eq!(world.get(cell), AIR);
    assert_eq!(m.cargo(world.materials()).len(), 1);
    let pose = m.rig_pose(id);
    m.restore_state(&mut world, m.save_state());
    assert_eq!(m.rig_pose(id), pose);
    assert_eq!(m.inventory_take(id, rubble, 2), 1);
    assert!(m.cargo(world.materials()).is_empty());
}

#[test]
fn excavator_finishes_each_layer_and_preserves_compressed_mass() {
    let (mut world, mut m, origin, id) = scene(MachineKind::Excavator);
    let outer = m.rig_pose(id).unwrap().radius_m;
    let top = origin.as_ivec3() + IVec3::new(0, -1, -(outer / m.rates.voxel_m).round() as i32);
    let bottom = top - IVec3::Y;
    let compressed = world.materials().id("compressed_regolith").unwrap();
    let loose = world.materials().id("regolith").unwrap();
    world.set(top, compressed);
    world.set(bottom, compressed);

    let State::Rig(rig) = &mut m.machines[0].state else {
        unreachable!()
    };
    rig.items.insert(loose, CAPACITY - 2);
    m.tick(&mut world);
    assert_eq!(world.get(top), compressed);
    assert_eq!(m.inventory_take(id, loose, CAPACITY), CAPACITY - 2);

    m.tick(&mut world);
    assert_eq!(world.get(top), AIR);
    assert_eq!(world.get(bottom), compressed);
    assert_eq!(m.inventory_take(id, loose, 10), 3);

    // Taking the controls changes the tool pose without advancing the automatic sweep.
    for _ in 0..15 {
        m.control_rig(
            id,
            RigControl {
                turn: 1,
                drive: -1,
                ..Default::default()
            },
        );
        m.tick(&mut world);
    }
    assert!(m.rig_pose(id).unwrap().radius_m < outer);
    for _ in 0..15 + 5 * usize::from(EXCAVATOR_SWEEP_STEPS) {
        m.tick(&mut world);
    }
    assert_eq!(world.get(bottom), AIR);
    assert_eq!(m.inventory_take(id, loose, 10), 3);
}

#[test]
fn excavator_sizes_share_the_slow_slew_and_support_vertical_control() {
    for (kind, scale) in [(MachineKind::Excavator, 0.5), (MachineKind::MiniExcavator, 0.25)] {
        let (mut world, mut machines, _, id) = scene(kind);
        let start = machines.rig_pose(id).unwrap();
        assert_eq!(start.radius_m, EXCAVATOR_OUTER_RADIUS_M * scale);
        let padding = kind.size_m(0.0) - Vec3::new(17.0, 39.0, 19.0) * scale;
        assert!(padding.min_element() >= 0.0 && padding.max_element() < machines.rates.voxel_m);

        for _ in 0..vi_core::determinism::TICKS_PER_SECOND {
            assert!(machines.control_rig(id, RigControl { turn: 1, drive: -1, vertical: 1, ..Default::default() }));
            machines.tick(&mut world);
        }
        let raised = machines.rig_pose(id).unwrap();
        assert!((raised.yaw.to_degrees() - 6.0).abs() < 1e-4);
        assert!(raised.radius_m < start.radius_m);
        assert!((raised.depth_m + 1.5).abs() < 1e-4);
        assert!(machines.control_rig(id, RigControl { vertical: -1, ..Default::default() }));
        machines.tick(&mut world);
        let lowered = machines.rig_pose(id).unwrap();
        assert!(lowered.depth_m > raised.depth_m);
        let saved = machines.save_state();
        machines.restore_state(&mut world, saved);
        assert_eq!(machines.rig_pose(id), Some(lowered));

        // Releasing control eases back to the automatic sweep without a jump in angle.
        for _ in 0..vi_core::determinism::TICKS_PER_SECOND {
            let before = machines.rig_pose(id).unwrap().yaw;
            machines.tick(&mut world);
            let after = machines.rig_pose(id).unwrap().yaw;
            assert!((after - before).abs() <= EXCAVATOR_TURN_STEP + 1e-6);
        }
        let before = machines.rig_pose(id).unwrap().yaw;
        for _ in 0..vi_core::determinism::TICKS_PER_SECOND {
            machines.tick(&mut world);
        }
        let after = machines.rig_pose(id).unwrap().yaw;
        assert!(((after - before).to_degrees() - 6.0).abs() < 1e-4);
    }
}

#[test]
fn both_excavators_collect_at_the_raised_head_without_a_dig_command() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let loose = world.materials().require("regolith").unwrap();
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let cell = (origin + Vec3::new(0.0, 0.45, -radius) / machines.rates.voxel_m).floor().as_ivec3();
        world.set(cell, loose);
        for _ in 0..10 {
            assert!(machines.control_rig(id, RigControl { vertical: 1, ..Default::default() }));
            machines.tick(&mut world);
        }
        assert_eq!(world.get(cell), AIR);
        assert_eq!(machines.inventory_take(id, loose, 1), 1);
    }
}

#[test]
fn tunnel_drill_moves_ownership_only_when_face_is_clear() {
    let (mut world, mut m, origin, id) = scene(MachineKind::TunnelDrill);
    let half = (MachineKind::TunnelDrill.size_m(0.0).z * 0.5 / m.rates.voxel_m).round() as i32;
    support(&mut world, origin, -half - 2..=half - 1);
    let rock = world.materials().id("breccia").unwrap();
    let front = origin.as_ivec3() + IVec3::new(0, 4, -half - 1);
    let rear = origin.as_ivec3() + IVec3::new(0, 4, half - 1);
    world.set(front, rock);
    let mut cmd = RigControl {
        drive: 1,
        ..Default::default()
    };
    m.control_rig(id, cmd);
    m.tick(&mut world);
    assert_eq!(m.rig_pose(id).unwrap().origin, origin);
    assert_eq!(m.target_machine(rear).unwrap().0, id);
    cmd.dig = true;
    m.control_rig(id, cmd);
    m.tick(&mut world);
    assert_eq!(m.rig_pose(id).unwrap().origin, origin - Vec3::Z);
    assert_eq!(world.get(front), AIR);
    assert_eq!(m.target_machine(front).unwrap().0, id);
    assert!(m.target_machine(rear).is_none());
    m.tick(&mut world);
    assert!(!m.rig_pose(id).unwrap().working);
}

#[test]
fn tunnel_drill_stops_at_the_edge_without_mining_ahead() {
    let (mut world, mut m, origin, id) = scene(MachineKind::TunnelDrill);
    let solid = world.materials().id("breccia").unwrap();
    let half = (MachineKind::TunnelDrill.size_m(0.0).z * 0.5 / m.rates.voxel_m).round() as i32;
    let face = origin.as_ivec3() + IVec3::new(0, 4, -half - 1);
    world.set(face, solid);
    support(&mut world, origin, -half..=half - 1);

    for _ in 0..4 {
        m.control_rig(
            id,
            RigControl {
                drive: 1,
                dig: true,
                ..Default::default()
            },
        );
        m.tick(&mut world);
    }
    assert_eq!(m.rig_pose(id).unwrap().origin, origin);
    assert!(!m.rig_pose(id).unwrap().working);
    assert_eq!(world.get(face), solid);
    assert!(m.cargo(world.materials()).is_empty());

    support(&mut world, origin, -half - 1..=-half - 1);
    m.control_rig(
        id,
        RigControl {
            drive: 1,
            dig: true,
            ..Default::default()
        },
    );
    m.tick(&mut world);
    assert_eq!(m.rig_pose(id).unwrap().origin, origin - Vec3::Z);
    assert_eq!(world.get(face), AIR);
}

#[test]
fn crusher_advances_and_lights_the_roof() {
    let (mut world, mut m, origin, id) = scene(MachineKind::Crusher);
    support(&mut world, origin, -70..=30);
    let start = origin.as_ivec3();
    let rock = world.materials().id("breccia").unwrap();
    let light = world.materials().id("light_cube_green").unwrap();
    world.set(start + IVec3::new(0, 1, -31), rock);
    for _ in 0..120 {
        m.tick(&mut world);
    }
    assert_eq!(m.rig_pose(id).unwrap().origin, origin - Vec3::Z * 40.0);
    assert_eq!(world.get(start + IVec3::new(0, 52, -67)), light);
    assert_eq!(m.cargo(world.materials()).len(), 1);
    for _ in 0..6 {
        m.tick(&mut world);
    }
    assert_eq!(m.rig_pose(id).unwrap().origin, origin - Vec3::Z * 40.0);
    assert!(!m.rig_pose(id).unwrap().working);
}

#[test]
fn collector_picks_up_loose_material_and_unloads_into_carts() {
    use crate::rail::{RailBuild, RailEndpoint, RailLane};
    use crate::rail_geometry::RailMode;

    let (mut world, mut m, origin, id) = scene(MachineKind::Collector);
    let mat = world.materials().id("regolith").unwrap();
    let receiver_origin = origin + Vec3::Z * 150.0;
    let receiver = m
        .place(
            &mut world,
            Placement::new(MachineKind::Container, receiver_origin, Quat::IDENTITY),
        )
        .unwrap();
    support(&mut world, origin, 40..=120);
    let grain = origin.as_ivec3() + IVec3::Y * 60;
    world.set(grain, mat);
    for _ in 0..40 {
        m.tick(&mut world);
    }
    assert_eq!(world.get(grain), AIR);

    let from = RailEndpoint::Port {
        machine: id,
        kind: PortKind::Output,
    };
    let to = RailEndpoint::Port {
        machine: receiver,
        kind: PortKind::Input,
    };
    let plan = m
        .rail_plan(
            &world,
            RailBuild::Section {
                from,
                to,
                mode: RailMode::Straight,
            },
        )
        .unwrap();
    m.rail_commit(&world, plan).unwrap();
    let section = m.rails().sections()[0].id;
    let plan = m
        .rail_plan(
            &world,
            RailBuild::Cart {
                section,
                distance_m: 0.0,
                lane: RailLane::Lower,
            },
        )
        .unwrap();
    m.rail_commit(&world, plan).unwrap();

    let mut travelled = false;
    let mut delivered = false;
    for _ in 0..600 {
        m.tick(&mut world);
        travelled |= m
            .rails()
            .carts()
            .iter()
            .any(|cart| cart.cargo.get(&mat) == Some(&1));
        delivered = m.inventory_take(receiver, mat, 1) == 1;
        if delivered {
            break;
        }
    }
    assert!(travelled);
    assert!(delivered);
    assert_eq!(m.inventory_take(id, mat, 1), 0);
    assert!(m.cargo(world.materials()).is_empty());
}
