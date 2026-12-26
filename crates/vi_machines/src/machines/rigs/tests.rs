use super::*;
use vi_world::test_util::{load_config, load_materials};

fn scene(kind: MachineKind) -> (VoxelWorld, MachineSystem, Vec3, u32) {
    scene_with_rotation(kind, Quat::IDENTITY)
}

fn scene_with_rotation(kind: MachineKind, rotation: Quat) -> (VoxelWorld, MachineSystem, Vec3, u32) {
    let mut config = load_config(96);
    config.margin_voxels = 520;
    config.physics.flow_gravity_fraction = 0.0;
    config.physics.float_gravity_fraction = 0.0;
    let mut world = VoxelWorld::generate(&config, load_materials()).unwrap().0;
    let mut machines = MachineSystem::new(world.materials()).unwrap();
    let origin = world.center() + Vec3::Y * 140.0;
    let p = Placement::new(kind, origin, rotation);
    let id = machines.place(&mut world, p).unwrap();
    assert_eq!(machines.place(&mut world, p), Err(PlaceError::Overlap));
    assert!(machines
        .model_colliders()
        .any(|b| b.center == machines.bounds(&p).center));
    if kind != MachineKind::TunnelDrill {
        assert!(machines
            .rail_ports()
            .iter()
            .any(|port| port.machine == id && port.kind == PortKind::Output));
    }
    (world, machines, origin, id)
}

fn support(world: &mut VoxelWorld, origin: Vec3, z_range: std::ops::RangeInclusive<i32>) {
    let rock = world.materials().id("breccia").unwrap();
    for z in z_range {
        world.set(origin.as_ivec3() + IVec3::new(0, -1, z), rock);
    }
}

fn carried(machines: &MachineSystem, id: u32, material: MaterialId) -> u32 {
    let State::Rig(r)=&machines.machines.iter().find(|m|m.id==id).unwrap().state else {unreachable!()};
    r.items.get(&material).copied().unwrap_or(0)+r.bucket_cargo().filter(|(m,_)|**m==material).map(|(_,n)|*n).sum::<u32>()
}

#[test]
fn excavators_collect_mixed_rim_materials_without_mining_the_wheel_centre() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale();
        let pose = machines.rig_pose(id).unwrap();
        let ray_origin = origin + Vec3::Y * 15.0 + Vec3::Z * 68.0 * scale / 0.5;
        assert_eq!(machines.rig_at_ray(ray_origin, Vec3::NEG_Z, 60.0), Some(id));
        let local = |x: f32, y: f32, z: f32| (origin + Vec3::new(x, y, z) / machines.rates.voxel_m).floor().as_ivec3();
        let centre_y = 5.94 * scale;
        let radius = EXCAVATOR_WHEEL_RADIUS_M * scale;
        let rim_y = centre_y - radius + 0.3 * scale;
        let first = local(-0.2 * scale, rim_y, -pose.radius_m);
        let second = local(0.2 * scale, rim_y, -pose.radius_m);
        let centre = local(0.0, centre_y, -pose.radius_m);
        let outside = local(EXCAVATOR_CUTTER_HALF_M * scale + 0.2, rim_y, -pose.radius_m);
        let rock = world.materials().require("breccia").unwrap();
        let ice = world.materials().require("ice").unwrap();
        let rubble = world.materials().require("breccia_rubble").unwrap();
        world.set(first, rock);
        world.set(second, ice);
        world.set(centre, rock);
        world.set(outside, rock);
        let State::Rig(rig) = &mut machines.machines[0].state else { unreachable!() };
        rig.items.insert(rubble, CAPACITY);
        // A cell in a gap between physical lips waits until a scoop reaches it.
        for _ in 0..60 {
            machines.control_rig(id, RigControl::default());
            machines.tick(&mut world);
            if world.get(first)==AIR && world.get(second)==AIR {break;}
        }
        assert_eq!(world.get(first), AIR);
        assert_eq!(world.get(second), AIR);
        assert_eq!(world.get(centre), rock);
        assert_eq!(world.get(outside), rock);
        let before = machines.rig_pose(id).unwrap();
        machines.control_rig(id, RigControl { turn: 1, drive: -1, ..Default::default() });
        machines.tick(&mut world);
        let after = machines.rig_pose(id).unwrap();
        assert!(after.yaw > before.yaw && after.radius_m < before.radius_m);
        let save = machines.save_state();
        machines.restore_state(&mut world, save);
        assert_eq!(machines.rig_pose(id), Some(after));
        assert_eq!(machines.inventory_take(id, rubble, CAPACITY + 1), CAPACITY);
        assert_eq!(carried(&machines,id,rubble),1);
        assert!(!machines.cargo(world.materials()).is_empty());
    }
}

#[test]
fn excavator_core_blocks_a_lateral_sweep_and_can_retreat() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale();
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let voxel = machines.rates.voxel_m;
        let half_width = wheel_hub_half_width(scale);
        let obstacle = (origin + Vec3::new(-half_width - 2.0 * voxel, 5.94 * scale, -radius) / voxel)
            .floor().as_ivec3();
        let rock = world.materials().require("breccia").unwrap();
        world.set(obstacle, rock);

        for _ in 0..20 {
            assert!(machines.control_rig(id, RigControl { turn: 1, ..Default::default() }));
            machines.tick(&mut world);
        }
        let stopped = machines.rig_pose(id).unwrap().yaw;
        assert!(stopped > 0.0 && stopped < 19.0 * EXCAVATOR_TURN_STEP, "{kind:?}: {stopped}");
        assert_eq!(world.get(obstacle), rock);

        // The rejected movement must not freeze the teeth at the safe pose.
        let wheel = EXCAVATOR_WHEEL_RADIUS_M * scale;
        let rim = (origin + Quat::from_rotation_y(stopped) * Vec3::new(0.0,
            5.94 * scale - wheel + 0.3 * scale, -radius) / voxel).floor().as_ivec3();
        let loose = world.materials().require("regolith").unwrap();
        assert!(world.set(rim, loose));
        for _ in 0..30 {
            assert!(machines.control_rig(id, RigControl { turn: 1, ..Default::default() }));
            machines.tick(&mut world);
            assert_eq!(machines.rig_pose(id).unwrap().yaw, stopped);
            if world.get(rim)==AIR {break;}
        }
        assert_eq!(world.get(rim), AIR, "{kind:?}: blocked wheel must still cut with its teeth");
        assert_eq!(carried(&machines,id,loose),1);

        assert!(machines.control_rig(id, RigControl { turn: -1, ..Default::default() }));
        machines.tick(&mut world);
        assert!(machines.rig_pose(id).unwrap().yaw < stopped);
        assert_eq!(world.get(obstacle), rock);
    }
}

#[test]
fn excavators_ignore_owned_model_space_and_machine_voxels() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale();
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let voxel = machines.rates.voxel_m;
        let half_width = wheel_hub_half_width(scale);
        let local = |v: Vec3| (origin + v / voxel).floor().as_ivec3();
        let owner = id + 100;
        let reserved = local(Vec3::new(-half_width - 2.0 * voxel, 5.94 * scale, -radius));
        let hull_cell = reserved + IVec3::Z;
        let rim_cell = local(Vec3::new(-half_width - 2.0 * voxel,
            (5.94 - EXCAVATOR_WHEEL_RADIUS_M + 0.3) * scale, -radius));
        let hull = world.materials().require("machine_hull").unwrap();
        assert_eq!(world.get(reserved), AIR);
        assert!(world.set(hull_cell, hull));
        assert!(world.set(rim_cell, hull));
        let occupied = Arc::make_mut(&mut machines.occupied);
        for cell in [reserved, hull_cell, rim_cell] { occupied.insert(cell, owner); }
        for _ in 0..20 {
            assert!(machines.control_rig(id, RigControl { turn: 1, ..Default::default() }));
            machines.tick(&mut world);
        }
        assert!((machines.rig_pose(id).unwrap().yaw - 20.0 * EXCAVATOR_TURN_STEP).abs() < 1e-5,
            "{kind:?} must sweep through other buildings");
        for cell in [reserved, hull_cell, rim_cell] { assert_eq!(machines.occupied.get(&cell), Some(&owner)); }
        assert_eq!(world.get(reserved), AIR);
        assert_eq!(world.get(hull_cell), hull);
        assert_eq!(world.get(rim_cell), hull);
        assert_eq!(machines.inventory_take(id, hull, 1), 0);
    }
}

#[test]
fn wheel_core_and_scoop_use_the_authored_axial_profile() {
    assert_eq!(slab_layers(0.1,0.5),8);
    assert_eq!(slab_layers(0.1,0.25),4);
    for scale in [0.25,0.5] {
        let at=|x,y|Vec3::new(x*scale,y*scale,0.0);
        assert!(wheel_core_contains(at(1.40,5.0),scale));
        assert!(!wheel_core_contains(at(1.6,5.0),scale));
        assert!(wheel_core_contains(at(2.0,4.2),scale));
        assert!(!wheel_core_contains(at(2.13,4.2),scale));
        assert!(!wheel_core_contains(at(0.0,5.3),scale));
        assert!(wheel_cut_contains(at(0.2,6.6),scale));
        assert!(!wheel_cut_contains(at(1.0,6.0),scale));
        assert!(!wheel_cut_contains(at(0.0,6.8),scale));
    }
}

#[test]
fn auto_excavator_lowers_to_core_contact_before_cutting_a_scoop_depth() {
    for kind in [MachineKind::Excavator,MachineKind::MiniExcavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let radius=machines.rig_pose(id).unwrap().radius_m;
        let y=wheel_center_height(scale)-wheel_core_radius(scale)-0.35;
        let x=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
        let top=(origin+Vec3::new(0.0,y,-radius)/voxel).floor().as_ivec3();
        let layer=(x.to_local(top.as_vec3()+Vec3::splat(0.5)).y/voxel).floor() as i32;
        let lower=top-IVec3::Y*(slab_layers(voxel,scale)-1);
        let outside=lower-IVec3::Y;
        let sand=world.materials().require("regolith").unwrap();
        for c in [top,lower,outside] { assert!(world.set(c,sand)); }
        let State::Rig(r)=&mut machines.machines[0].state else {unreachable!()};
        r.excavation.plan_geometry=EXCAVATION_PLAN_GEOMETRY; r.excavation.layer=Some(layer); r.excavation.target=Some(top);
        let intended=layer_depth(layer,voxel,scale);
        assert!(intended>0.15);
        let mut cut=false;
        let mut deepest=0.0_f32;
        for _ in 0..180 {
            machines.tick(&mut world);
            deepest=deepest.max(machines.rig_pose(id).unwrap().depth_m);
            assert_eq!(world.get(outside),sand,"must not excavate the next slab while the current one is active");
            if world.get(top)==AIR && world.get(lower)==AIR {
                assert!(deepest>=intended-voxel-1e-4,"{kind:?}: pass never reached core-contact depth, {deepest} vs {intended}");
                cut=true; break;
            }
        }
        assert!(cut,"{kind:?}: failed to cut the full scoop-depth slab");
        assert_eq!(world.get(outside),sand,"must not descend into next slab yet");
    }
}

#[test]
fn excavator_lowers_to_local_surface_inside_a_partly_cleared_slab() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale();
        let voxel = machines.rates.voxel_m;
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let x = Xform::new(&Placement::new(kind, origin, Quat::IDENTITY), voxel);
        let y = wheel_center_height(scale) - wheel_core_radius(scale) - 0.6;
        let cell = (origin + Vec3::new(0.0, y, -radius) / voxel).floor().as_ivec3();
        let local_layer = (x.to_local(cell.as_vec3() + Vec3::splat(0.5)).y / voxel).floor() as i32;
        // The global slab was selected from a higher patch elsewhere and is
        // now only partially cleared. The local surface is still in that band.
        let slab_top = local_layer + slab_layers(voxel, scale) - 2;
        let lower_band_cell = cell - IVec3::Y * (slab_layers(voxel, scale)+1);
        let sand = world.materials().require("regolith").unwrap();
        assert!(world.set(cell, sand));
        assert!(world.set(lower_band_cell, sand));
        let State::Rig(r) = &mut machines.machines[0].state else { unreachable!() };
        r.excavation.plan_geometry = EXCAVATION_PLAN_GEOMETRY;
        r.excavation.layer = Some(slab_top);
        r.excavation.target = Some(cell);
        let intended = layer_depth(local_layer, voxel, scale);
        let mut deepest=0.0_f32;
        for _ in 0..60 {
            machines.tick(&mut world);
            deepest=deepest.max(machines.rig_pose(id).unwrap().depth_m);
            assert_eq!(world.get(lower_band_cell), sand, "must preserve the next slab");
            if world.get(cell)==AIR && deepest>=intended-1e-4 {break;}
        }
        assert!(deepest>=intended-1e-4,"{kind:?}: failed to finish local lowering after removing surface: {deepest} vs {intended}");
        assert_eq!(world.get(cell), AIR, "{kind:?}: head never excavated the local surface");
        assert_eq!(carried(&machines, id, sand), 1);
    }
}

#[test]
fn excavator_finds_and_follows_two_surface_heights_in_one_slab() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale(); let voxel = machines.rates.voxel_m;
        let radius = machines.rig_pose(id).unwrap().radius_m - 0.2;
        let x = Xform::new(&Placement::new(kind, origin, Quat::IDENTITY), voxel);
        let y = wheel_center_height(scale)-wheel_core_radius(scale)-0.6;
        let low = (origin + Vec3::new(0.0,y,-radius)/voxel).floor().as_ivec3();
        let high = (origin + Quat::from_rotation_y(0.25)*Vec3::new(0.0,y+(slab_layers(voxel,scale)-2) as f32 * voxel,-radius)/voxel).floor().as_ivec3();
        let sand = world.materials().require("regolith").unwrap();
        for cell in [high,low] { assert!(world.set(cell,sand)); }
        let local_layer = (x.to_local(low.as_vec3()+Vec3::splat(0.5)).y/voxel).floor() as i32;
        let intended = layer_depth(local_layer,voxel,scale);
        let mut deepest=0.0_f32;
        for _ in 0..2400 {
            machines.tick(&mut world);
            deepest=deepest.max(machines.rig_pose(id).unwrap().depth_m);
            if world.get(low)==AIR {
                assert_eq!(world.get(high),AIR,"{kind:?}: lower surface removed before reaching higher patch");
                if deepest>=intended-1e-4 {break;}
            }
        }
        assert!(deepest>=intended-1e-4,"{kind:?}: didn't finish low patch depth");
        assert_eq!(world.get(low),AIR,"{kind:?}: planner failed to reach low patch");
        assert_eq!(carried(&machines,id,sand),2);
    }
}

#[test]
fn excavator_cuts_a_dense_patch_to_full_scoop_depth() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale(); let voxel = machines.rates.voxel_m;
        let radius = machines.rig_pose(id).unwrap().radius_m - 0.4;
        let x = Xform::new(&Placement::new(kind, origin, Quat::IDENTITY), voxel);
        let y = wheel_center_height(scale)-wheel_core_radius(scale)-0.6;
        let top = (origin+Vec3::new(0.0,y,-radius)/voxel).floor().as_ivec3();
        let sand=world.materials().require("regolith").unwrap();
        let width=if kind==MachineKind::Excavator {3} else {1};
        let levels=slab_layers(voxel,scale);
        let mut cells=Vec::new();
        for dx in -width..=width { for dz in -2..=2 { for dy in 0..levels {
            let cell=top+IVec3::new(dx,-dy,dz);
            assert!(world.set(cell,sand)); cells.push(cell);
        } } }
        let local_layer = (x.to_local(top.as_vec3()+Vec3::splat(0.5)).y/voxel).floor() as i32;
        let intended = layer_depth(local_layer,voxel,scale);
        let mut deepest=0.0_f32;
        for _ in 0..2400 {
            machines.tick(&mut world);
            deepest=deepest.max(machines.rig_pose(id).unwrap().depth_m);
            if cells.iter().all(|&cell|world.get(cell)==AIR) && deepest>=intended-voxel-1e-4 {break;}
        }
        assert!(deepest>=intended-voxel-1e-4,"{kind:?}: didn't cut to intended depth {intended}, actual {deepest}");
        let remaining=cells.iter().filter(|&&c|world.get(c)!=AIR).count();
        assert_eq!(remaining,0,"{kind:?}: dense patch retained {remaining}/{} cells",cells.len());
        assert_eq!(carried(&machines,id,sand),cells.len() as u32);
    }
}

#[test]
fn excavator_lowers_independently_when_the_combined_sweep_is_blocked() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale(); let voxel = machines.rates.voxel_m;
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let placement = Placement::new(kind, origin, Quat::IDENTITY);
        let x = Xform::new(&placement, voxel);
        let target = (origin + Quat::from_rotation_y(0.25) * Vec3::new(0.0,
            wheel_center_height(scale)-wheel_core_radius(scale)-0.6, -radius) / voxel).floor().as_ivec3();
        let local = x.to_local(target.as_vec3()+Vec3::splat(0.5));
        let target_radius = Vec2::new(local.x, local.z).length().clamp(INNER*scale, OUTER*scale);
        let next_radius = target_radius.clamp(radius-0.05, radius+0.05);
        let next_x = Xform { rotation: Quat::from_rotation_y(EXCAVATOR_TURN_STEP), ..x };
        let old_centre = Vec3::new(0.0,wheel_center_height(scale),-radius);
        let hcentre = Vec3::new(0.0,wheel_center_height(scale),-next_radius);
        let next_centre = hcentre-Vec3::Y*0.05;
        let extents = Vec3::new(wheel_hub_half_width(scale),wheel_core_radius(scale),wheel_core_radius(scale));
        let obstacle = iter_obb_cells(&next_x.obb(next_centre-extents,next_centre+extents)).find(|&c| {
            let p = c.as_vec3()+Vec3::splat(0.5);
            let old = x.to_local(p)-old_centre;
            let horizontal = next_x.to_local(p)-hcentre;
            let combined = next_x.to_local(p)-next_centre;
            wheel_core_contains(combined,scale) && wheel_core_contains(horizontal,scale)
                && !wheel_core_contains(old,scale) && !wheel_core_contains(old+Vec3::Y*0.05,scale)
        }).expect("lateral blocker outside the independent descending cylinder");
        let layer = (local.y/voxel).floor() as i32;
        let rock = world.materials().require("breccia").unwrap();
        let sand = world.materials().require("regolith").unwrap();
        assert!(world.set(obstacle,rock)); assert!(world.set(target,sand));
        let State::Rig(r) = &mut machines.machines[0].state else { unreachable!() };
        r.excavation.plan_geometry = EXCAVATION_PLAN_GEOMETRY;
        r.excavation.layer=Some(layer); r.excavation.target=Some(target);
        machines.tick(&mut world);
        let pose = machines.rig_pose(id).unwrap();
        assert!((pose.depth_m-0.05).abs()<1e-5, "{kind:?}: lateral obstacle blocked safe descent: {pose:?}");
        assert_eq!(pose.yaw,0.0);
        assert_eq!(world.get(obstacle),rock);
        assert_eq!(world.get(target),sand);
    }
}

#[test]
fn excavators_automatically_lift_to_clear_a_new_rock_step() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let scale = kind.excavator_scale();
        let voxel = machines.rates.voxel_m;
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let inner_radius = (EXCAVATOR_WHEEL_RADIUS_M-EXCAVATOR_BUCKET_DEPTH_M)*scale;
        let depth = layer_depth(-1,voxel,scale);
        let half_width = wheel_core_half_width(scale);
        let local = |v: Vec3| (origin + v/voxel).floor().as_ivec3();
        let rock = world.materials().require("breccia").unwrap();
        let target = local(Quat::from_rotation_y(0.2)*Vec3::new(0.0,-0.5*voxel,-radius));
        assert!(world.set(target,rock));
        let State::Rig(rig)=&mut machines.machines[0].state else {unreachable!()};
        rig.depth_m=depth;
        rig.excavation.plan_geometry=EXCAVATION_PLAN_GEOMETRY;
        rig.excavation.layer=Some(-1);
        rig.excavation.target=Some(target);
        // A step appeared after the current level was selected. Raise to
        // clear the core, without harvesting any other height band.
        let obstacle=local(Vec3::new(-half_width-2.0*voxel,5.94*scale-depth-inner_radius+0.2,-radius));
        for dx in -2..=0 {for dy in -2..=0 {for dz in -1..=1 {
            assert!(world.set(obstacle+IVec3::new(dx,dy,dz),rock));
        }}}
        let mut highest=depth;
        let mut restored_while_lifting = false;
        for _ in 0..160 {
            let before=machines.rig_pose(id).unwrap();
            machines.tick(&mut world);
            let after=machines.rig_pose(id).unwrap();
            highest=highest.min(after.depth_m);
            if !restored_while_lifting && after.depth_m < before.depth_m-1e-4 {
                let State::Rig(r) = &machines.machines[0].state else { unreachable!() };
                assert!(r.excavation.clearing_step);
                let saved = machines.save_state();
                machines.restore_state(&mut world,saved);
                let State::Rig(r) = &machines.machines[0].state else { unreachable!() };
                assert!(r.excavation.clearing_step,"lift recovery must survive save/load");
                restored_while_lifting = true;
            }
            assert!((after.depth_m-before.depth_m).abs()<=0.05+1e-5);
            assert!((after.radius_m-before.radius_m).abs()<=0.05+1e-5);
            if world.get(target)==AIR {break;}
        }
        assert!(restored_while_lifting);
        assert!(highest<depth-0.04,"{kind:?}: no lift, start={depth} highest={highest}");
        assert_eq!(world.get(target),AIR,"{kind:?}: never resumed excavation");
    }
}

#[test]
fn excavators_complete_all_high_points_before_cutting_a_lower_band() {
    for (kind,rotation) in [(MachineKind::Excavator,Quat::IDENTITY),(MachineKind::MiniExcavator,Quat::IDENTITY),
        (MachineKind::MiniExcavator,Quat::from_rotation_z(0.42)*Quat::from_rotation_x(0.17))] {
        let (mut world,mut machines,origin,id)=scene_with_rotation(kind,rotation);
        let scale=kind.excavator_scale();
        let voxel=machines.rates.voxel_m;
        let outer=OUTER*scale;
        let inner=INNER*scale;
        let point=|angle:f32,radius:f32,y:f32| (origin+rotation*Quat::from_rotation_y(angle)*Vec3::new(0.0,y,-radius)/voxel).floor().as_ivec3();
        let top=[point(0.0,outer-0.2,(slab_layers(voxel,scale) as f32 + 3.5)*voxel),point(0.15,inner+0.2,(slab_layers(voxel,scale) as f32 + 3.5)*voxel)];
        let bottom=[point(0.0,outer-0.2,0.5*voxel),point(0.15,inner+0.2,0.5*voxel)];
        let compressed=world.materials().require("compressed_regolith").unwrap();
        let loose=world.materials().require("regolith").unwrap();
        for cell in top.into_iter().chain(bottom) {assert!(world.set(cell,compressed));}
        let mut completed=false;
        for _ in 0..2400 {
            machines.tick(&mut world);
            if bottom.iter().any(|&cell|world.get(cell)==AIR) {
                assert!(top.iter().all(|&cell|world.get(cell)==AIR),"{kind:?}: dug a lower band before finishing the highest one");
            }
            if bottom.iter().all(|&cell|world.get(cell)==AIR) {completed=true; break;}
        }
        assert!(completed,"{kind:?}: failed to excavate all height bands: {:?}",machines.rig_pose(id));
        assert_eq!(carried(&machines,id,loose),12);
    }
}

#[test]
fn excavator_scan_progress_is_independent_of_region_residency() {
    let kind=MachineKind::MiniExcavator;
    let (mut a,ma,origin,id)=scene(kind);
    let (mut b,mb,_,_)=scene(kind);
    let voxel=ma.rates.voxel_m;
    let scale=kind.excavator_scale();
    let radius=ma.rig_pose(id).unwrap().radius_m;
    let top=(origin+Vec3::new(0.0,0.35,-radius)/voxel).floor().as_ivec3();
    let rock=a.materials().require("breccia").unwrap();
    assert!(a.set(top,rock)); assert!(b.set(top,rock));
    // Materialize an independent region only on peer B, a normal streaming
    // transition which cannot change when a scanning tick yields a target.
    let other=(origin+Vec3::new(0.0,-1.0,radius)/voxel).floor().as_ivec3();
    let index=b.chunk_index(VoxelWorld::chunk_of(other)).unwrap();
    b.materialize(index);
    let x=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
    let mut sa=Excavation::default(); let mut sb=Excavation::default();
    for _ in 0..2000 {
        let ta=sa.locate(&a,&ma.occupied,x,voxel,scale);
        let tb=sb.locate(&b,&mb.occupied,x,voxel,scale);
        assert_eq!((ta,sa.cursor,sa.highest,sa.layer),(tb,sb.cursor,sb.highest,sb.layer));
        if ta.is_some(){return;}
    }
    panic!("bounded scan never found the top");
}

#[test]
fn excavator_bucket_has_a_gradual_volume_scaled_fill_rate() {
    for kind in [MachineKind::Excavator,MachineKind::MiniExcavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let radius=machines.rig_pose(id).unwrap().radius_m;
        let outer=wheel_radius(scale);
        let width=EXCAVATOR_CUTTER_HALF_M*scale;
        let centre=Vec3::new(0.0,5.94*scale,-radius);
        let x=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
        let half=Vec3::new(width,outer,outer);
        let loose=world.materials().require("regolith").unwrap();
        let capacity=bucket_capacity(scale,voxel);
        let rate=(u64::from(capacity)*BUCKETS).div_ceil(WHEEL_TICKS) as u32;
        let mut placed=0;
        for c in iter_obb_cells(&x.obb(centre-half,centre+half)) {
            let q=x.to_local(c.as_vec3()+Vec3::splat(0.5))-centre;
            if wheel_cut_contains(q,scale) && world.set(c,loose) {
                placed+=1; if placed>=rate*3 {break;}
            }
        }
        assert!(placed>rate);
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        assert_eq!(carried(&machines,id,loose),rate);
        assert!(machines.rig_pose(id).unwrap().bucket_fill<0.1);
        assert_eq!(machines.inventory_take(id,loose,rate),0);
    }
}

#[test]
fn excavator_holds_phase_until_swept_contact_is_removed() {
    for kind in [MachineKind::Excavator,MachineKind::MiniExcavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let pose=machines.rig_pose(id).unwrap();
        let centre=Vec3::new(0.0,wheel_center_height(scale),-pose.radius_m);
        let x=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
        let extent=Vec3::new(EXCAVATOR_CUTTER_HALF_M*scale,wheel_radius(scale),wheel_radius(scale));
        let sand=world.materials().require("regolith").unwrap();
        let rate=(u64::from(bucket_capacity(scale,voxel))*BUCKETS).div_ceil(WHEEL_TICKS) as usize;
        let cells:Vec<_>=iter_obb_cells(&x.obb(centre-extent,centre+extent)).filter(|&cell| {
            tooth_sweep_contains(x.to_local(cell.as_vec3()+Vec3::splat(0.5))-centre,scale,0.0,0.0)
        }).take(rate*2).collect();
        assert!(cells.len()>rate);
        for &cell in &cells {assert!(world.set(cell,sand));}
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let stopped=machines.rig_pose(id).unwrap();
        assert_eq!((stopped.clock,stopped.wheel_subtick),(pose.clock,pose.wheel_subtick),"{kind:?}: phase advanced through solid contacts");
        assert!(cells.iter().any(|&cell|world.get(cell)!=AIR));
        for _ in 0..15 {
            machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
            if cells.iter().all(|&cell|world.get(cell)==AIR) {break;}
        }
        assert!(cells.iter().all(|&cell|world.get(cell)==AIR));
        assert!(machines.rig_pose(id).unwrap().clock>pose.clock);
        assert_eq!(carried(&machines,id,sand),cells.len() as u32);
    }
}

#[test]
fn excavator_mixed_hardness_contact_slows_or_blocks_the_same_tick() {
    for kind in [MachineKind::Excavator,MachineKind::MiniExcavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let pose=machines.rig_pose(id).unwrap();
        let centre=Vec3::new(0.0,wheel_center_height(scale),-pose.radius_m);
        let x=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
        let extent=Vec3::new(EXCAVATOR_CUTTER_HALF_M*scale,wheel_radius(scale),wheel_radius(scale));
        let cells:Vec<_>=iter_obb_cells(&x.obb(centre-extent,centre+extent)).filter(|&cell| {
            tooth_sweep_contains(x.to_local(cell.as_vec3()+Vec3::splat(0.5))-centre,scale,0.0,0.0)
        }).take(3).collect();
        let sand=world.materials().require("regolith").unwrap();
        let rock=world.materials().require("anorthosite").unwrap();
        let hard=world.materials().require("peridotite").unwrap();
        assert!(world.set(cells[0],sand)); assert!(world.set(cells[1],rock));
        let expected=resisted_wheel_rate(world.materials().get(rock).hardness);
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let slow=machines.rig_pose(id).unwrap();
        assert_eq!(slow.clock,0); assert_eq!(slow.wheel_subtick,u16::try_from(expected).unwrap());
        assert_eq!(world.get(cells[0]),AIR); assert_eq!(world.get(cells[1]),AIR);
        let spin=slow.wheel_phase()*std::f32::consts::TAU;
        let cell=iter_obb_cells(&x.obb(centre-extent,centre+extent)).find(|&cell| {
            tooth_sweep_contains(x.to_local(cell.as_vec3()+Vec3::splat(0.5))-centre,scale,spin,0.0)
        }).unwrap();
        assert!(world.set(cell,hard));
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let blocked=machines.rig_pose(id).unwrap();
        assert_eq!((blocked.clock,blocked.wheel_subtick),(slow.clock,slow.wheel_subtick));
        assert_eq!(world.get(cell),hard);
    }
}

#[test]
fn excavator_rejects_arm_step_into_undug_tooth_contact() {
    for kind in [MachineKind::Excavator,MachineKind::MiniExcavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let pose=machines.rig_pose(id).unwrap();
        let centre=Vec3::new(0.0,wheel_center_height(scale),-pose.radius_m);
        let old=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
        let mut next=old; next.rotation*=Quat::from_rotation_y(EXCAVATOR_TURN_STEP);
        let extent=Vec3::new(EXCAVATOR_CUTTER_HALF_M*scale,wheel_radius(scale),wheel_radius(scale));
        let blocker=iter_obb_cells(&next.obb(centre-extent,centre+extent)).find(|&cell| {
            let p=cell.as_vec3()+Vec3::splat(0.5);
            let a=old.to_local(p)-centre; let b=next.to_local(p)-centre;
            !wheel_cut_contains(a,scale) && !wheel_core_contains(b,scale) && tooth_sweep_contains(b,scale,0.0,0.0)
        }).expect("fixture has a newly contacted tooth cell outside the core");
        let hard=world.materials().require("peridotite").unwrap();
        assert!(world.set(blocker,hard));
        machines.control_rig(id,RigControl {turn:1,..Default::default()}); machines.tick(&mut world);
        assert_eq!(machines.rig_pose(id).unwrap().yaw,pose.yaw,"{kind:?}: arm moved into uncut tooth contact");
        assert_eq!(world.get(blocker),hard);
    }
}

#[test]
fn full_scoop_lifts_to_unload_and_resumes_contact_without_losing_mass() {
    for kind in [MachineKind::Excavator,MachineKind::MiniExcavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let pose=machines.rig_pose(id).unwrap();
        let centre=Vec3::new(0.0,wheel_center_height(scale),-pose.radius_m);
        let x=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
        let extent=Vec3::new(EXCAVATOR_CUTTER_HALF_M*scale,wheel_radius(scale),wheel_radius(scale));
        let cell=iter_obb_cells(&x.obb(centre-extent,centre+extent)).filter(|&cell| {
            let p=x.to_local(cell.as_vec3()+Vec3::splat(0.5))-centre;
            p.y < -wheel_radius(scale)*0.9 && tooth_sweep_contains(p,scale,0.0,0.0)
        }).min_by_key(|c|c.y).expect("bottom tooth contact");
        let sand=world.materials().require("regolith").unwrap();
        let capacity=bucket_capacity(scale,voxel);
        assert!(world.set(cell,sand));
        let State::Rig(r)=&mut machines.machines[0].state else {unreachable!()};
        r.excavation.bucket.insert(sand,capacity);
        r.excavation.plan_geometry=EXCAVATION_PLAN_GEOMETRY;
        r.excavation.layer=Some((x.to_local(cell.as_vec3()+Vec3::splat(0.5)).y/voxel).floor() as i32);
        r.excavation.target=Some(cell);
        let mut raised=false;
        for _ in 0..400 {
            machines.tick(&mut world);
            raised |= machines.rig_pose(id).unwrap().depth_m < pose.depth_m-1e-4;
            if world.get(cell)==AIR {break;}
        }
        assert!(raised,"{kind:?}: full scoop must withdraw before resuming");
        assert_eq!(world.get(cell),AIR,"{kind:?}: jammed indefinitely when scoop became full");
        assert_eq!(carried(&machines,id,sand),capacity+1);
    }
}

#[test]
fn full_scoop_spins_without_cutting_even_against_hard_terrain_after_restore() {
    for kind in [MachineKind::MiniExcavator,MachineKind::Excavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let pose=machines.rig_pose(id).unwrap();
        let cells=continuous_scoop_cells(kind,origin,pose.radius_m,voxel);
        let sand=world.materials().require("regolith").unwrap();
        let hard=world.materials().require("peridotite").unwrap();
        assert!(world.set(cells[0],sand)); assert!(world.set(cells[1],hard));
        let capacity=bucket_capacity(scale,voxel);
        let State::Rig(r)=&mut machines.machines[0].state else {unreachable!()};
        r.excavation.bucket.insert(sand,capacity);
        let mut crossed=false;
        for step in 0..20 {
            // Manual mode has no automatic retreat; the old full scoop jammed.
            machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
            let current=machines.rig_pose(id).unwrap();
            assert_eq!(current.clock,step+1,"{kind:?}: a loaded scoop must rotate without cutting");
            assert_eq!(current.wheel_subtick,0);
            assert_eq!(world.get(cells[0]),sand);
            assert_eq!(world.get(cells[1]),hard);
            assert_eq!(carried(&machines,id,sand),capacity);
            assert_eq!(current.yaw,pose.yaw);
            assert_eq!(current.depth_m,pose.depth_m);
            if step==2 {
                let saved=machines.save_state(); machines.restore_state(&mut world,saved);
                assert_eq!(machines.rig_pose(id),Some(current));
            }
            if current.bucket_fill==0.0 {crossed=true;break;}
        }
        assert!(crossed,"{kind:?}: full scoop never reached the following sector");
        // A new empty scoop resumes normal cutting. The unmineable contact
        // still stops its phase (the full-scoop exception no longer applies).
        let before=machines.rig_pose(id).unwrap();
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        assert_eq!(world.get(cells[0]),AIR);
        assert_eq!(world.get(cells[1]),hard);
        let after=machines.rig_pose(id).unwrap();
        assert_eq!((after.clock,after.wheel_subtick),(before.clock,before.wheel_subtick));
        assert_eq!(carried(&machines,id,sand),capacity+1);
    }
}

#[test]
fn nearly_full_scoop_with_indivisible_rock_and_scoop_filled_mid_tick_keep_rotating() {
    for kind in [MachineKind::MiniExcavator,MachineKind::Excavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
        let pose=machines.rig_pose(id).unwrap();
        let cells=continuous_scoop_cells(kind,origin,pose.radius_m,voxel);
        let sand=world.materials().require("regolith").unwrap();
        let compressed=world.materials().require("compressed_regolith").unwrap();
        assert!(world.set(cells[0],compressed));
        assert_eq!(Rig::harvest_output(world.materials(),compressed,false,true),Some((sand,3)));
        let capacity=bucket_capacity(scale,voxel);
        let State::Rig(r)=&mut machines.machines[0].state else {unreachable!()};
        r.excavation.bucket.insert(sand,capacity-1);
        let rate=resisted_wheel_rate(world.materials().get(compressed).hardness);
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let first=machines.rig_pose(id).unwrap();
        assert_eq!((first.clock,first.wheel_subtick),(0,rate as u16));
        assert_eq!(world.get(cells[0]),compressed);
        assert_eq!(carried(&machines,id,sand),capacity-1);
        // One loose unit fits exactly. Filling the last slot must not freeze
        // the phase even though the larger intact contact is still present.
        assert!(world.set(cells[1],sand));
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let second=machines.rig_pose(id).unwrap();
        assert_eq!(second.bucket_fill,1.0);
        assert_eq!(second.clock*WHEEL_SUBTICKS as u64+u64::from(second.wheel_subtick),u64::from(rate)*2);
        assert_eq!(world.get(cells[0]),compressed);
        assert_eq!(world.get(cells[1]),AIR);
        assert_eq!(carried(&machines,id,sand),capacity);
        // A full-at-start scoop has no cutting resistance.
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let third=machines.rig_pose(id).unwrap();
        assert_eq!(third.clock,second.clock+1);
        assert_eq!(third.wheel_subtick,second.wheel_subtick);
        assert_eq!(world.get(cells[0]),compressed);
        assert_eq!(carried(&machines,id,sand),capacity);
    }
}

#[test]
fn all_retained_loaded_scoops_keep_spinning_until_chute_room_returns() {
    let kind=MachineKind::MiniExcavator;
    let (mut world,mut machines,origin,id)=scene(kind);
    let scale=kind.excavator_scale(); let voxel=machines.rates.voxel_m;
    let radius=machines.rig_pose(id).unwrap().radius_m;
    let cell=continuous_scoop_cells(kind,origin,radius,voxel)[0];
    let sand=world.materials().require("regolith").unwrap();
    assert!(world.set(cell,sand));
    let capacity=bucket_capacity(scale,voxel);
    let State::Rig(r)=&mut machines.machines[0].state else {unreachable!()};
    r.items.insert(sand,u32::MAX);
    r.excavation.physical_buckets=true;
    for slot in 0..BUCKETS as u8 {
        r.excavation.loads.push_back(BucketLoad {release_sector:0,items:BTreeMap::from([(sand,capacity)]),slot:Some(slot),visual_material:Some(sand)});
    }
    let total=|machines:&MachineSystem| {
        let State::Rig(r)=&machines.machines[0].state else {unreachable!()};
        u64::from(r.items.get(&sand).copied().unwrap_or(0))+r.bucket_cargo().filter(|(m,_)|**m==sand).map(|(_,n)|u64::from(*n)).sum::<u64>()
    };
    let initial=total(&machines)+1;
    for step in 0..WHEEL_TICKS {
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        assert_eq!(machines.rig_pose(id).unwrap().clock,step+1);
        assert_eq!(world.get(cell),sand);
        assert_eq!(total(&machines)+1,initial);
    }
    let saved=machines.save_state(); machines.restore_state(&mut world,saved);
    let removed=machines.inventory_take(id,sand,capacity*BUCKETS as u32+1);
    assert_eq!(removed,capacity*BUCKETS as u32+1);
    let mut resumed=false;
    for _ in 0..WHEEL_TICKS*3 {
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let solid=world.get(cell)!=AIR;
        assert_eq!(total(&machines)+u64::from(removed)+u64::from(solid),initial);
        if !solid {resumed=true;}
        let State::Rig(r)=&machines.machines[0].state else {unreachable!()};
        if resumed && r.excavation.loads.is_empty() && r.excavation.bucket.is_empty() {break;}
    }
    assert!(resumed,"available physical scoop did not resume cutting");
    let State::Rig(r)=&machines.machines[0].state else {unreachable!()};
    assert!(r.excavation.loads.is_empty() && r.excavation.bucket.is_empty());
    assert_eq!(r.items[&sand],u32::MAX);
}

#[test]
fn excavator_render_pose_interpolates_accepted_step_and_wraps_yaw() {
    let (mut world,mut machines,_,id)=scene(MachineKind::Excavator);
    let State::Rig(r)=&mut machines.machines[0].state else {unreachable!()};
    r.yaw=std::f32::consts::TAU-EXCAVATOR_TURN_STEP*0.5;
    let before=machines.rig_pose(id).unwrap();
    machines.control_rig(id,RigControl {turn:1,drive:-1,vertical:1,..Default::default()});
    machines.tick(&mut world);
    let current=machines.rig_pose(id).unwrap();
    let rendered=|a|machines.model_placements(a).find_map(|p|p.rig.filter(|r|r.id==id)).unwrap();
    let half=rendered(0.5);
    assert!(half.yaw.abs()<1e-5 || (half.yaw-std::f32::consts::TAU).abs()<1e-5);
    assert!((half.radius_m-(before.radius_m+current.radius_m)*0.5).abs()<1e-5);
    assert!((half.depth_m-(before.depth_m+current.depth_m)*0.5).abs()<1e-5);
    assert_eq!(half.clock,0); assert_eq!(half.wheel_subtick,WHEEL_SUBTICKS as u16/2);
    assert_eq!(rendered(1.0),current);
    let saved=machines.save_state(); machines.restore_state(&mut world,saved);
    let after=machines.model_placements(0.0).find_map(|p|p.rig.filter(|r|r.id==id)).unwrap();
    assert_eq!(after,current,"presentation interpolation must start at restored state");
}

#[test]
fn excavator_rotation_really_slows_with_every_mineable_rock_hardness() {
    for kind in [MachineKind::MiniExcavator,MachineKind::Excavator] {
        let scale=kind.excavator_scale();
        let mut previous=i128::MAX;
        for hardness in [0.5_f32,1.0,2.0,3.5,5.0] {
            if hardness>hardness_limit(scale) { continue; }
            let mut r=Rig::new(kind);
            for _ in 0..WHEEL_TICKS { r.advance_wheel(hardness,true,scale); }
            let phase=r.wheel_subticks();
            let expected=(WHEEL_TICKS as f64*WHEEL_SUBTICKS as f64*0.5/f64::from(hardness)).round() as i128;
            assert!((phase-expected).abs() <= WHEEL_TICKS as i128, "{kind:?}, {hardness}: {phase} vs {expected}");
            assert!(phase>0 && phase<previous);
            previous=phase;
        }
    }
}

// Root of the physical scoop wall is continuous around the wheel. Use it
// for tests which require the *same* cell to be in contact on consecutive
// ticks; a tip cell can legitimately lie in the gap between scoops.
fn continuous_scoop_cells(kind:MachineKind, origin:Vec3, radius:f32, voxel:f32) -> Vec<IVec3> {
    let scale=kind.excavator_scale(); let centre=Vec3::new(0.0,wheel_center_height(scale),-radius);
    let x=Xform::new(&Placement::new(kind,origin,Quat::IDENTITY),voxel);
    let extent=Vec3::new(EXCAVATOR_CUTTER_HALF_M*scale,wheel_radius(scale),wheel_radius(scale));
    iter_obb_cells(&x.obb(centre-extent,centre+extent)).filter(|&cell| {
        let local=x.to_local(cell.as_vec3()+Vec3::splat(0.5))-centre;
        wheel_cut_contains(local,scale) && Vec2::new(local.y,local.z).length() < 5.25*scale
    }).take(4).collect()
}

#[test]
fn excavator_bucket_fills_then_unloads_and_rock_slows_the_wheel() {
    for kind in [MachineKind::Excavator,MachineKind::MiniExcavator] {
        let (mut world,mut machines,origin,id)=scene(kind);
        let voxel=machines.rates.voxel_m;
        let radius=machines.rig_pose(id).unwrap().radius_m;
        let root_cells=continuous_scoop_cells(kind,origin,radius,voxel);
        assert_eq!(root_cells.len(),4);
        let loose=world.materials().require("regolith").unwrap();
        let rock=world.materials().require("anorthosite").unwrap();
        let hard=world.materials().require("peridotite").unwrap();
        let basalt=world.materials().require("basalt").unwrap();
        let ilmenite=world.materials().require("ilmenite").unwrap();
        let sand=root_cells[0];
        assert!(world.set(sand,loose));
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        assert_eq!(carried(&machines,id,loose),1);
        assert_eq!(machines.inventory_take(id,loose,1),0,"bucket cargo must not teleport to the output");
        let after_sand=machines.rig_pose(id).unwrap();
        assert_eq!(after_sand.clock,1);
        assert!(after_sand.bucket_fill>0.0);
        let cells=[sand,root_cells[1],root_cells[2],root_cells[3]];
        for (c,m) in cells.into_iter().zip([rock,hard,basalt,ilmenite]) {assert!(world.set(c,m));}
        machines.control_rig(id,RigControl::default()); machines.tick(&mut world);
        let after_rock=machines.rig_pose(id).unwrap();
        assert_eq!(after_rock.clock,after_sand.clock,"rock must rotate slower than sand");
        assert!(after_rock.wheel_subtick<=WHEEL_SUBTICKS as u16/4);
        assert_eq!(world.get(cells[1]),hard);
        if kind==MachineKind::MiniExcavator {
            assert_eq!(world.get(cells[2]),basalt);
            assert_eq!(world.get(cells[3]),ilmenite);
        }
        // Clear the unmineable obstacles externally; the cutter must then
        // finish the reachable rock and resume, without losing its sand cargo.
        world.set(cells[1],AIR);
        if kind==MachineKind::MiniExcavator {world.set(cells[2],AIR); world.set(cells[3],AIR);}
        for _ in 0..180 {machines.control_rig(id,RigControl::default()); machines.tick(&mut world); if world.get(cells[0])==AIR {break;}}
        assert_eq!(world.get(cells[0]),AIR);
        let after_rock=machines.rig_pose(id).unwrap();
        let saved=machines.save_state(); machines.restore_state(&mut world,saved);
        assert_eq!(machines.rig_pose(id),Some(after_rock));
        assert!(!machines.cargo(world.materials()).is_empty());
        for _ in 0..180 {machines.control_rig(id,RigControl::default()); machines.tick(&mut world);}
        assert_eq!(machines.inventory_take(id,loose,1),1);
    }
}

#[test]
fn excavator_scoop_texture_follows_last_successful_source_not_dominant_product() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let voxel = machines.rates.voxel_m;
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let cell = continuous_scoop_cells(kind,origin,radius,voxel)[0];
        let sand = world.materials().require("regolith").unwrap();
        let rock = world.materials().require("breccia").unwrap();
        let rubble = world.materials().require("breccia_rubble").unwrap();
        let hard = world.materials().require("peridotite").unwrap();
        let tick = |world: &mut VoxelWorld, machines: &mut MachineSystem| {
            assert!(machines.control_rig(id, RigControl::default())); machines.tick(world);
        };
        for _ in 0..3 {
            assert!(world.set(cell, sand)); tick(&mut world, &mut machines);
        }
        assert_eq!(carried(&machines, id, sand), 3);
        assert_eq!(machines.rig_pose(id).unwrap().bucket_visuals[0].material, sand);
        assert!(world.set(cell, rock)); tick(&mut world, &mut machines);
        let rock_load = machines.rig_pose(id).unwrap().bucket_visuals[0];
        assert_eq!(rock_load.material, rock, "last successful source, not its fracture product or the majority sand");
        assert_eq!(carried(&machines, id, rubble), 1);
        assert_eq!(carried(&machines, id, rock), 0);
        // A harder rejected material must not change the visual tag.
        assert!(world.set(cell, hard)); tick(&mut world, &mut machines);
        assert_eq!(world.get(cell), hard);
        assert_eq!(machines.rig_pose(id).unwrap().bucket_visuals[0], rock_load);
        assert!(world.set(cell, AIR));
        let saved = machines.save_state(); machines.restore_state(&mut world, saved);
        assert_eq!(machines.rig_pose(id).unwrap().bucket_visuals[0], rock_load);
        // Let that scoop leave the bottom. A newly cut sand voxel belongs to
        // the next scoop and must not recolor the rock-textured previous one.
        for _ in 0..24 {
            let pose = machines.rig_pose(id).unwrap();
            if pose.wheel_phase() * EXCAVATOR_BUCKET_COUNT as f32 >= 1.0 { break; }
            tick(&mut world, &mut machines);
        }
        assert!(world.set(cell, sand)); tick(&mut world, &mut machines);
        let two = machines.rig_pose(id).unwrap();
        assert_eq!(two.bucket_visuals[0], rock_load);
        assert_eq!(two.bucket_visuals[1].material, sand);
        assert_eq!(machines.inventory_take(id, rubble, 1), 0, "not discharged yet");
        let saved = machines.save_state(); machines.restore_state(&mut world, saved);
        assert_eq!(machines.rig_pose(id).unwrap().bucket_visuals, two.bucket_visuals);
        for _ in 0..200 { tick(&mut world, &mut machines); }
        let done = machines.rig_pose(id).unwrap();
        assert!(done.bucket_visuals.iter().all(|b| b.fill == 0.0));
        assert_eq!(machines.inventory_take(id, rubble, 1), 1);
        assert_eq!(machines.inventory_take(id, sand, 4), 4);
    }
}

fn advance_wheel_to(rig: &mut Rig, scale: f32, wheel_subticks: i128) {
    while rig.wheel_subticks() < wheel_subticks { rig.advance_wheel(0.5, true, scale); }
}

fn before_chute(rig: &mut Rig, scale: f32, target: i128) {
    while rig.wheel_subticks() + (WHEEL_SUBTICKS as i128) < target { rig.advance_wheel(0.5, true, scale); }
}

fn set_wheel_subticks(rig: &mut Rig, subticks: i128) {
    rig.clock = (subticks / WHEEL_SUBTICKS as i128) as u64;
    rig.excavation.wheel_subtick = (subticks % WHEEL_SUBTICKS as i128) as u16;
}

#[test]
fn excavator_visual_slots_preserve_actual_loads_through_the_chute() {
    let mut rig = Rig::new(MachineKind::Excavator);
    let scale = MachineKind::Excavator.excavator_scale();
    let capacity = bucket_capacity(scale, vi_core::units::WORLD_VOXEL_SIZE_M) as f32;
    let sector = REVOLUTION_SUBTICKS / BUCKETS as i128;
    let chute = i128::from(chute_subtick(rig.radius_m, rig.depth_m, scale));
    rig.excavation.bucket.insert(1, 3);
    rig.excavation.bucket.insert(2, 5);
    let before = rig.bucket_visuals(scale);
    assert_eq!(before[0].material, 2);
    assert!((before[0].fill - 8.0 / capacity).abs() < 1e-6);
    assert_eq!(before.iter().filter(|b| b.fill > 0.0).count(), 1);
    advance_wheel_to(&mut rig, scale, sector);
    assert_eq!(rig.bucket_visuals(scale), before, "leaving the loading sector must not move cargo into a different scoop");
    assert_eq!(rig.excavation.loads[0].slot, Some(0));
    rig.excavation.bucket.insert(3, 5);
    let two = rig.bucket_visuals(scale);
    assert_eq!(two[1].material, 3);
    assert_eq!(two.iter().filter(|b| b.fill > 0.0).count(), 2);
    before_chute(&mut rig, scale, chute);
    assert!(rig.items.is_empty());
    assert_eq!(rig.bucket_visuals(scale), two);
    advance_wheel_to(&mut rig, scale, chute);
    assert_eq!(rig.items.get(&1), Some(&3));
    assert_eq!(rig.items.get(&2), Some(&5));
    assert_eq!(rig.bucket_visuals(scale)[0].fill, 0.0);
    assert_eq!(rig.bucket_visuals(scale)[1], two[1]);
    advance_wheel_to(&mut rig, scale, chute + sector);
    assert_eq!(rig.items.get(&3), Some(&5));
    assert!(rig.bucket_visuals(scale).iter().all(|b| b.fill == 0.0));
}

#[test]
fn excavator_full_output_retains_scoop_until_next_chute_pass() {
    let mut rig = Rig::new(MachineKind::MiniExcavator);
    let scale = MachineKind::MiniExcavator.excavator_scale();
    let chute = i128::from(chute_subtick(rig.radius_m, rig.depth_m, scale));
    rig.items.insert(1, u32::MAX);
    rig.excavation.bucket.insert(1, 3);
    advance_wheel_to(&mut rig, scale, chute);
    assert_eq!(rig.items[&1], u32::MAX);
    let vis = rig.bucket_visuals(scale)[0];
    assert!(vis.fill > 0.0);
    assert_eq!(rig.excavation.loads[0].slot, Some(0));
    rig.items.insert(1, 0);
    advance_wheel_to(&mut rig, scale, REVOLUTION_SUBTICKS);
    assert!(!rig.active_bucket_available(), "a retained load must prevent reloading the same scoop");
    assert_eq!(rig.items[&1], 0, "cargo cannot disappear away from the release chute");
    assert_eq!(rig.bucket_visuals(scale)[0], vis);
    before_chute(&mut rig, scale, chute + REVOLUTION_SUBTICKS);
    assert_eq!(rig.items[&1], 0);
    advance_wheel_to(&mut rig, scale, chute + REVOLUTION_SUBTICKS);
    assert_eq!(rig.items[&1], 3);
    assert_eq!(rig.bucket_visuals(scale)[0].fill, 0.0);
}

#[test]
fn excavator_legacy_loads_recover_slots_without_losing_material() {
    for (physical, old_release) in [(false, 5), (true, 10)] {
        let mut rig = Rig::new(MachineKind::Excavator);
        rig.excavation.physical_buckets = physical;
        let load = ron::from_str::<BucketLoad>(&format!("(release_sector:{old_release},items:{{1:11}})")).unwrap();
        assert_eq!(load.slot, None);
        rig.excavation.loads.push_back(load);
        let scale = MachineKind::Excavator.excavator_scale();
        let prior = rig.bucket_visuals(scale);
        assert!(prior[0].material == 1 && prior[0].fill > 0.0);
        rig.advance_wheel(0.5, true, scale);
        assert!(rig.excavation.physical_buckets);
        assert_eq!(rig.excavation.loads[0].slot, Some(0));
        assert_eq!(rig.bucket_visuals(scale), prior);
        // The new explicit slot and preceding chute phase survive a save.
        let encoded = ron::to_string(&rig).unwrap();
        rig = ron::from_str(&encoded).unwrap();
        assert_eq!(rig.bucket_visuals(scale), prior);
        assert_eq!(rig.excavation.loads[0].slot, Some(0));
        let chute = i128::from(chute_subtick(rig.radius_m, rig.depth_m, scale));
        assert_eq!(rig.excavation.previous_chute_subtick, Some(chute as u32));
        advance_wheel_to(&mut rig, scale, chute);
        assert_eq!(rig.items[&1], 11);
        assert!(rig.excavation.loads.is_empty());
    }
}

#[test]
fn excavator_chute_tracks_arm_and_crosses_held_scoops_in_both_directions() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let scale = kind.excavator_scale();
        let raised_reach = OUTER * scale;
        let raised_depth = -EXCAVATOR_RAISE_M * scale;
        let lowered_reach = INNER * scale;
        let lowered_depth = EXCAVATOR_DEPTH_M * scale;
        let raised = chute_subtick(raised_reach, raised_depth, scale);
        let lowered = chute_subtick(lowered_reach, lowered_depth, scale);
        assert!(raised > lowered + (REVOLUTION_SUBTICKS / 16) as u32, "chute must follow substantial articulation rather than a fixed sector");
        for (old_reach, old_depth, new_reach, new_depth, old_chute, new_chute) in [
            (raised_reach, raised_depth, lowered_reach, lowered_depth, raised, lowered),
            (lowered_reach, lowered_depth, raised_reach, raised_depth, lowered, raised),
        ] {
            let mut rig = Rig::new(kind);
            rig.radius_m = old_reach;
            rig.depth_m = old_depth;
            rig.excavation.physical_buckets = true;
            rig.excavation.previous_chute_subtick = Some(old_chute);
            let subticks = i128::from((raised + lowered) / 2);
            set_wheel_subticks(&mut rig, subticks);
            rig.excavation.loads.push_back(BucketLoad { release_sector: 10, items: BTreeMap::from([(1, 7)]), slot: Some(0), visual_material: None });
            assert_eq!(rig.bucket_visuals(scale)[0].material, 1);
            rig.radius_m = new_reach;
            rig.depth_m = new_depth;
            rig.advance_wheel(5.0, true, scale);
            assert_eq!(rig.items.get(&1), Some(&7), "motion crossing must unload now, not a revolution later");
            assert_eq!(rig.excavation.previous_chute_subtick, Some(new_chute));
            assert!(rig.excavation.loads.is_empty());
            assert_eq!(rig.bucket_visuals(scale)[0].fill, 0.0);
        }
        // A regular fixed arm path unloads at the different actual phase for
        // each extreme pose, not at a fixed scheduled sector.
        for (radius, depth, chute) in [(raised_reach, raised_depth, raised), (lowered_reach, lowered_depth, lowered)] {
            let mut rig = Rig::new(kind);
            rig.radius_m = radius; rig.depth_m = depth;
            rig.excavation.bucket.insert(1, 4);
            before_chute(&mut rig, scale, chute as i128);
            assert!(rig.items.is_empty());
            advance_wheel_to(&mut rig, scale, chute as i128);
            assert_eq!(rig.items.get(&1), Some(&4));
        }
    }
    let rev = REVOLUTION_SUBTICKS;
    let slot_phase = 15 * rev / BUCKETS as i128;
    assert!(crossed_chute(slot_phase - 1, slot_phase + 1, 15));
    assert!(crossed_chute(slot_phase + 1, slot_phase - 1, 15));
    assert!(crossed_chute(slot_phase + rev - 1, slot_phase + rev + 1, 15));
    assert!(crossed_chute(-1, 0, 0));
    assert!(crossed_chute(1, 0, 0));
    assert!(!crossed_chute(0, 1, 0));
    assert!(!crossed_chute(0, -1, 0));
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

        // Releasing manual control must scan safely without exceeding the actuator rates.
        for _ in 0..vi_core::determinism::TICKS_PER_SECOND {
            let before = machines.rig_pose(id).unwrap();
            machines.tick(&mut world);
            let after = machines.rig_pose(id).unwrap();
            assert!((after.yaw - before.yaw).abs() <= EXCAVATOR_TURN_STEP + 1e-6);
            assert!((after.radius_m - before.radius_m).abs() <= 0.05 + 1e-5);
            assert!((after.depth_m - before.depth_m).abs() <= 0.05 + 1e-5);
        }
        let before = machines.rig_pose(id).unwrap().yaw;
        for _ in 0..vi_core::determinism::TICKS_PER_SECOND {
            machines.tick(&mut world);
        }
        let after = machines.rig_pose(id).unwrap().yaw;
        assert_eq!(after,before,"the automatic rig should not sweep an empty reachable volume");
    }
}

#[test]
fn both_excavators_collect_at_the_raised_head_without_a_dig_command() {
    for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
        let (mut world, mut machines, origin, id) = scene(kind);
        let loose = world.materials().require("regolith").unwrap();
        let radius = machines.rig_pose(id).unwrap().radius_m;
        let scale = kind.excavator_scale();
        let y = (5.94 - EXCAVATOR_WHEEL_RADIUS_M + 0.3) * scale + 0.15;
        let cell = (origin + Vec3::new(0.0, y, -radius) / machines.rates.voxel_m).floor().as_ivec3();
        world.set(cell, loose);
        for _ in 0..10 {
            assert!(machines.control_rig(id, RigControl { vertical: 1, ..Default::default() }));
            machines.tick(&mut world);
        }
        assert_eq!(world.get(cell), AIR);
        assert_eq!(carried(&machines,id,loose),1);
        for _ in 0..140 {machines.control_rig(id,RigControl::default()); machines.tick(&mut world);}
        assert_eq!(machines.inventory_take(id, loose, 1), 1);
    }
}

#[test]
fn tunnel_drill_moves_ownership_only_when_face_is_clear() {
    let (mut world, mut m, origin, id) = scene(MachineKind::TunnelDrill);
    let half = (MachineKind::TunnelDrill.size_m(0.0).z * 0.5 / m.rates.voxel_m).round() as i32;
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
fn tunnel_drill_cuts_and_retreats_on_its_inclined_axis_without_support() {
    let kind = MachineKind::TunnelDrill;
    let rotation = Quat::from_rotation_y(0.6) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_4);
    let (mut world, mut m, origin, id) = scene_with_rotation(kind, rotation);
    let start = Placement::new(kind, origin, rotation);
    let forward = rotation * Vec3::NEG_Z;
    assert!(forward.y < 0.0);
    let next = Placement { origin: origin + forward, ..start };
    let voxel = m.rates.voxel_m;
    let rock = world.materials().id("breccia").unwrap();
    let entering = difference(next, start, voxel);
    let leaving = difference(start, next, voxel);
    assert!(!entering.is_empty() && !leaving.is_empty());
    for &cell in &entering {
        assert!(world.set(cell, rock));
    }

    m.control_rig(id, RigControl { turn: 1, vertical: 1, ..Default::default() });
    m.tick(&mut world);
    assert_eq!(m.rig_pose(id).unwrap().origin, origin);
    assert_eq!(m.rig_pose(id).unwrap().rotation, rotation);

    let advance = RigControl { turn: -1, drive: 1, dig: true, vertical: 1 };
    for _ in 0..MOVE_INTERVAL * 4 {
        m.control_rig(id, advance);
        m.tick(&mut world);
        if m.rig_pose(id).unwrap().origin != origin {
            break;
        }
    }
    let pose = m.rig_pose(id).unwrap();
    assert_eq!(pose.origin, next.origin);
    assert_eq!(pose.rotation, rotation);
    assert!(entering.iter().all(|&cell| world.get(cell) == AIR));
    assert!(entering.iter().all(|&cell| m.target_machine(cell).is_some_and(|(owner, _)| owner == id)));

    let saved = m.save_state();
    m.restore_state(&mut world, saved);
    let rear = leaving[0];
    assert!(world.set(rear, rock));
    let retreat = RigControl { turn: 1, drive: -1, dig: true, vertical: -1 };
    for _ in 0..MOVE_INTERVAL {
        m.control_rig(id, retreat);
        m.tick(&mut world);
    }
    assert_eq!(m.rig_pose(id).unwrap().origin, next.origin);
    assert_eq!(world.get(rear), rock);
    assert!(world.set(rear, AIR));
    m.control_rig(id, retreat);
    m.tick(&mut world);
    let pose = m.rig_pose(id).unwrap();
    assert_eq!(pose.origin, origin);
    assert_eq!(pose.rotation, rotation);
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
fn remote_collector_picks_up_loose_material_and_unloads_into_carts() {
    use crate::rail::{RailBuild, RailEndpoint, RailLane};
    use crate::rail_geometry::RailMode;

    let (mut world, mut m, origin, id) = scene(MachineKind::Collector);
    let focus = world.center() - Vec3::Y * 480.0;
    assert!(focus.distance(origin) > 500.0);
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
        m.tick_budgeted(&mut world, focus, crate::MachineBudget { max_machines: 1024 });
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
                // Collector and recessed container sockets now have different
                // authored heights; let Auto fit a continuous graded route.
                mode: RailMode::Auto,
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
        m.tick_budgeted(&mut world, focus, crate::MachineBudget { max_machines: 1024 });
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


#[test]
fn wheel_brick_broad_phase_matches_exact_old_contact_order_across_residency() {
    let (mut world, _, origin, _) = scene(MachineKind::Excavator);
    let sand = world.materials().require("regolith").unwrap();
    let rock = world.materials().require("breccia").unwrap();
    let hull = world.materials().require("machine_hull").unwrap();
    let middle = origin.floor().as_ivec3();
    // Scattered terrain and machine hulls across several exact bricks; a
    // broad sparse section remains procedural air. Also query near the
    // natural surface to exercise unknown generator cells.
    for z in -20..=20 {
        for x in -20..=20 {
            let y = (x*x + z*z) % 7 - 3;
            if (x + 2*z) % 3 == 0 { world.set(middle + IVec3::new(x,y,z),sand); }
            if (x + 2*z) % 5 == 0 { world.set(middle + IVec3::new(x,y+1,z),rock); }
            if (x + 2*z) % 11 == 0 { world.set(middle + IVec3::new(x,y+2,z),hull); }
        }
    }
    let assert_contacts = |world: &VoxelWorld| {
        for (center, scale) in [(origin,1.0),(origin,0.2),(world.center()+Vec3::Y*95.0,0.2)] {
            for angle in [0.0, 0.21, 0.73, 1.57] {
                let rotation = Quat::from_rotation_x(angle * 0.74) * Quat::from_rotation_y(angle);
                let half = Vec3::new(0.73,6.7,6.7) * (scale/0.1);
                let obb = Obb { center, half_extents: half, rotation };
                let shape = |cell: IVec3| wheel_cut_contains(rotation.inverse() * (cell.as_vec3()+Vec3::splat(0.5)-center)*0.1,scale);
                let old: Vec<_> = iter_obb_cells(&obb).filter_map(|cell| {
                    if !shape(cell) { return None; }
                    let mat=world.get(cell);
                    (mat!=AIR && !world.materials().is_machine(mat)).then_some((cell,mat))
                }).collect();
                let mut new = Vec::new();
                visit_wheel_terrain(world,&obb,|cell|shape(cell).then_some(()),|cell,mat,()| {new.push((cell,mat));false});
                new.sort_unstable_by_key(|&(cell,_)|contact_key(cell));
                assert_eq!(new,old,"centre {center:?}, scale {scale}, angle {angle}");
                assert_eq!(visit_wheel_terrain(world,&obb,|cell|shape(cell).then_some(()),|_,_,()| true), !old.is_empty());
            }
        }
    };
    assert_contacts(&world);
    let edits=world.export_edits();
    world.import_edits(edits);
    assert_contacts(&world);
}

#[test]
fn wheel_brick_scan_skips_sparse_shape_checks_and_reports_cost() {
    let (mut world, _, origin, _) = scene(MachineKind::Excavator);
    let sand=world.materials().require("regolith").unwrap();
    let rock=world.materials().require("breccia").unwrap();
    let center=origin+Vec3::Y*160.0;
    let rotation=Quat::from_rotation_x(0.4)*Quat::from_rotation_y(0.8);
    let obb=Obb {center, half_extents:Vec3::new(7.3,67.0,67.0),rotation};
    // Real full-size rim geometry, a few mixed edited bricks surrounded by air.
    let c=(center+rotation*Vec3::Y*58.0).floor().as_ivec3();
    for x in -8..8 { for y in -8..8 { for z in -8..8 {
        if (x+y+z)%3!=0 { world.set(c+IVec3::new(x,y,z),if x%2==0{sand}else{rock}); }
    } } }
    let benchmark=|world: &VoxelWorld,label:&str| {
        let local=|cell:IVec3| rotation.inverse() * (cell.as_vec3()+Vec3::splat(0.5)-center)*0.1;
        let old_count=std::cell::Cell::new(0usize);
        let new_count=std::cell::Cell::new(0usize);
        let start=std::time::Instant::now();
        let old:Vec<_>=iter_obb_cells(&obb).filter_map(|cell| {
            old_count.set(old_count.get()+1);
            let p=local(cell);
            if !wheel_cut_contains(p,1.0) {return None;}
            let mat=world.get(cell);
            (mat!=AIR && !world.materials().is_machine(mat) && tooth_sweep_contains(p,1.0,0.3,0.03)).then_some((cell,mat))
        }).collect();
        let old_ms=start.elapsed().as_secs_f64()*1000.0;
        let start=std::time::Instant::now();
        let mut new=Vec::new();
        visit_wheel_terrain(world,&obb,|cell| {
            new_count.set(new_count.get()+1);
            let p=local(cell);
            wheel_cut_contains(p,1.0).then_some(p)
        },|cell,mat,p| {if tooth_sweep_contains(p,1.0,0.3,0.03) {new.push((cell,mat));} false});
        new.sort_unstable_by_key(|&(cell,_)|contact_key(cell));
        let new_ms=start.elapsed().as_secs_f64()*1000.0;
        assert_eq!(new,old);
        assert!(!new.is_empty());
        assert!(new_count.get()*10<old_count.get(),"old {}, new {}",old_count.get(),new_count.get());
        eprintln!("{label} wheel exact rim scan: {} contacts; shape checks {} -> {}, {:.2} -> {:.2} ms (single isolated pass, not gameplay TPS)",new.len(),old_count.get(),new_count.get(),old_ms,new_ms);
    };
    benchmark(&world,"resident mixed");
    let edits=world.export_edits();
    world.import_edits(edits);
    benchmark(&world,"cold mixed");
}

#[test]
fn player_dismantles_loaded_excavator_and_salvages_every_scoop_once() {
    for kind in [MachineKind::MiniExcavator,MachineKind::Excavator] {
        let (mut world,mut machines,_,id)=scene(kind);
        let loose=world.materials().require("regolith").unwrap();
        let dense=world.materials().require("breccia").unwrap();
        let filled=bucket_capacity(kind.excavator_scale(),machines.rates.voxel_m);
        let State::Rig(rig)=&mut machines.machines[0].state else {unreachable!()};
        rig.items.insert(loose,25);
        rig.excavation.bucket.insert(loose,filled);
        rig.excavation.loads.push_back(BucketLoad {release_sector:20,items:BTreeMap::from([(loose,7),(dense,3)]),slot:Some(2),visual_material:Some(dense)});
        machines.machines[0].paid_cost=100.0;
        let before_credits=machines.credits;
        let before_grains=world.grain_count();
        let mut backpack=BTreeMap::from([(loose,u32::MAX)]);
        assert!(!machines.remove_by_id_with_salvage(&mut world,id,&mut backpack));
        assert_eq!(backpack[&loose],u32::MAX);
        assert_eq!(machines.credits,before_credits);
        assert_eq!(carried(&machines,id,loose),filled+32);
        backpack.insert(loose,1);
        assert!(machines.remove_by_id_with_salvage(&mut world,id,&mut backpack));
        assert_eq!(backpack[&loose],filled+33);
        assert_eq!(backpack[&dense],3);
        assert_eq!(machines.credits,before_credits+100.0);
        assert!(machines.rig_pose(id).is_none());
        assert!(machines.cargo(world.materials()).is_empty());
        assert_eq!(world.grain_count(),before_grains);
        assert!(!machines.remove_by_id_with_salvage(&mut world,id,&mut backpack));
        assert_eq!(backpack[&loose],filled+33);
    }
}

#[test]
fn player_salvage_does_not_remove_other_loaded_storage() {
    let (mut world,mut machines,_,id)=scene(MachineKind::Collector);
    let loose=world.materials().require("regolith").unwrap();
    let State::Rig(rig)=&mut machines.machines[0].state else { unreachable!() };
    rig.items.insert(loose,5);
    let mut backpack=BTreeMap::new();
    assert!(!machines.remove_by_id_with_salvage(&mut world,id,&mut backpack));
    assert!(backpack.is_empty());
    assert_eq!(carried(&machines,id,loose),5);
}
