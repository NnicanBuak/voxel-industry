use glam::{IVec3, Quat, Vec3};
use vi_core::AIR;
use vi_world::test_util::{moon_world, small_world};
use vi_world::World;

use crate::*;

fn voxel_m() -> f32 {
    vi_core::units::WORLD_VOXEL_SIZE_M
}

fn system(world: &World) -> MachineSystem {
    MachineSystem::new(world.materials()).unwrap()
}

/// Opens foundations the way the game does, with a reward card.
fn unlock_foundation(machines: &mut MachineSystem) {
    let mut campaign = machines.campaign().clone();
    campaign.grant(Reward::Building(MachineKind::Platform));
    machines.set_campaign(campaign);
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

#[test]
fn building_bounds_are_whole_voxels_in_the_local_grid() {
    let world = small_world(32);
    let machines = system(&world);
    let block_voxels = vox(BLOCK_M);
    assert!((block_voxels - block_voxels.round()).abs() < 1e-5);

    for kind in MachineKind::ALL {
        let mut placement = Placement::new(kind, Vec3::ZERO, Quat::IDENTITY);
        for length in [kind.default_length_m(), 1.37, 3.21] {
            placement.length_m = length;
            let size = machines.bounds(&placement).half_extents * 2.0;
            for dimension in size.to_array() {
                assert!(
                    (dimension - dimension.round()).abs() < 1e-4,
                    "{kind:?} length {length}: bounds {size:?} are not whole voxels",
                );
            }
        }
    }
}

fn row(kind: MachineKind, origin: Vec3, rotation: Quat, step: IVec3, count: usize) -> LineSpec {
    LineSpec { kind, origin, rotation, step, count, height_m: kind.default_length_m() }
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

/// Lays one layer of loose material on top of an unrotated block at `origin`, inside its
/// footprint; returns how many voxels were placed.
fn load_belt(world: &mut World, origin: Vec3, material: vi_core::MaterialId) -> usize {
    let mut placed = 0;
    let r = (vox(BLOCK_M * 0.5) as i32 - 1).max(1);
    let y = (origin.y + vox(BELT_HEIGHT_M) + 0.5).floor() as i32;
    for z in -r..r {
        for x in -r..r {
            let c = IVec3::new(origin.x.floor() as i32 + x, y, origin.z.floor() as i32 + z);
            if world.get(c) == AIR {
                world.set(c, material);
                placed += 1;
            }
        }
    }
    placed
}

/// Rocket whose bay takes what reaches the one-block slot `slot`: it stands one block further
/// along local +z, its back bay facing the slot.
fn rocket_after(slot: Vec3, rotation: Quat) -> Placement {
    Placement::new(MachineKind::Rocket, slot + rotation * Vec3::Z * vox(ROCKET_HALF_M + BLOCK_M * 0.5), rotation)
}

/// Whether a point lies inside one of the model's actual collision boxes.
fn model_contains(machines: &MachineSystem, point: Vec3) -> bool {
    machines.model_colliders().any(|bounds| {
        let local = bounds.rotation.inverse() * (point - bounds.center);
        local.abs().cmple(bounds.half_extents).all()
    })
}

/// A cell in the intake at the +z side of an unrotated rocket at `origin`, just outside the
/// deck's marked circle.
fn bay_cell(origin: Vec3) -> IVec3 {
    (origin + Vec3::new(0.0, vox(0.5), vox(3.9))).floor().as_ivec3()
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
    let out = weak.mine(&mut world, target, 0, 1.0, Vec3::Y);
    assert_eq!(out.broken, 0);
    assert!(out.too_hard);
    let mut strong = Miner::new(100.0, 20.0);
    assert_eq!(strong.mine(&mut world, target, 0, 1.0, Vec3::Y).broken, 1);
}
#[test]
fn rotated_building_is_one_block_with_an_invisible_hull() {
    let mut world = small_world(640);
    let hull = world.materials().require("machine_hull").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let rotation = Quat::from_rotation_y(30f32.to_radians()) * Quat::from_rotation_x(15f32.to_radians());
    let placement = Placement::new(MachineKind::Container, origin, rotation);
    machines.place(&mut world, placement).unwrap();

    let r = vox(5.0) as i32;
    let c = origin.as_ivec3();
    let hull_cells = |w: &World| count_in_box(w, c - IVec3::splat(r), c + IVec3::splat(r), |m| m == hull);
    let block = vox(2.0) * vox(2.0) * vox(5.0);
    let n = hull_cells(&world) as f32;
    assert!(n > block * 0.8 && n < block * 1.05, "hull is not one block: {n} of {block}");
    assert!(world.materials().get(hull).invisible);

    let visuals = machines.visuals(0.0);
    assert!(!visuals.is_empty());
    assert!(visuals.iter().all(|v| (v.obb.rotation.dot(rotation)).abs() > 0.999), "blocks keep the building rotation");

    assert_eq!(machines.place(&mut world, placement), Err(PlaceError::Overlap));
    let body = (origin + rotation * Vec3::Y * vox(0.25)).floor().as_ivec3();
    assert!(machines.remove_at(&mut world, body));
    assert_eq!(hull_cells(&world), 0);
    assert!(machines.visuals(0.0).is_empty());
}

#[test]
fn ground_drill_uses_model_sized_hull_and_output() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let rotation = Quat::from_rotation_y(0.3);
    let p = Placement::new(MachineKind::Drill, origin, rotation);
    let bounds = machines.bounds(&p);
    assert!((bounds.half_extents * 2.0 - Vec3::new(vox(4.0), vox(2.6), vox(4.1))).length() < 0.001);
    let id = machines.place(&mut world, p).unwrap();
    let hull = world.materials().require("machine_hull").unwrap();
    let inside = origin + rotation * Vec3::new(vox(0.7), vox(2.0), vox(1.1));
    assert_eq!(world.get(inside.floor().as_ivec3()), AIR);
    assert_eq!(machines.model_colliders().count(), 1);
    let eye = bounds.center + rotation * Vec3::Z * vox(5.0);
    let hit = machines.raycast_model(eye, rotation * Vec3::NEG_Z, vox(10.0)).unwrap();
    assert_eq!(machines.target_machine(hit.cell).unwrap().0, id);
    let (output, _) = machines.output_block(id).unwrap();
    assert!(output.distance(origin + rotation * Vec3::Z * vox(2.05 + BLOCK_M * 0.5)) < 0.001);
    let state = machines.save_state();
    // Emulate the obsolete solid body in an older save.
    world.set(inside.floor().as_ivec3(), hull);
    world.set(bounds.center.floor().as_ivec3(), hull);
    machines.restore_state(&mut world, state);
    assert_eq!(world.get(inside.floor().as_ivec3()), AIR);
    assert!(!machines.drill_placements().next().unwrap().1);
    assert!(machines.output_block(id).unwrap().0.distance(output) < 0.001);
    let sand = world.materials().require("regolith").unwrap();
    world.set(inside.floor().as_ivec3(), sand);
    assert!(machines.remove_by_id(&mut world, id));
    assert_eq!(world.get(inside.floor().as_ivec3()), sand);
    assert_eq!(machines.model_colliders().count(), 0);
}

#[test]
fn working_drill_with_buffered_matter_can_be_removed() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let id = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
    // Nothing takes the output, so the casing and auger fill with matter.
    for _ in 0..600 { machines.tick(&mut world); }
    assert!(machines.remove_by_id(&mut world, id), "a drill holding matter must stay removable");
}

#[test]
fn player_construction_limits_terrain_and_preview_matches_the_build() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let placement = Placement::new(MachineKind::Elevator, origin, Quat::IDENTITY);
    let regolith = world.materials().require("regolith").unwrap();
    let base = origin.floor().as_ivec3();
    let cells: Vec<_> = (-2..=2).flat_map(|x| (-2..=2).map(move |z| base + IVec3::new(x, 1, z))).collect();
    for &cell in &cells { world.set(cell, regolith); }
    let spec = row(MachineKind::Elevator, origin, Quat::IDENTITY, IVec3::ZERO, 1);
    assert_eq!(machines.check_line_exact(&world, &spec), Err(PlaceError::TooMuchTerrain));
    let credits = machines.credits;
    assert_eq!(machines.place_paid(&mut world, placement), Err(PlaceError::TooMuchTerrain));
    assert_eq!(machines.credits, credits);
    assert_eq!(machines.count(), 0);
    assert!(cells.iter().all(|&cell| world.get(cell) == regolith));
    for &cell in &cells { world.set(cell, AIR); }
    world.set(base + IVec3::Y, regolith);
    assert_eq!(machines.check_line_exact(&world, &spec), Err(PlaceError::TooMuchTerrain), "a lone voxel inside the body must block construction");
    world.set(base + IVec3::Y, AIR);
    world.set(base, regolith);
    assert!(machines.check_line_exact(&world, &spec).is_ok());
    assert!(machines.place_paid(&mut world, placement).is_ok());
}

#[test]
fn drill_preview_and_build_reject_terrain_above_its_base() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let placement = Placement::new(MachineKind::Drill, origin, Quat::IDENTITY);
    let cell = (origin + Vec3::Y * vox(1.0)).floor().as_ivec3();
    let regolith = world.materials().require("regolith").unwrap();
    world.set(cell, regolith);
    let spec = row(MachineKind::Drill, origin, Quat::IDENTITY, IVec3::ZERO, 1);
    assert_eq!(machines.check_line_exact(&world, &spec), Err(PlaceError::TooMuchTerrain));
    assert_eq!(machines.place_paid(&mut world, placement), Err(PlaceError::TooMuchTerrain));
    assert_eq!(world.get(cell), regolith);
}

#[test]
fn demolition_box_removes_only_buildings_it_touches() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let near = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let far = near + Vec3::X * vox(6.0);
    machines.place(&mut world, Placement::new(MachineKind::Conveyor, near, Quat::IDENTITY)).unwrap();
    machines.place(&mut world, Placement::new(MachineKind::Conveyor, far, Quat::IDENTITY)).unwrap();

    let c = near.as_ivec3();
    let reach = IVec3::splat(vox(1.0) as i32);
    assert_eq!(machines.remove_in_box(&mut world, c - reach, c + reach), 1);
    assert_eq!(machines.remove_in_box(&mut world, c - reach, c + reach), 0);
    let f = far.as_ivec3();
    assert_eq!(machines.remove_in_box(&mut world, f - reach, f + reach), 1);
    assert!(machines.visuals(0.0).is_empty());
}

#[test]
fn aimed_block_identifies_the_selected_elevator_level() {
    let mut world = small_world(96);
    let mut machines = system(&world);
    let origin = world.center() + Vec3::Y * 140.0;
    let rotation = Quat::from_rotation_y(0.43) * Quat::from_rotation_z(0.2);
    let mut placement = Placement::new(MachineKind::Elevator, origin, rotation);
    placement.length_m = BLOCK_M * 5.0;
    machines.place(&mut world, placement).unwrap();
    let block = vox(BLOCK_M);
    for level in 0..5 {
        let point = origin + rotation * Vec3::new(block * 0.5, (level as f32 + 0.5) * block, 0.0);
        let cell = (point - rotation * Vec3::X).floor().as_ivec3();
        let (base, q) = machines.aimed_block(cell, point, IVec3::X).unwrap();
        assert!(base.distance(origin + rotation * Vec3::Y * (level as f32 * block)) < 1e-3);
        assert!(q.dot(rotation).abs() > 0.99999);
    }
}

#[test]
fn aiming_at_a_block_face_snaps_the_next_block_onto_it() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let rotation = Quat::from_rotation_y(20f32.to_radians());
    machines.place(&mut world, Placement::new(MachineKind::Platform, origin, rotation)).unwrap();
    let local_of = |p: Vec3| rotation.inverse() * (p - origin) * voxel_m();

    // Top face, off centre: the new block stands on top.
    let aim = origin + rotation * Vec3::new(vox(0.1), vox(BLOCK_M), vox(-0.12));
    let cell = (origin + rotation * Vec3::new(vox(0.1), vox(0.4), vox(-0.12))).floor().as_ivec3();
    let (snapped, rot) = machines.snap_to_building(cell, aim, IVec3::Y).expect("aimed at the block");
    assert!((rot.dot(rotation)).abs() > 0.9999);
    assert!(local_of(snapped).distance(Vec3::new(0.0, BLOCK_M, 0.0)) < 1e-3, "on top: {}", local_of(snapped));

    // Side face: the new block stands beside it on the same level.
    let aim = origin + rotation * Vec3::new(vox(BLOCK_M * 0.5), vox(0.2), vox(0.05));
    let cell = (origin + rotation * Vec3::new(vox(0.15), vox(0.2), vox(0.05))).floor().as_ivec3();
    let (snapped, _) = machines.snap_to_building(cell, aim, IVec3::X).expect("aimed at the block");
    assert!(local_of(snapped).distance(Vec3::new(BLOCK_M, 0.0, 0.0)) < 1e-3, "beside: {}", local_of(snapped));

    // A block in the air nearby joins the same grid.
    let free = origin + rotation * Vec3::new(vox(1.07), vox(0.8), vox(-0.46));
    let (snapped, _) = machines.snap_near(free, vox(3.0)).expect("near the block");
    let local = local_of(snapped);
    for v in [local.x, local.y, local.z] {
        let blocks = v / BLOCK_M;
        assert!((blocks - blocks.round()).abs() < 1e-3, "not on the block grid: {local}");
    }
}

#[test]
fn adjacent_grid_picking_follows_rotated_faces_and_elevator_levels() {
    let mut world = small_world(96);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let rotation = Quat::from_rotation_y(0.43) * Quat::from_rotation_z(0.2);
    let mut elevator = Placement::new(MachineKind::Elevator, origin, rotation);
    elevator.length_m = 4.0;
    machines.place(&mut world, elevator).unwrap();
    for level in [0, 3, 7] {
        for face in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
            let slot = if face == Vec3::Y {
                Vec3::Y * 8.0
            } else if face == Vec3::NEG_Y {
                Vec3::NEG_Y
            } else {
                face + Vec3::Y * level as f32
            };
            let expected = origin + rotation * slot * vox(BLOCK_M);
            let center = expected + rotation * Vec3::Y * vox(BLOCK_M * 0.5);
            let look = -(rotation * face);
            let eye = center - look * vox(3.0);
            let (placed, q) = machines.snap_along_ray(eye, look, vox(10.0)).expect("empty neighbour under the crosshair");
            assert!(placed.distance(expected) < 1e-3, "face {face}, level {level}: {placed} vs {expected}");
            assert!(q.dot(rotation).abs() > 0.9999);
            let near = center + rotation * Vec3::new(vox(0.03), vox(0.02), vox(0.01));
            let (placed, q) = machines.snap_near(near, vox(0.1)).expect("aimed next to a free slot");
            assert!(placed.distance(expected) < 1e-3);
            assert!(q.dot(rotation).abs() > 0.9999);
        }
    }
}

#[test]
fn grid_picking_respects_reach_direction_and_occupied_slots() {
    let mut world = small_world(96);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    machines.place(&mut world, Placement::new(MachineKind::Elevator, origin, Quat::IDENTITY)).unwrap();
    let next = origin + Vec3::X * vox(BLOCK_M);
    let center = next + Vec3::Y * vox(BLOCK_M * 0.5);
    let eye = center - Vec3::Z * vox(6.0);
    assert!(machines.snap_along_ray(eye, Vec3::Z, vox(10.0)).is_some());
    // A terrain hit before the neighbouring cell caps the ray's reach.
    assert!(machines.snap_along_ray(eye, Vec3::Z, vox(3.0)).is_none());
    assert!(machines.snap_along_ray(eye, Vec3::NEG_Z, vox(10.0)).is_none());
    assert!(machines.snap_along_ray(eye, Vec3::ZERO, vox(10.0)).is_none());
    assert!(machines.snap_along_ray(eye + Vec3::X * vox(1.0), Vec3::Z, vox(10.0)).is_none());
    machines.place(&mut world, Placement::new(MachineKind::Elevator, next, Quat::IDENTITY)).unwrap();
    assert!(machines.snap_near(center, vox(0.2)).is_none(), "an occupied slot must not attract the ghost to a different cell");
}

#[test]
fn rows_turn_belts_along_the_drag_and_stack_elevators() {
    let world = small_world(640);
    let machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    let belts = machines.line_placements(&row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::NEG_X, 4));
    assert_eq!(belts.len(), 4);
    for (i, p) in belts.iter().enumerate() {
        assert!((p.rotation * Vec3::Z).distance(Vec3::NEG_X) < 1e-4, "belt runs along the row");
        assert!((p.rotation * Vec3::Y).distance(Vec3::Y) < 1e-4, "belt stays upright");
        assert!((p.origin - origin).distance(Vec3::NEG_X * vox(BLOCK_M) * i as f32) < 1e-2);
    }
    let up = machines.line_placements(&row(MachineKind::Elevator, origin, Quat::IDENTITY, IVec3::Y, 6));
    assert_eq!(up.len(), 1);
    assert!((up[0].length_m - 6.0 * BLOCK_M).abs() < 1e-4);
    let down = machines.line_placements(&row(MachineKind::Elevator, origin, Quat::IDENTITY, IVec3::NEG_Y, 6));
    assert!((down[0].origin - (origin - Vec3::Y * vox(5.0 * BLOCK_M))).length() < 1e-2, "dragged down: foot at the low end");
    let bounds = machines.line_bounds(&row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 3));
    assert!((bounds.half_extents * 2.0 * voxel_m() - Vec3::new(BLOCK_M, BLOCK_M, 3.0 * BLOCK_M)).length() < 1e-3);
}

#[test]
fn conveyor_bed_has_one_voxel_of_collision_and_a_flush_visible_base() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = (ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5)).floor();
    let placement = Placement::new(MachineKind::Conveyor, origin, Quat::IDENTITY);
    machines.place(&mut world, placement).unwrap();
    let hull = world.materials().require("machine_hull").unwrap();
    let c = origin.as_ivec3();
    for z in -2..2 {
        for x in -1..1 {
            let bed = c + IVec3::new(x, 0, z);
            assert_eq!(world.get(bed), hull, "the collision raster must be invisible");
            assert_eq!(world.get(bed - IVec3::Y), AIR, "unexpected pedestal");
            assert_eq!(world.get(bed + IVec3::Y), AIR, "bed exceeds one voxel");
        }
    }
    // Belts have soft clearance: a second one may cross the first, with a warning.
    assert_eq!(machines.check(&world, &placement), Ok(()));
    assert!(machines.soft_overlap(&world, &placement));
    let bounds = machines.line_bounds(&row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 1));
    assert!((bounds.half_extents.y * 2.0 - vox(BLOCK_M)).abs() < 1e-4);
    assert_eq!(machines.describe_all(&world).len(), 1);
    assert!(machines.remove_at(&mut world, c));
    assert_eq!(world.get(c), AIR);
}

#[test]
fn conveyor_base_and_treads_stay_inside_the_building_at_every_angle() {
    for degrees in [0.0f32, 17.0, 45.0, 89.0] {
        let mut world = small_world(640);
        let mut machines = system(&world);
        let origin = ground_point(&world, IVec3::ZERO) + Vec3::new(0.17, vox(2.0), 0.31);
        let rotation = Quat::from_rotation_y(degrees.to_radians()) * Quat::from_rotation_z((degrees * 0.7).to_radians())
            * Quat::from_rotation_x((degrees * 0.4).to_radians());
        machines.place(&mut world, Placement::new(MachineKind::Conveyor, origin, rotation)).unwrap();
        let belt = world.materials().require("belt").unwrap();
        let panel = world.materials().require("machine_light").unwrap();
        let half = BLOCK_M * 0.5;
        for _ in 0..4 {
            for alpha in [0.0, 0.25, 0.9] {
                let visuals = machines.visuals(alpha);
                assert_eq!(visuals.iter().filter(|v| v.material == belt).count(), 1);
                assert!(visuals.iter().any(|v| v.material == panel), "moving treads disappeared");
                for visual in visuals {
                    assert!(visual.obb.rotation.dot(rotation).abs() > 0.9999, "world-aligned voxel escaped the base");
                    let center = rotation.inverse() * (visual.obb.center - origin) * voxel_m();
                    let extent = visual.obb.half_extents * voxel_m();
                    let (lo, hi) = (center - extent, center + extent);
                    let epsilon = 0.00002;
                    assert!(lo.x >= -half - epsilon && hi.x <= half + epsilon, "side overhang at {degrees} degrees: {lo}..{hi}");
                    assert!(lo.y >= -epsilon && hi.y <= BLOCK_M + epsilon, "part below or above the block: {lo}..{hi}");
                    assert!(lo.z >= -half - epsilon && hi.z <= half + epsilon, "end overhang: {lo}..{hi}");
                    if visual.material == belt || visual.material == panel {
                        let inner = half - voxel_m();
                        assert!(lo.x >= -inner - epsilon && hi.x <= inner + epsilon, "tread outside the walls");
                    }
                }
            }
            machines.tick(&mut world);
        }
        let center = origin.floor().as_ivec3();
        let reach = IVec3::splat(vox(BLOCK_M * 1.5).ceil() as i32);
        assert_eq!(
            count_in_box(&world, center - reach, center + reach, |m| m != AIR && !world.materials().get(m).invisible),
            0,
            "visible collision voxels protrude through the oriented base"
        );
    }
}

#[test]
fn conveyor_is_a_cage_of_eight_edges_with_orange_side_walls() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    machines.place(&mut world, Placement::new(MachineKind::Conveyor, origin, Quat::IDENTITY)).unwrap();
    let rail = world.materials().require("rail").unwrap();
    let frame = world.materials().require("machine_frame").unwrap();
    let b = vox(BLOCK_M);
    let top = origin.y + vox(BELT_HEIGHT_M + 0.01);
    let (mut edges, mut walls) = (0, 0);
    for v in machines.visuals(0.0) {
        assert_ne!(v.material, rail);
        let top_y = v.obb.center.y + v.obb.half_extents.y;
        assert!(top_y <= origin.y + b + 0.01, "part sticks out above the block: {:?}", v.obb);
        if top_y <= top {
            continue;
        }
        // Everything rising over the bed is building-coloured: cage edges (thin along two
        // axes) and the two side walls (thin across the belt only).
        assert_eq!(v.material, frame, "not orange: {:?}", v.obb);
        let size = v.obb.half_extents * 2.0 * voxel_m();
        match size.to_array().iter().filter(|&&e| e < 0.05).count() {
            2 | 3 => edges += 1,
            _ if size.x <= voxel_m() + 1e-3 => walls += 1,
            _ => panic!("unexpected part over the belt: {:?}", v.obb),
        }
    }
    assert_eq!((edges, walls), (8, 2), "four posts and four top edges, plus two closed walls");
}

#[test]
fn belt_walls_open_where_belts_join_and_on_demand() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let b = vox(BLOCK_M);
    // A belt row running +Z ends at a corner belt running +X: the corner's side facing the row opens.
    machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 2));
    let corner = origin + Vec3::Z * 2.0 * b;
    machines.place_line(&mut world, &row(MachineKind::Conveyor, corner, Quat::IDENTITY, IVec3::X, 2));
    let wall_cell = |at: Vec3, x: f32| (at + Vec3::new(x * (b * 0.5 - 0.5), vox(BELT_HEIGHT_M) + 2.0, 0.0)).floor().as_ivec3();
    let corner_center = (corner + Vec3::Y * vox(BELT_HEIGHT_M) * 0.5).floor().as_ivec3();
    let status = machines.describe(&world, corner_center).unwrap();
    assert!(status.contains("open") && status.contains("wall"), "corner walls: {status}");
    // Straight belts keep both walls.
    assert_ne!(world.get(wall_cell(origin, -1.0)), AIR);
    assert_ne!(world.get(wall_cell(origin, 1.0)), AIR);
    // RMB on a side flips it and remembers the choice.
    let side = wall_cell(origin, 1.0);
    assert_eq!(machines.toggle_wall(&mut world, side, side.as_vec3() + Vec3::splat(0.5)), Some((false, true)));
    assert_eq!(world.get(side), AIR);
    assert!(machines.describe(&world, (origin + Vec3::Y * vox(BELT_HEIGHT_M) * 0.5).floor().as_ivec3()).unwrap().contains("open (set)"));
    let below = (origin + Vec3::new(b * 0.5 - 1.0, vox(BELT_HEIGHT_M) * 0.5, 0.0)).floor().as_ivec3();
    assert_eq!(machines.toggle_wall(&mut world, below, below.as_vec3() + Vec3::splat(0.5)), Some((false, false)));
    assert_ne!(world.get(side), AIR);
}

#[test]
fn belt_row_carries_voxels_into_a_rocket() {
    let mut world = small_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    // Keep the pickup volume clear of natural regolith.
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    let (belts, refused) = machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 6));
    assert_eq!((belts.len(), refused), (6, None));
    machines.place(&mut world, rocket_after(origin + Vec3::Z * vox(6.0 * BLOCK_M), Quat::IDENTITY)).unwrap();

    let loaded = load_belt(&mut world, origin, regolith);
    assert_eq!(loaded, 4, "loaded {loaded}");
    // At 0.75 m/s, a 0.1 m voxel travels one cell every four ticks.
    for _ in 0..4 { machines.tick(&mut world); }
    assert!(world.flights().iter().any(|f| f.duration == 4), "belt moves are animated over the step interval");
    for _ in 0..240 {
        machines.tick(&mut world);
    }
    assert_eq!(machines.rocket_contents().get(&regolith).copied(), Some(loaded as u32), "voxels lost or duplicated");
}

#[test]
fn forty_eight_belt_lines_deliver_their_full_load_without_loss() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let base = ground_point(&world, IVec3::ZERO) + Vec3::new(-vox(12.0), vox(DECK_HEIGHT_M + 0.5), -vox(22.0));
    let mut loaded = 0;
    for lane in 0..48 {
        // Lanes far enough apart for the rockets at their ends.
        let origin = base + Vec3::new(vox((lane % 8) as f32 * 8.0), 0.0, vox((lane / 8) as f32 * 10.0));
        let (built, refused) = machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 6));
        assert_eq!((built.len(), refused), (6, None), "lane {lane} was not fully built");
        machines.place(&mut world, rocket_after(origin + Vec3::Z * vox(6.0 * BLOCK_M), Quat::IDENTITY)).unwrap();
        loaded += load_belt(&mut world, origin, sand);
    }
    assert_eq!(machines.count(), 48 * 7);
    assert_eq!(loaded, 48 * 4);
    // Four seconds at the unchanged belt speed suffice for all six-block rows.
    for _ in 0..120 {
        machines.tick(&mut world);
        assert_eq!(machines.stats.deferred, 0);
    }
    assert_eq!(machines.rocket_contents().get(&sand).copied(), Some(loaded as u32));
}

#[test]
fn belts_keep_running_past_the_machine_budget() {
    let mut world = small_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    // Keep the pickup volume clear of natural regolith.
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 4));
    machines.place(&mut world, rocket_after(origin + Vec3::Z * vox(4.0 * BLOCK_M), Quat::IDENTITY)).unwrap();
    let loaded = load_belt(&mut world, origin, regolith) as u32;
    let starved = MachineBudget { max_machines: 0, max_ms: 0.0 };
    for _ in 0..30 {
        machines.tick_budgeted(&mut world, origin, starved);
    }
    // The rocket waited, but every belt ran: the load has moved off the first block.
    assert_eq!(machines.stats.processed, 4);
    assert_eq!(machines.stats.deferred, 1);
    let r = vox(BLOCK_M * 0.5) as i32;
    let o = origin.floor().as_ivec3();
    let first = count_in_box(&world, o + IVec3::new(-r, vox(BLOCK_M) as i32, -r), o + IVec3::new(r, vox(1.0) as i32, r), |m| m == regolith);
    assert_eq!(first, 0, "belts stalled under the budget");
    for _ in 0..60 {
        machines.tick(&mut world);
    }
    assert_eq!(machines.rocket_contents().get(&regolith).copied(), Some(loaded));
}

#[test]
fn open_belt_end_spills_voxels() {
    let mut world = small_world(640);
    // This material does not occur in the terrain, so the census isolates the load.
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let mut machines = system(&world);
    // Belts hang above the ground so gravity can clear the open end.
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 3));
    // First voxel row past the last belt block.
    let end_z = (origin.z + vox(2.5 * BLOCK_M)).floor() as i32;
    // An inert catch bin keeps grains from rolling back under the belt after landing.
    let hull = world.materials().require("machine_hull").unwrap();
    let floor = origin.y.floor() as i32 - vox(1.5) as i32;
    let top = origin.y.floor() as i32 - 1;
    // The back wall stands under the belt's last row, so landed grains cannot roll back.
    let back = end_z - 1;
    let front = back + vox(1.5) as i32;
    let left = origin.x.floor() as i32 - vox(0.75) as i32;
    let right = origin.x.floor() as i32 + vox(0.75) as i32;
    for z in back..=front {
        for y in floor..=top {
            for x in left..=right {
                if y == floor || z == back || z == front || x == left || x == right {
                    world.set(IVec3::new(x, y, z), hull);
                }
            }
        }
    }
    let s = origin.floor().as_ivec3();
    let lo = IVec3::new(left - 2, floor - 2, s.z - vox(0.5) as i32);
    let hi = IVec3::new(right + 2, s.y + vox(1.5) as i32, front + 2);
    assert_eq!(count_in_box(&world, lo, hi, |m| m == sand), 0, "test region already contains load material");
    let loaded = load_belt(&mut world, origin, sand);
    assert!(loaded > 0);
    let mut sim = vi_sim::GranularSim::new(&world);
    for _ in 0..240 {
        sim.step(&mut world);
        machines.tick(&mut world);
    }
    assert_eq!(count_in_box(&world, lo, hi, |m| m == sand), loaded, "voxels lost or duplicated");
    let spilled = count_in_box(&world, IVec3::new(lo.x, lo.y, end_z), hi, |m| m == sand);
    assert_eq!(spilled, loaded, "voxels should be pushed out of the far end");
}

#[test]
fn machine_budget_prioritizes_nearby_rockets_without_starving_distant_ones() {
    let mut world = small_world(640);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let mut machines = system(&world);
    // Keep the pickup volume clear of natural regolith.
    let near = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    let far = near + Vec3::Z * vox(8.0);
    for origin in [near, far] {
        machines.place(&mut world, Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY)).unwrap();
        world.set(bay_cell(origin), sand);
    }
    let near_feed = bay_cell(near);
    let far_feed = bay_cell(far);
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
    assert_eq!(world.get(far_feed), AIR, "distant rocket starved");
    assert_eq!(machines.rocket_contents().get(&sand), Some(&2), "budgeting lost or duplicated material");
}

#[test]
fn machine_snapshots_keep_inventory_and_geometry_independent() {
    let mut world = small_world(640);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let mut machines = system(&world);
    // Keep the pickup volume clear of natural regolith.
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    machines.place(&mut world, Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY)).unwrap();
    let block = origin + Vec3::X * vox(ROCKET_HALF_M + PLATFORM_M * 0.5 + 0.5);
    machines.place(&mut world, Placement::new(MachineKind::Platform, block, Quat::IDENTITY)).unwrap();
    world.set(bay_cell(origin), sand);
    machines.tick(&mut world);
    let mut snapshot = machines.clone();
    let mut other_world = world.simulation_snapshot();
    other_world.set(bay_cell(origin), sand);
    snapshot.tick(&mut other_world);
    assert_eq!(machines.rocket_contents().get(&sand), Some(&1));
    assert_eq!(snapshot.rocket_contents().get(&sand), Some(&2));
    let hull_cell = (block + Vec3::Y * vox(0.25)).floor().as_ivec3();
    assert!(snapshot.remove_at(&mut other_world, hull_cell));
    assert!(snapshot.describe(&other_world, hull_cell).is_none());
    assert!(machines.describe(&world, hull_cell).is_some(), "snapshot removal changed the source ownership");
}

#[test]
fn shallow_drills_render_while_lifting_their_first_material() {
    for kind in [MachineKind::Drill] {
        for layers in 0..=3 {
            let mut world = small_world(96);
            let mut machines = system(&world);
            let sand = world.materials().require("regolith").unwrap();
            let barrier = world.materials().require("machine_hull").unwrap();
            let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
            let base = origin.floor().as_ivec3();
            let reach = vox(BLOCK_M * 0.5) as i32;
            // A thin loose deposit over an undrillable floor keeps the auger shallow.
            for z in -reach..=reach {
                for x in -reach..=reach {
                    for depth in 1..=layers + 1 {
                        let material = if depth <= layers { sand } else { barrier };
                        world.set(base + IVec3::new(x, -depth, z), material);
                    }
                }
            }
            let rig = machines.place(&mut world, Placement::new(kind, origin, Quat::IDENTITY)).unwrap();
            let (output, _) = machines.output_block(rig).unwrap();
            let output = output.floor().as_ivec3();
            let mut lifted = false;
            for _ in 0..30 {
                machines.tick(&mut world);
                lifted |= !machines.cargo(world.materials()).is_empty();
                for alpha in [0.0, 0.25, 0.5, 0.9] {
                    let visuals = machines.visuals(alpha);
                    assert!(!visuals.is_empty());
                    assert!(visuals.iter().all(|v| v.obb.center.is_finite() && v.obb.half_extents.is_finite()));
                }
            }
            if layers > 0 {
                assert!(lifted, "{kind:?}, {layers} layers: no material lifted");
                let reach = IVec3::splat(reach);
                assert!(count_in_box(&world, output - reach, output + reach, |m| m == sand) > 0,
                    "{kind:?}, {layers} layers: no material delivered");
            }
        }
    }
}

#[test]
fn tilted_drill_lays_its_output_through_its_front_face() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.25);
    let rotation = Quat::from_rotation_y(30f32.to_radians()) * Quat::from_rotation_x(15f32.to_radians());
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, rotation)).unwrap();
    let (front, rot) = machines.output_block(drill).unwrap();
    // The output layer rests on the bed of the slot in front, not on top of it.
    let center = (front + rot * Vec3::Y * vox(0.1)).floor().as_ivec3();
    let extent = IVec3::splat(vox(0.3) as i32);
    let granular = |world: &World| count_in_box(world, center - extent, center + extent, |m| world.materials().is_granular(m));
    // The slot reaches the ground, whose loose surface counts too.
    let before = granular(&world);
    for _ in 0..30 {
        machines.tick(&mut world);
    }
    assert!(granular(&world) > before, "tilted drill did not emit material");
}

#[test]
fn elevator_buckets_scoop_at_the_foot_and_the_head_throws_out_its_front() {
    let mut world = small_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.5);
    let height = 3.0;
    let mut placement = Placement::new(MachineKind::Elevator, origin, Quat::IDENTITY);
    placement.length_m = height;
    machines.place(&mut world, placement).unwrap();
    // A strip of rubble against the side of the foot.
    let feed: Vec<IVec3> =
        (0..30).map(|k| (origin + Vec3::new(vox(0.3), 2.0 + (k / 6) as f32, (k % 6) as f32 - 3.0)).floor().as_ivec3()).collect();
    for &c in &feed {
        world.set(c, regolith);
    }
    let o = origin.floor().as_ivec3();
    let r = vox(BLOCK_M * 0.5) as i32;
    let head = height - BLOCK_M;
    let lo = IVec3::new(o.x - r, o.y + vox(head) as i32 - 1, o.z + r - 1);
    let hi = IVec3::new(o.x + r, o.y + vox(head + BLOCK_M * 0.5) as i32, o.z + vox(0.75) as i32 + 1);
    let mut delivered = 0;
    let mut rode_buckets = false;
    for _ in 0..900 {
        machines.tick(&mut world);
        rode_buckets |= !machines.cargo(world.materials()).is_empty();
        delivered = count_in_box(&world, lo, hi, |m| m == regolith);
        if delivered == feed.len() {
            break;
        }
    }
    assert!(feed.iter().all(|&c| world.get(c) == AIR), "buckets did not scoop the foot");
    assert!(rode_buckets, "matter must ride the buckets");
    assert_eq!(delivered, feed.len(), "everything scooped must come out in front of the head");
    let shaft = (origin + Vec3::Y * vox(1.0)).floor().as_ivec3();
    assert!(machines.describe(&world, shaft).unwrap().contains("buckets"));
    // Clear the full outlet so the chain can resume before checking interpolation.
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let cell = IVec3::new(x, y, z);
                if world.get(cell) == regolith { world.set(cell, AIR); }
            }
        }
    }
    machines.tick(&mut world);
    let (a, b) = (machines.visuals(0.0), machines.visuals(0.9));
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(&b).any(|(x, y)| x.obb.center.distance(y.obb.center) > vox(0.005)), "buckets glide between ticks");
}

#[test]
fn drill_belt_elevator_rocket_chain_collects_material() {
    let mut world = small_world(640);
    let mut sim = vi_sim::GranularSim::new(&world);
    let mut machines = system(&world);
    machines.set_quota_voxels(1000);
    let rot = Quat::IDENTITY;
    let b = vox(BLOCK_M);

    let drill_origin = ground_point(&world, IVec3::ZERO);
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, drill_origin, rot)).unwrap();
    let (belt_start, _) = machines.output_block(drill).unwrap();
    let (_, refused) = machines.place_line(&mut world, &row(MachineKind::Conveyor, belt_start, rot, IVec3::Z, 3));
    assert_eq!(refused, None);
    let mut lift = Placement::new(MachineKind::Elevator, belt_start + Vec3::Z * 3.0 * b, rot);
    lift.length_m = 2.0;
    let elevator = machines.place(&mut world, lift).unwrap();
    let (top, _) = machines.output_block(elevator).unwrap();
    let (_, refused) = machines.place_line(&mut world, &row(MachineKind::Conveyor, top, rot, IVec3::Z, 3));
    assert_eq!(refused, None);
    machines.place(&mut world, rocket_after(top + Vec3::Z * 3.0 * b, rot)).unwrap();

    for _ in 0..900 {
        sim.step(&mut world);
        machines.tick(&mut world);
    }
    let collected: u32 = machines.rocket_contents().values().sum();
    assert!(collected > 500, "rocket collected only {collected}");
    assert!(machines.rocket().unwrap().value > 0.0);
}

/// Removes nearly the moon's whole pull (as far as the ledger's block softening allows).
fn hollow_out(world: &mut World) {
    let mass = world.body().intact_mass_kg();
    let center = world.center();
    world.body_mut().add_mass(center, -mass);
    world.body_mut().tick(0.0);
}

/// Ticks `machines` until the first rocket is in `phase`; panics after `limit` ticks.
fn tick_until(machines: &mut MachineSystem, world: &mut World, phase: RocketPhase, limit: usize) {
    for _ in 0..limit {
        if machines.rocket().unwrap().phase == phase {
            return;
        }
        machines.tick(world);
    }
    panic!("rocket stuck in {:?}, expected {phase:?}", machines.rocket().unwrap().phase);
}

#[test]
fn launch_site_stands_in_a_level_crater() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    let started = std::time::Instant::now();
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    eprintln!("launch site built in {:.2} s", started.elapsed().as_secs_f32());
    let center = world.center();
    let floor_r = (origin - center).length() - vox(DECK_HEIGHT_M);
    // Highest solid radius along a ray from the moon centre, scanning down from above the deck.
    let top = |dir: Vec3| {
        let mut r = floor_r + vox(6.0);
        while world.get((center + dir * r).floor().as_ivec3()) == AIR {
            r -= 0.25;
        }
        r
    };
    // The floor is level for gravity: the same radius beside the deck and near the wall,
    // although the moon curves away from the deck plane by over a metre there.
    for (angle, arc_m) in [(0.8, 8.5), (2.4, 8.5), (3.9, 9.5), (5.5, 9.0)] {
        let t = Vec3::new((angle as f32).cos(), 0.0, (angle as f32).sin());
        let a = vox(arc_m) / floor_r;
        let dir = Vec3::Y * a.cos() + t * a.sin();
        let r = top(dir);
        assert!((r - floor_r).abs() < 1.5, "floor at {arc_m} m, angle {angle}: {:.1} voxels off", r - floor_r);
    }
    // The wall rises outward and meets the original surface.
    let wall = top((Vec3::Y + Vec3::X * (vox(16.7 + 3.0) / floor_r).tan()).normalize());
    assert!(wall > floor_r + vox(0.8) && wall < floor_r + vox(1.6), "wall {:.1} m over the floor", (wall - floor_r) * voxel_m());
}

#[test]
fn launch_deck_uses_model_collision_without_voxel_hulls() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    assert_eq!(machines.count() - 1, 1, "the deck is one foundation");
    // Foundations are never ticked and never take a budgeted machine slot from the rocket.
    machines.tick_budgeted(&mut world, origin, MachineBudget { max_machines: 1, max_ms: f32::INFINITY });
    assert_eq!((machines.stats.processed, machines.stats.deferred), (1, 0));
    assert!(machines.simulation_regions(&world).len() < 64, "every foundation keeps sand awake");
    // The deck has model collision under the collection ring, without invisible voxel hulls.
    for x in [-1.0, -0.4, 0.4, 1.0] {
        let below = (origin + Vec3::new(vox(x), -vox(0.25), vox(1.0))).floor().as_ivec3();
        assert_eq!(world.get(below), AIR, "the model deck must not stamp voxels");
        assert!(model_contains(&machines, below.as_vec3() + Vec3::splat(0.5)), "hole in deck collision at {x} m");
    }
    // Model-only collision still reserves the deck and protects it against demolition.
    let deck = (origin + Vec3::new(vox(3.0), -vox(0.25), 0.0)).floor().as_ivec3();
    assert!(machines.describe(&world, deck).is_some());
    assert!(!machines.remove_at(&mut world, deck));
    let below = origin + Vec3::new(0.0, -vox(DECK_HEIGHT_M + 0.5), vox(2.0));
    assert!(!model_contains(&machines, below), "collision extends below the deck model");
}

#[test]
fn rocket_ships_its_quota_off_the_moon_and_pays_on_touchdown() {
    let mut world = moon_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();

    // The deck of foundations survives a blast and cannot be demolished, nor can the rocket.
    let pad_cell = (origin + Vec3::new(vox(3.95), -vox(0.1), 0.0)).floor().as_ivec3();
    assert_eq!(world.get(pad_cell), AIR);
    assert!(model_contains(&machines, pad_cell.as_vec3() + Vec3::splat(0.5)));
    assert!(machines.describe(&world, pad_cell).is_some_and(|d| d.starts_with("Launch pad")));
    explode(&mut world, pad_cell + IVec3::Y * 4, vox(1.0), 20.0);
    assert_eq!(world.get(pad_cell), AIR);
    assert!(model_contains(&machines, pad_cell.as_vec3() + Vec3::splat(0.5)), "a blast broke the launch pad");
    assert!(!machines.remove_at(&mut world, pad_cell), "the launch pad was demolished");
    let body = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    assert_eq!(world.get(body), AIR);
    assert!(model_contains(&machines, body.as_vec3() + Vec3::splat(0.5)));
    assert!(!machines.remove_at(&mut world, body));
    assert_eq!(machines.remove_in_box(&mut world, body - IVec3::splat(4), body + IVec3::splat(4)), 0);
    assert_eq!(machines.credits, 100.0, "the game starts with 100 credits");

    machines.set_quota_voxels(9);
    let bay = bay_cell(origin);
    for dz in -1..=1 {
        for dx in -1..=1 {
            world.set(bay + IVec3::new(dx, 0, dz), regolith);
        }
    }
    machines.tick(&mut world);
    // The cargo is complete but the order is not: two cards must be chosen first.
    assert_eq!(machines.rocket().unwrap().phase, RocketPhase::Loading, "the rocket left without an order");
    assert_eq!(machines.rocket().unwrap().requirements[0].loaded, 9);
    assert_eq!(machines.campaign().offers.len(), 3);
    assert!(machines.toggle_reward(0) && machines.toggle_reward(1));
    assert!(machines.toggle_reward(2));
    assert_eq!(machines.campaign().selected_offers, vec![2]);
    machines.tick(&mut world);
    let loaded = machines.rocket().unwrap();
    assert_eq!(loaded.phase, RocketPhase::Closing, "quota aboard and order placed: the bays shut");
    assert_eq!(machines.rocket_contents().get(&regolith), Some(&9));
    let voxel = (voxel_m() as f64).powi(3);
    assert!((loaded.loaded_kg / (9.0 * voxel * 1500.0) - 1.0).abs() < 1e-6);
    let cargo: f64 = machines.cargo(world.materials()).iter().map(|c| c.mass_kg).sum();
    assert!((cargo - loaded.loaded_kg).abs() < 1e-9, "cargo on the pad still belongs to the moon");
    assert!(loaded.value > 0.0);
    let altitude = |machines: &MachineSystem| machines.model_placements(0.0).find_map(|pose| match pose.site {
        Some(SiteModelPose::Rocket { altitude_m }) => Some(altitude_m),
        _ => None,
    }).expect("the rocket has a model pose");
    assert_eq!(altitude(&machines), Some(0.0), "the rocket stands on the pad");
    assert!(!machines.toggle_reward(1), "the order is fixed once the rocket is closing");

    // Lift-off: the cargo leaves the moon and the hull leaves the grid; nothing is paid yet.
    let shipped = world.body().shipped_kg();
    tick_until(&mut machines, &mut world, RocketPhase::Countdown, 200);
    assert_eq!(machines.rocket().unwrap().hologram, 1.0, "the hologram displays the launch countdown");
    tick_until(&mut machines, &mut world, RocketPhase::Flight, 200);
    assert!((world.body().shipped_kg() - shipped - loaded.loaded_kg).abs() < 1e-9);
    assert!(machines.cargo(world.materials()).is_empty());
    assert_eq!(world.get(body), AIR);
    assert!(!model_contains(&machines, body.as_vec3() + Vec3::splat(0.5)));
    assert_eq!(machines.credits, 100.0, "nothing is paid before the return");
    assert_eq!(machines.campaign().quota, 1, "the next quota waits for the return");
    let before = machines.campaign().clone();
    for _ in 0..(20.0 * 30.0) as usize {
        machines.tick(&mut world);
    }
    assert_eq!(machines.campaign().shovel, before.shovel, "upgrades are not granted in flight");
    assert_eq!(altitude(&machines), None, "the rocket is out of sight mid-flight");
    assert!(machines.place(&mut world, Placement::new(MachineKind::Container, origin, Quat::IDENTITY)).is_err(), "built over the landing spot");

    // Sand that slid onto the empty spot goes aboard on touchdown.
    world.set(body, regolith);
    tick_until(&mut machines, &mut world, RocketPhase::Opening, (FLIGHT_S * 30.0) as usize);
    let landed = machines.rocket().unwrap();
    assert!((machines.credits - 100.0 - loaded.value).abs() < 1e-9, "paid {} for cargo worth {}", machines.credits, loaded.value);
    assert_eq!(landed.flights, 1);
    assert_eq!(landed.quota, 2, "the next quota opens on return");
    assert!(landed.selected_offers.is_empty(), "new cards start unselected");
    assert_eq!(world.get(body), AIR);
    assert!(model_contains(&machines, body.as_vec3() + Vec3::splat(0.5)));
    assert_eq!(machines.rocket_contents().get(&regolith), Some(&1));
    tick_until(&mut machines, &mut world, RocketPhase::Loading, 120);
}

#[test]
fn quotas_follow_the_schedule_and_grow_quadratically() {
    let world = small_world(96);
    let materials = world.materials();
    let cfg = crate::ProgressionConfig::load_default().unwrap();
    let id = |name: &str| materials.id(name).unwrap();
    let q1 = cfg.quota_for(1, materials);
    assert_eq!(q1.len(), 1);
    assert_eq!(q1[&id("regolith")], 100);
    assert_eq!(cfg.quota_for(2, materials)[&id("regolith")], 400);
    assert_eq!(cfg.quota_for(3, materials)[&id("regolith")], 900, "quadratic growth");
    assert_eq!(cfg.quota_for(4, materials)[&id("breccia_rubble")], 100);
    assert_eq!(cfg.quota_for(5, materials)[&id("breccia_rubble")], 400);
    for (quota, name) in [(7, "anorthosite_sand"), (10, "basalt_gravel"), (13, "ilmenite_sand"), (16, "olivine_sand"), (19, "iron_grit")] {
        assert!(!cfg.quota_for(quota - 1, materials).contains_key(&id(name)), "{name} appears early");
        assert_eq!(cfg.quota_for(quota, materials)[&id(name)], 100, "{name}");
        assert!(cfg.quota_for(quota + 9, materials).contains_key(&id(name)), "earlier resources stay");
    }
    assert_eq!(cfg.quota_for(19, materials).len(), 7);
    for quota in 1..40 {
        assert!(!cfg.quota_for(quota, materials).contains_key(&id("cheese_crumbs")), "cheese in the quota");
    }
}

#[test]
fn one_sided_cargo_uses_only_the_nearest_receiver() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    let material = world.materials().require("regolith").unwrap();
    // A pile on the marked circle, at the +z rim.
    let pile = (origin + Vec3::new(0.0, vox(0.5), vox(1.9))).floor().as_ivec3();
    for dx in -2..=2 { for dz in 0..=2 { world.set(pile + IVec3::new(dx, 0, dz), material); } }
    machines.tick(&mut world);
    let mut targets: Vec<_> = world.flights().iter().filter(|f| f.tag == vi_world::FLIGHT_TAG_ROCKET).map(|f| f.to.to_array()).collect();
    assert!(!targets.is_empty(), "no cargo flights drawn");
    targets.dedup();
    assert_eq!(targets.len(), 1, "one pile activated multiple receivers");
}

#[test]
fn full_rocket_refuses_grid_grains_and_direct_unloading_without_losing_resources() {
    let mut world = moon_world(640);
    let material = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    machines.set_quota_voxels(2);
    let hull = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    assert_eq!(machines.load_rocket_at(world.materials(), hull, material, 100), 2);
    assert_eq!(machines.load_rocket_at(world.materials(), hull, material, 100), 0);
    let cell = bay_cell(origin);
    world.set(cell, material);
    let flying = origin + Vec3::new(0.0, vox(0.6), vox(1.65));
    world.launch_grain(flying.floor().as_ivec3(), material, Vec3::ZERO);
    let before = world.grain_count();
    machines.tick(&mut world);
    assert_eq!(world.get(cell), material);
    assert_eq!(world.grain_count(), before);
    let status = machines.rocket().unwrap();
    assert_eq!(status.phase, RocketPhase::Loading, "wait for upgrade choice");
    assert_eq!(status.requirements[0].loaded, 2);
    assert!(machines.toggle_reward(0));
    assert!(machines.toggle_reward(1));
    machines.tick(&mut world);
    assert_eq!(machines.rocket().unwrap().phase, RocketPhase::Closing);
    tick_until(&mut machines, &mut world, RocketPhase::Countdown, 200);
    assert!(machines.rocket().unwrap().seconds_left > 0.0);
    assert_eq!(machines.rocket().unwrap().hologram, 1.0);
}

#[test]
fn cheese_is_accepted_without_limit_sold_and_never_counted_towards_the_quota() {
    let mut world = moon_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let cheese = world.materials().require("cheese_crumbs").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    machines.set_quota_voxels(9);
    let bay = bay_cell(origin);
    for round in 0..4u32 {
        for dz in -1..=1 {
            for dx in -1..=1 {
                world.set(bay + IVec3::new(dx, 0, dz), cheese);
            }
        }
        machines.tick(&mut world);
        assert_eq!(machines.rocket_contents().get(&cheese), Some(&(9 * (round + 1))), "cheese was refused");
    }
    machines.toggle_reward(0);
    machines.toggle_reward(1);
    machines.tick(&mut world);
    let status = machines.rocket().unwrap();
    assert_eq!(status.phase, RocketPhase::Loading, "cheese filled the regolith quota");
    assert_eq!(status.requirements[0].loaded, 0);
    for dz in -1..=1 {
        for dx in -1..=1 {
            world.set(bay + IVec3::new(dx, 0, dz), regolith);
        }
    }
    machines.tick(&mut world);
    let status = machines.rocket().unwrap();
    assert_eq!(status.phase, RocketPhase::Closing);
    let cheese_price = world.materials().get(cheese).price as f64;
    assert!(status.value >= 36.0 * cheese_price, "cheese is sold with the cargo");
}

#[test]
fn several_trips_pay_and_grant_once_and_cards_stay_fixed_within_a_quota() {
    let mut world = moon_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    machines.set_quota_voxels(9);
    let bay = bay_cell(origin);
    let mut credits = machines.credits;
    for trip in 1..=3u32 {
        assert_eq!(machines.campaign().quota, trip);
        let offers = machines.campaign().offers.clone();
        // Nothing reshuffles the cards while the quota stays open.
        for _ in 0..5 {
            machines.tick(&mut world);
            assert_eq!(machines.campaign().offers, offers);
        }
        let before = machines.campaign().clone();
        machines.toggle_reward(0);

        let chosen: Vec<_> = machines.campaign().selected_offers.iter().map(|&i| offers[i]).collect();
        for _ in 0..40 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if world.get(bay + IVec3::new(dx, 0, dz)) == AIR {
                        world.set(bay + IVec3::new(dx, 0, dz), regolith);
                    }
                }
            }
            machines.tick(&mut world);
            if machines.rocket().unwrap().phase != RocketPhase::Loading {
                break;
            }
        }
        tick_until(&mut machines, &mut world, RocketPhase::Flight, 400);
        tick_until(&mut machines, &mut world, RocketPhase::Opening, (FLIGHT_S * 30.0) as usize + 60);
        assert_eq!(machines.rocket().unwrap().flights, trip);
        assert_eq!(machines.campaign().quota, trip + 1);
        assert!(machines.credits > credits, "the cargo was not paid for");
        // Delivery is physical: no upgrade until pickup, and each is applied once.
        assert_eq!(machines.campaign().shovel, before.shovel);
        assert_eq!(machines.campaign().parcels.len(), chosen.len());
        tick_until(&mut machines, &mut world, RocketPhase::Loading, 120);
        let ids: Vec<_> = machines.campaign().parcels.iter().map(|p| p.id).collect();
        for id in ids {
            assert!(machines.parcel_position(id, 0.0).is_none());
            let position = origin;
            assert!(!machines.collect_reward(id, position + Vec3::Y * 1000.0, -Vec3::Y));
            assert!(machines.collect_reward(id, position + Vec3::Y * 10.0, -Vec3::Y));
            assert!(!machines.collect_reward(id, position + Vec3::Y * 10.0, -Vec3::Y));
        }
        let mut expected = before.clone();
        for reward in chosen {
            expected.grant(reward);
        }
        let now = machines.campaign();
        assert_eq!(
            (now.shovel, now.hammer, now.vacuum, now.drill, now.backpack, now.dynamite, now.jetpack),
            (expected.shovel, expected.hammer, expected.vacuum, expected.drill, expected.backpack, expected.dynamite, expected.jetpack)
        );
        assert_eq!(now.buildings, expected.buildings);
        tick_until(&mut machines, &mut world, RocketPhase::Loading, 120);
        // The bay may still hold sand on the pad; only compare after the cargo is settled.
        let quota = machines.campaign().quota;
        let paid = machines.credits;
        for _ in 0..2 {
            machines.tick(&mut world);
        }
        assert_eq!(machines.campaign().quota, quota, "a quota advanced twice");
        assert_eq!(machines.credits, paid, "payment repeated");
        credits = machines.credits;
    }
}

#[test]
fn rocket_pulls_in_grains_flying_past_a_bay() {
    let mut world = small_world(640);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let mut machines = system(&world);
    // Keep the pickup volume clear of natural regolith.
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    machines.place(&mut world, Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY)).unwrap();
    let mouth = origin + Vec3::new(0.0, vox(0.6), vox(3.95));
    world.launch_grain(mouth.floor().as_ivec3(), sand, Vec3::NEG_Z);
    world.launch_grain((mouth + Vec3::X * vox(3.0)).floor().as_ivec3(), sand, Vec3::NEG_Z);
    machines.tick(&mut world);
    assert_eq!(machines.rocket_contents().get(&sand), Some(&1));
    assert_eq!(world.grain_count(), 1, "a grain far from the bays was taken");
}

#[test]
fn blast_debris_lands_nearby_on_the_intact_moon_and_escapes_from_a_hollow_one() {
    let blast = |hollow: bool, ticks: u32| {
        let mut world = moon_world(640);
        if hollow {
            hollow_out(&mut world);
        }
        let center = ground_point(&world, IVec3::ZERO).floor().as_ivec3() - IVec3::Y * 2;
        let broken = explode(&mut world, center, 20.0, 6.0);
        assert!(broken > 500);
        let thrown = world.grain_count();
        assert!(thrown > 100, "only {thrown} grains thrown");
        for _ in 0..ticks {
            world.step_debris(1.0 / 30.0);
        }
        (thrown, world.debris_stats(), world.grain_count())
    };
    let (thrown, stats, flying) = blast(false, 900);
    assert_eq!(flying, 0, "grains still flying after 30 s");
    assert_eq!(stats.escaped, 0);
    assert!(stats.landed as usize + stats.lost as usize == thrown);
    assert!(stats.lost as usize <= thrown / 20, "too many grains lost: {stats:?}");

    let (thrown, stats, _) = blast(true, 1500);
    assert!(stats.escaped as usize > thrown / 10, "only {} of {thrown} grains escaped", stats.escaped);
}

/// Result of [`tilted_belt_run`], in voxels of sand.
struct BeltRun {
    loaded: usize,
    on_belt: usize,
    elsewhere: usize,
    in_rocket: u32,
}

/// Belts on the sphere stand tilted and turned against the voxel lattice. Lays a heap of
/// `layers` voxel layers over the first two blocks of a six-block belt row into a rocket, runs
/// belts and sand for `ticks` and counts where the sand ended up.
fn tilted_belt_run(layers: usize, ticks: usize, direction: Vec3, yaw_deg: f32, wall: f32) -> BeltRun {
    let mut world = small_world(640);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let mut machines = system(&world);
    let dir = direction.normalize();
    let surface = world.center() + dir * (world.generator().surface_radius(dir) + vox(DECK_HEIGHT_M + 0.5));
    let up = world.up_at(surface);
    let rotation = basis_rotation(up, Quat::from_axis_angle(up, yaw_deg.to_radians()) * up.any_orthonormal_vector());
    let b = vox(BLOCK_M);
    let (belts, refused) = machines.place_line(&mut world, &row(MachineKind::Conveyor, surface, rotation, IVec3::Z, 6));
    assert_eq!((belts.len(), refused), (6, None));
    machines.place(&mut world, rocket_after(surface + rotation * (Vec3::Z * 6.0 * b), rotation)).unwrap();

    let to_world = |local_m: Vec3| surface + rotation * (local_m / voxel_m());
    let to_local = |world: Vec3| rotation.inverse() * (world - surface) * voxel_m();
    let half = BLOCK_M * 0.5;
    // A loading stop closes only the rear. Otherwise startup settling can spill a
    // waiting pile through that open end, which is unrelated to side-wall leakage.
    let frame = world.materials().require("machine_frame").unwrap();
    let centre = surface.floor().as_ivec3();
    let stop_reach = vox(BLOCK_M * 1.5).ceil() as i32;
    for z in -stop_reach..=stop_reach {
        for y in -stop_reach..=stop_reach {
            for x in -stop_reach..=stop_reach {
                let cell = centre + IVec3::new(x, y, z);
                let local = to_local(cell.as_vec3() + Vec3::splat(0.5));
                if local.x.abs() <= half + voxel_m() && local.y >= -voxel_m() && local.y <= BLOCK_M
                    && local.z >= -half - wall && local.z < -half {
                    world.set(cell, frame);
                }
            }
        }
    }
    let mut loaded = 0;
    // Leave space behind the load for the heap to settle against the loading stop.
    for iz in 5..(2.0 * b) as i32 {
        for ix in 0..((BLOCK_M - 2.0 * wall) / voxel_m()) as i32 {
            for iy in 0..layers as i32 {
                let local = Vec3::new(
                    -half + wall + (ix as f32 + 0.5) * voxel_m(),
                    BELT_HEIGHT_M + (iy as f32 + 0.5) * voxel_m(),
                    -half + (iz as f32 + 0.5) * voxel_m(),
                );
                let cell = to_world(local).floor().as_ivec3();
                if world.get(cell) == AIR {
                    world.set(cell, sand);
                    loaded += 1;
                }
            }
        }
    }
    // Register the resting load on the conveyor lattice before gravity starts.
    machines.tick(&mut world);
    let mut sim = vi_sim::GranularSim::new(&world);
    for _ in 0..ticks {
        sim.step(&mut world);
        machines.tick(&mut world);
    }
    let (mut on_belt, mut elsewhere) = (0, 0);
    let reach = (8.0 * b) as i32;
    let centre = surface.floor().as_ivec3();
    for z in -reach..=reach {
        for y in -reach..=reach {
            for x in -reach..=reach {
                let c = centre + IVec3::new(x, y, z);
                if world.get(c) != sand {
                    continue;
                }
                let l = to_local(c.as_vec3() + Vec3::splat(0.5));
                if l.x.abs() <= half && l.y > BELT_HEIGHT_M - 0.01 && l.z > -half && l.z < 5.5 * BLOCK_M {
                    on_belt += 1;
                } else {
                    elsewhere += 1;
                }
            }
        }
    }
    BeltRun { loaded, on_belt, elsewhere, in_rocket: machines.rocket_contents().get(&sand).copied().unwrap_or(0) }
}

#[test]
fn belts_off_the_lattice_keep_sand_inside_their_walls_and_deliver_it() {
    let mut failures = Vec::new();
    for direction in [Vec3::new(0.30, 1.0, 0.17), Vec3::new(-0.45, 1.0, 0.25)] {
        for yaw in [0.0, 15.0, 30.0, 45.0, 60.0, 120.0, 200.0] {
            for layers in [4] {
                let run = tilted_belt_run(layers, 900, direction, yaw, 2.0 * voxel_m());
                if run.on_belt != 0 || run.elsewhere != 0 || run.in_rocket as usize != run.loaded {
                    failures.push(format!(
                        "tilt {direction}, yaw {yaw}, {layers} layers: loaded {}, on belt {}, elsewhere {}, rocket {}",
                        run.loaded, run.on_belt, run.elsewhere, run.in_rocket
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "belts that lost or held back sand:
{}", failures.join("
"));
}

#[test]
fn full_width_tilted_belt_keeps_material_inside() {
    for yaw in [0.0, 30.0, 45.0, 120.0] {
        let run = tilted_belt_run(4, 900, Vec3::new(0.30, 1.0, 0.17), yaw, voxel_m());
        assert_eq!(run.elsewhere, 0, "material escaped the belt at {yaw} degrees");
        assert_eq!(run.loaded, run.on_belt + run.in_rocket as usize, "material was lost at {yaw} degrees");
    }
}

#[test]
fn drill_stops_digging_while_its_outlet_is_covered() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.25);
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
    let (front, rotation) = machines.output_block(drill).unwrap();
    machines.place(&mut world, Placement::new(MachineKind::Platform, front, rotation)).unwrap();
    let body = (origin + Vec3::Y * vox(BLOCK_M * 0.5)).floor().as_ivec3();
    for _ in 0..600 {
        machines.tick(&mut world);
    }
    let status = machines.describe(&world, body).unwrap();
    assert!(status.contains("Backed"), "{status}");
    for _ in 0..60 {
        machines.tick(&mut world);
    }
    assert_eq!(machines.describe(&world, body).unwrap(), status, "a backed-up rig must not keep digging");
}

#[test]
fn elevator_chain_stops_while_its_head_outlet_is_covered() {
    let mut world = small_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.5);
    let mut placement = Placement::new(MachineKind::Elevator, origin, Quat::IDENTITY);
    placement.length_m = 3.0 * BLOCK_M;
    let elevator = machines.place(&mut world, placement).unwrap();
    let (front, rotation) = machines.output_block(elevator).unwrap();
    machines.place(&mut world, Placement::new(MachineKind::Platform, front, rotation)).unwrap();
    for k in 0..200 {
        let c = (origin + Vec3::new(vox(0.3), 2.0 + (k / 20) as f32, (k % 20) as f32 - 10.0)).floor().as_ivec3();
        world.set(c, regolith);
    }
    for _ in 0..900 {
        machines.tick(&mut world);
    }
    let shaft = (origin + Vec3::Y * vox(BLOCK_M)).floor().as_ivec3();
    let status = machines.describe(&world, shaft).unwrap();
    assert!(status.contains("stopped"), "{status}");
    let (a, b) = (machines.visuals(0.0), machines.visuals(0.9));
    assert!(a.iter().zip(&b).all(|(x, y)| x.obb.center.distance(y.obb.center) < 1e-3), "a stopped chain must not glide");
}

#[test]
fn belt_carries_the_whole_pile_resting_on_it() {
    let mut world = small_world(640);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let mut machines = system(&world);
    let origin = (ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0)).floor() + Vec3::new(0.5, 0.0, 0.5);
    machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 3));
    // Only the layers inside the block ride; the overflow must remain under gravity.
    let base = origin.floor().as_ivec3() + IVec3::Y * vox(BELT_HEIGHT_M).round() as i32;
    let tall = vox(BLOCK_M * 1.5).round() as i32;
    for y in 0..tall {
        world.set(base + IVec3::Y * y, sand);
    }
    // At 0.75 m/s, each voxel takes four ticks to travel 0.1 m.
    for _ in 0..8 {
        machines.tick(&mut world);
    }
    // Every layer rode along by the same two cells: the column moved whole, nothing dropped.
    for y in 0..tall {
        let cell = base + IVec3::Y * y;
        if y < vox(BLOCK_M - BELT_HEIGHT_M).round() as i32 {
            assert_eq!(world.get(cell), AIR, "inside layer {y} stayed behind");
            assert_eq!(world.get(cell + IVec3::Z * 2), sand, "inside layer {y} did not ride");
        } else {
            assert_eq!(world.get(cell), sand, "overflow layer {y} rode outside the block");
            assert!(!world.is_transport_cell(cell));
        }
    }
}

#[test]
fn tilted_belt_never_carries_the_gravity_column_outside_its_block() {
    for up in [IVec3::Y, IVec3::X, IVec3::new(1, 1, 0)] {
        let mut world = small_world(640);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let rubble = world.materials().require("regolith").unwrap();
        let mut machines = system(&world);
        let direction = up.as_vec3().normalize();
        let origin = (world.center() + direction * (world.generator().surface_radius(direction) + vox(2.0))).floor() + Vec3::splat(0.5);
        // Roll the bed away from gravity while keeping its travel along world +Z.
        let rotation = basis_rotation(direction, Vec3::Z) * Quat::from_rotation_z(10f32.to_radians());
        let (built, refused) = machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, rotation, IVec3::Z, 3));
        assert_eq!((built.len(), refused), (3, None));
        let mut base = (origin + rotation * Vec3::Y * vox(BELT_HEIGHT_M * 0.5)).floor().as_ivec3();
        assert_ne!(world.get(base), AIR, "fixture must start inside the bed");
        while world.get(base) != AIR {
            base += up;
        }
        let reach = IVec3::splat(20);
        let background = count_in_box(&world, base - reach, base + reach, |m| m == sand || m == rubble);
        let tall = 6;
        let material = |layer| if layer % 2 == 0 { sand } else { rubble };
        for layer in 0..tall {
            let cell = base + up * layer;
            assert_eq!(world.get(cell), AIR, "gravity {up}, layer {layer}: fixture intersects the cage");
            assert_eq!(world.get(cell + IVec3::Z), AIR, "gravity {up}, layer {layer}: fixture destination intersects the cage");
            world.set(cell, material(layer));
        }
        for _ in 0..4 {
            machines.tick(&mut world);
        }
        for layer in 0..tall {
            let cell = base + up * layer;
            let local = rotation.inverse() * (cell.as_vec3() + Vec3::splat(0.5) - origin) * voxel_m();
            if local.y >= BLOCK_M || local.x.abs() >= BLOCK_M * 0.5 || local.z.abs() >= BLOCK_M * 0.5 {
                assert_eq!(world.get(cell), material(layer), "outside layer {layer} rode through the air");
                assert!(!world.is_transport_cell(cell));
            }
        }
        assert_eq!(count_in_box(&world, base - reach, base + reach, |m| m == sand || m == rubble), background + tall as usize);
    }
}

#[test]
fn a_snag_at_the_top_does_not_stop_the_belt_underneath() {
    let mut world = small_world(640);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let stone = world.materials().require("cheese").unwrap();
    let mut machines = system(&world);
    let origin = (ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0)).floor() + Vec3::new(0.5, 0.0, 0.5);
    machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 3));
    let base = origin.floor().as_ivec3() + IVec3::Y * vox(BELT_HEIGHT_M).round() as i32;
    let tall = vox(BLOCK_M - BELT_HEIGHT_M).round() as i32;
    for layer in 0..tall {
        world.set(base + IVec3::Y * layer, sand);
    }
    // A suspended overhang blocks the two top layers in every forward detour; the rest of the
    // column has room.
    let snag = tall - 2;
    for x in -2..=2 {
        for y in snag..=tall {
            for z in 1..=2 {
                world.set(base + IVec3::new(x, y, z), stone);
            }
        }
    }
    // Two ticks: one belt step.
    for _ in 0..2 {
        machines.tick(&mut world);
    }
    for layer in 0..snag {
        let cell = base + IVec3::Y * layer;
        assert_eq!(world.get(cell), AIR, "layer {layer} under the snag did not move");
        assert_eq!(world.get(cell + IVec3::Z), sand, "layer {layer} did not ride with the bottom grain");
    }
    for layer in snag..tall {
        assert_eq!(world.get(base + IVec3::Y * layer), sand, "snagged layer {layer} moved into the overhang");
    }
    let reach = IVec3::splat(12);
    assert_eq!(count_in_box(&world, base - reach, base + reach, |m| m == sand), tall as usize, "sand lost or duplicated");
}

#[test]
fn elevators_are_at_least_three_blocks_tall() {
    assert_eq!(MachineKind::Elevator.default_length_m(), ELEVATOR_MIN_BLOCKS as f32 * BLOCK_M);
    let world = small_world(640);
    let machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    let dragged = machines.line_placements(&row(MachineKind::Elevator, origin, Quat::IDENTITY, IVec3::Y, 2));
    assert!((dragged[0].length_m - ELEVATOR_MIN_BLOCKS as f32 * BLOCK_M).abs() < 1e-4);
    let mut short = Placement::new(MachineKind::Elevator, origin, Quat::IDENTITY);
    short.length_m = BLOCK_M;
    let height = machines.bounds(&short).half_extents.y * 2.0 * voxel_m();
    assert!((height - ELEVATOR_MIN_BLOCKS as f32 * BLOCK_M).abs() < 1e-4, "height {height}");
}

#[test]
fn right_angle_snap_picks_the_nearest_grid_pose() {
    let near = snap_right_angles(Quat::from_rotation_y(80f32.to_radians()) * Quat::from_rotation_x(10f32.to_radians()));
    assert!(near.dot(Quat::from_rotation_y(90f32.to_radians())).abs() > 0.9999);
    let tipped = snap_right_angles(Quat::from_rotation_z(100f32.to_radians()));
    assert!(tipped.dot(Quat::from_rotation_z(90f32.to_radians())).abs() > 0.9999);
}

#[test]
fn drill_facing_an_elevator_feeds_its_buckets_directly() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.25);
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
    let (front, rotation) = machines.output_block(drill).unwrap();
    let mut lift = Placement::new(MachineKind::Elevator, front, rotation);
    lift.length_m = 4.0 * BLOCK_M;
    let elevator = machines.place(&mut world, lift).unwrap();
    let (head_out, head_rot) = machines.output_block(elevator).unwrap();
    let out = (head_out + head_rot * Vec3::Y * vox(0.1)).floor().as_ivec3();
    let reach = IVec3::splat(vox(0.3) as i32);
    let granular = |world: &World| count_in_box(world, out - reach, out + reach, |m| world.materials().is_granular(m));
    let before = granular(&world);
    for _ in 0..900 {
        machines.tick(&mut world);
    }
    let body = (origin + Vec3::Y * vox(BLOCK_M * 0.5)).floor().as_ivec3();
    let status = machines.describe(&world, body).unwrap();
    assert!(granular(&world) > before, "nothing came out of the elevator head; drill: {status}");
    // The elevator boot covers the rig's outlet, yet the rig was not blocked: it dug. (It backs
    // up in the end only because nothing clears the elevator's own outlet here.)
    assert!(!status.contains("depth 0.0"), "{status}");
}

#[test]
fn a_settled_pile_rides_the_belt_whole_with_sand_physics_running() {
    let mut world = small_world(640);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let mut machines = system(&world);
    let origin = (ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0)).floor() + Vec3::new(0.5, 0.0, 0.5);
    machines.place_line(&mut world, &row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::Z, 24));
    let base = origin.floor().as_ivec3() + IVec3::Y * vox(BELT_HEIGHT_M).round() as i32;
    let layers = vox(BLOCK_M - BELT_HEIGHT_M).round() as i32;
    for y in 0..layers {
        for z in 10..18 {
            // Keep the fixture inside the current 0.5 m belt footprint.
            for x in -1..=1 {
                world.set(base + IVec3::new(x, y, z), sand);
            }
        }
    }
    // Give landing grains time to contact the moving belt.
    let mut sim = vi_sim::GranularSim::new(&world);
    for _ in 0..120 {
        machines.tick(&mut world);
        sim.step(&mut world);
    }
    let layer = |world: &World, y: i32| {
        let (mut sum, mut n) = (0i64, 0i64);
        for z in -10..140 {
            for x in -5..=5 {
                if world.get(base + IVec3::new(x, y, z)) == sand {
                    sum += z as i64;
                    n += 1;
                }
            }
        }
        (n, sum as f32 / n.max(1) as f32)
    };
    let before: Vec<_> = (0..layers).map(|y| layer(&world, y)).collect();
    assert!(before[layers as usize - 2].0 > 0, "fixture: the settled heap must keep upper layers");
    let ticks = 40;
    for _ in 0..ticks {
        sim.step(&mut world);
        machines.tick(&mut world);
    }
    // Riding the belt does not wake the heap: no layer slumps, every layer advances at belt speed.
    let travel = BELT_SPEED / voxel_m() * ticks as f32 / 30.0;
    for y in 0..layers {
        let ((n0, z0), (n1, z1)) = (before[y as usize], layer(&world, y));
        assert_eq!(n1, n0, "layer {y} lost or gained grains: the heap slumped on the belt");
        assert!(z1 - z0 > travel * 0.8, "layer {y} moved {:.1} of {travel:.1} voxels", z1 - z0);
    }
}

#[test]
fn belts_tilted_against_the_lattice_never_let_sand_through_their_bed() {
    let mut leaks = Vec::new();
    for direction in [Vec3::new(0.30, 1.0, 0.17), Vec3::new(-0.45, 1.0, 0.25), Vec3::new(0.6, 1.0, -0.4)] {
        for (yaw, pitch, roll) in [(0.0, 8.0, 0.0), (30.0, -6.0, 5.0), (60.0, 12.0, -9.0), (200.0, 0.0, 14.0)] {
            let mut world = small_world(640);
            let sand = world.materials().require("anorthosite_sand").unwrap();
            let mut machines = system(&world);
            let dir = Vec3::from(direction).normalize();
            let surface = world.center() + dir * (world.generator().surface_radius(dir) + vox(3.0));
            let up = world.up_at(surface);
            let level = basis_rotation(up, Quat::from_axis_angle(up, f32::to_radians(yaw)) * up.any_orthonormal_vector());
            let rotation = level * Quat::from_rotation_x(f32::to_radians(pitch)) * Quat::from_rotation_z(f32::to_radians(roll));
            let (built, _) = machines.place_line(&mut world, &row(MachineKind::Conveyor, surface, rotation, IVec3::Z, 6));
            assert_eq!(built.len(), 6);
            let to_world = |l: Vec3| surface + rotation * (l / voxel_m());
            let to_local = |w: Vec3| rotation.inverse() * (w - surface) * voxel_m();
            // A heap three layers deep over the first two blocks, inside the walls.
            let (half, wall) = (BLOCK_M * 0.5, 2.0 * voxel_m());
            for iz in 0..20 {
                for ix in 0..((BLOCK_M - 2.0 * wall) / voxel_m()) as i32 {
                    for iy in 0..3 {
                        let l = Vec3::new(-half + wall + (ix as f32 + 0.5) * voxel_m(), BELT_HEIGHT_M + (iy as f32 + 0.5) * voxel_m(), -half + (iz as f32 + 0.5) * voxel_m());
                        let c = to_world(l).floor().as_ivec3();
                        if world.get(c) == AIR {
                            world.set(c, sand);
                        }
                    }
                }
            }
            // A grain through the bed shows up right under it, away from the open ends and the
            // walls; grains spilling off an end fall clear of that band. The band is sampled on
            // the belt's own grid; a set keeps each cell once.
            let band: Vec<IVec3> = {
                let mut cells = std::collections::BTreeSet::new();
                let step = voxel_m() * 0.5;
                let mut z = -half + 0.15;
                while z < 5.5 * BLOCK_M - 0.15 {
                    let mut x = -half + wall;
                    while x < half - wall {
                        for y in [-0.025, -0.075, -0.125] {
                            let c = to_world(Vec3::new(x, y, z)).floor().as_ivec3();
                            let l = to_local(c.as_vec3() + Vec3::splat(0.5));
                            if l.y < 0.0 && l.y > -0.15 && l.x.abs() < half - wall {
                                cells.insert((c.x, c.y, c.z));
                            }
                        }
                        x += step;
                    }
                    z += step;
                }
                cells.into_iter().map(|(x, y, z)| IVec3::new(x, y, z)).collect()
            };
            let under = |world: &World| band.iter().filter(|&&c| world.get(c) == sand).count();
            let mut sim = vi_sim::GranularSim::new(&world);
            let mut below = 0;
            for _ in 0..200 {
                sim.step(&mut world);
                machines.tick(&mut world);
                below += under(&world);
            }
            if below > 0 {
                leaks.push(format!("dir {direction}, yaw {yaw}, pitch {pitch}, roll {roll}: {below} grain-ticks under the bed"));
            }
        }
    }
    assert!(leaks.is_empty(), "sand through belt beds with sand physics running:\n{}", leaks.join("\n"));
}

#[test]
fn a_tilted_elevator_feeding_a_belt_from_behind_keeps_both_walls_closed() {
    for (pitch, roll) in [(0.0, 0.0), (0.0, 12.0), (-12.0, 6.0), (10.0, -15.0)] {
        let mut world = small_world(640);
        let mut machines = system(&world);
        let foot = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.3);
        let rotation = Quat::from_rotation_y(0.7) * Quat::from_rotation_x(f32::to_radians(pitch)) * Quat::from_rotation_z(f32::to_radians(roll));
        let mut lift = Placement::new(MachineKind::Elevator, foot, rotation);
        lift.length_m = 8.0 * BLOCK_M;
        let elevator = machines.place(&mut world, lift).unwrap();
        let (start, rot) = machines.output_block(elevator).unwrap();
        let (built, refused) = machines.place_line(&mut world, &row(MachineKind::Conveyor, start, rot, IVec3::Z, 2));
        assert_eq!((built.len(), refused), (2, None));
        // The head feeds the belt over its back end, not over a side: both side walls stay.
        let bed = (start + rot * Vec3::Y * vox(BELT_HEIGHT_M * 0.5)).floor().as_ivec3();
        let status = machines.describe(&world, bed).unwrap();
        assert!(status.contains("left wall, right wall"), "pitch {pitch}, roll {roll}: {status}");
    }
}

#[test]
#[ignore]
fn launch_site_block_count() {
    let mut world = moon_world(2560);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    let started = std::time::Instant::now();
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    eprintln!("built {} machines in {:.2} s", machines.count(), started.elapsed().as_secs_f32());
}

#[test]
fn closed_buildings_cannot_be_built_and_the_first_block_costs_ten() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    assert_eq!(machines.credits, 100.0);
    for kind in [MachineKind::Platform, MachineKind::Conveyor, MachineKind::Elevator, MachineKind::Drill] {
        assert!(!machines.building_unlocked(kind), "{kind:?} should start closed");
        let result = machines.place_paid(&mut world, Placement::new(kind, origin, Quat::IDENTITY));
        assert_eq!(result, Err(PlaceError::Locked), "{kind:?} was built while closed");
    }
    assert_eq!(machines.credits, 100.0, "a refused building must not cost anything");
    assert_eq!(machines.count(), 0);
    unlock_foundation(&mut machines);
    assert!(machines.building_unlocked(MachineKind::Platform));
    machines.place_paid(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
    assert_eq!(machines.credits, 90.0);
}

#[test]
fn building_prices_follow_the_config_and_a_line_is_priced_before_it_is_built() {
    let world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let price = |kind: MachineKind| machines.line_cost(&row(kind, origin, Quat::IDENTITY, IVec3::X, 1));
    assert_eq!(price(MachineKind::Platform), 10.0);
    assert_eq!(price(MachineKind::Conveyor), 50.0);
    assert_eq!(price(MachineKind::Drill), 1000.0);
    assert_eq!(machines.line_cost(&row(MachineKind::Conveyor, origin, Quat::IDENTITY, IVec3::X, 7)), 350.0);
    let mut elevator = row(MachineKind::Elevator, origin, Quat::IDENTITY, IVec3::ZERO, 1);
    elevator.height_m = 3.0;
    assert_eq!(machines.line_cost(&elevator), 600.0, "100 per block of height: 6 blocks");
}

#[test]
fn a_line_stops_when_money_runs_out_and_only_built_blocks_are_paid() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    unlock_foundation(&mut machines);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let spec = row(MachineKind::Platform, origin, Quat::IDENTITY, IVec3::X, 4);
    assert_eq!(machines.line_cost(&spec), 40.0);
    machines.credits = 30.0;
    let (built, refused) = machines.place_line_paid(&mut world, &spec);
    assert_eq!(built.len(), 3, "30 credits buy three foundations");
    assert_eq!(refused, Some(PlaceError::InsufficientCredits));
    assert_eq!(machines.credits, 0.0);
    // Overlapping blocks are not paid for either.
    let mut again = system(&world);
    again.grant_everything();
    again.credits = 2000.0;
    let first = again.place_paid(&mut world, Placement::new(MachineKind::Drill, origin + Vec3::Z * vox(40.0), Quat::IDENTITY)).unwrap();
    let overlapping = again.place_paid(&mut world, Placement::new(MachineKind::Drill, origin + Vec3::Z * vox(40.0), Quat::IDENTITY));
    assert_eq!(overlapping, Err(PlaceError::Overlap));
    assert_eq!(again.credits, 1000.0, "a refused placement was charged");
    let _ = first;
}

#[test]
fn demolishing_returns_what_was_paid_and_free_objects_return_nothing() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    unlock_foundation(&mut machines);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let paid_cell = origin + Vec3::Y * vox(BLOCK_M * 0.5);
    machines.place_paid(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
    assert_eq!(machines.credits, 90.0);
    assert!(machines.remove_at(&mut world, paid_cell.floor().as_ivec3()));
    assert_eq!(machines.credits, 100.0, "the full price comes back");
    // A scenario block is free and gives nothing back; no money can be farmed from it.
    let free_origin = origin + Vec3::X * vox(5.0);
    machines.place(&mut world, Placement::new(MachineKind::Platform, free_origin, Quat::IDENTITY)).unwrap();
    assert_eq!(machines.credits, 100.0);
    assert!(machines.remove_at(&mut world, (free_origin + Vec3::Y * vox(BLOCK_M * 0.5)).floor().as_ivec3()));
    assert_eq!(machines.credits, 100.0, "a free object paid out on removal");
}

#[test]
fn the_launch_site_gives_no_money_and_cannot_be_removed() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    let pad_cell = (origin + Vec3::new(vox(3.95), -vox(0.1), 0.0)).floor().as_ivec3();
    assert!(!machines.remove_at(&mut world, pad_cell));
    assert_eq!(machines.credits, 100.0);
}

#[test]
fn compressor_model_has_no_voxel_hull_and_old_saves_are_migrated() {
    let mut world = small_world(128);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let rotation = Quat::from_rotation_y(0.3);
    let placement = Placement::new(MachineKind::Compressor, origin, rotation);
    let bounds = machines.bounds(&placement);
    let id = machines.place(&mut world, placement).unwrap();
    let inside = bounds.center.floor().as_ivec3();
    let other = (bounds.center + rotation * Vec3::X * vox(0.5)).floor().as_ivec3();
    assert_eq!(world.get(inside), AIR);
    assert_eq!(machines.model_colliders().count(), 1);
    let hit = machines.raycast_model(bounds.center + rotation * Vec3::Z * vox(5.0), rotation * Vec3::NEG_Z, vox(10.0)).unwrap();
    assert_eq!(machines.target_machine(hit.cell).unwrap().0, id);
    assert!(machines.inventory_at(hit.cell).is_some());
    assert_eq!(machines.place(&mut world, placement), Err(PlaceError::Overlap));

    let saved = machines.save_state();
    let hull = world.materials().require("machine_hull").unwrap();
    let sand = world.materials().require("regolith").unwrap();
    // A partially cleared old hull must migrate even if its centre is already empty.
    world.set(other, hull);
    machines.restore_state(&mut world, saved);
    assert_eq!(world.get(other), AIR);
    assert_eq!(machines.target_machine(hit.cell).unwrap().0, id);
    assert!(machines.inventory_at(hit.cell).is_some());
    world.set(inside, sand);
    assert!(machines.remove_at(&mut world, hit.cell));
    assert_eq!(world.get(inside), sand);
    assert_eq!(machines.model_colliders().count(), 0);
}

#[test]
fn compressor_conserves_mass_and_restores_its_partial_inventory() {
    let mut world = small_world(128);
    let materials = world.materials().clone();
    let loose = materials.require("regolith").unwrap();
    let dense = materials.compressed(loose).unwrap();
    assert_eq!(materials.get(dense).density, materials.get(loose).density * 3.0);
    assert_eq!(materials.get(dense).price, materials.get(loose).price * 3.0);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let id = machines.place(&mut world, Placement::new(MachineKind::Compressor, origin, Quat::IDENTITY)).unwrap();
    let cell = (origin + Vec3::Y * vox(1.0)).floor().as_ivec3();
    assert_eq!(machines.inventory_add(id, loose, 7, &materials), 7);
    let mass_before = machines.cargo(&materials).iter().map(|c| c.mass_kg).sum::<f64>();
    for _ in 0..6 { machines.tick(&mut world); }
    let inv = machines.inventory_at(cell).unwrap();
    assert_eq!(inv.input.get(&loose), Some(&1));
    assert_eq!(inv.output.get(&dense), Some(&2));
    assert!((machines.cargo(&materials).iter().map(|c| c.mass_kg).sum::<f64>() - mass_before).abs() < 1e-5);
    assert!(!machines.remove_at(&mut world, cell));
    let serialized = ron::to_string(&machines.save_state()).unwrap();
    let saved = ron::from_str(&serialized).unwrap();
    let mut restored = system(&world);
    restored.restore_state(&mut world, saved);
    assert_eq!(restored.inventory_take(id, dense, 1), 1);
    assert_eq!(restored.inventory_take(id, loose, 5), 1);
    assert_eq!(restored.inventory_take(id, dense, 5), 1);
    assert!(restored.remove_at(&mut world, cell));
}

#[test]
fn compressed_rocket_cargo_counts_as_three_and_keeps_boundary_value() {
    let mut world = small_world(128);
    let materials = world.materials().clone();
    let loose = materials.require("regolith").unwrap();
    let dense = materials.compressed(loose).unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    machines.place(&mut world, Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY)).unwrap();
    let cell = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    machines.set_quota_voxels(5);
    assert_eq!(machines.load_rocket_at(&materials, cell, loose, 1), 1);
    assert_eq!(machines.load_rocket_at(&materials, cell, dense, 100), 2);
    assert_eq!(machines.load_rocket_at(&materials, cell, dense, 1), 0);
    let status = machines.rocket().unwrap();
    assert_eq!(status.requirements[0].material, dense);
    assert_eq!(status.requirements[0].loaded, 7);
    assert_eq!(status.requirements[0].required, 5);
    assert_eq!(status.value, 7.0);
}

#[test]
fn drill_buffer_remains_accessible_and_fully_drains_when_output_is_free() {
    let mut world = small_world(128);
    let materials = world.materials().clone();
    let sand = materials.require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(2.0);
    let id = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
    let cell = (origin + Vec3::Y).floor().as_ivec3();
    assert_eq!(machines.inventory_add(id, sand, 5, &materials), 5);
    assert_eq!(machines.inventory_at(cell).unwrap().output[&sand], 5);
    assert_eq!(machines.inventory_take(id, sand, 2), 2);
    for _ in 0..9 { machines.tick(&mut world); }
    assert!(machines.inventory_at(cell).unwrap().output.is_empty());
    let (output, _) = machines.output_block(id).unwrap();
    let center = output.floor().as_ivec3();
    let reach = IVec3::splat(vox(BLOCK_M * 0.5) as i32);
    assert_eq!(count_in_box(&world, center - reach, center + reach, |m| m == sand), 3);
}

#[test]
fn compressor_upgrades_scale_throughput_and_preserve_mass() {
    for (level, expected) in [(1, 2), (2, 4), (3, 8), (4, 16)] {
        let mut world = small_world(128);
        let materials = world.materials().clone();
        let loose = materials.require("regolith").unwrap();
        let dense = materials.compressed(loose).unwrap();
        let mut machines = system(&world);
        let mut campaign = machines.campaign().clone();
        campaign.building_levels.insert(MachineKind::Compressor, level);
        machines.set_campaign(campaign);
        let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
        let id = machines.place(&mut world, Placement::new(MachineKind::Compressor, origin, Quat::IDENTITY)).unwrap();
        let cell = (origin + Vec3::Y * vox(1.0)).floor().as_ivec3();
        assert_eq!(machines.inventory_add(id, loose, 60, &materials), 60);
        let mass_before: f64 = machines.cargo(&materials).iter().map(|c| c.mass_kg).sum();
        for _ in 0..6 { machines.tick(&mut world); }
        let inventory = machines.inventory_at(cell).unwrap();
        assert_eq!(inventory.output[&dense], expected, "level {level}");
        assert_eq!(inventory.input[&loose], 60 - expected * 3);
        let mass_after: f64 = machines.cargo(&materials).iter().map(|c| c.mass_kg).sum();
        assert!((mass_after - mass_before).abs() < 1e-5, "level {level}");
    }
}

#[test]
fn routes_join_a_drill_to_a_lift_and_the_lift_to_a_rocket_bay() {
    let mut world = small_world(640);
    let mut sim = vi_sim::GranularSim::new(&world);
    let mut machines = system(&world);
    machines.grant_everything();
    machines.set_quota_voxels(1000);

    let drill_origin = ground_point(&world, IVec3::ZERO);
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, drill_origin, Quat::IDENTITY)).unwrap();
    let start = machines.ports().into_iter().find(|p| p.machine == drill && p.kind == PortKind::Output).unwrap().pose;
    let mut lift = Placement::new(MachineKind::Elevator, start.origin + Vec3::new(vox(3.0), 0.0, vox(4.0)), Quat::IDENTITY);
    lift.length_m = 2.0;
    let elevator = machines.place(&mut world, lift).unwrap();

    let foot = machines.ports().into_iter()
        .filter(|p| p.machine == elevator && p.kind == PortKind::Input)
        .min_by(|a, b| a.pose.origin.distance(start.origin).total_cmp(&b.pose.origin.distance(start.origin)))
        .unwrap();
    let path = machines.plan_route(&world, start, foot.pose, true, true).expect("no route from the drill to the lift");
    assert!(path.len() >= 3);
    assert!(path.last().unwrap().origin.distance(foot.pose.origin) < 1e-3);
    let (built, refused) = machines.place_path_exact(&mut world, &path);
    assert_eq!((built.len(), refused), (path.len(), None));

    let head = machines.ports().into_iter().find(|p| p.machine == elevator && p.kind == PortKind::Output).unwrap().pose;
    let rocket = Placement::new(MachineKind::Rocket, head.origin + Vec3::new(vox(2.0), 0.0, vox(6.0)), Quat::IDENTITY);
    let rocket_id = machines.place(&mut world, rocket).unwrap();
    let bay = machines.ports().into_iter()
        .filter(|p| p.machine == rocket_id && p.kind == PortKind::Input)
        .min_by(|a, b| a.pose.origin.distance(head.origin).total_cmp(&b.pose.origin.distance(head.origin)))
        .unwrap();
    let path = machines.plan_route(&world, head, bay.pose, true, true).expect("no route from the lift to the rocket");
    let (built, refused) = machines.place_path_exact(&mut world, &path);
    assert_eq!((built.len(), refused), (path.len(), None));

    for _ in 0..1500 {
        sim.step(&mut world);
        machines.tick(&mut world);
    }
    let collected: u32 = machines.rocket_contents().values().sum();
    assert!(collected > 100, "the rocket collected only {collected} voxels through the routed belts");
}

#[test]
fn a_sloped_route_lifts_a_drill_s_output_up_to_a_raised_rocket_bay() {
    let mut world = small_world(640);
    let mut sim = vi_sim::GranularSim::new(&world);
    let mut machines = system(&world);
    machines.grant_everything();
    machines.set_quota_voxels(1000);

    let drill_origin = ground_point(&world, IVec3::ZERO);
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, drill_origin, Quat::IDENTITY)).unwrap();
    let start = machines.ports().into_iter().find(|p| p.machine == drill && p.kind == PortKind::Output).unwrap().pose;
    // The bay stands 1 m above the drill's output, 8 m away: a gentle climb.
    let rocket = Placement::new(MachineKind::Rocket, start.origin + Vec3::new(vox(2.0), vox(1.0), vox(9.0)), Quat::IDENTITY);
    let rocket_id = machines.place(&mut world, rocket).unwrap();
    let bay = machines.ports().into_iter()
        .filter(|p| p.machine == rocket_id && p.kind == PortKind::Input)
        .min_by(|a, b| a.pose.origin.distance(start.origin).total_cmp(&b.pose.origin.distance(start.origin)))
        .unwrap();
    let path = machines.plan_route(&world, start, bay.pose, true, true).expect("no sloped route");
    assert!(path.iter().any(|p| (p.rotation * Vec3::Z).y > 0.05), "no cell leans up the slope");
    assert!(path.windows(2).all(|w| w[1].origin.y >= w[0].origin.y - 1e-4));
    let (built, refused) = machines.place_path_exact(&mut world, &path);
    assert_eq!((built.len(), refused), (path.len(), None));

    for _ in 0..2400 {
        sim.step(&mut world);
        machines.tick(&mut world);
    }
    let collected: u32 = machines.rocket_contents().values().sum();
    assert!(collected > 50, "only {collected} voxels climbed the sloped belt into the rocket");
}

#[test]
fn foundation_aim_stacks_on_the_middle_and_continues_beside_the_border() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    machines.place(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
    let top = |dx: f32, dz: f32| origin + Vec3::new(vox(dx), vox(PLATFORM_HEIGHT_M), vox(dz));
    let cell = |p: Vec3| (p - Vec3::Y * 0.5).floor().as_ivec3();
    let aim = |p: Vec3, normal: IVec3| machines.platform_aim(&world, cell(p), p, normal).unwrap();

    let middle = aim(top(1.0, -1.0), IVec3::Y);
    assert!(middle.stacked);
    assert!((middle.origin - (origin + Vec3::Y * vox(PLATFORM_HEIGHT_M))).length() < 1e-3);

    let border = aim(top(2.0, 0.5), IVec3::Y);
    assert!(!border.stacked);
    assert!((border.origin - (origin + Vec3::X * vox(PLATFORM_M))).length() < 1e-3);

    let side = aim(origin + Vec3::new(vox(-PLATFORM_M * 0.5), vox(0.5), 0.0), IVec3::NEG_X);
    assert!(!side.stacked);
    assert!((side.origin - (origin - Vec3::X * vox(PLATFORM_M))).length() < 1e-3);
}

#[test]
fn drills_stand_on_the_moon_and_not_on_a_foundation() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    machines.place(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
    let on_deck = origin + Vec3::Y * vox(PLATFORM_HEIGHT_M);
    assert_eq!(machines.place(&mut world, Placement::new(MachineKind::Drill, on_deck, Quat::IDENTITY)), Err(PlaceError::OnFoundation));
    let beside = origin + Vec3::X * vox(PLATFORM_M * 2.0);
    assert!(machines.place(&mut world, Placement::new(MachineKind::Drill, beside, Quat::IDENTITY)).is_ok());
}

/// Averaged ground around the world's top, sampled the way the build tool does.
fn flat_scene() -> (World, MachineSystem, BuildSurface, Vec3) {
    let world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    let ground = ground_point(&world, IVec3::ZERO);
    let surface = machines.sample_build_surface(&world, ground + Vec3::Y * vox(2.0), vox(25.0)).expect("terrain to average");
    (world, machines, surface, ground)
}

fn single(kind: MachineKind, origin: Vec3) -> LineSpec {
    LineSpec { kind, origin, rotation: Quat::IDENTITY, step: IVec3::ZERO, count: 1, height_m: kind.default_length_m() }
}

#[test]
fn foundations_are_five_metres_wide_and_old_ones_keep_their_ten() {
    let world = small_world(640);
    let machines = system(&world);
    let new = machines.bounds(&Placement::new(MachineKind::Platform, Vec3::ZERO, Quat::IDENTITY));
    assert!((new.half_extents.x * 2.0 - vox(5.0)).abs() < 1e-3 && (new.half_extents.z * 2.0 - vox(5.0)).abs() < 1e-3);
    let mut saved = Placement::new(MachineKind::Platform, Vec3::ZERO, Quat::IDENTITY);
    saved.length_m = LEGACY_BLOCK_M;
    assert!((machines.bounds(&saved).half_extents.x * 2.0 - vox(10.0)).abs() < 1e-3);
}

#[test]
fn the_flat_lift_puts_a_buried_box_on_the_averaged_ground_and_leaves_a_resting_one() {
    let (_, machines, surface, ground) = flat_scene();
    // The mean level differs from the highest voxel by the terrain's roughness.
    let level = ground - Vec3::Y * surface.height(ground);
    let resting = single(MachineKind::Container, level + Vec3::Y * vox(0.3));
    assert_eq!(machines.line_lift_flat(&surface, &resting), 0.0);
    let buried = single(MachineKind::Container, level - Vec3::Y * vox(0.3));
    let lift = machines.line_lift_flat(&surface, &buried);
    // A flat box sits on a curved ground: its corners clear it a little before the middle does.
    assert!((lift - 0.3).abs() < 0.08, "lifted {lift} m");
}

#[test]
fn the_flat_check_sees_neighbours_without_reading_voxels() {
    let (world, mut machines, surface, ground) = flat_scene();
    let mut world_copy = world;
    machines.place(&mut world_copy, Placement::new(MachineKind::Container, ground, Quat::IDENTITY)).unwrap();
    let on_top = single(MachineKind::Container, ground);
    assert_eq!(machines.check_line_flat(&world_copy, &surface, &on_top), Err(PlaceError::Overlap));
    let beside = single(MachineKind::Container, ground + Vec3::X * vox(3.0));
    assert_eq!(machines.check_line_flat(&world_copy, &surface, &beside), Ok(()));
    // Flush against it is a seam, not an overlap.
    let flush = single(MachineKind::Container, ground + Vec3::X * vox(2.0));
    assert_eq!(machines.check_line_flat(&world_copy, &surface, &flush), Ok(()));
    // Foundations may cross buildings, with a warning.
    let deck = single(MachineKind::Platform, ground + Vec3::Y * vox(0.5));
    assert_eq!(machines.check_line_flat(&world_copy, &surface, &deck), Ok(()));
    assert!(machines.line_soft_overlap_flat(&deck));
    assert!(!machines.line_soft_overlap_flat(&beside));
}

#[test]
fn foundation_legs_reach_fifteen_metres_and_no_further() {
    let (mut world, mut machines, surface, ground) = flat_scene();
    let deck = single(MachineKind::Platform, ground + Vec3::Y * vox(8.0));
    assert_eq!(machines.check_line_flat(&world, &surface, &deck), Ok(()));
    // The same deck over ground that lies 20 m below it.
    let deep = BuildSurface::at_level(world.center(), ground, vox(25.0), (ground - world.center()).length() - vox(12.0));
    assert_eq!(machines.check_line_flat(&world, &deep, &deck), Err(PlaceError::NoFoundation));

    // A foundation stacked on another stands on it, however far down the ground is.
    machines.place(&mut world, Placement::new(MachineKind::Platform, deck.origin, Quat::IDENTITY)).unwrap();
    let stacked = single(MachineKind::Platform, deck.origin + Vec3::Y * vox(PLATFORM_HEIGHT_M));
    assert_eq!(machines.check_line_flat(&world, &deep, &stacked), Ok(()));
}

#[test]
fn the_real_placement_refuses_legs_over_fifteen_metres() {
    let (mut world, mut machines, _, ground) = flat_scene();
    let origin = ground + Vec3::Y * vox(9.0);
    // Dig a pit under the deck: the legs now have to reach 9 m + 7 m.
    for z in -40..40 {
        for x in -40..40 {
            for y in 0..70 {
                world.set((ground + Vec3::new(x as f32, -(y as f32) - 1.0, z as f32)).floor().as_ivec3(), AIR);
            }
        }
    }
    assert_eq!(machines.place(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)), Err(PlaceError::NoFoundation));
    // Lower, the legs need 3 m + 7 m and reach the pit floor.
    let low = ground + Vec3::Y * vox(3.0);
    assert!(machines.place(&mut world, Placement::new(MachineKind::Platform, low, Quat::IDENTITY)).is_ok());
}

#[test]
fn averaging_ignores_buildings_standing_on_the_ground() {
    let (mut world, mut machines, before, ground) = flat_scene();
    machines.place(&mut world, Placement::new(MachineKind::Platform, ground + Vec3::Y * vox(3.0), Quat::IDENTITY)).unwrap();
    let after = machines.sample_build_surface(&world, ground + Vec3::Y * vox(2.0), vox(25.0)).unwrap();
    assert!((after.height(ground + Vec3::Y * vox(1.0)) - before.height(ground + Vec3::Y * vox(1.0))).abs() < 0.2);
}

/// Cost of the belt-tool preview: port snapping plus route search among many buildings.
/// Run with `cargo test -p vi_machines --release route_preview_cost -- --ignored --nocapture`.
#[test]
#[ignore]
fn route_preview_cost() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    let side = 14;
    for ix in 0..side {
        for iz in 0..side {
            let origin = ground_point(&world, IVec3::new((ix as f32 * vox(6.0)) as i32 - 60, 0, (iz as f32 * vox(6.0)) as i32 - 60));
            let _ = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY));
        }
    }
    let t = std::time::Instant::now();
    let ports = machines.ports();
    println!("ports: {} in {:?}", ports.len(), t.elapsed());
    let start = ports.iter().find(|p| p.kind == PortKind::Output).unwrap().pose;
    let probe = start.origin + Vec3::new(vox(40.0), 0.0, vox(30.0));
    let t = std::time::Instant::now();
    let near = machines.nearest_port(&world, probe, vox(3.0), PortKind::Input);
    println!("nearest_port: {:?} in {:?}", near.is_some(), t.elapsed());
    for (label, dx, dz) in [("near", 20.0, 10.0), ("far", 150.0, 120.0), ("beyond", 400.0, 400.0)] {
        let end = route::Pose { origin: start.origin + Vec3::new(vox(dx), 0.0, vox(dz)), rotation: start.rotation };
        let t = std::time::Instant::now();
        let result = machines.plan_route(&world, start, end, true, false);
        println!("plan_route {label}: {:?} in {:?}", result.as_ref().map(|p| p.len()), t.elapsed());
    }
    let mut calls = 0u32;
    let end = route::Pose { origin: start.origin + Vec3::new(vox(30.0), 0.0, vox(30.0)), rotation: start.rotation };
    let t = std::time::Instant::now();
    let walled = route::plan(start, end, true, false, BLOCK_M / voxel_m(), &mut |_| { calls += 1; true });
    println!("walled-in {:?}: {calls} blocked() calls in {:?}", walled.err(), t.elapsed());
    // Worst case: the goal is walled in, so the search covers its whole detour area.
    let cell = BLOCK_M / voxel_m();
    let goal = start.origin + Vec3::new(1.0, 0.0, 40.0) * 0.0 + start.rotation * Vec3::new(0.0, 0.0, 40.0 * cell);
    let end = route::Pose { origin: goal, rotation: start.rotation };
    let mut calls = 0u32;
    let t = std::time::Instant::now();
    let walled = route::plan(start, end, true, false, cell, &mut |pose| { calls += 1; (pose.origin - goal).length() < 3.0 * cell });
    println!("enclosed goal {:?}: {calls} blocked() calls in {:?}", walled.err(), t.elapsed());
    let mut real = 0u32;
    let t = std::time::Instant::now();
    let walled = route::plan(start, end, true, false, cell, &mut |pose| { real += 1; let _ = machines.belt_cell_free(&world, pose); (pose.origin - goal).length() < 3.0 * cell });
    println!("enclosed goal with real belt_cell_free {:?}: {real} calls in {:?}", walled.err(), t.elapsed());
    let near_end = route::Pose { origin: start.origin + Vec3::new(vox(20.0), 0.0, vox(10.0)), rotation: start.rotation };
    for label in ["free", "real"] {
        let mut calls = 0u32;
        let t = std::time::Instant::now();
        let planned = route::plan(start, near_end, true, false, cell, &mut |pose| { calls += 1; label == "real" && !machines.belt_cell_free(&world, pose) });
        println!("near route ({label}): {:?} cells, {calls} blocked() calls in {:?}", planned.map(|p| p.len()), t.elapsed());
    }
}
