use glam::{IVec3, Quat, Vec3};
use vi_core::AIR;
use vi_world::test_util::{moon_world, small_world};
use vi_world::VoxelWorld;

use crate::*;
use crate::machines::BUILD_LINE_STAGGER_TICKS;

pub(crate) fn voxel_m() -> f32 {
    vi_core::units::WORLD_VOXEL_SIZE_M
}

pub(crate) fn system(world: &VoxelWorld) -> MachineSystem {
    MachineSystem::new(world.materials()).unwrap()
}

/// Opens foundations the way the game does, with a reward card.
fn unlock_foundation(machines: &mut MachineSystem) {
    let mut campaign = machines.campaign().clone();
    campaign.grant(Reward::Building(MachineKind::Platform));
    machines.set_campaign(campaign);
}

/// Ground point (top face centre of the highest solid voxel) straight up from the centre.
pub(crate) fn ground_point(world: &VoxelWorld, offset_xz: IVec3) -> Vec3 {
    let column = world.center().as_ivec3() + offset_xz;
    let mut y = world.size_voxels() - 1;
    while y > 0 && world.get(IVec3::new(column.x, y, column.z)) == AIR {
        y -= 1;
    }
    Vec3::new(column.x as f32 + 0.5, (y + 1) as f32, column.z as f32 + 0.5)
}

/// Levels a square of terrain around `centre` to the plane `y = top` (voxels), so a building rests
/// on it flat whatever the moon's curvature and roughness. `half_m` is half the square's side.
pub(crate) fn level_ground(world: &mut VoxelWorld, centre: Vec3, half_m: f32, top: f32) {
    let rock = world.get((Vec3::new(centre.x, top, centre.z) - Vec3::Y * 3.0).floor().as_ivec3());
    assert_ne!(rock, AIR, "no rock to level with");
    let half = vox(half_m).ceil() as i32;
    let (cx, cz, top) = (centre.x.floor() as i32, centre.z.floor() as i32, top.floor() as i32);
    for z in cz - half..=cz + half {
        for x in cx - half..=cx + half {
            for y in top - 40..top {
                world.set(IVec3::new(x, y, z), rock);
            }
            for y in top..top + 60 {
                world.set(IVec3::new(x, y, z), AIR);
            }
        }
    }
}

/// Voxels covering `metres`.
pub(crate) fn vox(metres: f32) -> f32 {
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

fn count_in_box(world: &VoxelWorld, lo: IVec3, hi: IVec3, pred: impl Fn(vi_core::MaterialId) -> bool) -> usize {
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
#[cfg(any())] // Helper retained for the factory load test.
fn load_belt(world: &mut VoxelWorld, origin: Vec3, material: vi_core::MaterialId) -> usize {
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
#[cfg(any())] // Helper retained for the factory load test.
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
fn rotated_container_keeps_model_collision_and_ownership_without_voxel_hull() {
    let mut world = small_world(640);
    let hull = world.materials().require("machine_hull").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(1.0);
    let rotation = Quat::from_rotation_y(30f32.to_radians()) * Quat::from_rotation_x(15f32.to_radians());
    let placement = Placement::new(MachineKind::Container, origin, rotation);
    let id = machines.place(&mut world, placement).unwrap();

    let r = vox(5.0) as i32;
    let c = origin.as_ivec3();
    let hull_cells = |w: &VoxelWorld| count_in_box(w, c - IVec3::splat(r), c + IVec3::splat(r), |m| m == hull);
    // Containers have a dedicated oriented model collider; they do not fill the
    // voxel field with an additional invisible box. Ownership still prevents
    // overlapping construction and supports selection and demolition.
    assert_eq!(hull_cells(&world), 0);
    let bounds = machines.bounds(&placement);
    let colliders: Vec<_> = machines.model_colliders().collect();
    assert_eq!(colliders.len(), 1);
    assert!(colliders[0].center.abs_diff_eq(bounds.center, 0.001));
    assert!(colliders[0].half_extents.abs_diff_eq(Vec3::new(vox(1.0), vox(1.0), vox(2.5)), 0.001));
    assert!(colliders[0].rotation.dot(rotation).abs() > 0.999);
    let eye = bounds.center + rotation * Vec3::Z * vox(5.0);
    let hit = machines.raycast_model(eye, rotation * Vec3::NEG_Z, vox(10.0)).unwrap();
    assert_eq!(machines.target_machine(hit.cell).unwrap().0, id);
    let body = (origin + rotation * Vec3::Y * vox(0.25)).floor().as_ivec3();
    assert_eq!(machines.target_machine(body).unwrap().0, id);
    assert_eq!(machines.place(&mut world, placement), Err(PlaceError::Overlap));
    assert!(machines.remove_at(&mut world, body));
    assert_eq!(hull_cells(&world), 0);
    assert_eq!(machines.model_colliders().count(), 0);
    assert!(machines.target_machine(body).is_none());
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
    assert!((bounds.half_extents * 2.0 - Vec3::new(vox(6.6), vox(13.9), vox(6.5))).length() < 0.001);
    let id = machines.place(&mut world, p).unwrap();
    let hull = world.materials().require("machine_hull").unwrap();
    let inside = origin + rotation * Vec3::new(vox(0.7), vox(2.0), vox(1.1));
    assert_eq!(world.get(inside.floor().as_ivec3()), AIR);
    assert_eq!(machines.model_colliders().count(), 1);
    let eye = bounds.center + rotation * Vec3::Z * vox(5.0);
    let hit = machines.raycast_model(eye, rotation * Vec3::NEG_Z, vox(10.0)).unwrap();
    assert_eq!(machines.target_machine(hit.cell).unwrap().0, id);
    let (output, _) = machines.output_block(id).unwrap();
    assert!(output.distance(origin + rotation * Vec3::Z * vox(3.25 + 0.5)) < 0.001);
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
fn drill_preview_and_build_reject_a_rig_buried_past_the_limit() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    let ground = ground_point(&world, IVec3::ZERO);
    level_ground(&mut world, ground, 6.0, ground.y);
    // Cover half the height of the current model across the entire footprint.
    let regolith = world.materials().require("regolith").unwrap();
    let shelf = vox(MachineKind::Drill.size_m(0.0).y * 0.5).round() as i32;
    for z in -38..=38 {
        for x in -38..=38 {
            for y in 0..shelf {
                world.set(IVec3::new(ground.x.floor() as i32 + x, ground.y as i32 + y, ground.z.floor() as i32 + z), regolith);
            }
        }
    }
    let placement = Placement::new(MachineKind::Drill, ground, Quat::IDENTITY);
    let spec = row(MachineKind::Drill, ground, Quat::IDENTITY, IVec3::ZERO, 1);
    assert_eq!(machines.check_line_exact(&world, &spec), Err(PlaceError::TooMuchTerrain));
    assert_eq!(machines.place_paid(&mut world, placement), Err(PlaceError::TooMuchTerrain));
    // Autolift stops at the limit, and the row it picks is accepted.
    let lifted = machines.line_above_terrain(&world, &spec);
    assert!(lifted.origin.y > ground.y);
    assert_eq!(machines.check_line_exact(&world, &lifted), Ok(()));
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
#[cfg(any())] // Retained for adaptation after transport removal.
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
fn machine_budget_processes_one_ready_rocket_per_tick() {
    let mut world = small_world(640);
    let sand = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let near = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    let far = near + Vec3::Z * vox(8.0);
    for origin in [near, far] {
        machines.place(&mut world, Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY)).unwrap();
        let cell = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
        assert_eq!(machines.load_rocket_at(world.materials(), cell, sand, 1), 1);
    }
    let budget = MachineBudget { max_machines: 1 };
    for _ in 0..30 {
        machines.tick_budgeted(&mut world, near, budget);
        assert!(machines.stats.processed <= 1);
    }
    assert_eq!(machines.stats.deferred, 1);
    assert_eq!(machines.credits, 102.0, "both sales must settle exactly once");
}

#[test]
fn machine_snapshots_keep_inventory_and_geometry_independent() {
    let mut world = small_world(640);
    let sand = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    // Keep the pickup volume clear of natural regolith.
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(DECK_HEIGHT_M + 0.5);
    machines.place(&mut world, Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY)).unwrap();
    let block = origin + Vec3::X * vox(ROCKET_HALF_M + PLATFORM_M * 0.5 + 0.5);
    machines.place(&mut world, Placement::new(MachineKind::Platform, block, Quat::IDENTITY)).unwrap();
    let cell = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    assert_eq!(machines.load_rocket_at(world.materials(), cell, sand, 1), 1);
    machines.tick(&mut world);
    let mut snapshot = machines.clone();
    let mut other_world = world.simulation_snapshot();
    assert_eq!(snapshot.load_rocket_at(other_world.materials(), cell, sand, 1), 1);
    snapshot.tick(&mut other_world);
    assert!(machines.rocket_contents().is_empty());
    assert!(snapshot.rocket_contents().is_empty());
    assert_eq!(snapshot.credits, machines.credits + 1.0);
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
            let reach = vox(DRILL_BORE_M * 0.5).ceil() as i32;
            // Put a thin loose deposit and an undrillable floor under each auger.
            for offset in DRILL_HEAD_OFFSETS_M {
                let base = (origin + offset / voxel_m()).floor().as_ivec3();
                for z in -reach..=reach {
                    for x in -reach..=reach {
                        for depth in 1..=layers + 1 {
                            let material = if depth <= layers { sand } else { barrier };
                            world.set(base + IVec3::new(x, -depth, z), material);
                        }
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
                // Inspect the 1 m output port, excluding the deposit below the wider bore.
                let reach = IVec3::splat(vox(0.5).ceil() as i32);
                let min = output - IVec3::new(reach.x, 0, reach.z);
                assert_eq!(count_in_box(&world, min, output + reach, |m| m == sand), 0);
                assert!(machines.inventory_take(rig, sand, 1) == 1,
                    "{kind:?}, {layers} layers: no material reached storage");
            }
        }
    }
}

#[test]
fn rotated_drill_mines_both_heads_into_one_buffer_and_leaves_the_center_intact() {
    let mut world = small_world(128);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(4.0);
    let rotation = Quat::from_rotation_y(0.61) * Quat::from_rotation_x(0.23);
    let to_world = |local: Vec3| origin + rotation * local / voxel_m();
    let cell_at = |local: Vec3| to_world(local).floor().as_ivec3();
    let sand = world.materials().require("regolith").unwrap();
    let rock = world.materials().require("breccia").unwrap();
    let rubble = world.materials().get(rock).fracture_product;
    let barrier = world.materials().require("machine_hull").unwrap();
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, rotation)).unwrap();

    // Keep the cutters in an isolated shallow layer so only the seeded resources can be mined.
    let slab_center = cell_at(Vec3::NEG_Y * 0.35);
    for z in -37..=37 {
        for y in -15..=15 {
            for x in -37..=37 {
                let cell = slab_center + IVec3::new(x, y, z);
                let local = rotation.inverse() * ((cell.as_vec3() + Vec3::splat(0.5) - origin) * voxel_m());
                if (-0.55..=-0.25).contains(&local.y) {
                    world.set(cell, barrier);
                }
            }
        }
    }

    let first_layer = Vec3::NEG_Y * (voxel_m() * 0.5);
    let left = cell_at(first_layer + DRILL_HEAD_OFFSETS_M[0]);
    let right = cell_at(first_layer + DRILL_HEAD_OFFSETS_M[1]);
    let center = cell_at(first_layer);
    assert!(world.set(left, sand));
    assert!(world.set(right, rock));
    assert!(world.set(center, sand));

    for _ in 0..60 {
        machines.tick(&mut world);
    }

    assert_eq!(world.get(left), AIR);
    assert_eq!(world.get(right), AIR);
    assert_eq!(world.get(center), sand);
    assert_eq!(world.grain_count(), 0, "drilled rock never became a flying grain");
    let body = cell_at(Vec3::Y * 0.5);
    let output = machines.inventory_at(body).unwrap().output;
    assert_eq!(output.len(), 2);
    assert_eq!(output.get(&sand), Some(&1));
    assert_eq!(output.get(&rubble), Some(&1));
    assert_eq!(machines.campaign().production.drilled, 2, "each head earns one unit, including a chip caught by the auger");
    assert_eq!(machines.inventory_take(drill, sand, 1), 1);
    assert_eq!(machines.inventory_take(drill, rubble, 1), 1);
}

#[test]
fn tilted_drill_keeps_its_output_inside() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.25);
    let rotation = Quat::from_rotation_y(30f32.to_radians()) * Quat::from_rotation_x(15f32.to_radians());
    let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, rotation)).unwrap();
    let (front, rot) = machines.output_block(drill).unwrap();
    // The output layer rests on the bed of the slot in front, not on top of it.
    let center = (front + rot * Vec3::Y * vox(0.1)).floor().as_ivec3();
    let extent = IVec3::splat(vox(0.3) as i32);
    let granular = |world: &VoxelWorld| count_in_box(world, center - extent, center + extent, |m| world.materials().is_granular(m));
    // The slot reaches the ground, whose loose surface counts too.
    let before = granular(&world);
    for _ in 0..30 {
        machines.tick(&mut world);
    }
    assert_eq!(granular(&world), before, "tilted drill spilled material");
    let body = (origin + rotation * Vec3::Y * vox(0.5)).floor().as_ivec3();
    assert!(!machines.inventory_at(body).unwrap().output.is_empty());
}

/// Removes nearly the moon's whole pull (as far as the ledger's block softening allows).
fn hollow_out(world: &mut VoxelWorld) {
    let mass = world.body().intact_mass_kg();
    let center = world.center();
    world.body_mut().add_mass(center, -mass);
    world.body_mut().tick(0.0);
}

/// Ticks `machines` until the first rocket is in `phase`; panics after `limit` ticks.
fn tick_until(machines: &mut MachineSystem, world: &mut VoxelWorld, phase: RocketPhase, limit: usize) {
    for _ in 0..limit {
        if machines.rocket().unwrap().phase == phase {
            return;
        }
        machines.tick(world);
    }
    panic!("rocket stuck in {:?}, expected {phase:?}", machines.rocket().unwrap().phase);
}

/// Highest solid voxel face (world y) in the columns under a `half_m` square around `floor`.
fn column_tops(world: &VoxelWorld, floor: Vec3, half_m: f32) -> (f32, f32) {
    let n = vox(half_m).round() as i32;
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for dz in -n..n {
        for dx in -n..n {
            let column = floor.floor().as_ivec3() + IVec3::new(dx, 0, dz);
            let mut y = world.size_voxels() - 1;
            while y > 0 && world.get(IVec3::new(column.x, y, column.z)) == AIR { y -= 1; }
            lo = lo.min((y + 1) as f32);
            hi = hi.max((y + 1) as f32);
        }
    }
    (lo, hi)
}

#[test]
fn crater_site_leaves_the_terrain_untouched_and_hovers_within_a_metre() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let floor = ground_point(&world, IVec3::ZERO);
    let half = platform_edge_m(PAD_PLATFORM_M) * 0.5 + 6.0;
    let n = vox(half).round() as i32;
    let sample = |world: &VoxelWorld, machines: &MachineSystem| -> Vec<_> {
        let c = floor.floor().as_ivec3();
        (-n..n).step_by(3).flat_map(|dx| (-n..n).step_by(3).flat_map(move |dz| (-12..40).map(move |dy| IVec3::new(c.x + dx, c.y + dy, c.z + dz))))
            .map(|cell| if machines.describe(world, cell).is_some() { AIR } else { world.get(cell) }).collect()
    };
    let before = sample(&world, &machines);
    let (low, high) = column_tops(&world, floor, platform_edge_m(PAD_PLATFORM_M) * 0.5);
    machines.place_crater_capsule_site(&mut world, floor, Quat::IDENTITY).unwrap();
    assert!(before == sample(&world, &machines), "terrain outside the foundation and the capsule changed");

    // Foundation bottom over the highest floor voxel under it: 0..=1 m.
    let (origin, _) = machines.cargo_capsule_placement().unwrap();
    let underside = origin.y - vox(PLATFORM_HEIGHT_M);
    let gap_m = (underside - high) * voxel_m();
    assert!((0.0..=1.0).contains(&gap_m), "gap to the highest floor voxel {gap_m} m");
    assert!((underside - low) * voxel_m() <= 1.0 + 1e-3 + (high - low) * voxel_m(), "gap to the lowest floor voxel");
}

#[test]
fn starting_site_is_a_standard_foundation_with_only_the_capsule_model_collider() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let floor = ground_point(&world, IVec3::ZERO);
    machines.place_crater_capsule_site(&mut world, floor, Quat::IDENTITY).unwrap();
    machines.finish_capsule_descent();
    let (origin, _) = machines.cargo_capsule_placement().unwrap();
    assert_eq!(machines.count(), 2, "the capsule and exactly one Foundation");
    let bodies: Vec<_> = machines.launch_site_colliders().collect();
    assert_eq!(bodies.len(), 4, "only the capsule's four hull sections are model colliders");
    for obb in &bodies {
        let local = (obb.center - origin) * voxel_m();
        let half = obb.half_extents * voxel_m();
        assert!(local.x.abs() + half.x <= 1.3 + 1e-3 && local.z.abs() + half.z <= 1.5 + 1e-3, "collider outside the capsule: {local:?} {half:?}");
        assert!(local.y - half.y >= -1e-3 && local.y + half.y <= 2.8 + 1e-3, "collider outside the capsule: {local:?} {half:?}");
    }
    // The Foundation's collider is its voxel hull right under the capsule.
    let under = (origin - Vec3::Y * vox(0.5)).floor().as_ivec3();
    assert_ne!(world.get(under), AIR);
    assert!(machines.describe(&world, under).is_some_and(|d| d.starts_with("Foundation")));
}

#[test]
fn cargo_capsule_intake_mouths_cover_all_four_faces() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let floor = ground_point(&world, IVec3::ZERO);
    machines.place_crater_capsule_site(&mut world, floor, Quat::IDENTITY).unwrap();
    let (origin, rotation) = machines.cargo_capsule_placement().unwrap();
    let receivers = machines.rocket_receivers();
    assert_eq!(receivers.len(), 4);
    for (receiver, expected) in receivers.into_iter().zip([
        Vec3::new(0.0, 1.0, -1.22), Vec3::new(0.0, 1.0, 1.0),
        Vec3::new(-1.14, 1.0, 0.0), Vec3::new(1.14, 1.0, 0.0),
    ]) {
        let local = rotation.inverse() * (receiver - origin) * voxel_m();
        assert!(local.abs_diff_eq(expected, 1e-4), "mouth outside hull face: {local:?}");
    }
}

#[test]
fn fresh_capsule_does_not_sell_untouched_terrain_after_descent() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let floor = ground_point(&world, IVec3::ZERO);
    machines.place_crater_capsule_site(&mut world, floor, Quat::IDENTITY).unwrap();
    machines.finish_capsule_descent();
    let starting_balance = machines.credits;
    for _ in 0..65 {
        machines.tick(&mut world);
    }
    assert_eq!(machines.credits, starting_balance);
}

#[test]
fn launch_deck_is_a_standard_foundation() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let anchor = ground_point(&world, IVec3::ZERO);
    let origin = machines.launch_site_origin(&world, anchor, Quat::IDENTITY);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    assert_eq!(machines.count() - 1, 1, "the deck is one foundation");
    // Foundations are never ticked and never take a budgeted machine slot from the rocket.
    machines.tick_budgeted(&mut world, origin, MachineBudget { max_machines: 1 });
    assert_eq!((machines.stats.processed, machines.stats.deferred), (1, 0));
    assert!(machines.simulation_regions(&world).len() < 64, "every foundation keeps sand awake");
    // A standard Foundation: its hull is voxels, owned by the machine and protected from demolition.
    for x in [-1.0, -0.4, 0.4, 1.0] {
        let below = (origin + Vec3::new(vox(x), -vox(0.15), vox(1.0))).floor().as_ivec3();
        assert_ne!(world.get(below), AIR, "foundation hull at {x} m");
        assert!(machines.describe(&world, below).is_some());
    }
    let deck = (origin + Vec3::new(vox(2.0), -vox(0.15), 0.0)).floor().as_ivec3();
    assert!(!machines.remove_at(&mut world, deck));
}

#[test]
fn rocket_sells_without_waiting_for_an_order_or_flight() {
    let mut world = moon_world(640);
    let material = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(5.0);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    let cell = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    let shipped = world.body().shipped_kg();
    assert_eq!(machines.load_rocket_at(world.materials(), cell, material, 9), 9);
    machines.tick(&mut world);
    assert_eq!(machines.credits, 109.0);
    assert!(world.body().shipped_kg() > shipped);
    assert!(machines.rocket_contents().is_empty());
    assert_eq!(machines.rocket().unwrap().phase, RocketPhase::Loading);
    machines.tick(&mut world);
    assert_eq!(machines.credits, 109.0, "cargo cannot be sold twice");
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
fn rocket_ignores_loose_material_on_the_old_pickup_circle() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(5.0);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    let material = world.materials().require("regolith").unwrap();
    // A pile on the marked circle, at the +z rim.
    let pile = (origin + Vec3::new(0.0, vox(0.5), vox(1.9))).floor().as_ivec3();
    for dx in -2..=2 { for dz in 0..=2 { world.set(pile + IVec3::new(dx, 0, dz), material); } }
    machines.tick(&mut world);
    assert!(machines.rocket_contents().is_empty());
    for dx in -2..=2 { for dz in 0..=2 { assert_eq!(world.get(pile + IVec3::new(dx, 0, dz)), material); } }
    assert!(!world.flights().iter().any(|f| f.tag == vi_world::FLIGHT_TAG_ROCKET));
}

#[test]
fn sales_accept_unrestricted_quantities_without_duplication() {
    let mut world = moon_world(640);
    let material = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(5.0);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    let hull = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    assert_eq!(machines.load_rocket_at(world.materials(), hull, material, 100), 100);
    assert_eq!(machines.load_rocket_at(world.materials(), hull, material, 100), 100);
    machines.tick(&mut world);
    assert_eq!(machines.credits, 300.0);
    assert!(machines.rocket_contents().is_empty());
    assert_eq!(machines.campaign().credit_progress.pending, 1);
}

#[test]
fn rare_material_is_sold_without_a_required_resource() {
    let mut world = moon_world(640);
    let cheese = world.materials().require("cheese_crumbs").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(5.0);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    let cell = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    let price = world.materials().get(cheese).price as f64;
    for round in 1..=4 {
        assert_eq!(machines.load_rocket_at(world.materials(), cell, cheese, 9), 9);
        machines.tick(&mut world);
        assert_eq!(machines.credits, 100.0 + round as f64 * 9.0 * price);
        assert!(machines.rocket_contents().is_empty());
    }
}

#[test]
fn credit_milestones_offer_and_grant_rewards_once() {
    let mut world = moon_world(640);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(5.0);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    let cell = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    assert_eq!(machines.load_rocket_at(world.materials(), cell, regolith, 300), 300);
    machines.tick(&mut world);
    assert_eq!(machines.campaign().credit_progress.pending, 2);
    let reward = machines.campaign().offers[0];
    let mut expected = machines.campaign().clone();
    expected.grant(reward);
    assert!(machines.toggle_reward(0));
    assert_eq!(machines.campaign().credit_progress.pending, 1);
    assert_eq!((machines.campaign().shovel, machines.campaign().pickaxe, machines.campaign().jetpack), (expected.shovel, expected.pickaxe, expected.jetpack));
    assert!(machines.toggle_reward(0));
    assert_eq!(machines.campaign().credit_progress.pending, 0);
    assert!(!machines.toggle_reward(0));
    machines.tick(&mut world);
    assert_eq!(machines.campaign().credit_progress.pending, 0);
}

#[test]
fn rocket_does_not_collect_grains_flying_past_a_bay() {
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
    assert!(machines.rocket_contents().is_empty());
    assert_eq!(world.grain_count(), 2, "the rocket captured flying matter");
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

#[test]
fn drill_keeps_working_beyond_its_old_buffer_limit() {
    let mut world = small_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(0.25);
    machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
    let body = (origin + Vec3::Y * vox(BLOCK_M * 0.5)).floor().as_ivec3();
    for _ in 0..600 {
        machines.tick(&mut world);
    }
    let status = machines.describe(&world, body).unwrap();
    assert!(!status.contains("Backed"), "{status}");
    let before: u32 = machines.inventory_at(body).unwrap().output.values().sum();
    assert!(before > 499);
    for _ in 0..60 { machines.tick(&mut world); }
    let after: u32 = machines.inventory_at(body).unwrap().output.values().sum();
    assert!(after > before);
}

#[test]
fn right_angle_snap_picks_the_nearest_grid_pose() {
    let near = snap_right_angles(Quat::from_rotation_y(80f32.to_radians()) * Quat::from_rotation_x(10f32.to_radians()));
    assert!(near.dot(Quat::from_rotation_y(90f32.to_radians())).abs() > 0.9999);
    let tipped = snap_right_angles(Quat::from_rotation_z(100f32.to_radians()));
    assert!(tipped.dot(Quat::from_rotation_z(90f32.to_radians())).abs() > 0.9999);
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
    let drill_at = ground_point(&world, IVec3::new(0, 0, 40));
    level_ground(&mut world, drill_at, 4.0, drill_at.y);
    let first = again.place_paid(&mut world, Placement::new(MachineKind::Drill, drill_at, Quat::IDENTITY)).unwrap();
    let overlapping = again.place_paid(&mut world, Placement::new(MachineKind::Drill, drill_at, Quat::IDENTITY));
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
    let pad_cell = (origin + Vec3::new(vox(2.4), -vox(0.1), 0.0)).floor().as_ivec3();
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
    assert_eq!(machines.campaign().production.compressed, 2);
    assert_eq!(machines.campaign().production.delivered, 0, "hand loading does not count as rail delivery");
    for _ in 0..6 { machines.tick(&mut world); }
    assert_eq!(machines.campaign().production.compressed, 2, "insufficient input cannot earn output credit");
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
fn compressed_material_is_sold_at_its_full_value() {
    let mut world = small_world(128);
    let materials = world.materials().clone();
    let loose = materials.require("regolith").unwrap();
    let dense = materials.compressed(loose).unwrap();
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO) + Vec3::Y * vox(5.0);
    machines.place(&mut world, Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY)).unwrap();
    let cell = (origin + Vec3::Y * vox(1.5)).floor().as_ivec3();
    assert_eq!(machines.load_rocket_at(&materials, cell, loose, 1), 1);
    assert_eq!(machines.load_rocket_at(&materials, cell, dense, 2), 2);
    machines.tick(&mut world);
    assert_eq!(machines.credits, 100.0 + materials.get(loose).price as f64 + 2.0 * materials.get(dense).price as f64);
    assert!(machines.rocket_contents().is_empty());
}

#[test]
fn drill_buffer_only_drains_on_collection() {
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
    assert_eq!(machines.inventory_at(cell).unwrap().output[&sand], 3);
    let (output, _) = machines.output_block(id).unwrap();
    let center = output.floor().as_ivec3();
    let reach = IVec3::splat(vox(DRILL_BORE_M * 0.5) as i32);
    assert_eq!(count_in_box(&world, center - reach, center + reach, |m| m == sand), 0);
    assert_eq!(machines.inventory_take(id, sand, 3), 3);
    assert!(machines.inventory_at(cell).unwrap().output.is_empty());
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
fn flat_scene() -> (VoxelWorld, MachineSystem, BuildSurface, Vec3) {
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
    let resting = single(MachineKind::Container, level + Vec3::Y * vox(0.45));
    assert_eq!(machines.line_lift_flat(&surface, &resting), 0.0);
    let buried = single(MachineKind::Container, level - Vec3::Y * vox(0.45));
    let lift = machines.line_lift_flat(&surface, &buried);
    // A flat box sits on a curved ground: its corners clear it a little before the middle does.
    assert!((lift - 0.45).abs() < 0.12, "lifted {lift} m");
}

#[test]
fn the_flat_check_sees_neighbours_without_rasterising_buildings() {
    let (world, mut machines, surface, ground) = flat_scene();
    let mut world_copy = world;
    level_ground(&mut world_copy, ground, 12.0, ground.y);
    machines.place(&mut world_copy, Placement::new(MachineKind::Container, ground, Quat::IDENTITY)).unwrap();
    let on_top = single(MachineKind::Container, ground);
    assert_eq!(machines.check_line_flat(&world_copy, &surface, &on_top), Err(PlaceError::Overlap));
    let beside = single(MachineKind::Container, ground + Vec3::X * vox(4.5));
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
#[cfg(any())] // Retained for adaptation after transport removal.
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

/// A flat 16 m square at the world's top.
fn level_scene() -> (VoxelWorld, MachineSystem, Vec3) {
    let mut world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    let ground = ground_point(&world, IVec3::ZERO);
    level_ground(&mut world, ground, 8.0, ground.y);
    (world, machines, ground)
}

#[test]
fn a_building_may_sink_into_the_terrain_by_thirty_percent_of_its_volume() {
    let (world, machines, ground) = level_scene();
    // A container is 2 m tall: 0.5 m is 25% of it, 0.7 m is 35%.
    let shallow = single(MachineKind::Container, ground - Vec3::Y * vox(0.5));
    let deep = single(MachineKind::Container, ground - Vec3::Y * vox(0.7));
    assert_eq!(machines.check_line_exact(&world, &shallow), Ok(()));
    assert_eq!(machines.check_line_exact(&world, &deep), Err(PlaceError::TooMuchTerrain));
}

#[test]
fn autolift_lifts_to_the_buried_limit_and_no_further() {
    let (world, machines, ground) = level_scene();
    let buried = single(MachineKind::Container, ground - Vec3::Y * vox(2.25));
    // 2.25 m under a flat surface; 30% of 2 m may stay below it.
    let lift = machines.line_lift_m(&world, &buried);
    assert!((lift - (2.25 - 0.6)).abs() < 0.03, "lifted {lift} m");
    let lifted = machines.line_above_terrain(&world, &buried);
    assert_eq!(machines.check_line_exact(&world, &lifted), Ok(()));
    assert_eq!(machines.line_lift_m(&world, &lifted), 0.0, "lifting twice must change nothing");
    // A building that already rests within the limit is not moved.
    let resting = single(MachineKind::Container, ground - Vec3::Y * vox(0.4));
    assert_eq!(machines.line_lift_m(&world, &resting), 0.0);
}

#[test]
fn foundations_are_never_autolifted_and_ignore_the_ground_rules() {
    let (world, machines, ground) = level_scene();
    let deck = single(MachineKind::Platform, ground - Vec3::Y * vox(0.8));
    assert_eq!(machines.line_lift_m(&world, &deck), 0.0);
    assert_eq!(machines.line_above_terrain(&world, &deck).origin, deck.origin);
    assert_ne!(machines.check_line_exact(&world, &deck), Err(PlaceError::TooMuchTerrain));
}

#[test]
fn more_than_half_of_the_base_in_the_air_forbids_building() {
    let (mut world, machines, ground) = level_scene();
    // Cut the ground away from z = `edge` onwards; the container spans z = +-2.5 m.
    let cut = |world: &mut VoxelWorld, edge_m: f32| {
        for z in (ground.z + vox(edge_m)).floor() as i32..=(ground.z + vox(6.0)).floor() as i32 {
            for x in -20..=20 {
                for y in 1..=40 {
                    world.set(IVec3::new(ground.x.floor() as i32 + x, ground.y as i32 - y, z), AIR);
                }
            }
        }
    };
    let container = single(MachineKind::Container, ground);
    cut(&mut world, 0.75);
    assert_eq!(machines.check_line_exact(&world, &container), Ok(()), "40% over the edge is allowed");
    cut(&mut world, -0.75);
    assert_eq!(machines.check_line_exact(&world, &container), Err(PlaceError::TooMuchAir));
    // Lifting never helps a base that hangs.
    assert!(machines.check_line_exact(&world, &machines.line_above_terrain(&world, &container)).is_err());
}

#[test]
fn the_flat_check_applies_the_same_ground_rules() {
    let (world, machines, ground) = level_scene();
    let surface = machines.sample_build_surface(&world, ground + Vec3::Y * vox(3.0), vox(15.0)).expect("terrain to average");
    let buried = single(MachineKind::Container, ground - Vec3::Y * vox(1.05));
    assert_eq!(machines.check_line_flat(&world, &surface, &buried), Err(PlaceError::TooMuchTerrain));
    let hovering = single(MachineKind::Container, ground + Vec3::Y * vox(1.5));
    assert_eq!(machines.check_line_flat(&world, &surface, &hovering), Err(PlaceError::TooMuchAir));
    assert_eq!(machines.check_line_flat(&world, &surface, &single(MachineKind::Container, ground)), Ok(()));
}

#[test]
fn a_building_on_a_foundation_counts_as_supported() {
    let (mut world, mut machines, ground) = level_scene();
    let deck_at = ground + Vec3::Y * vox(3.0);
    machines.place(&mut world, Placement::new(MachineKind::Platform, deck_at, Quat::IDENTITY)).unwrap();
    let on_deck = single(MachineKind::Container, deck_at + Vec3::Y * vox(PLATFORM_HEIGHT_M));
    assert_eq!(machines.check_line_exact(&world, &on_deck), Ok(()));
    // The same height beside the foundation hangs in the air.
    let beside = single(MachineKind::Container, deck_at + Vec3::new(vox(8.0), vox(PLATFORM_HEIGHT_M), 0.0));
    assert_eq!(machines.check_line_exact(&world, &beside), Err(PlaceError::TooMuchAir));
}

/// Solid and loose voxels in a box around `centre`; the box is large enough to catch displaced matter.
fn matter_around(world: &VoxelWorld, centre: Vec3) -> (usize, usize) {
    let (cx, cy, cz) = (centre.x as i32, centre.y as i32, centre.z as i32);
    let (mut solid, mut loose) = (0, 0);
    for z in cz - 200..=cz + 200 {
        for y in cy - 40..=cy + 60 {
            for x in cx - 200..=cx + 200 {
                let material = world.get(IVec3::new(x, y, z));
                if material == AIR { continue; }
                if world.materials().is_granular(material) { loose += 1 } else { solid += 1 }
            }
        }
    }
    (solid, loose)
}

#[test]
fn a_building_preserves_solid_terrain_through_restore_and_removal() {
    let (mut world, mut machines, ground) = level_scene();
    let rock = world.materials().id("basalt").expect("basalt material");
    let (gx, gy, gz) = (ground.x.floor() as i32, ground.y.floor() as i32, ground.z.floor() as i32);
    for z in gz - 30..=gz + 30 {
        for x in gx - 30..=gx + 30 {
            for y in gy - 10..gy {
                world.set(IVec3::new(x, y, z), rock);
            }
        }
    }
    // A drill writes no hull voxels, so every voxel that is not air afterwards was there before.
    let spec = single(MachineKind::Drill, ground - Vec3::Y * vox(0.5));
    assert_eq!(machines.check_line_exact(&world, &spec), Ok(()));
    let (solid_before, loose_before) = matter_around(&world, ground);
    let placed = machines.place_line_exact(&mut world, &spec);
    assert_eq!((placed.0.len(), placed.1), (1, None));
    let (solid_after, loose_after) = matter_around(&world, ground);
    assert_eq!((solid_after, loose_after), (solid_before, loose_before));
    let inside = (ground - Vec3::Y * vox(0.25)).floor().as_ivec3();
    assert_eq!(world.get(inside), rock);
    let save = machines.save_state();
    machines.restore_state(&mut world, save);
    assert_eq!(world.get(inside), rock);
    assert!(machines.remove_by_id(&mut world, placed.0[0]));
    assert_eq!(world.get(inside), rock);
}

#[test]
fn buildings_and_launch_site_use_their_source_dimensions() {
    let container_size = Vec3::new(2.0, 2.0, 5.0);
    let compressor_size = Vec3::new(2.6, 3.0, 3.9);
    assert!(MachineKind::Container.size_m(0.5).abs_diff_eq(container_size, 1e-4));
    assert!(MachineKind::Compressor.size_m(0.5).abs_diff_eq(compressor_size, 1e-4));
    assert_eq!(DRILL_MODEL_SCALE, 1.0);
    assert_eq!(PAD_PLATFORM_M, 5.0);
    assert_eq!(MachineKind::Rocket.size_m(0.5), Vec3::new(7.6, 16.1, 7.6));
    assert_eq!(MachineKind::CargoCapsule.size_m(0.5), Vec3::new(2.6, 2.8, 3.0));
    assert_eq!(platform_edge_m(PAD_PLATFORM_M), 5.0);

    // The placement bounds and colliders use the same dimensions.
    let mut world = small_world(256);
    let mut machines = system(&world);
    let floor = ground_point(&world, IVec3::ZERO);
    let container = machines.place(&mut world, Placement::new(MachineKind::Container, floor + Vec3::Y * vox(0.2), Quat::IDENTITY)).unwrap();
    let compressor = machines.place(&mut world, Placement::new(MachineKind::Compressor, floor + Vec3::new(vox(30.0), vox(0.2), 0.0), Quat::IDENTITY)).unwrap();
    let _ = (container, compressor);
    let mut colliders = machines.model_colliders();
    let container_box = colliders.next().expect("the warehouse is a model collider");
    assert!((container_box.half_extents * voxel_m()).abs_diff_eq(container_size * 0.5, 1e-3));
    let compressor_box = colliders.next().expect("the compressor is a model collider");
    assert!((compressor_box.half_extents * voxel_m()).abs_diff_eq(compressor_size * 0.5, 1e-3));
    let container_bounds = machines.bounds(&Placement::new(MachineKind::Container, floor, Quat::IDENTITY));
    assert!((container_bounds.half_extents * voxel_m()).abs_diff_eq(container_size * 0.5, 1e-3));
    let drill = Placement::new(MachineKind::Drill, floor, Quat::IDENTITY);
    let drill_bounds = machines.bounds(&drill);
    assert!((drill_bounds.half_extents.x * voxel_m() - 3.3).abs() < 0.01, "drill footprint {:?}", drill_bounds.half_extents);

    // The crater capsule and its pad are unchanged by the scale.
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let floor = ground_point(&world, IVec3::ZERO);
    machines.place_crater_capsule_site(&mut world, floor, Quat::IDENTITY).unwrap();
    machines.finish_capsule_descent();
    let (origin, _) = machines.cargo_capsule_placement().unwrap();
    let bodies: Vec<_> = machines.launch_site_colliders().collect();
    assert_eq!(bodies.len(), 4);
    for obb in &bodies {
        let local = (obb.center - origin) * voxel_m();
        let half = obb.half_extents * voxel_m();
        assert!(local.x.abs() + half.x <= 1.3 + 1e-3 && local.z.abs() + half.z <= 1.5 + 1e-3 && local.y + half.y <= 2.8 + 1e-3);
    }
}

fn drill_scene() -> (VoxelWorld, MachineSystem, Vec3) {
    let mut world = small_world(640);
    let mut machines = system(&world);
    machines.grant_everything();
    machines.credits = 5000.0;
    let at = ground_point(&world, IVec3::ZERO);
    level_ground(&mut world, at, 4.0, at.y);
    (world, machines, at)
}

fn building_ids(machines: &MachineSystem) -> Vec<u32> {
    machines.buildings_in_progress(0.0).map(|b| b.id).collect()
}

#[test]
fn build_time_grows_with_size_within_one_and_a_half_to_three_seconds() {
    let ticks = |kind: MachineKind| build_ticks_for(kind, kind.default_length_m());
    let all: Vec<u32> = MachineKind::ALL.iter().map(|&k| ticks(k)).collect();
    assert!(all.iter().all(|&t| (45..=90).contains(&t)), "{all:?}");
    assert!(ticks(MachineKind::Compressor) > ticks(MachineKind::Container));
    assert!(ticks(MachineKind::Rocket) >= ticks(MachineKind::Compressor));
}

#[test]
fn a_placed_drill_idles_for_its_build_time_then_works() {
    let (mut world, mut machines, at) = drill_scene();
    let id = machines.place_paid(&mut world, Placement::new(MachineKind::Drill, at, Quat::IDENTITY)).unwrap();
    let expected = build_ticks_for(MachineKind::Drill, MachineKind::Drill.default_length_m());
    assert!(machines.is_building(id));
    assert!(machines.has_machine(MachineKind::Drill));
    assert!(!machines.has_machine(MachineKind::Compressor));
    assert_eq!(machines.model_colliders().count(), 1, "the body stands at once");
    let before = world.get((at + Vec3::Y * vox(1.0)).floor().as_ivec3());
    let _ = before;
    let state_before = machines.state_text(id).unwrap();
    let mut idle = 0;
    while machines.is_building(id) {
        machines.tick(&mut world);
        idle += 1;
        assert!(idle <= expected, "build never ends");
        assert_eq!(machines.vibration_level(at, voxel_m()), if machines.is_building(id) { 0.0 } else { machines.vibration_level(at, voxel_m()) });
    }
    assert_eq!(idle, expected);
    assert_eq!(machines.campaign().production.drilled, 0);
    // Nothing was dug while building: the state equals the fresh one apart from timers.
    let (a, b) = (state_before, machines.state_text(id).unwrap());
    assert_eq!(a, b, "a drill under construction must not change its state");
    for _ in 0..200 { machines.tick(&mut world); }
    let after = machines.state_text(id).unwrap();
    assert_ne!(a, after, "the finished drill digs");
}

#[test]
fn build_progress_rises_monotonically_to_none() {
    let (mut world, mut machines, at) = drill_scene();
    let id = machines.place_paid(&mut world, Placement::new(MachineKind::Drill, at, Quat::IDENTITY)).unwrap();
    let mut last = -1.0_f32;
    let mut steps = 0;
    loop {
        let Some(b) = machines.buildings_in_progress(0.5).find(|b| b.id == id) else { break };
        let model = machines.model_placements(0.5).next().unwrap().build.unwrap();
        assert_eq!(b.progress, model);
        assert!(b.progress >= last && (0.0..1.0).contains(&b.progress));
        assert!(b.size_m.y > 0.0 && b.center.is_finite());
        last = b.progress;
        machines.tick(&mut world);
        steps += 1;
        assert!(steps < 200);
    }
    assert!(last > 0.9);
    assert!(machines.model_placements(0.0).all(|p| p.build.is_none()));
}

#[test]
fn a_building_under_construction_reports_progress_instead_of_its_work_status() {
    let (mut world, mut machines, at) = drill_scene();
    let id = machines.place_paid(&mut world, Placement::new(MachineKind::Drill, at, Quat::IDENTITY)).unwrap();
    let site = machines.buildings_in_progress(0.0).find(|b| b.id == id).unwrap();
    assert_eq!(site.rotation, Quat::IDENTITY);
    let cell = site.center.floor().as_ivec3();
    assert!(machines.is_building_at(cell) && machines.exists(id));
    for _ in 0..10 { machines.tick(&mut world); }
    let text = machines.describe(&world, cell).unwrap();
    let percent = (machines.buildings_in_progress(0.0).next().unwrap().progress * 100.0).round();
    assert!(percent > 0.0 && text.ends_with(&format!(": building, {percent:.0}%")), "{text}");
    assert!(!text.contains("depth") && !text.contains("power"), "no work status while building: {text}");
    while machines.is_building(id) { machines.tick(&mut world); }
    assert!(machines.exists(id) && !machines.describe(&world, cell).unwrap().contains("building"));
    assert!(!machines.exists(id + 1000));
}

#[test]
fn saving_mid_build_keeps_the_remaining_ticks_and_old_saves_load_built() {
    let (mut world, mut machines, at) = drill_scene();
    let id = machines.place_paid(&mut world, Placement::new(MachineKind::Drill, at, Quat::IDENTITY)).unwrap();
    for _ in 0..10 { machines.tick(&mut world); }
    let (left, total) = machines.build_ticks(id).unwrap();
    assert!(left > 0 && left < total);
    let save = machines.save_state();
    let mut restored = system(&world);
    restored.restore_state(&mut world, save.clone());
    assert_eq!(restored.build_ticks(id).unwrap(), (left, total));
    assert!(restored.is_building(id));
    // An old save has neither field.
    let text = ron::to_string(&save).unwrap();
    let strip = |text: String, key: &str| {
        let start = text.find(key).unwrap();
        let end = start + text[start..].find(|c| c == ',' || c == ')').unwrap();
        let end = if text.as_bytes()[end] == b',' { end + 1 } else { end };
        format!("{}{}", &text[..start], &text[end..])
    };
    let old = strip(strip(text, "build_ticks_left:"), "build_ticks_total:");
    assert!(!old.contains("build_ticks"));
    let old_save: MachinesSave = ron::from_str(&old).unwrap();
    let mut loaded = system(&world);
    loaded.restore_state(&mut world, old_save);
    assert!(!loaded.is_building(id));
    assert!(loaded.model_placements(0.0).all(|p| p.build.is_none()));
}

#[test]
fn launch_site_fixed_and_free_buildings_have_no_build_delay() {
    let mut world = moon_world(640);
    let mut machines = system(&world);
    let origin = ground_point(&world, IVec3::ZERO);
    machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
    assert!(building_ids(&machines).is_empty());
    let free = machines.place(&mut world, Placement::new(MachineKind::Container, origin + Vec3::X * vox(30.0), Quat::IDENTITY));
    if let Ok(id) = free { assert!(!machines.is_building(id)); }
    assert!(machines.model_placements(0.0).all(|p| p.build.is_none()));
}

#[test]
fn a_row_of_three_finishes_one_after_another() {
    let (mut world, mut machines, at) = drill_scene();
    machines.credits = 5000.0;
    let spec = row(MachineKind::Platform, at + Vec3::Y * vox(1.0), Quat::IDENTITY, IVec3::X, 3);
    let (built, refused) = machines.place_line_exact(&mut world, &spec);
    assert_eq!((built.len(), refused), (3, None));
    let total = build_ticks_for(MachineKind::Platform, MachineKind::Platform.default_length_m());
    let mut done = Vec::new();
    for tick in 1..=total + 2 * BUILD_LINE_STAGGER_TICKS + 2 {
        machines.tick(&mut world);
        for (i, &id) in built.iter().enumerate() {
            if done.len() == i && !machines.is_building(id) { done.push(tick); }
        }
    }
    assert_eq!(done, vec![total, total + BUILD_LINE_STAGGER_TICKS, total + 2 * BUILD_LINE_STAGGER_TICKS]);
}
