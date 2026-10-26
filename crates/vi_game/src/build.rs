//! Where the build tool puts a block, and rows of blocks dragged out from it.
//!
//! Every building is one block. A press picks the first block, the drag follows the crosshair
//! along one of that block's axes, and the release builds the whole row. Blocks stand up along
//! local gravity unless they snap onto an existing building, and can be placed in the air.

use glam::{IVec3, Quat, Vec3};
use vi_machines::{gravity_rotation, LineSpec, MachineKind, MachineSystem, BLOCK_M, MAX_LINE_BLOCKS};
use vi_world::{RayHit, World};

/// Distance in front of the eye a block goes when nothing is under the crosshair, metres.
pub const AIR_BUILD_M: f32 = 3.0;
/// Maximum correction towards a free face-adjacent slot, metres; outside it placement is free.
const SNAP_NEAR_M: f32 = 0.2;
/// Heading step of the gravity-aligned default orientation, degrees.
const YAW_STEP_DEG: f32 = 15.0;

/// First block of the row being dragged.
#[derive(Clone, Copy, Debug)]
pub struct LineStart {
    pub kind: MachineKind,
    pub origin: Vec3,
    pub rotation: Quat,
}

/// Origin and rotation of the block under the crosshair. Aiming at a building puts the block
/// against the aimed face on that building's grid, and aiming next to one puts it on the
/// nearest free place of that grid. Otherwise the block stands along local
/// gravity, turned towards the view and then by the player's `adjust`: on the aimed ground,
/// out from an aimed wall or ceiling, or [`AIR_BUILD_M`] ahead in the air.
pub fn aim_block(world: &World, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, adjust: Quat) -> (Vec3, Quat) {
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    let half = BLOCK_M * 0.5 / voxel_m;
    let upright = |at: Vec3| {
        let up = world.up_at(at);
        (up, gravity_rotation(up, look, YAW_STEP_DEG.to_radians()) * adjust)
    };
    if let Some(hit) = hit {
        if let Some(snapped) = machines.snap_to_building(hit.cell, hit.point, hit.normal) {
            return snapped;
        }
    }
    let reach = hit.map_or(crate::game::REACH_M / voxel_m, |hit| hit.distance);
    if let Some(snapped) = machines.snap_along_ray(eye, look, reach) {
        return snapped;
    }
    if let Some(hit) = hit {
        let (up, rotation) = upright(hit.point);
        let normal = hit.normal.as_vec3();
        let origin = if normal.dot(up) > 0.7 { hit.point } else { hit.point + normal * half - up * half };
        if let Some(snapped) = machines.snap_near(origin + up * half, SNAP_NEAR_M / voxel_m) {
            return snapped;
        }
        return (origin, rotation);
    }
    let center = eye + look.normalize_or_zero() * (AIR_BUILD_M / voxel_m);
    if let Some(snapped) = machines.snap_near(center, SNAP_NEAR_M / voxel_m) {
        return snapped;
    }
    let (up, rotation) = upright(center);
    (center - up * half, rotation)
}

/// Row from `start` towards the crosshair: along whichever axis of the first block the view
/// ray passes closest to, as far as the ray's closest point on that axis.
pub fn line_to(start: LineStart, height_m: f32, eye: Vec3, look: Vec3) -> LineSpec {
    let block = BLOCK_M / vi_core::units::WORLD_VOXEL_SIZE_M;
    let center = start.origin + start.rotation * Vec3::Y * (block * 0.5);
    let look = look.normalize_or_zero();
    let reach = (MAX_LINE_BLOCKS - 1) as f32;
    let mut best = (f32::MAX, IVec3::Z, 0.0f32);
    for axis in [IVec3::X, IVec3::Y, IVec3::Z] {
        let dir = start.rotation * axis.as_vec3();
        let w = eye - center;
        let along = look.dot(dir);
        let denom = 1.0 - along * along;
        if denom < 1e-4 {
            continue;
        }
        let (dw, lw) = (dir.dot(w), look.dot(w));
        let (mut t, mut s) = ((along * dw - lw) / denom, (dw - along * lw) / denom);
        if t < 0.0 {
            t = 0.0;
            s = dw;
        }
        let distance = (eye + look * t).distance(center + dir * s);
        if distance < best.0 {
            best = (distance, axis, (s / block).round().clamp(-reach, reach));
        }
    }
    let (_, axis, blocks) = best;
    let (step, count) = if blocks == 0.0 { (IVec3::ZERO, 1) } else { (axis * blocks.signum() as i32, blocks.abs() as usize + 1) };
    LineSpec { kind: start.kind, origin: start.origin, rotation: start.rotation, step, count, height_m }
}

#[cfg(test)]
mod tests {
    use vi_machines::Placement;
    use vi_world::test_util::small_world;

    use crate::tools::{Tool, ToolInput, Toolbelt};

    use super::*;

    fn vox(m: f32) -> f32 {
        m / vi_core::units::WORLD_VOXEL_SIZE_M
    }

    fn scene() -> (World, MachineSystem, Vec3) {
        let world = small_world(96);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + vox(1.0));
        (world, machines, origin)
    }

    #[test]
    fn free_placement_keeps_the_aimed_position_and_player_rotation() {
        let (world, machines, origin) = scene();
        let eye = origin + Vec3::new(0.37, vox(2.0), 0.19);
        let look = Vec3::new(0.2, 0.1, 1.0).normalize();
        let adjust = Quat::from_rotation_z(0.3);
        let center = eye + look * vox(AIR_BUILD_M);
        let up = world.up_at(center);
        let (placed, rotation) = aim_block(&world, &machines, None, eye, look, adjust);
        assert!(placed.distance(center - up * vox(BLOCK_M * 0.5)) < 1e-3);
        let expected = gravity_rotation(up, look, YAW_STEP_DEG.to_radians()) * adjust;
        assert!(rotation.dot(expected).abs() > 0.9999);

        let point = origin + Vec3::new(0.37, 0.0, 0.19);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        let (placed, _) = aim_block(&world, &machines, Some(&hit), eye, -Vec3::Y, adjust);
        assert!(placed.distance(point) < 1e-3, "free placement moved off the aimed point");
    }

    #[test]
    fn aiming_beside_a_distant_rotated_block_joins_its_grid() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_y(0.37) * Quat::from_rotation_z(0.2);
        machines.place(&mut world, Placement::new(MachineKind::Hopper, origin, rotation)).unwrap();
        let expected = origin + rotation * Vec3::X * vox(BLOCK_M);
        let center = expected + rotation * Vec3::Y * vox(BLOCK_M * 0.5);
        let look = rotation * Vec3::Z;
        let eye = center - look * vox(6.0);
        let (placed, q) = aim_block(&world, &machines, None, eye, look, Quat::IDENTITY);
        assert!(placed.distance(expected) < 1e-3, "missed the adjacent grid slot: {placed} vs {expected}");
        assert!(q.dot(rotation).abs() > 0.9999);

        // A background surface does not take the ghost away from the empty neighbour cell.
        let point = eye + look * vox(10.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::NEG_Z, point, distance: vox(10.0), material: vi_core::AIR };
        let (placed, _) = aim_block(&world, &machines, Some(&hit), eye, look, Quat::IDENTITY);
        assert!(placed.distance(expected) < 1e-3);
    }

    #[test]
    fn tall_elevator_does_not_capture_free_placement_metres_away() {
        let (mut world, mut machines, origin) = scene();
        let mut elevator = Placement::new(MachineKind::Elevator, origin, Quat::IDENTITY);
        elevator.length_m = 8.0;
        machines.place(&mut world, elevator).unwrap();
        let point = origin + Vec3::new(vox(2.0) + 0.37, vox(4.0), 0.19);
        let eye = point + Vec3::Y * vox(2.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        let (placed, _) = aim_block(&world, &machines, Some(&hit), eye, -Vec3::Y, Quat::IDENTITY);
        assert!(placed.distance(point) < 1e-3, "a distant tower pulled free placement onto its grid");
    }

    #[test]
    fn foreground_surface_hides_grid_and_out_of_reach_blocks_stay_free() {
        let (mut world, mut machines, origin) = scene();
        machines.place(&mut world, Placement::new(MachineKind::Hopper, origin, Quat::IDENTITY)).unwrap();
        let center = origin + Vec3::new(vox(BLOCK_M), vox(BLOCK_M * 0.5), 0.0);
        let eye = center - Vec3::Z * vox(6.0);
        let point = eye + Vec3::Z * vox(2.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::NEG_Z, point, distance: vox(2.0), material: vi_core::AIR };
        let (placed, _) = aim_block(&world, &machines, Some(&hit), eye, Vec3::Z, Quat::IDENTITY);
        let half = vox(BLOCK_M * 0.5);
        let expected = point - Vec3::Z * half - world.up_at(point) * half;
        assert!(placed.distance(expected) < 1e-3, "a foreground surface failed to occlude the grid");

        let eye = center - Vec3::Z * vox(crate::game::REACH_M + 1.0);
        let (placed, _) = aim_block(&world, &machines, None, eye, Vec3::Z, Quat::IDENTITY);
        let free_center = eye + Vec3::Z * vox(AIR_BUILD_M);
        assert!(placed.distance(free_center - world.up_at(free_center) * half) < 1e-3);
    }

    #[test]
    fn preview_and_click_place_the_same_snapped_block() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_y(0.37) * Quat::from_rotation_z(0.2);
        machines.place(&mut world, Placement::new(MachineKind::Hopper, origin, rotation)).unwrap();
        let center = origin + rotation * Vec3::new(vox(BLOCK_M), vox(BLOCK_M * 0.5), 0.0);
        let look = rotation * Vec3::Z;
        let eye = center - look * vox(6.0);
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Hopper);
        let preview = tools.build_line(&world, &machines, None, eye, look).unwrap();
        let expected = machines.line_bounds(&preview);
        assert_eq!(preview.count, 1);
        assert!(machines.check_line_quick(&world, &preview).is_ok());
        let press = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, look, press, 1.0 / 30.0);
        tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / 30.0);
        assert_eq!(machines.count(), 2, "the previewed block was not built: {:?}", tools.message);
        assert!(tools.line_start.is_none());
        assert!(machines.visuals(1.0).iter().any(|v| {
            v.obb.center.distance(expected.center) < 1e-3
                && v.obb.half_extents.distance(expected.half_extents) < 1e-3
                && v.obb.rotation.dot(expected.rotation).abs() > 0.9999
        }), "the built block differs from the preview");
    }

    #[test]
    fn a_row_started_freely_can_align_to_an_existing_grid_during_the_drag() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_y(0.43) * Quat::from_rotation_z(0.2);
        machines.place(&mut world, Placement::new(MachineKind::Hopper, origin, rotation)).unwrap();
        let target = origin + rotation * Vec3::X * vox(BLOCK_M);
        let free_center = target + rotation * Vec3::new(vox(5.18 * BLOCK_M), vox(0.69 * BLOCK_M), vox(0.23 * BLOCK_M));
        let free_eye = free_center + Vec3::Y * vox(AIR_BUILD_M);
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Conveyor);
        let free = tools.build_line(&world, &machines, None, free_eye, Vec3::NEG_Y).unwrap();
        assert!(free.origin.distance(target) > vox(2.0));
        let press = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, free_eye, Vec3::NEG_Y, press, 1.0 / 30.0);
        let start = tools.line_start.unwrap();

        let look = rotation * Vec3::Z;
        let eye = target + rotation * Vec3::Y * vox(BLOCK_M * 0.5) - look * vox(3.0);
        let aligned = tools.build_line(&world, &machines, None, eye, look).unwrap();
        assert!(aligned.rotation.dot(rotation).abs() > 0.9999, "the row kept its original free orientation");
        assert_eq!(aligned.step, IVec3::NEG_X);
        assert_eq!(aligned.count, 6);
        let end = aligned.origin + aligned.rotation * aligned.step.as_vec3() * vox((aligned.count - 1) as f32 * BLOCK_M);
        assert!(end.distance(target) < 1e-3, "the row's end missed the existing grid");
        let placements = machines.line_placements(&aligned);
        for p in &placements {
            let grid = rotation.inverse() * (p.origin - origin) / vox(BLOCK_M);
            assert!(grid.distance(grid.round()) < 1e-3, "a block is off the reference grid: {grid}");
            assert!((p.rotation * Vec3::Z).distance(rotation * Vec3::NEG_X) < 1e-3, "the belts must run towards the joined grid");
        }
        assert!(machines.check_line_quick(&world, &aligned).is_ok());

        // Moving the aim away restores the original free anchor, without accumulating drift.
        let away = tools.build_line(&world, &machines, None, eye, -look).unwrap();
        assert!(away.origin.distance(start.origin) < 1e-3);
        assert!(away.rotation.dot(start.rotation).abs() > 0.9999);
        let again = tools.build_line(&world, &machines, None, eye, look).unwrap();
        assert!(again.origin.distance(aligned.origin) < 1e-3);
        assert_eq!(again.count, aligned.count);

        tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / 30.0);
        assert_eq!(machines.count(), placements.len() + 1, "the aligned row did not build: {:?}", tools.message);
        assert!(tools.line_start.is_none());
        let visuals = machines.visuals(1.0);
        for p in placements {
            let expected = machines.bounds(&p);
            assert!(visuals.iter().any(|v| {
                v.obb.center.distance(expected.center) < 1e-3
                    && v.obb.half_extents.distance(expected.half_extents) < 1e-3
                    && v.obb.rotation.dot(expected.rotation).abs() > 0.9999
            }), "a placed belt differs from the aligned preview");
        }
    }
}
