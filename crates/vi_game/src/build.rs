//! Where the build tool puts a block, and rows of blocks dragged out from it.
//!
//! Every building is one block. A press picks the first block, the drag follows the crosshair
//! along one of that block's axes, and the release builds the whole row. Plain blocks dragged
//! over the ground lay a rectangular platform instead. Aiming beside an
//! existing building aligns the whole row to its grid, even after a free start. Blocks stand
//! up along local gravity otherwise, and can be placed in the air.

use glam::{IVec3, Quat, Vec3};
use vi_machines::{dominant_axis, gravity_rotation, snap_right_angles, LineSpec, MachineKind, MachineSystem, BLOCK_M, MAX_LINE_BLOCKS, MAX_PLATFORM_BLOCKS};
use vi_world::{RayHit, World};

/// Distance in front of the eye a block goes when nothing is under the crosshair, metres.
pub const AIR_BUILD_M: f32 = 3.0;
/// Maximum correction towards a free face-adjacent slot, metres; outside it placement is free.
const SNAP_NEAR_M: f32 = 0.2;
/// Heading step of the gravity-aligned default orientation, degrees.
const YAW_STEP_DEG: f32 = 15.0;

/// Original first block of the row being dragged; temporary grid alignment never changes it.
#[derive(Clone, Copy, Debug)]
pub struct LineStart {
    pub kind: MachineKind,
    pub origin: Vec3,
    pub rotation: Quat,
}

/// Block under the crosshair, with an explicit indication that its pose came from a grid.
#[derive(Clone, Copy, Debug)]
pub struct BlockAim {
    pub origin: Vec3,
    pub rotation: Quat,
    pub grid_aligned: bool,
}

/// Shared by the placement ghost, HUD and the actual build on mouse release.
#[derive(Clone, Copy, Debug)]
pub struct BuildPlan {
    pub line: LineSpec,
    pub grid_aligned: bool,
}

/// Whole-block demolition volume in the grid captured on F press.
#[derive(Clone, Copy, Debug)]
pub struct RemoveZone {
    origin: Vec3,
    rotation: Quat,
    end: IVec3,
}

impl RemoveZone {
    pub fn start(world: &World, machines: &MachineSystem, hit: &RayHit, look: Vec3) -> Self {
        let (origin, rotation) = machines.aimed_block(hit.cell, hit.point, hit.normal)
            .unwrap_or_else(|| {
                let rotation = gravity_rotation(world.up_at(hit.point), look, YAW_STEP_DEG.to_radians());
                let face = dominant_axis(rotation.inverse() * hit.normal.as_vec3());
                let half = BLOCK_M * 0.5 / vi_core::units::WORLD_VOXEL_SIZE_M;
                (hit.point - rotation * (face.as_vec3() + Vec3::Y) * half, rotation)
            });
        Self { origin, rotation, end: IVec3::ZERO }
    }

    pub fn update(&mut self, hit: &RayHit) {
        let block = BLOCK_M / vi_core::units::WORLD_VOXEL_SIZE_M;
        // Bias inside the aimed face, using the captured grid even over other buildings.
        let face = dominant_axis(self.rotation.inverse() * hit.normal.as_vec3());
        let local = self.rotation.inverse() * (hit.point - self.origin) - face.as_vec3() * 0.5;
        self.end = (local / block + Vec3::new(0.5, 0.0, 0.5)).floor().as_ivec3();
    }

    pub fn bounds(self) -> vi_machines::Obb {
        let block = BLOCK_M / vi_core::units::WORLD_VOXEL_SIZE_M;
        let min = self.end.min(IVec3::ZERO).as_vec3();
        let max = self.end.max(IVec3::ZERO).as_vec3();
        vi_machines::Obb {
            center: self.origin + self.rotation * ((min + max + Vec3::Y) * (block * 0.5)),
            half_extents: (max - min + Vec3::ONE) * (block * 0.5),
            rotation: self.rotation,
        }
    }
}

/// Origin and rotation of the block under the crosshair. Aiming at a building puts the block
/// against the aimed face on that building's grid, and aiming next to one puts it on the
/// nearest free place of that grid. Otherwise the block stands along local
/// gravity, turned towards the view and then by the player's `adjust`: on the aimed ground,
/// out from an aimed wall or ceiling, or [`AIR_BUILD_M`] ahead in the air.
pub fn aim_block(world: &World, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, adjust: Quat) -> BlockAim {
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    let half = BLOCK_M * 0.5 / voxel_m;
    let upright = |at: Vec3| {
        let up = world.up_at(at);
        (up, gravity_rotation(up, look, YAW_STEP_DEG.to_radians()) * adjust)
    };
    // On a grid the player's turn counts only in right angles, about the block's centre, so the
    // new block still lines up with its neighbours.
    let turn = snap_right_angles(adjust);
    let on_grid = |(origin, rotation): (Vec3, Quat)| {
        let center = origin + rotation * Vec3::Y * half;
        let rotation = rotation * turn;
        BlockAim { origin: center - rotation * Vec3::Y * half, rotation, grid_aligned: true }
    };
    if let Some(hit) = hit {
        if let Some(snapped) = machines.snap_to_building(hit.cell, hit.point, hit.normal) {
            return on_grid(snapped);
        }
    }
    let reach = hit.map_or(crate::game::REACH_M / voxel_m, |hit| hit.distance);
    if let Some(snapped) = machines.snap_along_ray(eye, look, reach) {
        return on_grid(snapped);
    }
    if let Some(hit) = hit {
        let (up, rotation) = upright(hit.point);
        let normal = hit.normal.as_vec3();
        let origin = if normal.dot(up) > 0.7 { hit.point } else { hit.point + normal * half - up * half };
        if let Some(snapped) = machines.snap_near(origin + up * half, SNAP_NEAR_M / voxel_m) {
            return on_grid(snapped);
        }
        return BlockAim { origin, rotation, grid_aligned: false };
    }
    let center = eye + look.normalize_or_zero() * (AIR_BUILD_M / voxel_m);
    if let Some(snapped) = machines.snap_near(center, SNAP_NEAR_M / voxel_m) {
        return on_grid(snapped);
    }
    let (up, rotation) = upright(center);
    BlockAim { origin: center - up * half, rotation, grid_aligned: false }
}

/// Joins the row's aimed end to a neighbouring grid slot. Project the original start onto
/// the nearest axis through that slot and round its length in that grid, so every block
/// lines up and the end stays attached. Keep `start` intact so aiming away restores free drag.
pub fn line_aligned_to(start: LineStart, height_m: f32, target: BlockAim) -> LineSpec {
    let block = BLOCK_M / vi_core::units::WORLD_VOXEL_SIZE_M;
    let first_center = start.origin + start.rotation * Vec3::Y * (block * 0.5);
    let target_center = target.origin + target.rotation * Vec3::Y * (block * 0.5);
    let delta = target.rotation.inverse() * (target_center - first_center) / block;
    let axis = dominant_axis(delta);
    if start.kind.builds_platforms() && axis.y == 0 {
        // Laid out from the aimed slot, so that corner stays attached; the start rounds onto its grid.
        return platform(start.kind, target.origin, target.rotation, -delta.x, -delta.z, height_m);
    }
    let steps = delta.dot(axis.as_vec3()).round().clamp(0.0, (MAX_LINE_BLOCKS - 1) as f32) as usize;
    let step = if steps == 0 { IVec3::ZERO } else { axis };
    LineSpec {
        kind: start.kind,
        origin: target.origin - target.rotation * step.as_vec3() * (steps as f32 * block),
        rotation: target.rotation,
        step,
        count: steps + 1,
        across: IVec3::ZERO,
        rows: 1,
        height_m,
    }
}

/// Platform of plain blocks from `start` to where the view ray meets the ground plane of the
/// first block. `None` when the ray does not come down to that plane, so a drag aimed upwards
/// still raises a column.
pub fn area_to(start: LineStart, height_m: f32, eye: Vec3, look: Vec3) -> Option<LineSpec> {
    if !start.kind.builds_platforms() {
        return None;
    }
    let block = BLOCK_M / vi_core::units::WORLD_VOXEL_SIZE_M;
    let up = start.rotation * Vec3::Y;
    let look = look.normalize_or_zero();
    let down = -look.dot(up);
    if down < 1e-3 {
        return None;
    }
    let t = (eye - start.origin).dot(up) / down;
    if t < 0.0 {
        return None;
    }
    let local = start.rotation.inverse() * (eye + look * t - start.origin) / block;
    Some(platform(start.kind, start.origin, start.rotation, local.x, local.z, height_m))
}

/// Rows along local x and z from the block at `origin` to the one `dx`, `dz` blocks away.
fn platform(kind: MachineKind, origin: Vec3, rotation: Quat, dx: f32, dz: f32, height_m: f32) -> LineSpec {
    let reach = (MAX_PLATFORM_BLOCKS - 1) as f32;
    let (dx, dz) = (dx.round().clamp(-reach, reach) as i32, dz.round().clamp(-reach, reach) as i32);
    LineSpec {
        kind,
        origin,
        rotation,
        step: IVec3::X * dx.signum(),
        count: dx.unsigned_abs() as usize + 1,
        across: IVec3::Z * dz.signum(),
        rows: dz.unsigned_abs() as usize + 1,
        height_m,
    }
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
    LineSpec { kind: start.kind, origin: start.origin, rotation: start.rotation, step, count, across: IVec3::ZERO, rows: 1, height_m }
}

#[cfg(test)]
mod tests {
    use vi_machines::{Placement, BELT_HEIGHT_M};
    use vi_world::test_util::small_world;

    use crate::tools::{Tool, ToolInput, Toolbelt};

    use super::*;

    fn vox(m: f32) -> f32 {
        m / vi_core::units::WORLD_VOXEL_SIZE_M
    }

    #[test]
    fn removal_snaps_both_corners_to_whole_blocks_on_the_captured_grid() {
        let block = vox(BLOCK_M);
        let rotation = Quat::from_rotation_y(0.43) * Quat::from_rotation_z(0.2);
        let origin = Vec3::new(2037.37, 50.23, -3000.91);
        for end in [IVec3::ZERO, IVec3::new(3, 2, 4), IVec3::new(-3, -2, -4), IVec3::new(-2, 1, 3)] {
            let mut zone = RemoveZone { origin, rotation, end: IVec3::ZERO };
            // Off-centre points on the same top face must all pick the same block.
            for offset in [-0.35, 0.0, 0.35] {
                let point = origin + rotation * (end.as_vec3() + Vec3::new(offset, 1.0, -offset)) * block;
                zone.update(&RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: 1.0, material: vi_core::AIR });
                assert_eq!(zone.end, end);
                let bounds = zone.bounds();
                assert!(bounds.rotation.dot(rotation).abs() > 0.99999);
                assert!(bounds.half_extents.distance((end.abs().as_vec3() + Vec3::ONE) * (block * 0.5)) < 1e-3);
                let local_center = rotation.inverse() * (bounds.center - origin) / block;
                assert!(local_center.distance((end.as_vec3() + Vec3::Y) * 0.5) < 1e-3);
            }
        }
    }

    #[test]
    fn removal_started_on_ground_stays_one_whole_block_after_refresh() {
        let (world, machines, origin) = scene();
        let hit = RayHit { cell: origin.floor().as_ivec3(), normal: IVec3::Y, point: origin, distance: 1.0, material: vi_core::AIR };
        let mut zone = RemoveZone::start(&world, &machines, &hit, Vec3::Z);
        zone.update(&hit);
        assert_eq!(zone.end, IVec3::ZERO);
        assert!(zone.bounds().half_extents.distance(Vec3::splat(vox(BLOCK_M * 0.5))) < 1e-3);
    }

    fn scene() -> (World, MachineSystem, Vec3) {
        let world = small_world(96);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        machines.grant_everything();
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
        let BlockAim { origin: placed, rotation, grid_aligned } = aim_block(&world, &machines, None, eye, look, adjust);
        assert!(!grid_aligned);
        assert!(placed.distance(center - up * vox(BLOCK_M * 0.5)) < 1e-3);
        let expected = gravity_rotation(up, look, YAW_STEP_DEG.to_radians()) * adjust;
        assert!(rotation.dot(expected).abs() > 0.9999);

        let point = origin + Vec3::new(0.37, 0.0, 0.19);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        let BlockAim { origin: placed, grid_aligned, .. } = aim_block(&world, &machines, Some(&hit), eye, -Vec3::Y, adjust);
        assert!(!grid_aligned);
        assert!(placed.distance(point) < 1e-3, "free placement moved off the aimed point");
    }

    #[test]
    fn aiming_beside_a_distant_rotated_block_joins_its_grid() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_y(0.37) * Quat::from_rotation_z(0.2);
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, origin, rotation)).unwrap();
        let expected = origin + rotation * Vec3::X * vox(BLOCK_M);
        let center = expected + rotation * Vec3::Y * vox(BLOCK_M * 0.5);
        let look = rotation * Vec3::Z;
        let eye = center - look * vox(6.0);
        let BlockAim { origin: placed, rotation: q, grid_aligned } = aim_block(&world, &machines, None, eye, look, Quat::IDENTITY);
        assert!(grid_aligned);
        assert!(placed.distance(expected) < 1e-3, "missed the adjacent grid slot: {placed} vs {expected}");
        assert!(q.dot(rotation).abs() > 0.9999);

        // A background surface does not take the ghost away from the empty neighbour cell.
        let point = eye + look * vox(10.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::NEG_Z, point, distance: vox(10.0), material: vi_core::AIR };
        let BlockAim { origin: placed, .. } = aim_block(&world, &machines, Some(&hit), eye, look, Quat::IDENTITY);
        assert!(placed.distance(expected) < 1e-3);
    }

    #[test]
    fn turns_beside_a_grid_are_right_angles_about_the_block_centre() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_y(0.37);
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, origin, rotation)).unwrap();
        let slot = origin + rotation * Vec3::X * vox(BLOCK_M);
        let center = slot + rotation * Vec3::Y * vox(BLOCK_M * 0.5);
        let look = rotation * Vec3::Z;
        let eye = center - look * vox(6.0);
        // A free 30° turn does not tilt the block off its neighbour's grid.
        let aim = aim_block(&world, &machines, None, eye, look, Quat::from_rotation_y(30f32.to_radians()));
        assert!(aim.grid_aligned && aim.rotation.dot(rotation).abs() > 0.9999);
        // A right-angle turn lies on the side, still filling the same slot.
        let mut tools = Toolbelt::new();
        tools.rotate(vi_machines::RotateAxis::Roll, 1.0, false, true);
        let aim = aim_block(&world, &machines, None, eye, look, tools.adjust);
        let expected = rotation * Quat::from_rotation_z(90f32.to_radians());
        assert!(aim.rotation.dot(expected).abs() > 0.9999);
        let placed_center = aim.origin + aim.rotation * Vec3::Y * vox(BLOCK_M * 0.5);
        assert!(placed_center.distance(center) < 1e-2, "turned block left its slot");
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
        let BlockAim { origin: placed, .. } = aim_block(&world, &machines, Some(&hit), eye, -Vec3::Y, Quat::IDENTITY);
        assert!(placed.distance(point) < 1e-3, "a distant tower pulled free placement onto its grid");
    }

    #[test]
    fn foreground_surface_hides_grid_and_out_of_reach_blocks_stay_free() {
        let (mut world, mut machines, origin) = scene();
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, origin, Quat::IDENTITY)).unwrap();
        let center = origin + Vec3::new(vox(BLOCK_M), vox(BLOCK_M * 0.5), 0.0);
        let eye = center - Vec3::Z * vox(6.0);
        let point = eye + Vec3::Z * vox(2.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::NEG_Z, point, distance: vox(2.0), material: vi_core::AIR };
        let BlockAim { origin: placed, .. } = aim_block(&world, &machines, Some(&hit), eye, Vec3::Z, Quat::IDENTITY);
        let half = vox(BLOCK_M * 0.5);
        let expected = point - Vec3::Z * half - world.up_at(point) * half;
        assert!(placed.distance(expected) < 1e-3, "a foreground surface failed to occlude the grid");

        let eye = center - Vec3::Z * vox(crate::game::REACH_M + 1.0);
        let BlockAim { origin: placed, .. } = aim_block(&world, &machines, None, eye, Vec3::Z, Quat::IDENTITY);
        let free_center = eye + Vec3::Z * vox(AIR_BUILD_M);
        assert!(placed.distance(free_center - world.up_at(free_center) * half) < 1e-3);
    }

    #[test]
    fn preview_and_click_place_the_same_snapped_block() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_y(0.37) * Quat::from_rotation_z(0.2);
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, origin, rotation)).unwrap();
        let center = origin + rotation * Vec3::new(vox(BLOCK_M), vox(BLOCK_M * 0.5), 0.0);
        let look = rotation * Vec3::Z;
        let eye = center - look * vox(6.0);
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::GravityGenerator);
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
    fn dragging_plain_blocks_over_the_ground_lays_a_platform() {
        let (mut world, mut machines, origin) = scene();
        let point = origin + Vec3::new(0.3, 0.0, 0.2);
        let eye = point + Vec3::new(0.0, vox(1.6), -vox(1.0));
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(1.9), material: vi_core::AIR };
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Block);
        let press = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, Some(hit), eye, (point - eye).normalize(), press, 1.0 / 30.0);
        let start = tools.line_start.unwrap();
        // Aim 3 blocks across and 4 ahead of the first block, on its ground plane.
        let corner = start.origin + start.rotation * Vec3::new(vox(3.0 * BLOCK_M), 0.0, vox(4.0 * BLOCK_M));
        let look = (corner - eye).normalize();
        let line = tools.build_line(&world, &machines, None, eye, look).unwrap();
        assert_eq!((line.count, line.rows), (4, 5));
        let held = ToolInput { primary: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, look, held, 1.0 / 30.0);
        tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / 30.0);
        assert_eq!(machines.count(), 20, "{:?}", tools.message);
        // Looking up from the first block raises a column instead.
        let line = area_to(start, BLOCK_M, eye, Vec3::Y);
        assert!(line.is_none());
    }

    #[test]
    fn a_row_started_freely_can_align_to_an_existing_grid_during_the_drag() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_y(0.43) * Quat::from_rotation_z(0.2);
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, origin, rotation)).unwrap();
        let target = origin + rotation * Vec3::X * vox(BLOCK_M);
        let free_center = target + rotation * Vec3::new(vox(5.18 * BLOCK_M), vox(0.69 * BLOCK_M), vox(0.23 * BLOCK_M));
        let free_eye = free_center + Vec3::Y * vox(AIR_BUILD_M);
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Conveyor);
        let free_plan = tools.build_plan(&world, &machines, None, free_eye, Vec3::NEG_Y).unwrap();
        assert!(!free_plan.grid_aligned);
        let free = free_plan.line;
        assert!(free.origin.distance(target) > vox(2.0));
        let press = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, free_eye, Vec3::NEG_Y, press, 1.0 / 30.0);
        let start = tools.line_start.unwrap();

        let look = rotation * Vec3::Z;
        let eye = target + rotation * Vec3::Y * vox(BLOCK_M * 0.5) - look * vox(3.0);
        let aligned_plan = tools.build_plan(&world, &machines, None, eye, look).unwrap();
        assert!(aligned_plan.grid_aligned);
        let aligned = aligned_plan.line;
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
        let away_plan = tools.build_plan(&world, &machines, None, eye, -look).unwrap();
        assert!(!away_plan.grid_aligned);
        let away = away_plan.line;
        assert!(away.origin.distance(start.origin) < 1e-3);
        assert!(away.rotation.dot(start.rotation).abs() > 0.9999);
        let again = tools.build_line(&world, &machines, None, eye, look).unwrap();
        assert!(again.origin.distance(aligned.origin) < 1e-3);
        assert_eq!(again.count, aligned.count);

        tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / 30.0);
        assert_eq!(machines.count(), placements.len() + 1, "the aligned row did not build: {:?}", tools.message);
        assert!(tools.line_start.is_none());
        let hull = world.materials().require("machine_hull").unwrap();
        for p in placements {
            let bed = (p.origin + p.rotation * Vec3::Y * vox(BELT_HEIGHT_M * 0.5)).floor().as_ivec3();
            assert_eq!(world.get(bed), hull, "the built collision bed differs from the aligned preview");
            assert!((machines.bounds(&p).half_extents.y * 2.0 - vox(BLOCK_M)).abs() < 1e-3);
        }
    }

    #[test]
    fn snapped_belts_use_the_bottom_of_full_building_slots() {
        let (mut world, mut machines, origin) = scene();
        machines.place(&mut world, Placement::new(MachineKind::Conveyor, origin, Quat::IDENTITY)).unwrap();
        let point = origin + Vec3::new(vox(BLOCK_M * 0.5), vox(BELT_HEIGHT_M * 0.5), 0.0);
        let hit = RayHit { cell: (point - Vec3::X * 0.1).floor().as_ivec3(), normal: IVec3::X, point, distance: 2.0, material: vi_core::AIR };
        let belt = aim_block(&world, &machines, Some(&hit), point + Vec3::X * 2.0, Vec3::NEG_X, Quat::IDENTITY);
        assert!(belt.grid_aligned);
        assert!(belt.origin.distance(origin + Vec3::X * vox(BLOCK_M)) < 1e-3, "joining belts gained height");

    }

    #[test]
    fn aligned_rows_round_length_on_all_axes_and_keep_the_target_within_the_limit() {
        let block = vox(BLOCK_M);
        let rotation = Quat::from_rotation_y(0.33) * Quat::from_rotation_x(0.2);
        let target = BlockAim { origin: Vec3::new(20.37, 50.23, -30.91), rotation, grid_aligned: true };
        let end_center = target.origin + rotation * Vec3::Y * (block * 0.5);
        for axis in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
            for requested in [1, 3, MAX_LINE_BLOCKS, MAX_LINE_BLOCKS + 50] {
                let first_center = end_center - rotation * axis.as_vec3() * ((requested as f32 - 0.8) * block);
                let start = LineStart { kind: MachineKind::Elevator, origin: first_center - Vec3::Y * (block * 0.5), rotation: Quat::IDENTITY };
                let line = line_aligned_to(start, 2.5, target);
                assert_eq!(line.count, requested.min(MAX_LINE_BLOCKS));
                assert_eq!(line.step, if requested == 1 { IVec3::ZERO } else { axis });
                assert_eq!(line.height_m, 2.5);
                assert!(line.rotation.dot(rotation).abs() > 0.9999);
                let end = line.origin + line.rotation * line.step.as_vec3() * ((line.count - 1) as f32 * block);
                assert!(end.distance(target.origin) < 1e-3, "axis {axis}, count {requested}: detached end");
                let grid = rotation.inverse() * (line.origin - target.origin) / block;
                assert!(grid.distance(grid.round()) < 1e-3);
            }
        }
    }

    #[test]
    fn a_surface_in_front_hides_row_alignment_and_right_click_cancels_it() {
        let (mut world, mut machines, origin) = scene();
        machines.place(&mut world, Placement::new(MachineKind::GravityGenerator, origin, Quat::IDENTITY)).unwrap();
        let target = origin + Vec3::X * vox(BLOCK_M);
        let start = LineStart {
            kind: MachineKind::GravityGenerator,
            origin: target + Vec3::new(vox(4.2 * BLOCK_M), 0.0, vox(0.2 * BLOCK_M)),
            rotation: Quat::from_rotation_y(0.3),
        };
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(start.kind);
        tools.line_start = Some(start);
        let eye = target + Vec3::Y * vox(BLOCK_M * 0.5) - Vec3::Z * vox(3.0);
        assert!(tools.build_plan(&world, &machines, None, eye, Vec3::Z).unwrap().grid_aligned);
        let point = eye + Vec3::Z * vox(1.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::NEG_Z, point, distance: vox(1.0), material: vi_core::AIR };
        let hidden = tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::Z).unwrap();
        assert!(!hidden.grid_aligned);
        assert!(hidden.line.origin.distance(start.origin) < 1e-3);
        assert!(hidden.line.rotation.dot(start.rotation).abs() > 0.9999);
        let cancel = ToolInput { primary: true, secondary: true, secondary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, cancel, 1.0 / 30.0);
        assert!(tools.line_start.is_none());
        assert_eq!(machines.count(), 1, "cancelling the aligned row must not build it");
        assert_eq!(tools.build_plan(&world, &machines, None, eye, Vec3::Z).unwrap().line.count, 1);
    }
}
