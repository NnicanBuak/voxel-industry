//! Where the build tool puts a block, and rows of blocks dragged out from it.
//!
//! In row mode a click picks the first block, the crosshair then follows one of its horizontal
//! axes, and a second click fixes the row. Rows never run vertically.
//! The first placement follows the aimed point and local gravity without snapping to neighbours.

use glam::{IVec3, Quat, Vec3};
use vi_machines::route::Pose;
use vi_machines::Placement;
use vi_machines::{dominant_axis, gravity_rotation, LineSpec, MachineKind, MAX_LINE_BLOCKS};
#[cfg(test)]
use vi_machines::BLOCK_M;
#[cfg(test)]
use vi_machines::MachineSystem;
use vi_world::{RayHit, World};

use crate::build_pose::ZOOP_MAX;

/// Distance in front of the eye a block goes when nothing is under the crosshair, metres.
pub const AIR_BUILD_M: f32 = 3.0;
/// Heading step of the gravity-aligned default orientation, degrees.
const YAW_STEP_DEG: f32 = 15.0;

/// How the build tool lays buildings that come in rows (foundations and elevators).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuildMode {
    /// One building per click.
    #[default]
    Single,
    /// Two clicks: the row's first and last building.
    Row,
}

impl BuildMode {
    pub fn toggled(self) -> Self {
        match self {
            Self::Single => Self::Row,
            Self::Row => Self::Single,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Single => "Single object",
            Self::Row => "Row",
        }
    }
}

/// Whether the building has a [`BuildMode`] to choose from.
pub fn supports_row(kind: MachineKind) -> bool {
    matches!(kind, MachineKind::Platform | MachineKind::Elevator)
}

/// Original first block of the row being dragged; temporary grid alignment never changes it.
#[derive(Clone, Copy, Debug)]
pub struct LineStart {
    pub kind: MachineKind,
    pub origin: Vec3,
    pub rotation: Quat,
}

/// Foundation, or a row of them, whose slot and heading are fixed by the clicks; only the height
/// is still open.
#[derive(Clone, Copy, Debug)]
pub struct PlatformStage {
    pub origin: Vec3,
    pub rotation: Quat,
    /// Unit step between foundations along one of the first one's horizontal axes.
    pub step: IVec3,
    pub count: usize,
}

/// Highest a staged foundation may be raised above its slot, metres.
pub const PLATFORM_STAGE_MAX_RISE_M: f32 = vi_machines::PLATFORM_MAX_RISE_M;

/// First cell of the belt route being laid out; the route ends where the player clicks next.
#[derive(Clone, Copy, Debug)]
pub struct RouteStart {
    /// Cell the route leaves from, before any autolift.
    pub pose: Pose,
    /// The cell is a building's output: the route keeps that height instead of lifting.
    pub fixed: bool,
}

/// Block under the crosshair, with an explicit indication that its pose came from a grid.
#[derive(Clone, Copy, Debug)]
pub struct BlockAim {
    pub origin: Vec3,
    pub rotation: Quat,
    pub grid_aligned: bool,
}

/// Shared by the placement ghost, HUD and the actual build on mouse release.
#[derive(Clone, Debug)]
pub struct BuildPlan {
    pub line: LineSpec,
    pub grid_aligned: bool,
    /// The pose follows an existing building's grid or connection points.
    pub snapped_to_building: bool,
    /// Height added by autolift over terrain, metres along local up; zero when it is off.
    pub lift_m: f32,
    /// Autolift was allowed for this pose.
    pub autolift: bool,
    /// The hologram is frozen with H.
    pub held: bool,
    /// Nothing is aimed at (or the building was raised off its support): it would hang in the air.
    pub in_air: bool,
    /// Belt cells of a point-to-point route; empty when no route reaches the aim.
    pub path: Option<Vec<Placement>>,
    /// Why a route could not be planned.
    pub note: Option<&'static str>,
}

/// Origin and rotation of the block under the crosshair. It stands along local gravity,
/// turned towards the view and then by the player's `adjust`: on the aimed ground,
/// out from an aimed wall or ceiling, or [`AIR_BUILD_M`] ahead in the air.
#[cfg(test)]
pub fn aim_block(world: &World, _machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, adjust: Quat) -> BlockAim {
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    let half = BLOCK_M * 0.5 / voxel_m;
    let upright = |at: Vec3| {
        let up = world.up_at(at);
        (up, gravity_rotation(up, look, YAW_STEP_DEG.to_radians()) * adjust)
    };
    if let Some(hit) = hit {
        let (up, rotation) = upright(hit.point);
        let normal = hit.normal.as_vec3();
        let origin = if normal.dot(up) > 0.7 { hit.point } else { hit.point + normal * half - up * half };
        return BlockAim { origin, rotation, grid_aligned: false };
    }
    let center = eye + look.normalize_or_zero() * (AIR_BUILD_M / voxel_m);
    let (up, rotation) = upright(center);
    BlockAim { origin: center - up * half, rotation, grid_aligned: false }
}

/// Keep only the heading of a saved or interactive local rotation.
pub(crate) fn yaw_only(adjust: Quat) -> Quat {
    let forward = adjust * Vec3::Z;
    if !forward.is_finite() || forward.x * forward.x + forward.z * forward.z < 1e-8 {
        return Quat::IDENTITY;
    }
    Quat::from_rotation_y(forward.x.atan2(forward.z))
}

/// Aim using the selected building's dimensions rather than a block-sized slot.
pub fn aim_building(world: &World, kind: MachineKind, height_m: f32, hit: Option<&RayHit>, eye: Vec3, look: Vec3, adjust: Quat) -> BlockAim {
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    let point = hit.map_or_else(|| eye + look.normalize_or_zero() * (AIR_BUILD_M / voxel_m), |hit| hit.point);
    let half = kind.size_m(height_m) * (0.5 / voxel_m);
    let mut rotation = gravity_rotation(world.up_at(point), look, YAW_STEP_DEG.to_radians()) * yaw_only(adjust);
    let origin_for = |rotation: Quat| {
        if hit.is_some() { point } else { point - rotation * Vec3::Y * half.y }
    };
    // The base follows the aimed point, regardless of which voxel face was hit.
    for _ in 0..3 {
        let origin = origin_for(rotation);
        rotation = gravity_rotation(world.up_at(origin), look, YAW_STEP_DEG.to_radians()) * yaw_only(adjust);
    }
    let origin = origin_for(rotation);
    BlockAim { origin, rotation, grid_aligned: false }
}

/// Joins the row's aimed end to a neighbouring grid slot. Project the original start onto
/// the nearest horizontal axis through that slot and round its length in that grid, so every block
/// lines up and the end stays attached. Keep `start` intact so aiming away restores free drag.
pub fn line_aligned_to(start: LineStart, height_m: f32, target: BlockAim) -> LineSpec {
    let block = start.kind.size_m(height_m).x / vi_core::units::WORLD_VOXEL_SIZE_M;
    let half_height = start.kind.size_m(height_m).y * 0.5 / vi_core::units::WORLD_VOXEL_SIZE_M;
    let first_center = start.origin + start.rotation * Vec3::Y * half_height;
    let target_center = target.origin + target.rotation * Vec3::Y * half_height;
    let delta = target.rotation.inverse() * (target_center - first_center) / block;
    let axis = dominant_axis(Vec3::new(delta.x, 0.0, delta.z));
    let steps = delta.dot(axis.as_vec3()).round().clamp(0.0, (line_limit(start.kind) - 1) as f32) as usize;
    let step = if steps == 0 { IVec3::ZERO } else { axis };
    LineSpec {
        kind: start.kind,
        origin: target.origin - target.rotation * step.as_vec3() * (steps as f32 * block),
        rotation: target.rotation,
        step,
        count: steps + 1,
        height_m,
    }
}

/// Most buildings of `kind` in one dragged row. Zoop lays at most [`ZOOP_MAX`] foundations.
fn line_limit(kind: MachineKind) -> usize {
    if kind == MachineKind::Platform { ZOOP_MAX } else { MAX_LINE_BLOCKS }
}

/// Row from `start` towards the crosshair: along whichever horizontal axis of the first block the
/// view ray passes closest to, as far as the ray's closest point on that axis.
pub fn line_to(start: LineStart, height_m: f32, eye: Vec3, look: Vec3) -> LineSpec {
    let size = start.kind.size_m(height_m) / vi_core::units::WORLD_VOXEL_SIZE_M;
    let center = start.origin + start.rotation * Vec3::Y * (size.y * 0.5);
    let look = look.normalize_or_zero();
    let reach = (line_limit(start.kind) - 1) as f32;
    let mut best = (f32::MAX, IVec3::Z, 0.0f32);
    for axis in [IVec3::X, IVec3::Z] {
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
            best = (distance, axis, (s / axis.as_vec3().dot(size)).round().clamp(-reach, reach));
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
    fn nearby_building_does_not_snap_position_or_rotation() {
        let (mut world, mut machines, origin) = scene();
        machines.place(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
        let point = origin + Vec3::new(vox(BLOCK_M) + 0.37, 0.0, 0.19);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        let adjust = Quat::from_rotation_y(0.23);
        let look = Vec3::NEG_Y;
        let aim = aim_block(&world, &machines, Some(&hit), point + Vec3::Y * vox(2.0), look, adjust);
        assert!(!aim.grid_aligned);
        assert!(aim.origin.distance(point) < 1e-3);
        let expected = gravity_rotation(world.up_at(point), look, YAW_STEP_DEG.to_radians()) * adjust;
        assert!(aim.rotation.dot(expected).abs() > 0.9999);
    }

    #[test]
    fn drill_aim_uses_its_full_size_and_does_not_snap() {
        let (mut world, mut machines, origin) = scene();
        machines.place(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
        let point = origin + Vec3::new(vox(3.0) + 0.37, 0.0, 0.19);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        let aim = aim_building(&world, MachineKind::Drill, BLOCK_M, Some(&hit), point + Vec3::Y * vox(2.0), Vec3::NEG_Y, Quat::IDENTITY);
        assert!(!aim.grid_aligned);
        assert!(aim.origin.distance(point) < 0.001);
    }

    #[test]
    fn adjacent_voxel_faces_do_not_shift_building_by_its_width() {
        let (world, _, origin) = scene();
        let point = origin + Vec3::new(0.37, 0.0, 0.19);
        let eye = point + Vec3::Y * vox(2.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        let mut side = hit;
        side.normal = IVec3::X;
        side.point += Vec3::X * 0.01;
        let top = aim_building(&world, MachineKind::Drill, BLOCK_M, Some(&hit), eye, Vec3::NEG_Y, Quat::IDENTITY);
        let side = aim_building(&world, MachineKind::Drill, BLOCK_M, Some(&side), eye, Vec3::NEG_Y, Quat::IDENTITY);
        assert!(top.origin.distance(side.origin) < 0.02);
        assert!(top.rotation.dot(side.rotation).abs() > 0.99999);
    }

    #[test]
    fn old_tilt_is_ignored_and_only_yaw_can_be_adjusted() {
        let (world, machines, origin) = scene();
        let eye = origin + Vec3::Y * vox(3.0);
        let look = Vec3::Z;
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Platform);
        tools.adjust = Quat::from_rotation_y(0.4) * Quat::from_rotation_x(0.6) * Quat::from_rotation_z(0.3);
        let plan = tools.build_plan(&world, &machines, None, eye, look).unwrap();
        let target = eye + look * vox(AIR_BUILD_M);
        assert!((plan.line.rotation * Vec3::Y).dot(world.up_at(target)) > 0.99999);
        tools.rotate(vi_machines::RotateAxis::Pitch, 1.0, false, false);
        let original = tools.adjust;
        tools.rotate(vi_machines::RotateAxis::Roll, 1.0, false, false);
        tools.adjust_build(1);
        assert!(original.dot(tools.adjust).abs() > 0.99999);
        tools.rotate(vi_machines::RotateAxis::Yaw, 1.0, false, false);
        assert!(original.dot(tools.adjust).abs() < 0.999);
        assert!((tools.adjust * Vec3::Y).distance(Vec3::Y) < 1e-5);
        tools.tool = Tool::Build(MachineKind::Elevator);
        let before = tools.elevator_height_m;
        tools.adjust_build(1);
        assert!((tools.elevator_height_m - before - 0.5).abs() < 1e-5);
    }

    #[test]
    fn lift_does_not_inherit_a_tilted_neighbours_rotation() {
        let (mut world, mut machines, origin) = scene();
        let rotation = Quat::from_rotation_z(0.35);
        machines.place(&mut world, Placement::new(MachineKind::Elevator, origin, rotation)).unwrap();
        let center = origin + rotation * Vec3::Y * vox(BLOCK_M * 0.5);
        let hit = RayHit { cell: center.floor().as_ivec3(), normal: IVec3::X, point: center + Vec3::X * vox(BLOCK_M * 0.5), distance: vox(2.0), material: vi_core::AIR };
        assert!(machines.snap_to_building(hit.cell, hit.point, hit.normal).is_some());
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Elevator);
        let plan = tools.build_plan(&world, &machines, Some(&hit), center + Vec3::X * vox(2.0), Vec3::NEG_X).unwrap();
        assert!(!plan.grid_aligned);
        assert!((plan.line.rotation * Vec3::Y).dot(world.up_at(plan.line.origin)) > 0.99999);
    }

    #[test]
    fn lift_snaps_to_an_upright_neighbour_and_still_turns_about_gravity() {
        let (mut world, mut machines, origin) = scene();
        let rotation = gravity_rotation(world.up_at(origin), Vec3::Z, YAW_STEP_DEG.to_radians());
        machines.place(&mut world, Placement::new(MachineKind::Platform, origin, rotation)).unwrap();
        let center = origin + rotation * Vec3::Y * vox(BLOCK_M * 0.5);
        let hit = RayHit { cell: center.floor().as_ivec3(), normal: IVec3::X, point: center + Vec3::X * vox(BLOCK_M * 0.5), distance: vox(2.0), material: vi_core::AIR };
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Elevator);
        let eye = center + Vec3::X * vox(2.0);
        let initial = tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::NEG_X).unwrap();
        assert!(initial.grid_aligned);
        tools.rotate(vi_machines::RotateAxis::Yaw, 1.0, false, true);
        let turned = tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::NEG_X).unwrap();
        assert!(turned.grid_aligned);
        assert!((turned.line.rotation * Vec3::Y).dot(world.up_at(turned.line.origin)) > 0.99999);
        assert!((initial.line.rotation * Vec3::Z).dot(turned.line.rotation * Vec3::Z).abs() < 0.01);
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
        machines.place(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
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
        machines.place(&mut world, Placement::new(MachineKind::Elevator, origin, rotation)).unwrap();
        let center = origin + rotation * Vec3::new(vox(BLOCK_M), vox(BLOCK_M * 0.5), 0.0);
        let look = rotation * Vec3::Z;
        let eye = center - look * vox(6.0);
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Elevator);
        let ground = RayHit { cell: center.floor().as_ivec3(), normal: IVec3::Y, point: center - rotation * Vec3::Y * vox(BLOCK_M * 0.5), distance: vox(6.0), material: vi_core::AIR };
        let preview = tools.build_line(&world, &machines, Some(&ground), eye, look).unwrap();
        assert_eq!(preview.count, 1);
        assert!(machines.check_line_quick(&world, &preview).is_ok());
        let press = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, Some(ground), eye, look, press, 1.0 / 30.0);
        tools.apply(&mut world, &mut machines, Some(ground), eye, look, ToolInput::default(), 1.0 / 30.0);
        assert_eq!(machines.count(), 2, "the previewed block was not built: {:?}", tools.message);
        assert!(tools.line_start.is_none());
    }

    /// Ground point of the flat test surface plus a rock bump under one corner of a block.
    fn bumpy_scene() -> (World, MachineSystem, RayHit) {
        let (mut world, machines, origin) = scene();
        let rock = (0..80)
            .map(|down| world.get((origin - Vec3::Y * down as f32).floor().as_ivec3()))
            .find(|&material| material != vi_core::AIR)
            .expect("ground below the test point");
        let point = origin + Vec3::new(0.37, 0.0, 0.19);
        // A 0.4 m pillar poking up under the far corner of a 0.5 m block.
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        // The block's heading comes from the view, so find its corner in the block's own frame.
        let free = aim_building(&world, MachineKind::Platform, BLOCK_M, Some(&hit), point + Vec3::Y * vox(2.0), Vec3::NEG_Y, Quat::IDENTITY);
        let corner = free.origin + free.rotation * Vec3::new(vox(0.2), 0.0, vox(0.2));
        for step in 0..4 {
            world.set((corner + Vec3::Y * step as f32).floor().as_ivec3(), rock);
        }
        (world, machines, hit)
    }

    fn block_plan(tools: &mut Toolbelt, world: &World, machines: &MachineSystem, hit: &RayHit) -> BuildPlan {
        tools.tool = Tool::Build(MachineKind::Platform);
        tools.build_plan(world, machines, Some(hit), hit.point + Vec3::Y * vox(2.0), Vec3::NEG_Y).unwrap()
    }

    #[test]
    fn autolift_clears_the_pillar_under_a_corner_and_keeps_the_horizontal_pose() {
        let (world, machines, hit) = bumpy_scene();
        let mut tools = Toolbelt::new();
        let plan = block_plan(&mut tools, &world, &machines, &hit);
        assert!(plan.autolift);
        assert!(plan.lift_m > 0.0, "the pillar was ignored");
        let up = world.up_at(hit.point);
        let free = aim_building(&world, MachineKind::Platform, BLOCK_M, Some(&hit), hit.point + Vec3::Y * vox(2.0), Vec3::NEG_Y, Quat::IDENTITY);
        let moved = plan.line.origin - free.origin;
        assert!((moved.dot(up) - vox(plan.lift_m)).abs() < 1e-3);
        assert!((moved - up * moved.dot(up)).length() < 1e-3, "autolift moved the building sideways");
        assert!(machines.line_lift_m(&world, &plan.line) == 0.0, "the lifted building still touches the terrain");
        assert_eq!(machines.check_line_exact(&world, &plan.line), Ok(()));
    }

    #[test]
    fn hold_and_manual_height_switch_autolift_off_and_stay_exact() {
        let (world, machines, hit) = bumpy_scene();
        let mut tools = Toolbelt::new();
        let lifted = block_plan(&mut tools, &world, &machines, &hit);
        tools.toggle_hold(Some(&lifted));
        // Aiming elsewhere does not move a held hologram, and it keeps the lifted height.
        let far = RayHit { point: hit.point + Vec3::X * vox(3.0), cell: (hit.point + Vec3::X * vox(3.0)).floor().as_ivec3(), ..hit };
        let held = block_plan(&mut tools, &world, &machines, &far);
        assert!(held.held && !held.autolift && held.lift_m == 0.0);
        assert!(held.line.origin.distance(lifted.line.origin) < 1e-4);
        tools.nudge_height(-1.0, false);
        let lowered = block_plan(&mut tools, &world, &machines, &far);
        assert!(((lifted.line.origin - lowered.line.origin).dot(world.up_at(hit.point)) - vox(1.0)).abs() < 1e-3);
        tools.nudge_height(-1.0, false);
        tools.nudge_height(-1.0, false);
        let buried = block_plan(&mut tools, &world, &machines, &far);
        assert!(buried.held && buried.lift_m == 0.0);
        assert!(machines.line_lift_m(&world, &buried.line) > 0.0, "a held pose must be allowed to sink into the ground");
        tools.toggle_hold(Some(&buried));
        assert!(!tools.pose.is_held());
    }

    #[test]
    fn free_height_offset_is_applied_after_autolift() {
        let (world, machines, hit) = bumpy_scene();
        let mut tools = Toolbelt::new();
        let base = block_plan(&mut tools, &world, &machines, &hit);
        tools.nudge_height(1.0, true);
        let raised = block_plan(&mut tools, &world, &machines, &hit);
        let up = world.up_at(hit.point);
        assert!(((raised.line.origin - base.line.origin).dot(up) - vox(0.5)).abs() < 1e-3);
        assert!((raised.lift_m - base.lift_m).abs() < 1e-6);
    }

    #[test]
    fn grid_snap_is_horizontal_on_the_surface_and_lifted_heights_stay_on_the_vertical_grid() {
        let (world, machines, hit) = bumpy_scene();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Container);
        tools.grid_align = true;
        let plan = tools.build_plan(&world, &machines, Some(&hit), hit.point + Vec3::Y * vox(2.0), Vec3::NEG_Y).unwrap();
        assert!(plan.grid_aligned);
        let frame = vi_machines::gravity_rotation(world.up_at(plan.line.origin), Vec3::Z, std::f32::consts::FRAC_PI_2);
        let local = frame.inverse() * (plan.line.origin - world.center()) / vox(1.0);
        assert!((local.y - local.y.round()).abs() < 2e-2 || plan.lift_m > 0.0);
        assert!((local.x - local.x.round()).abs() < 1e-2 && (local.z - local.z.round()).abs() < 1e-2);
    }

    #[test]
    fn foundations_turn_in_45_degree_steps_and_only_lay_rows() {
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Platform);
        tools.rotate(vi_machines::RotateAxis::Yaw, 1.0, false, false);
        let (yaw, _, _) = yaw_only(tools.adjust).to_euler(glam::EulerRot::YXZ);
        assert!((yaw.to_degrees().abs() - 45.0).abs() < 1e-3);
        let start = LineStart { kind: MachineKind::Platform, origin: Vec3::ZERO, rotation: Quat::IDENTITY };
        let line = line_to(start, 2.5, Vec3::new(0.0, 5.0, -500.0), Vec3::Z);
        assert!(line.count <= ZOOP_MAX);
    }

    #[test]
    fn soft_clearance_foundations_cross_buildings_with_a_warning_but_functional_ones_do_not() {
        let (mut world, mut machines, origin) = scene();
        machines.place(&mut world, Placement::new(MachineKind::Container, origin + Vec3::Y * vox(3.0), Quat::IDENTITY)).unwrap();
        let inside = origin + Vec3::new(0.0, vox(3.5), 0.0);
        let platform = LineSpec {
            kind: MachineKind::Platform, origin: inside, rotation: Quat::IDENTITY, step: IVec3::ZERO, count: 1,
            height_m: BLOCK_M,
        };
        assert!(machines.line_soft_overlap(&world, &platform));
        let hard = LineSpec { kind: MachineKind::Compressor, ..platform };
        assert!(!machines.line_soft_overlap(&world, &hard));
        assert_eq!(machines.check_line_exact(&world, &hard), Err(vi_machines::PlaceError::Overlap));
    }

    #[test]
    fn belts_run_from_a_building_output_to_a_free_spot_in_two_clicks() {
        let (mut world, mut machines, origin) = scene();
        let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
        let port = machines.ports().into_iter().find(|p| p.machine == drill && p.kind == vi_machines::PortKind::Output).unwrap().pose;
        let aim = |point: Vec3| RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(3.0), material: vi_core::AIR };
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Conveyor);
        let press = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        let eye = port.origin + Vec3::Y * vox(2.0);

        // The first click snaps to the drill's output and keeps its height.
        let near = aim(port.origin + Vec3::new(0.2, 0.0, 0.1));
        let plan = tools.build_plan(&world, &machines, Some(&near), eye, Vec3::NEG_Y).unwrap();
        assert!(plan.snapped_to_building && plan.line.origin.distance(port.origin) < 1e-3);
        tools.apply(&mut world, &mut machines, Some(near), eye, Vec3::NEG_Y, press, 1.0 / 30.0);
        assert!(tools.route_start.is_some_and(|start| start.fixed));
        assert_eq!(machines.count(), 1);

        // The plan then follows the crosshair with a whole route, and the second click builds it.
        let far = aim(port.origin + port.rotation * Vec3::new(vox(2.0), 0.0, vox(4.0)));
        let plan = tools.build_plan(&world, &machines, Some(&far), eye, Vec3::NEG_Y).unwrap();
        let path = plan.path.clone().expect("a route was planned");
        assert!(path.len() >= 8, "{} cells", path.len());
        assert!(path[0].origin.distance(port.origin) < 1e-3);
        assert_eq!(machines.check_path_exact(&world, &path), Ok(()));
        tools.apply(&mut world, &mut machines, Some(far), eye, Vec3::NEG_Y, press, 1.0 / 30.0);
        assert!(tools.route_start.is_none());
        assert_eq!(machines.count(), 1 + path.len(), "{:?}", tools.message);

        // RMB drops a started route.
        tools.apply(&mut world, &mut machines, Some(near), eye, Vec3::NEG_Y, ToolInput { secondary_pressed: true, ..Default::default() }, 1.0 / 30.0);
        tools.route_start = Some(crate::build::RouteStart { pose: port, fixed: true });
        tools.apply(&mut world, &mut machines, Some(far), eye, Vec3::NEG_Y, ToolInput { secondary_pressed: true, ..Default::default() }, 1.0 / 30.0);
        assert!(tools.route_start.is_none());
    }

    #[test]
    fn a_cached_route_is_replaced_once_a_building_stands_in_its_way() {
        let (mut world, mut machines, origin) = scene();
        let drill = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
        let port = machines.ports().into_iter().find(|p| p.machine == drill && p.kind == vi_machines::PortKind::Output).unwrap().pose;
        let aim = |point: Vec3| RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(3.0), material: vi_core::AIR };
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Conveyor);
        tools.route_start = Some(crate::build::RouteStart { pose: port, fixed: true });
        let eye = port.origin + Vec3::Y * vox(2.0);
        let far = aim(port.origin + port.rotation * Vec3::new(0.0, 0.0, vox(5.0)));

        let first = tools.build_plan(&world, &machines, Some(&far), eye, Vec3::NEG_Y).unwrap().path.unwrap();
        let again = tools.build_plan(&world, &machines, Some(&far), eye, Vec3::NEG_Y).unwrap().path.unwrap();
        assert!(first.len() >= 4, "{} cells", first.len());
        assert_eq!(first.iter().map(|c| c.origin).collect::<Vec<_>>(), again.iter().map(|c| c.origin).collect::<Vec<_>>());

        // A block on the straight way: the preview must route around it, not reuse the old answer.
        let middle = first[first.len() / 2];
        machines.place(&mut world, Placement::new(MachineKind::Drill, middle.origin, Quat::IDENTITY)).expect("a drill stands on the route");
        let detour = tools.build_plan(&world, &machines, Some(&far), eye, Vec3::NEG_Y).unwrap();
        let blocked = detour.path.unwrap_or_default();
        assert!(blocked.is_empty() || blocked.iter().all(|c| c.origin.distance(middle.origin) > 1e-3), "route still crosses the new building");
        assert_ne!(first.iter().map(|c| c.origin).collect::<Vec<_>>(), blocked.iter().map(|c| c.origin).collect::<Vec<_>>());
    }

    #[test]
    fn aligned_rows_round_length_on_horizontal_axes_and_keep_the_target_within_the_limit() {
        let block = vox(BLOCK_M);
        let rotation = Quat::from_rotation_y(0.33) * Quat::from_rotation_x(0.2);
        let target = BlockAim { origin: Vec3::new(20.37, 50.23, -30.91), rotation, grid_aligned: true };
        let half_height = MachineKind::Elevator.size_m(2.5).y * 0.5 / vi_core::units::WORLD_VOXEL_SIZE_M;
        let end_center = target.origin + rotation * Vec3::Y * half_height;
        for axis in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
            for requested in [1, 3, MAX_LINE_BLOCKS, MAX_LINE_BLOCKS + 50] {
                let first_center = end_center - rotation * axis.as_vec3() * ((requested as f32 - 0.8) * block);
                let start = LineStart { kind: MachineKind::Elevator, origin: first_center - Vec3::Y * half_height, rotation: Quat::IDENTITY };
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
    fn rows_never_run_vertically() {
        let start = LineStart { kind: MachineKind::Platform, origin: Vec3::ZERO, rotation: Quat::IDENTITY };
        // Looking straight up the first foundation's vertical axis from far below it.
        let line = line_to(start, 5.0, Vec3::new(0.0, -300.0, 0.0), Vec3::Y);
        assert_eq!(line.step.y, 0);
        let up = BlockAim { origin: Vec3::new(1.0, 400.0, 0.0), rotation: Quat::IDENTITY, grid_aligned: true };
        assert_eq!(line_aligned_to(start, 5.0, up).step.y, 0);
    }

    fn click() -> ToolInput {
        ToolInput { primary: true, primary_pressed: true, ..Default::default() }
    }

    fn ground_hit(point: Vec3) -> RayHit {
        RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR }
    }

    /// Flat ground wide enough for a row of foundations.
    fn wide_scene() -> (World, MachineSystem, Vec3) {
        let world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        machines.grant_everything();
        let origin = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + vox(1.0));
        (world, machines, origin)
    }

    #[test]
    fn a_foundation_takes_one_click_for_the_spot_and_one_for_the_height() {
        let (mut world, mut machines, origin) = wide_scene();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Platform);
        let hit = ground_hit(origin);
        let eye = origin + Vec3::Y * vox(2.0);
        let dt = 1.0 / 30.0;
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, click(), dt);
        let stage = tools.platform_stage.expect("the first click fixes the spot");
        assert_eq!((stage.count, machines.count()), (1, 0));

        // The cursor passes the slot vertical axis four metres up.
        let eye = stage.origin + Vec3::new(vox(3.0), vox(4.0), 0.0);
        let plan = tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::NEG_X).unwrap();
        let up = stage.rotation * Vec3::Y;
        assert!(((plan.line.origin - stage.origin).dot(up) - vox(4.0)).abs() < 1e-3);
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_X, click(), dt);
        assert!(tools.platform_stage.is_none());
        assert_eq!(machines.count(), 1, "{:?}", tools.message);
    }

    #[test]
    fn a_staged_foundation_rises_ten_metres_at_most() {
        let (mut world, mut machines, origin) = wide_scene();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Platform);
        let hit = ground_hit(origin);
        tools.apply(&mut world, &mut machines, Some(hit), origin + Vec3::Y * vox(2.0), Vec3::NEG_Y, click(), 1.0 / 30.0);
        let stage = tools.platform_stage.unwrap();
        let eye = stage.origin + Vec3::new(vox(3.0), vox(30.0), 0.0);
        let plan = tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::NEG_X).unwrap();
        assert!(((plan.line.origin - stage.origin).dot(stage.rotation * Vec3::Y) - vox(10.0)).abs() < 1e-3);
        assert_eq!(PLATFORM_STAGE_MAX_RISE_M, 10.0);
    }

    #[test]
    fn row_mode_lays_foundations_between_two_clicks_and_never_upwards() {
        let (mut world, mut machines, origin) = wide_scene();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Platform);
        assert_eq!(tools.build_mode, BuildMode::Single);
        assert!(tools.toggle_build_mode());
        assert_eq!(tools.build_mode, BuildMode::Row);
        let dt = 1.0 / 30.0;

        let eye = origin + Vec3::Y * vox(3.0);
        tools.apply(&mut world, &mut machines, Some(ground_hit(origin)), eye, Vec3::NEG_Y, click(), dt);
        assert!(tools.line_start.is_some() && tools.platform_stage.is_none(), "the first click only starts the row");

        // Aiming at the ground two foundations further along: three in a level row.
        let end = origin + Vec3::X * vox(2.0 * vi_machines::PLATFORM_M);
        let eye = end + Vec3::Y * vox(3.0);
        tools.apply(&mut world, &mut machines, Some(ground_hit(end)), eye, Vec3::NEG_Y, click(), dt);
        let stage = tools.platform_stage.expect("the second click ends the row");
        assert_eq!(stage.count, 3);
        assert_eq!(stage.step.y, 0, "rows stay level");
        let along = (stage.rotation * stage.step.as_vec3()).normalize();
        assert!(along.dot(Vec3::X).abs() > 0.9, "the row runs towards the second click: {along:?}");
        assert!(tools.line_start.is_none());

        let eye = stage.origin + Vec3::new(vox(3.0), 0.0, 0.0);
        tools.apply(&mut world, &mut machines, Some(ground_hit(end)), eye, Vec3::NEG_X, click(), dt);
        assert_eq!(machines.count(), 3, "{:?}", tools.message);
    }

    #[test]
    fn rmb_cancels_a_half_made_row_or_height() {
        let (mut world, mut machines, origin) = wide_scene();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Platform);
        tools.toggle_build_mode();
        let hit = ground_hit(origin);
        let eye = origin + Vec3::Y * vox(3.0);
        let cancel = ToolInput { secondary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, click(), 1.0 / 30.0);
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, cancel, 1.0 / 30.0);
        assert!(tools.line_start.is_none() && machines.count() == 0);
        tools.toggle_build_mode();
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, click(), 1.0 / 30.0);
        assert!(tools.platform_stage.is_some());
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, cancel, 1.0 / 30.0);
        assert!(tools.platform_stage.is_none() && machines.count() == 0);
    }

    #[test]
    fn only_buildings_that_come_in_rows_have_a_mode() {
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Container);
        assert!(!tools.supports_modes() && !tools.toggle_build_mode());
        tools.tool = Tool::Build(MachineKind::Elevator);
        assert!(tools.supports_modes() && tools.toggle_build_mode());
        assert_eq!(tools.build_mode, BuildMode::Row);
        assert!(tools.toggle_build_mode());
        assert_eq!(tools.build_mode, BuildMode::Single);
        tools.tool = Tool::Shovel;
        assert!(!tools.toggle_build_mode());
    }

    #[test]
    fn nothing_is_built_in_the_air() {
        let (mut world, mut machines, origin) = wide_scene();
        let eye = origin + Vec3::Y * vox(3.0);
        for kind in [MachineKind::Platform, MachineKind::Container, MachineKind::Elevator, MachineKind::Drill, MachineKind::Conveyor] {
            let mut tools = Toolbelt::new();
            tools.tool = Tool::Build(kind);
            let plan = tools.build_plan(&world, &machines, None, eye, Vec3::Z).unwrap();
            assert!(plan.in_air, "{kind:?} may hang in the air");
            tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, click(), 1.0 / 30.0);
            assert_eq!(machines.count(), 0, "{kind:?} was built in the air");
            assert!(tools.platform_stage.is_none() && tools.route_start.is_none());
            assert!(tools.message.as_deref().is_some_and(|m| m.contains("air")), "{kind:?}: {:?}", tools.message);
        }
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Container);
        assert!(!tools.build_plan(&world, &machines, Some(&ground_hit(origin)), eye, Vec3::NEG_Y).unwrap().in_air);
    }

    #[test]
    fn buildings_other_than_foundations_cannot_be_raised() {
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Container);
        tools.nudge_height(1.0, false);
        assert_eq!(tools.pose.height_m, 0.0);
        tools.nudge_height(-1.0, false);
        assert_eq!(tools.pose.height_m, -1.0);
        tools.tool = Tool::Build(MachineKind::Platform);
        tools.pose.reset();
        for _ in 0..30 {
            tools.nudge_height(1.0, false);
        }
        assert_eq!(tools.pose.height_m, PLATFORM_STAGE_MAX_RISE_M);
    }

    #[test]
    fn the_ground_is_sampled_once_per_building_session_and_dropped_when_it_ends() {
        let (mut world, mut machines, hit) = bumpy_scene();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Container);
        let eye = hit.point + Vec3::Y * vox(2.0);
        assert!(tools.surface().is_none());
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, ToolInput::default(), 1.0 / 30.0);
        let surface = *tools.surface().expect("sampled on entering build mode");
        let before = tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::NEG_Y).unwrap().lift_m;

        // Digging a trench afterwards does not change what the hologram is judged against.
        for x in -30..30 {
            for z in -30..30 {
                for y in 1..8 {
                    world.set((hit.point + Vec3::new(x as f32, -(y as f32), z as f32)).floor().as_ivec3(), vi_core::AIR);
                }
            }
        }
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, ToolInput::default(), 1.0 / 30.0);
        assert_eq!(tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::NEG_Y).unwrap().lift_m, before);
        assert!((surface.height(hit.point) - tools.surface().unwrap().height(hit.point)).abs() < 1e-6);

        tools.tool = Tool::Shovel;
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, ToolInput::default(), 1.0 / 30.0);
        assert!(tools.surface().is_none(), "the ground must not outlive building");
        tools.tool = Tool::Build(MachineKind::Container);
        tools.apply(&mut world, &mut machines, Some(hit), eye, Vec3::NEG_Y, ToolInput::default(), 1.0 / 30.0);
        assert!(tools.surface().is_some());
    }

    #[test]
    fn walking_out_of_the_sampled_ball_samples_again_around_the_player() {
        let (mut world, mut machines, origin) = wide_scene();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Build(MachineKind::Container);
        let eye = origin + Vec3::Y * vox(2.0);
        tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, ToolInput::default(), 1.0 / 30.0);
        let first = *tools.surface().unwrap();
        let moved = eye + Vec3::X * vox(60.0);
        assert!(first.covers(eye) && !first.covers(moved));
        tools.apply(&mut world, &mut machines, None, moved, Vec3::Z, ToolInput::default(), 1.0 / 30.0);
        assert!(tools.surface().unwrap().covers(moved));
    }

}
