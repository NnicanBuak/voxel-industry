//! Where the build tool puts a block, and rows of blocks dragged out from it.
//!
//! In row mode a click picks the first block, the crosshair then follows one of its horizontal
//! axes, and a second click fixes the row. Rows never run vertically.
//! The first placement follows the aimed point and local gravity without snapping to neighbours.

use glam::{IVec3, Quat, Vec3};
use vi_machines::{dominant_axis, gravity_rotation, LineSpec, MachineKind, MAX_LINE_BLOCKS};
#[cfg(test)]
use vi_machines::BLOCK_M;
#[cfg(test)]
use vi_machines::MachineSystem;
use vi_world::{RayHit, VoxelWorld};

use crate::build_pose::ZOOP_MAX;

/// Distance in front of the eye a block goes when nothing is under the crosshair, metres.
pub const AIR_BUILD_M: f32 = 3.0;
/// Heading step of the gravity-aligned default orientation, degrees.
const YAW_STEP_DEG: f32 = 15.0;

/// How the build tool lays buildings that come in rows (foundations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
    matches!(kind, MachineKind::Platform)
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
    #[cfg(test)]
    pub autolift: bool,
    /// The hologram is frozen with H.
    pub held: bool,
    /// Nothing is aimed at (or the building was raised off its support): it would hang in the air.
    pub in_air: bool,
}

/// Origin and rotation of the block under the crosshair. It stands along local gravity,
/// turned towards the view and then by the player's `adjust`: on the aimed ground,
/// out from an aimed wall or ceiling, or [`AIR_BUILD_M`] ahead in the air.
#[cfg(test)]
pub fn aim_block(world: &VoxelWorld, _machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, adjust: Quat) -> BlockAim {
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
pub fn aim_building(world: &VoxelWorld, kind: MachineKind, height_m: f32, hit: Option<&RayHit>, eye: Vec3, look: Vec3, adjust: Quat) -> BlockAim {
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

    fn scene() -> (VoxelWorld, MachineSystem, Vec3) {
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

    /// A rock shelf 1.5 m above the aimed point, wider than a container: too much to build into.
    fn bumpy_scene() -> (VoxelWorld, MachineSystem, RayHit) {
        let (mut world, machines, origin) = scene();
        let rock = (0..80)
            .map(|down| world.get((origin - Vec3::Y * down as f32).floor().as_ivec3()))
            .find(|&material| material != vi_core::AIR)
            .expect("ground below the test point");
        let point = origin + Vec3::new(0.37, 0.0, 0.19);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point, distance: vox(2.0), material: vi_core::AIR };
        let (shelf, half) = (vox(1.5).round() as i32, vox(4.0).ceil() as i32);
        let centre = point.floor().as_ivec3();
        for z in -half..=half {
            for x in -half..=half {
                for y in -50..shelf {
                    world.set(centre + IVec3::new(x, y, z), rock);
                }
            }
        }
        (world, machines, hit)
    }

    fn block_plan(tools: &mut Toolbelt, world: &VoxelWorld, machines: &MachineSystem, hit: &RayHit) -> BuildPlan {
        tools.tool = Tool::Build(MachineKind::Container);
        tools.build_plan(world, machines, Some(hit), hit.point + Vec3::Y * vox(2.0), Vec3::NEG_Y).unwrap()
    }

    #[test]
    fn autolift_lifts_out_of_a_shelf_to_the_buried_limit_and_keeps_the_horizontal_pose() {
        let (world, machines, hit) = bumpy_scene();
        let mut tools = Toolbelt::new();
        let plan = block_plan(&mut tools, &world, &machines, &hit);
        assert!(plan.autolift);
        assert!(plan.lift_m > 0.5, "the shelf was ignored");
        let up = world.up_at(hit.point);
        let free = aim_building(&world, MachineKind::Container, MachineKind::Container.default_length_m(), Some(&hit), hit.point + Vec3::Y * vox(2.0), Vec3::NEG_Y, Quat::IDENTITY);
        let moved = plan.line.origin - free.origin;
        assert!((moved.dot(up) - vox(plan.lift_m)).abs() < 1e-3);
        assert!((moved - up * moved.dot(up)).length() < 1e-3, "autolift moved the building sideways");
        assert!(machines.line_lift_m(&world, &plan.line) == 0.0, "the lifted building is still buried past the limit");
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
        // Only foundations can be raised; every other building can be sunk by hand.
        tools.nudge_height(-1.0, true);
        let lowered = block_plan(&mut tools, &world, &machines, &hit);
        let up = world.up_at(hit.point);
        assert!(((base.line.origin - lowered.line.origin).dot(up) - vox(0.5)).abs() < 1e-3);
        assert!((lowered.lift_m - base.lift_m).abs() < 1e-6);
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
    fn wide_scene() -> (VoxelWorld, MachineSystem, Vec3) {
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
