//! Manual layer of the building pose: the held hologram, its nudges and height offset, the
//! snapping grids and the verdict the hologram shows.
//!
//! The placement pipeline itself lives in [`crate::tools::Toolbelt::build_plan`]: raycast,
//! snapping, rotation, autolift, manual offset, clearance. Everything here is a pure helper
//! of one of those steps, so it is unit-testable without a world.

use glam::{Quat, Vec3};
use vi_machines::{MachineKind, PlaceError, PLATFORM_M};

/// How close the crosshair must be to a building's belt connection to snap to it, metres.
pub const PORT_SNAP_M: f32 = 1.5;
/// Farthest the build tool reaches along the crosshair ray, metres.
pub const BUILD_REACH_M: f32 = 20.0;
/// Horizontal step of the world foundation grid, metres.
// NOTE: follows the foundation footprint so neighbours tile without gaps.
pub const FOUNDATION_GRID_M: f32 = PLATFORM_M;
/// Horizontal step of large equipment on the grid, metres.
pub const EQUIPMENT_GRID_M: f32 = 1.0;
/// Vertical step of the grid for foundations and large equipment, metres.
pub const GRID_VERTICAL_M: f32 = 1.0;
/// Heading step of a foundation, degrees; Alt selects the fine step.
pub const FOUNDATION_ROTATE_STEP_DEG: f32 = 45.0;
/// Page Up / Page Down height step, metres; halved while Ctrl is held.
pub const HEIGHT_STEP_M: f32 = 1.0;
pub const HEIGHT_STEP_FINE_M: f32 = 0.5;
/// Arrow-key step of a held hologram, metres.
pub const NUDGE_STEP_M: f32 = 1.0;
/// Most foundations Zoop lays along one side.
pub const ZOOP_MAX: usize = 10;
/// Rate at which the ghost glides to a new autolift height, 1/s.
pub const LIFT_GLIDE_RATE: f32 = 16.0;

/// What the hologram tells the player about the pose it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildVerdict {
    Allowed,
    /// Buildable, but a soft-clearance building crosses another building.
    Warning,
    Forbidden,
}

impl BuildVerdict {
    /// Combine the hard checks with the soft-clearance overlap test.
    pub fn from_checks(result: Result<(), PlaceError>, soft_overlap: bool) -> Self {
        match result {
            Ok(()) if soft_overlap => Self::Warning,
            Ok(()) => Self::Allowed,
            Err(_) => Self::Forbidden,
        }
    }
}

/// Horizontal and vertical grid steps of a building, metres. Everything standing on a
/// foundation snaps to a 1 m grid; foundations follow the world foundation grid.
pub fn grid_steps_m(kind: MachineKind) -> (f32, f32) {
    match kind {
        MachineKind::Platform => (FOUNDATION_GRID_M, GRID_VERTICAL_M),
        _ => (EQUIPMENT_GRID_M, GRID_VERTICAL_M),
    }
}

/// Round `local` (x and z horizontal, y along gravity) to the grid.
pub fn snap_to_grid(local: Vec3, horizontal: f32, vertical: f32) -> Vec3 {
    Vec3::new(
        (local.x / horizontal).round() * horizontal,
        (local.y / vertical).round() * vertical,
        (local.z / horizontal).round() * horizontal,
    )
}

/// Round a lift up to the vertical grid so a lifted building stays on it.
pub fn lift_on_grid(lift_m: f32, vertical: f32) -> f32 {
    if lift_m <= 0.0 { 0.0 } else { (lift_m / vertical - 1e-4).ceil() * vertical }
}

/// Ease `shown` towards `target` over `dt` seconds without overshooting.
pub fn glide(shown: f32, target: f32, dt: f32) -> f32 {
    let k = 1.0 - (-LIFT_GLIDE_RATE * dt.max(0.0)).exp();
    shown + (target - shown) * k
}

/// Hologram frozen with H, in world voxels.
#[derive(Clone, Copy, Debug)]
pub struct HeldPose {
    pub origin: Vec3,
    pub rotation: Quat,
}

/// Player adjustments applied after snapping and autolift.
#[derive(Clone, Copy, Debug, Default)]
pub struct ManualPose {
    pub held: Option<HeldPose>,
    /// Height offset of the free hologram along local up, metres.
    pub height_m: f32,
    /// Building the pose was made for; picking another one starts from scratch.
    pub kind: Option<MachineKind>,
}

impl ManualPose {
    /// H: freeze the hologram where it is, or release it. The height offset is folded into
    /// the frozen pose, so neither transition makes the hologram jump.
    pub fn toggle_hold(&mut self, shown: HeldPose) {
        self.held = if self.held.is_some() { None } else { Some(shown) };
        self.height_m = 0.0;
    }

    pub fn is_held(&self) -> bool {
        self.held.is_some()
    }

    /// Back to the free hologram.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Page Up / Page Down: raise or lower by one step; `direction` is `1.0` or `-1.0`.
    pub fn nudge_height(&mut self, direction: f32, fine: bool, voxel_m: f32) {
        let step = direction * if fine { HEIGHT_STEP_FINE_M } else { HEIGHT_STEP_M };
        match &mut self.held {
            Some(held) => held.origin += held.rotation * Vec3::Y * (step / voxel_m),
            None => self.height_m += step,
        }
    }

    /// Arrow keys: move a held hologram one step along the horizontal axis of its own frame
    /// closest to `direction` (world space). Returns `false` when nothing is held.
    pub fn nudge_horizontal(&mut self, direction: Vec3, voxel_m: f32) -> bool {
        let Some(held) = &mut self.held else { return false };
        let local = held.rotation.inverse() * direction;
        let axis = if local.x.abs() >= local.z.abs() { Vec3::X * local.x.signum() } else { Vec3::Z * local.z.signum() };
        if !axis.is_finite() {
            return true;
        }
        held.origin += held.rotation * axis * (NUDGE_STEP_M / voxel_m);
        true
    }

    /// Turn a held hologram about its own up axis by `radians`.
    pub fn turn_held(&mut self, radians: f32) {
        if let Some(held) = &mut self.held {
            let up = held.rotation * Vec3::Y;
            held.rotation = (Quat::from_axis_angle(up, radians) * held.rotation).normalize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_rounds_each_axis_to_its_own_step() {
        let snapped = snap_to_grid(Vec3::new(4.9, 1.4, -3.1), 4.0, 1.0);
        assert_eq!(snapped, Vec3::new(4.0, 1.0, -4.0));
    }

    #[test]
    fn lifting_on_the_grid_only_rounds_up_and_never_adds_a_step_to_a_clean_height() {
        assert_eq!(lift_on_grid(0.0, 1.0), 0.0);
        assert_eq!(lift_on_grid(0.01, 1.0), 1.0);
        assert_eq!(lift_on_grid(2.0, 1.0), 2.0);
        assert_eq!(lift_on_grid(2.3, 1.0), 3.0);
    }

    #[test]
    fn hold_folds_the_offset_and_arrows_move_only_the_held_pose() {
        let mut pose = ManualPose::default();
        assert!(!pose.nudge_horizontal(Vec3::X, 0.1));
        pose.nudge_height(1.0, false, 0.1);
        assert_eq!(pose.height_m, 1.0);
        pose.toggle_hold(HeldPose { origin: Vec3::ZERO, rotation: Quat::IDENTITY });
        assert_eq!(pose.height_m, 0.0);
        assert!(pose.nudge_horizontal(Vec3::new(0.2, 0.0, -0.9), 0.1));
        pose.nudge_height(-1.0, true, 0.1);
        let held = pose.held.unwrap();
        assert!(held.origin.distance(Vec3::new(0.0, -5.0, -10.0)) < 1e-4);
        pose.toggle_hold(held);
        assert!(!pose.is_held());
    }

    #[test]
    fn everything_but_foundations_snaps_to_one_metre() {
        for kind in [MachineKind::Conveyor, MachineKind::Elevator, MachineKind::Container, MachineKind::Drill] {
            assert_eq!(grid_steps_m(kind), (1.0, 1.0));
        }
        assert_eq!(grid_steps_m(MachineKind::Platform).0, FOUNDATION_GRID_M);
    }

    #[test]
    fn gliding_converges_without_overshoot() {
        let mut shown = 0.0;
        for _ in 0..120 {
            shown = glide(shown, 1.0, 1.0 / 60.0);
            assert!(shown <= 1.0);
        }
        assert!(shown > 0.99);
    }

    #[test]
    fn soft_overlap_downgrades_only_an_accepted_pose_to_a_warning() {
        assert_eq!(BuildVerdict::from_checks(Ok(()), false), BuildVerdict::Allowed);
        assert_eq!(BuildVerdict::from_checks(Ok(()), true), BuildVerdict::Warning);
        assert_eq!(BuildVerdict::from_checks(Err(PlaceError::Overlap), true), BuildVerdict::Forbidden);
    }
}
