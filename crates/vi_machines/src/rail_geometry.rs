//! Shared, metre-parameterised geometry for suspended rail routes.
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use vi_core::units::RAIL_SCALE;

/// Distance from the machine face to the rail port, in metres.
pub const PORT_REACH_M: f32 = 0.90 * RAIL_SCALE;
/// Height of the rail axis above the machine origin, in metres.
pub const PORT_AXIS_M: f32 = 0.47 * RAIL_SCALE;
/// Root-node scale of the turnaround export.
pub const TURNAROUND_SCALE: f32 = 2.894_317_6;
const LEGACY_CORNER_RADIUS_M: f32 = 0.226_932_1;
/// Radius of the authored quarter turn, metres.
pub const CORNER_RADIUS_M: f32 = LEGACY_CORNER_RADIUS_M * RAIL_SCALE;
/// Longest single section, metres.
pub const MAX_LENGTH_M: f32 = 20.0;
/// Steepest allowed incline, degrees.
pub const MAX_SLOPE_DEG: f32 = 20.0;
const MAX_SLOPE: f32 = 0.363_970_25; // tan(20°)
const STEPS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RailAnchor {
    /// Position in world voxels.
    pub position: Vec3,
    /// Points from this anchor towards the other end of the section.
    pub outward: Vec3,
    pub up: Vec3,
}

impl RailAnchor {
    /// Quarter turn of minimum radius leaving the anchor along `outward`, bending to the
    /// right (`side` > 0) or left (`side` < 0) of the travel direction. World voxels.
    pub fn turn_arc(&self, voxel_m: f32, side: f32, steps: usize) -> Vec<Vec3> {
        let (Some(forward), Some(up)) = (self.outward.try_normalize(), self.up.try_normalize())
        else {
            return Vec::new();
        };
        let Some(right) = up.cross(forward).try_normalize() else { return Vec::new() };
        let radius = CORNER_RADIUS_M / voxel_m;
        let sign = if side < 0.0 { -1.0 } else { 1.0 };
        (0..=steps.max(1))
            .map(|i| {
                let t = std::f32::consts::FRAC_PI_2 * i as f32 / steps.max(1) as f32;
                self.position + forward * (radius * t.sin()) + right * (sign * radius * (1.0 - t.cos()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchor(position: Vec3, outward: Vec3) -> RailAnchor {
        RailAnchor {
            position,
            outward,
            up: Vec3::Y,
        }
    }

    #[test]
    fn rail_dimensions_match_authored_metres() {
        assert!((PORT_REACH_M - 2.609_456).abs() < 1e-6);
        assert!((PORT_AXIS_M - 1.362_715_7).abs() < 1e-6);
        assert!((CORNER_RADIUS_M - 0.657_965_84).abs() < 1e-6);
        assert!((crate::rail::CART_SPACING_M - 1.014_788_3).abs() < 1e-6);
        assert!((crate::rail::PARKING_PROGRESS_M - 1.101_770_2).abs() < 1e-6);
        let a = anchor(Vec3::ZERO, Vec3::Z);
        for (radius_m, builds, restores) in [
            (CORNER_RADIUS_M, true, false),
            (LEGACY_CORNER_RADIUS_M, false, true),
            (LEGACY_CORNER_RADIUS_M * 1.5, false, true),
            (LEGACY_CORNER_RADIUS_M * 3.0, false, true),
            (LEGACY_CORNER_RADIUS_M * 2.5, false, false),
        ] {
            let radius = radius_m / 0.1;
            let b = anchor(Vec3::new(radius, 0.0, radius), -Vec3::X);
            let path = RailPath::between(a, b, RailMode::Corner, 0.1);
            assert_eq!(path.is_some(), builds);
            if let Some(path) = path {
                assert!(path.authored_corner().is_some());
            }
            let path = RailPath::restore(a, b, RailMode::Corner, 0.1, true);
            assert_eq!(path.is_some(), restores);
            if let Some(path) = path {
                assert!((path.len_m() - radius_m * std::f32::consts::FRAC_PI_2).abs() < 1e-5);
                assert!(path.authored_corner().is_none());
                assert!(path.uses_legacy_geometry());
            }
        }
    }

    #[test]
    fn cart_covers_original_segment_in_1_6_seconds() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::Z * 32.0, -Vec3::Z);
        let path = RailPath::between(a, b, RailMode::Straight, 0.1).unwrap();
        assert!((path.len_m() / crate::rail::CART_SPEED_M_S - 1.6).abs() < 1e-4);
    }

    #[test]
    fn straight_uses_metres_and_reverses_body_and_direction() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::Z * 100.0, -Vec3::Z);
        let path = RailPath::between(a, b, RailMode::Straight, 0.1).unwrap();
        let cloned = path.clone();
        assert!(Arc::ptr_eq(&path.poses, &cloned.poses));
        assert!(Arc::ptr_eq(&path.distances, &cloned.distances));
        assert!((path.len_m() - 10.0).abs() < 1e-4);
        let top = path.sample(2.0);
        let bottom = path.sample_reverse(8.0);
        assert!(top.position.abs_diff_eq(bottom.position, 1e-4));
        assert!((top.rotation * Vec3::Z).dot(bottom.rotation * Vec3::Z) < -0.999);
        assert!((top.rotation * Vec3::Y).dot(bottom.rotation * Vec3::Y) < -0.999);
    }

    #[test]
    fn rejects_excess_length_and_slope() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let far = anchor(Vec3::Z * 201.0, -Vec3::Z);
        assert!(RailPath::between(a, far, RailMode::Auto, 0.1).is_none());
        let dir = Vec3::new(0.0, 0.5, 1.0).normalize();
        let a = anchor(Vec3::ZERO, dir);
        let b = anchor(dir * 50.0, -dir);
        assert!(RailPath::between(a, b, RailMode::Straight, 0.1).is_none());
    }

    fn near_route(path: &RailPath, point: Vec3) -> f32 {
        path.samples().iter().map(|p| p.position.distance(point)).fold(f32::MAX, f32::min)
    }

    #[test]
    fn diagnoses_tight_bend_with_available_and_required_radius() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::new(1.0, 0.0, 1.0), -Vec3::X);
        assert!(RailPath::between(a, b, RailMode::Straight, 0.1).is_none());
        let d = RailPath::diagnose(a, b, RailMode::Straight, 0.1);
        let path = d.path.expect("ghost route");
        let v = d.violation.expect("violation");
        let RailFault::Curvature { radius_m, required_m } = v.fault else { panic!("{:?}", v.fault) };
        assert!((radius_m - 0.1).abs() < 1e-4 && (required_m - CORNER_RADIUS_M).abs() < 1e-6);
        assert!(path.len_m() > 0.0 && v.distance_m <= path.len_m());
        assert!(near_route(&path, v.position) < 1.0);
    }

    #[test]
    fn diagnoses_steep_incline_at_the_steepest_point() {
        let dir = Vec3::new(0.0, 0.5, 1.0).normalize();
        let (a, b) = (anchor(Vec3::ZERO, dir), anchor(dir * 50.0, -dir));
        assert!(RailPath::between(a, b, RailMode::Straight, 0.1).is_none());
        let d = RailPath::diagnose(a, b, RailMode::Straight, 0.1);
        let path = d.path.expect("ghost route");
        let v = d.violation.expect("violation");
        let RailFault::Slope { degrees, max_degrees } = v.fault else { panic!("{:?}", v.fault) };
        assert!((degrees - 26.565).abs() < 0.05 && max_degrees == MAX_SLOPE_DEG);
        assert!(near_route(&path, v.position) < 1e-3 && v.distance_m <= path.len_m());
    }

    #[test]
    fn diagnoses_excess_length_where_the_limit_is_crossed() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::Z * 201.0, -Vec3::Z);
        assert!(RailPath::between(a, b, RailMode::Auto, 0.1).is_none());
        let d = RailPath::diagnose(a, b, RailMode::Auto, 0.1);
        let path = d.path.expect("ghost route");
        let v = d.violation.expect("violation");
        let RailFault::Length { length_m, max_m } = v.fault else { panic!("{:?}", v.fault) };
        assert!((length_m - 20.1).abs() < 0.01 && max_m == MAX_LENGTH_M);
        assert!((v.distance_m - MAX_LENGTH_M).abs() < 0.3);
        assert!(near_route(&path, v.position) < 1.0);
    }

    #[test]
    fn diagnosis_of_valid_route_matches_between() {
        let cases = [
            (anchor(Vec3::ZERO, Vec3::Z), anchor(Vec3::Z * 100.0, -Vec3::Z), RailMode::Straight),
            (anchor(Vec3::ZERO, Vec3::Z), anchor(Vec3::new(40.0, 0.0, 60.0), -Vec3::X), RailMode::Straight),
            (anchor(Vec3::ZERO, Vec3::Z), anchor(Vec3::new(20.0, 0.0, 30.0), -Vec3::Z), RailMode::Auto),
        ];
        for (a, b, mode) in cases {
            let d = RailPath::diagnose(a, b, mode, 0.1);
            let strict = RailPath::between(a, b, mode, 0.1).expect("valid");
            assert!(d.violation.is_none());
            let path = d.path.unwrap();
            assert_eq!(path.samples().len(), strict.samples().len());
            assert!((path.len_m() - strict.len_m()).abs() < 1e-6);
        }
    }

    #[test]
    fn turn_arc_leaves_along_outward_with_minimum_radius() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let arc = a.turn_arc(0.1, 1.0, 16);
        let radius = CORNER_RADIUS_M / 0.1;
        assert!(arc[0].abs_diff_eq(Vec3::ZERO, 1e-6));
        assert!(arc[16].abs_diff_eq(Vec3::new(radius, 0.0, radius), 1e-4));
        assert!(a.turn_arc(0.1, -1.0, 16)[16].x < 0.0);
    }

    #[test]
    fn quarter_turn_matches_authored_endpoints_and_tangents() {
        let radius = CORNER_RADIUS_M / 0.1;
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::new(radius, 0.0, radius), -Vec3::X);
        let path = RailPath::between(a, b, RailMode::Corner, 0.1).unwrap();
        assert!(path.authored_corner().is_some());
        assert!(path
            .sample(path.len_m())
            .position
            .abs_diff_eq(b.position, 1e-4));
        assert!((path.sample(path.len_m()).rotation * Vec3::Z).dot(Vec3::X) > 0.999);
    }

    #[test]
    fn legacy_orthogonal_section_keeps_its_original_corner_radius() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::new(40.0, 0.0, 60.0), -Vec3::X);
        let path = RailPath::restore(a, b, RailMode::Straight, 0.1, true).unwrap();
        let expected = 10.0 - (2.0 - std::f32::consts::FRAC_PI_2) * LEGACY_CORNER_RADIUS_M;
        assert!((path.len_m() - expected).abs() < 1e-4);
    }

    #[test]
    fn orthogonal_ports_connect_with_straight_arms() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::new(40.0, 0.0, 60.0), -Vec3::X);
        let path = RailPath::between(a, b, RailMode::Straight, 0.1).unwrap();
        assert!(path
            .sample(path.len_m())
            .position
            .abs_diff_eq(b.position, 1e-4));
        assert!((path.sample(0.0).rotation * Vec3::Z).dot(Vec3::Z) > 0.999);
        assert!((path.sample(path.len_m()).rotation * Vec3::Z).dot(Vec3::X) > 0.999);
        let expected = 10.0 - (2.0 - std::f32::consts::FRAC_PI_2) * CORNER_RADIUS_M;
        assert!((path.len_m() - expected).abs() < 0.02);
    }

    #[test]
    fn turnaround_returns_to_port_with_opposite_frame() {
        let anchor = anchor(Vec3::ZERO, Vec3::Z);
        let path = RailPath::turnaround(anchor, 0.1);
        let start = path.sample(0.0);
        let end = path.sample(path.len_m());
        assert!(start.position.abs_diff_eq(end.position, 1e-5));
        assert!((start.rotation * Vec3::Z).abs_diff_eq(-Vec3::Z, 1e-6));
        assert!((end.rotation * Vec3::Z).abs_diff_eq(Vec3::Z, 1e-6));
        assert!((start.rotation * Vec3::Y).abs_diff_eq(Vec3::Y, 1e-6));
        assert!((end.rotation * Vec3::Y).abs_diff_eq(-Vec3::Y, 1e-6));
        assert!((start.rotation * Vec3::Y).dot(end.rotation * Vec3::Y) < -0.99);
        assert!((start.rotation * Vec3::Z).dot(end.rotation * Vec3::Z) < -0.99);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RailMode {
    Auto,
    Straight,
    Corner,
}

#[derive(Clone, Copy, Debug)]
pub struct RailPose {
    pub position: Vec3,
    /// Local +Z is travel direction and +Y points toward the cart body.
    pub rotation: Quat,
}

#[derive(Clone, Debug)]
pub struct RailPath {
    poses: Arc<[RailPose]>,
    distances: Arc<[f32]>,
    authored_corner: Option<RailPose>,
    legacy_geometry: bool,
}

fn rotation(forward: Vec3, up: Vec3) -> Option<Quat> {
    let forward = forward.try_normalize()?;
    let right = up.cross(forward).try_normalize()?;
    let up = forward.cross(right).normalize();
    Some(Quat::from_mat3(&Mat3::from_cols(right, up, forward)).normalize())
}

/// Why a route cannot be built, with the numbers the player needs to fix it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RailFault {
    /// The tightest bend that fits is smaller than the rail can turn.
    Curvature { radius_m: f32, required_m: f32 },
    /// Steepest incline of the route.
    Slope { degrees: f32, max_degrees: f32 },
    Length { length_m: f32, max_m: f32 },
    /// Handles, planes or alignment do not match the selected mode.
    Shape,
}

/// First offence of a route and where it happens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RailViolation {
    pub fault: RailFault,
    /// World voxels.
    pub position: Vec3,
    /// Distance along the traced route to the sample nearest to `position`, metres.
    pub distance_m: f32,
}

/// Route traced without rejection, plus its first offence. `path` is `None` only when
/// the input is degenerate and nothing sensible can be drawn.
#[derive(Clone, Debug)]
pub struct RailDiagnosis {
    pub path: Option<RailPath>,
    pub violation: Option<RailViolation>,
}

type Fault = Option<(RailFault, Vec3)>;

impl RailPath {
    /// Constructs a section with outward-facing handles, in world voxels.
    /// Rejects degenerate routes, sections over 20 m and inclines over 20°.
    pub fn between(a: RailAnchor, b: RailAnchor, mode: RailMode, voxel_m: f32) -> Option<Self> {
        Self::restore(a, b, mode, voxel_m, false)
    }

    pub(crate) fn restore(a: RailAnchor, b: RailAnchor, mode: RailMode, voxel_m: f32, legacy: bool) -> Option<Self> {
        let diagnosis = Self::diagnose_with_geometry(a, b, mode, voxel_m, legacy);
        if diagnosis.violation.is_some() {
            None
        } else {
            let mut path = diagnosis.path?;
            path.legacy_geometry = legacy;
            Some(path)
        }
    }

    pub(crate) fn uses_legacy_geometry(&self) -> bool {
        self.legacy_geometry
    }

    /// Same rules as [`Self::between`], but keeps the route it would have built and
    /// reports the first offence instead of discarding everything.
    pub fn diagnose(a: RailAnchor, b: RailAnchor, mode: RailMode, voxel_m: f32) -> RailDiagnosis {
        Self::diagnose_with_geometry(a, b, mode, voxel_m, false)
    }

    fn diagnose_with_geometry(a: RailAnchor, b: RailAnchor, mode: RailMode, voxel_m: f32, legacy: bool) -> RailDiagnosis {
        let nothing = RailDiagnosis { path: None, violation: None };
        if !voxel_m.is_finite()
            || voxel_m <= 0.0
            || !a.position.is_finite()
            || !b.position.is_finite()
        {
            return nothing;
        }
        let delta = b.position - a.position;
        let chord = delta.length();
        if !chord.is_finite() || chord * voxel_m < 0.001 {
            return nothing;
        }
        let (Some(f0), Some(back), Some(up0), Some(up1)) = (
            a.outward.try_normalize(),
            b.outward.try_normalize(),
            a.up.try_normalize(),
            b.up.try_normalize(),
        ) else {
            return nothing;
        };
        let f1 = -back;
        let mut fault: Fault = None;
        let path = Self::trace(a, b, mode, voxel_m, [f0, f1, up0, up1], &mut fault, legacy);
        let chord_m = chord * voxel_m;
        let path_m = path.as_ref().map_or(chord_m, Self::len_m);
        if chord_m > MAX_LENGTH_M || path_m > MAX_LENGTH_M + 1e-4 {
            let at = path
                .as_ref()
                .map_or(a.position, |p| p.sample(MAX_LENGTH_M.min(p.len_m())).position);
            fault = Some((
                RailFault::Length { length_m: path_m.max(chord_m), max_m: MAX_LENGTH_M },
                at,
            ));
        }
        if path.is_none() && fault.is_none() {
            return nothing;
        }
        let violation = fault.map(|(fault, position)| RailViolation {
            fault,
            position,
            distance_m: path.as_ref().map_or(0.0, |p| p.nearest_distance(position)),
        });
        RailDiagnosis { path, violation }
    }

    fn trace(
        a: RailAnchor,
        b: RailAnchor,
        mode: RailMode,
        voxel_m: f32,
        [f0, f1, up0, up1]: [Vec3; 4],
        fault: &mut Fault,
        legacy: bool,
    ) -> Option<Self> {
        let corner_radius_m = if legacy { LEGACY_CORNER_RADIUS_M } else { CORNER_RADIUS_M };
        let delta = b.position - a.position;
        let chord = delta.length();
        let middle = a.position + delta * 0.5;
        let direction = delta / chord;
        if mode == RailMode::Straight && f0.dot(f1).abs() < 0.02 {
            let radius = corner_radius_m / voxel_m;
            let along0 = delta.dot(f0);
            let along1 = delta.dot(f1);
            if up0.dot(up1) < 0.999
                || f0.dot(up0).abs() > 0.001
                || f1.dot(up0).abs() > 0.001
                || (delta - f0 * along0 - f1 * along1).length() * voxel_m > 0.001
            {
                *fault = Some((RailFault::Shape, middle));
                return Self::curve(a, b, voxel_m, true, [f0, f1, up0, up1], fault);
            }
            // Largest arc that still fits between the two arms.
            let fit = radius.min(along0).min(along1);
            if along0 < radius || along1 < radius {
                *fault = Some((
                    RailFault::Curvature {
                        radius_m: fit.max(0.0) * voxel_m,
                        required_m: corner_radius_m,
                    },
                    a.position + f0 * along0,
                ));
            }
            if fit <= 1e-4 {
                return Self::curve(a, b, voxel_m, true, [f0, f1, up0, up1], &mut None);
            }
            let arc_start = a.position + f0 * (along0 - fit);
            let arc_end = arc_start + (f0 + f1) * fit;
            let mut poses = Vec::with_capacity(STEPS + 3);
            poses.push(RailPose { position: a.position, rotation: rotation(f0, up0)? });
            for i in 0..=STEPS {
                let t = std::f32::consts::FRAC_PI_2 * i as f32 / STEPS as f32;
                let position = arc_start + f0 * (fit * t.sin()) + f1 * (fit * (1.0 - t.cos()));
                let tangent = f0 * t.cos() + f1 * t.sin();
                poses.push(RailPose { position, rotation: rotation(tangent, up0)? });
            }
            poses.push(RailPose {
                position: arc_end + f1 * (along1 - fit),
                rotation: rotation(f1, up1)?,
            });
            return Self::from_poses(poses, voxel_m);
        }
        if mode == RailMode::Corner {
            let right = up0.cross(f0).try_normalize()?;
            let side = f1.dot(right);
            let forward_distance = delta.dot(f0);
            let side_distance = delta.dot(right);
            let radius = forward_distance;
            // The authored quarter turn is horizontal and has a fixed [`CORNER_RADIUS_M`] radius.
            // Reject other shapes instead of silently changing the selected template.
            if side.abs() < 0.999
                || f0.dot(f1).abs() > 0.02
                || up0.dot(up1) < 0.999
                || delta.dot(up0).abs() * voxel_m > 0.001
                || radius <= 0.0
                || (side_distance.abs() - radius).abs() * voxel_m > 0.001
            {
                *fault = Some((RailFault::Shape, middle));
                return Self::curve(a, b, voxel_m, true, [f0, f1, up0, up1], &mut None);
            }
            // Saved 3x rails also accepted half their radius. Keep both paths segmented.
            let early_export = legacy && [1.5, 3.0].into_iter()
                .any(|factor| (radius * voxel_m - LEGACY_CORNER_RADIUS_M * factor).abs() <= 0.001);
            if !early_export && (radius * voxel_m - corner_radius_m).abs() > 0.001 {
                *fault = Some((
                    RailFault::Curvature { radius_m: radius * voxel_m, required_m: corner_radius_m },
                    a.position + f0 * radius,
                ));
            }
            let sign = side.signum();
            let mut poses = Vec::with_capacity(STEPS + 1);
            for i in 0..=STEPS {
                let t = std::f32::consts::FRAC_PI_2 * i as f32 / STEPS as f32;
                let position = a.position
                    + f0 * (radius * t.sin())
                    + right * (sign * radius * (1.0 - t.cos()));
                let tangent = f0 * t.cos() + right * (sign * t.sin());
                poses.push(RailPose { position, rotation: rotation(tangent, up0)? });
            }
            let mut path = Self::from_poses(poses, voxel_m)?;
            if !legacy {
                // The same mesh fits a left turn from its exit, facing backwards.
                path.authored_corner = Some(if sign > 0.0 {
                    path.poses[0]
                } else {
                    RailPose { position: b.position, rotation: rotation(-f1, up0)? }
                });
            }
            return Some(path);
        }
        let mut straight = mode == RailMode::Straight
            || (mode == RailMode::Auto && f0.dot(direction) > 0.999 && f1.dot(direction) > 0.999);
        if mode == RailMode::Straight && (f0.dot(direction) < 0.999 || f1.dot(direction) < 0.999) {
            *fault = Some((RailFault::Shape, middle));
            straight = true;
        }
        Self::curve(a, b, voxel_m, straight, [f0, f1, up0, up1], fault)
    }

    /// Straight line or cubic with handles along the anchors; records the steepest incline.
    fn curve(
        a: RailAnchor,
        b: RailAnchor,
        voxel_m: f32,
        straight: bool,
        [f0, f1, up0, up1]: [Vec3; 4],
        fault: &mut Fault,
    ) -> Option<Self> {
        let delta = b.position - a.position;
        let handle = delta.length() / 3.0;
        let p0 = a.position;
        let p1 = p0 + f0 * handle;
        let p3 = b.position;
        let p2 = p3 - f1 * handle;
        let mut poses = Vec::with_capacity(STEPS + 1);
        // (excess over the limit, degrees, position) of the worst sample.
        let mut worst: Option<(f32, f32, Vec3)> = None;
        for i in 0..=STEPS {
            let t = i as f32 / STEPS as f32;
            let s = 1.0 - t;
            let (position, tangent) = if straight {
                (p0 + delta * t, delta)
            } else {
                (
                    p0 * s * s * s + p1 * 3.0 * s * s * t + p2 * 3.0 * s * t * t + p3 * t * t * t,
                    (p1 - p0) * 3.0 * s * s + (p2 - p1) * 6.0 * s * t + (p3 - p2) * 3.0 * t * t,
                )
            };
            let up = up0.lerp(up1, t).try_normalize()?;
            let vertical = tangent.dot(up).abs();
            let horizontal = (tangent - up * tangent.dot(up)).length();
            if horizontal <= 1e-6 || vertical > horizontal * MAX_SLOPE + 1e-5 {
                let excess = vertical - horizontal * MAX_SLOPE;
                if worst.is_none_or(|(old, _, _)| excess > old) {
                    worst = Some((excess, vertical.atan2(horizontal).to_degrees(), position));
                }
            }
            // A vertical tangent has no frame; reuse the previous one so the ghost still draws.
            let frame = rotation(tangent, up)
                .or_else(|| poses.last().map(|p: &RailPose| p.rotation));
            poses.push(RailPose { position, rotation: frame? });
        }
        if let (Some((_, degrees, position)), None) = (worst, &*fault) {
            *fault = Some((RailFault::Slope { degrees, max_degrees: MAX_SLOPE_DEG }, position));
        }
        Self::from_poses(poses, voxel_m)
    }

    fn from_poses(poses: Vec<RailPose>, voxel_m: f32) -> Option<Self> {
        let mut distances = Vec::with_capacity(poses.len());
        distances.push(0.0);
        for pair in poses.windows(2) {
            distances.push(
                distances.last().copied()? + pair[0].position.distance(pair[1].position) * voxel_m,
            );
        }
        if *distances.last()? <= 1e-6 {
            return None;
        }
        Some(Self {
            poses: poses.into(),
            distances: distances.into(),
            authored_corner: None,
            legacy_geometry: false,
        })
    }

    /// Distance along the route of the sample closest to `point`, metres.
    pub fn nearest_distance(&self, point: Vec3) -> f32 {
        self.poses
            .iter()
            .zip(self.distances.iter())
            .min_by(|x, y| {
                x.0.position.distance_squared(point).total_cmp(&y.0.position.distance_squared(point))
            })
            .map_or(0.0, |(_, d)| *d)
    }

    pub fn len_m(&self) -> f32 {
        self.distances.last().copied().unwrap_or(0.0)
    }
    pub fn samples(&self) -> &[RailPose] {
        &self.poses
    }
    /// Candidate support poses at a fixed spacing; caller resolves ground contact.
    pub fn support_poses(&self, spacing_m: f32) -> Vec<RailPose> {
        if !spacing_m.is_finite() || spacing_m <= 0.0 {
            return Vec::new();
        }
        let count = (self.len_m() / spacing_m).floor() as usize;
        (1..=count)
            .filter_map(|i| {
                let distance = i as f32 * spacing_m;
                (distance < self.len_m() - 1e-4).then(|| self.sample(distance))
            })
            .collect()
    }
    /// Present when the path exactly matches the source quarter-turn geometry.
    pub fn authored_corner(&self) -> Option<RailPose> {
        self.authored_corner
    }
    pub fn sample(&self, distance_m: f32) -> RailPose {
        let d = if distance_m.is_finite() {
            distance_m.clamp(0.0, self.len_m())
        } else {
            0.0
        };
        let i = self
            .distances
            .partition_point(|&x| x < d)
            .clamp(1, self.distances.len() - 1);
        let span = self.distances[i] - self.distances[i - 1];
        let t = if span > 1e-8 {
            (d - self.distances[i - 1]) / span
        } else {
            0.0
        };
        let a = self.poses[i - 1];
        let b = self.poses[i];
        RailPose {
            position: a.position.lerp(b.position, t),
            rotation: a.rotation.slerp(b.rotation, t),
        }
    }
    /// On the underside the body points down, and travel proceeds in reverse.
    pub fn sample_reverse(&self, distance_m: f32) -> RailPose {
        let mut pose = self.sample(self.len_m() - distance_m);
        pose.rotation *= Quat::from_rotation_x(std::f32::consts::PI);
        pose
    }

    /// Fixed teardrop path at the end of a line, travelling from upper to lower side.
    /// The loop extends opposite to `port.outward`.
    pub fn turnaround(port: RailAnchor, voxel_m: f32) -> Self {
        let forward = -port.outward.normalize_or_zero();
        let up = port.up.normalize_or_zero();
        // Measured from the source model. Cubic curves give a smooth closed return.
        let knots = [
            (0.0, 0.0),
            (0.12, 0.018),
            (0.45, 0.19),
            (0.55, 0.15),
            (0.55, 0.04),
            (0.45, 0.0),
            (0.0, 0.0),
        ];
        let point = |i: usize| {
            let (z, y) = (knots[i].0 * TURNAROUND_SCALE, knots[i].1 * TURNAROUND_SCALE);
            port.position + (forward * z + up * y) / voxel_m
        };
        let mut positions = Vec::new();
        // Extrapolated control points make both endpoint tangents parallel to the beam.
        for segment in 0..knots.len() - 1 {
            let p1 = point(segment);
            let p2 = point(segment + 1);
            let p0 = if segment == 0 {
                p2 - forward * p1.distance(p2)
            } else {
                point(segment - 1)
            };
            let p3 = if segment + 2 >= knots.len() {
                p1 - forward * p1.distance(p2)
            } else {
                point(segment + 2)
            };
            for j in 0..16 {
                let t = j as f32 / 16.0;
                positions.push(
                    (p1 * 2.0
                        + (p2 - p0) * t
                        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t * t
                        + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t * t * t)
                        * 0.5,
                );
            }
        }
        positions.push(point(knots.len() - 1));
        let last = positions.len() - 1;
        let mut poses = Vec::with_capacity(positions.len());
        for i in 0..=last {
            let tangent = if i == 0 {
                forward
            } else if i == last {
                -forward
            } else {
                positions[i + 1] - positions[i - 1]
            };
            // Loop lies in the forward/up plane. Its right vector remains constant;
            // consequently the body points up on entry and down on return.
            let right = up.cross(forward).normalize_or_zero();
            let normal = tangent.normalize_or_zero().cross(right);
            let rot = rotation(tangent, normal).unwrap_or(Quat::IDENTITY);
            poses.push(RailPose {
                position: positions[i],
                rotation: rot,
            });
        }
        Self::from_poses(poses, voxel_m).expect("valid turnaround anchor and voxel size")
    }
}
