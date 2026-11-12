//! Shared, metre-parameterised geometry for suspended rail routes.
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use vi_core::units::RAIL_SCALE;

/// Distance from the machine face to the rail port, in metres.
pub const PORT_REACH_M: f32 = 0.90 * RAIL_SCALE;
/// Height of the rail axis above the machine origin, in metres.
pub const PORT_AXIS_M: f32 = 0.47 * RAIL_SCALE;
/// Radius of the authored quarter turn, metres.
pub const CORNER_RADIUS_M: f32 = 0.226_932_1 * RAIL_SCALE;
const MAX_LENGTH_M: f32 = 20.0;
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
    fn rail_dimensions_are_one_and_a_half_times_the_original() {
        // Original values, before the rails were enlarged.
        const OLD_REACH: f32 = 0.90;
        const OLD_AXIS: f32 = 0.47;
        const OLD_RADIUS: f32 = 0.226_932_1;
        const OLD_SPACING: f32 = 0.35;
        const OLD_PARKING: f32 = 0.38;
        const OLD_SPEED: f32 = 2.0;
        let k = 1.5;
        assert!((RAIL_SCALE - k).abs() < 1e-6);
        assert!((PORT_REACH_M - OLD_REACH * k).abs() < 1e-6);
        assert!((PORT_AXIS_M - OLD_AXIS * k).abs() < 1e-6);
        assert!((CORNER_RADIUS_M - OLD_RADIUS * k).abs() < 1e-6);
        assert!((crate::rail::CART_SPACING_M - OLD_SPACING * k).abs() < 1e-6);
        assert!((crate::rail::PARKING_PROGRESS_M - OLD_PARKING * k).abs() < 1e-6);
        assert!((crate::rail::CART_SPEED_M_S - OLD_SPEED * k).abs() < 1e-6);
        // A straight segment between two ports 3.2 m apart is 4.8 m now.
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::Z * 48.0, -Vec3::Z);
        let path = RailPath::between(a, b, RailMode::Straight, 0.1).unwrap();
        assert!((path.len_m() - 3.2 * k).abs() < 1e-4);
        // The authored quarter turn only accepts the enlarged radius.
        let radius = CORNER_RADIUS_M / 0.1;
        let b = anchor(Vec3::new(radius, 0.0, radius), -Vec3::X);
        assert!(RailPath::between(a, b, RailMode::Corner, 0.1).is_some());
        let old = OLD_RADIUS / 0.1;
        let b = anchor(Vec3::new(old, 0.0, old), -Vec3::X);
        assert!(RailPath::between(a, b, RailMode::Corner, 0.1).is_none());
    }

    #[test]
    fn travel_time_between_ports_is_unchanged_by_the_scale() {
        use crate::rail::CART_SPEED_M_S;
        let old = {
            let path = RailPath::between(anchor(Vec3::ZERO, Vec3::Z), anchor(Vec3::Z * 32.0, -Vec3::Z), RailMode::Straight, 0.1).unwrap();
            path.len_m() / 2.0
        };
        let new = {
            let path = RailPath::between(anchor(Vec3::ZERO, Vec3::Z), anchor(Vec3::Z * 48.0, -Vec3::Z), RailMode::Straight, 0.1).unwrap();
            path.len_m() / CART_SPEED_M_S
        };
        assert!((old - new).abs() < 1e-4, "{old} s vs {new} s");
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
        assert!(path.len_m() < 10.0 && path.len_m() > 9.8);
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
}

fn rotation(forward: Vec3, up: Vec3) -> Option<Quat> {
    let forward = forward.try_normalize()?;
    let right = up.cross(forward).try_normalize()?;
    let up = forward.cross(right).normalize();
    Some(Quat::from_mat3(&Mat3::from_cols(right, up, forward)).normalize())
}

impl RailPath {
    /// Constructs a section with outward-facing handles, in world voxels.
    /// Rejects degenerate routes, sections over 20 m and inclines over 20°.
    pub fn between(a: RailAnchor, b: RailAnchor, mode: RailMode, voxel_m: f32) -> Option<Self> {
        if !voxel_m.is_finite()
            || voxel_m <= 0.0
            || !a.position.is_finite()
            || !b.position.is_finite()
        {
            return None;
        }
        let delta = b.position - a.position;
        let chord = delta.length();
        if !chord.is_finite() || chord * voxel_m < 0.001 || chord * voxel_m > MAX_LENGTH_M {
            return None;
        }
        let f0 = a.outward.try_normalize()?;
        let f1 = -b.outward.try_normalize()?;
        let up0 = a.up.try_normalize()?;
        let up1 = b.up.try_normalize()?;
        let direction = delta / chord;
        if mode == RailMode::Straight && f0.dot(f1).abs() < 0.02 {
            let radius = CORNER_RADIUS_M / voxel_m;
            let along0 = delta.dot(f0);
            let along1 = delta.dot(f1);
            if up0.dot(up1) < 0.999
                || f0.dot(up0).abs() > 0.001
                || f1.dot(up0).abs() > 0.001
                || (delta - f0 * along0 - f1 * along1).length() * voxel_m > 0.001
                || along0 < radius
                || along1 < radius
            {
                return None;
            }
            let arc_start = a.position + f0 * (along0 - radius);
            let arc_end = arc_start + (f0 + f1) * radius;
            let mut poses = Vec::with_capacity(STEPS + 3);
            poses.push(RailPose {
                position: a.position,
                rotation: rotation(f0, up0)?,
            });
            for i in 0..=STEPS {
                let t = std::f32::consts::FRAC_PI_2 * i as f32 / STEPS as f32;
                let position =
                    arc_start + f0 * (radius * t.sin()) + f1 * (radius * (1.0 - t.cos()));
                let tangent = f0 * t.cos() + f1 * t.sin();
                poses.push(RailPose {
                    position,
                    rotation: rotation(tangent, up0)?,
                });
            }
            poses.push(RailPose {
                position: arc_end + f1 * (along1 - radius),
                rotation: rotation(f1, up1)?,
            });
            let path = Self::from_poses(poses, voxel_m)?;
            return if path.len_m() <= MAX_LENGTH_M + 1e-4 {
                Some(path)
            } else {
                None
            };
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
                || (radius * voxel_m - CORNER_RADIUS_M).abs() > 0.001
            {
                return None;
            }
            let sign = side.signum();
            let mut poses = Vec::with_capacity(STEPS + 1);
            for i in 0..=STEPS {
                let t = std::f32::consts::FRAC_PI_2 * i as f32 / STEPS as f32;
                let position = a.position
                    + f0 * (radius * t.sin())
                    + right * (sign * radius * (1.0 - t.cos()));
                let tangent = f0 * t.cos() + right * (sign * t.sin());
                poses.push(RailPose {
                    position,
                    rotation: rotation(tangent, up0)?,
                });
            }
            let mut path = Self::from_poses(poses, voxel_m)?;
            // Left turns use segmented geometry; the source quarter turn faces right.
            if sign > 0.0 {
                path.authored_corner = Some(path.poses[0]);
            }
            return Some(path);
        }
        let straight = mode == RailMode::Straight
            || (mode == RailMode::Auto && f0.dot(direction) > 0.999 && f1.dot(direction) > 0.999);
        if mode == RailMode::Straight && (f0.dot(direction) < 0.999 || f1.dot(direction) < 0.999) {
            return None;
        }
        let handle = chord / 3.0;
        let p0 = a.position;
        let p1 = p0 + f0 * handle;
        let p3 = b.position;
        let p2 = p3 - f1 * handle;
        let mut poses = Vec::with_capacity(STEPS + 1);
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
                return None;
            }
            poses.push(RailPose {
                position,
                rotation: rotation(tangent, up)?,
            });
        }
        let path = Self::from_poses(poses, voxel_m)?;
        if path.len_m() > MAX_LENGTH_M + 1e-4 {
            None
        } else {
            Some(path)
        }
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
        })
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
            let (z, y) = (knots[i].0 * RAIL_SCALE, knots[i].1 * RAIL_SCALE);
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
