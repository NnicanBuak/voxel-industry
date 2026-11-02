use glam::{IVec3, Mat3, Quat, Vec3};

/// First point of a ray inside a local box, no farther than `reach`.
pub(crate) fn ray_box_entry(eye: Vec3, dir: Vec3, lo: Vec3, hi: Vec3, reach: f32) -> Option<f32> {
    let (mut near, mut far) = (0.0f32, reach);
    for axis in 0..3 {
        if dir[axis] == 0.0 {
            if eye[axis] < lo[axis] || eye[axis] > hi[axis] {
                return None;
            }
            continue;
        }
        let a = (lo[axis] - eye[axis]) / dir[axis];
        let b = (hi[axis] - eye[axis]) / dir[axis];
        near = near.max(a.min(b));
        far = far.min(a.max(b));
        if near > far {
            return None;
        }
    }
    Some(near)
}

/// Unit axis vector most aligned with `v`.
pub fn dominant_axis(v: Vec3) -> IVec3 {
    let a = v.abs();
    if a.x >= a.y && a.x >= a.z {
        IVec3::new(v.x.signum() as i32, 0, 0)
    } else if a.y >= a.z {
        IVec3::new(0, v.y.signum() as i32, 0)
    } else {
        IVec3::new(0, 0, v.z.signum() as i32)
    }
}

/// Default build orientation: local up along gravity's opposite (`up`), forward towards `look`
/// with the heading snapped to `yaw_step` radians. The heading is measured from the grid axis
/// nearest to the look direction, so repeated placements line up with each other and, near a
/// cube-grid pole, with the voxel grid.
pub fn gravity_rotation(up: Vec3, look: Vec3, yaw_step: f32) -> Quat {
    let up = up.normalize();
    let tangent = |v: Vec3| v - up * v.dot(up);
    let mut flat_look = tangent(look);
    if flat_look.length_squared() < 1e-8 {
        flat_look = up.any_orthonormal_vector();
    }
    let flat_look = flat_look.normalize();
    let mut reference = tangent(dominant_axis(flat_look).as_vec3());
    if reference.length_squared() < 1e-8 {
        reference = flat_look;
    }
    let reference = reference.normalize();
    let angle = reference.cross(flat_look).dot(up).atan2(reference.dot(flat_look));
    let snapped = (angle / yaw_step).round() * yaw_step;
    let forward = Quat::from_axis_angle(up, snapped) * reference;
    basis_rotation(up, forward)
}

/// Rotation whose local Y maps to `up` and local Z to `forward` (re-orthogonalized).
pub fn basis_rotation(up: Vec3, forward: Vec3) -> Quat {
    let up = up.normalize();
    let forward = (forward - up * forward.dot(up)).normalize();
    let right = up.cross(forward);
    Quat::from_mat3(&Mat3::from_cols(right, up, forward)).normalize()
}

/// Nearest of the 24 right-angle rotations: each local axis turned to the grid axis it is
/// closest to. Up is kept first, so a nearly upright block stays upright.
pub fn snap_right_angles(q: Quat) -> Quat {
    let up = dominant_axis(q * Vec3::Y).as_vec3();
    let mut forward = q * Vec3::Z;
    forward -= up * forward.dot(up);
    let forward = if forward.length_squared() < 1e-6 { up.any_orthonormal_vector() } else { dominant_axis(forward).as_vec3() };
    basis_rotation(up, forward)
}

/// Local rotation axis for player adjustments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotateAxis {
    /// Around the machine's up axis.
    Yaw,
    /// Around the machine's right axis (tilts forward/back).
    Pitch,
    /// Around the machine's forward axis (tilts sideways).
    Roll,
}

/// Applies a rotation of `radians` about a machine-local axis to a local adjustment.
pub fn rotate_local(adjust: Quat, axis: RotateAxis, radians: f32) -> Quat {
    let local = match axis {
        RotateAxis::Yaw => Vec3::Y,
        RotateAxis::Pitch => Vec3::X,
        RotateAxis::Roll => Vec3::Z,
    };
    (adjust * Quat::from_axis_angle(local, radians)).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rotation_follows_gravity_and_snaps_heading() {
        let up = Vec3::new(0.1, 1.0, 0.05).normalize();
        let look = Vec3::new(0.3, -0.4, 1.0);
        let q = gravity_rotation(up, look, 15f32.to_radians());
        assert!((q * Vec3::Y - up).length() < 1e-4, "up not along gravity");
        let forward = q * Vec3::Z;
        assert!(forward.dot(up).abs() < 1e-4);
        // Heading snapped: 0.3/1.0 is ~16.7°, nearest step is 15°.
        let reference = (Vec3::Z - up * up.z).normalize();
        let angle = reference.cross(forward).dot(up).atan2(reference.dot(forward)).to_degrees();
        assert!((angle.abs() - 15.0).abs() < 0.5, "angle {angle}");
    }

    #[test]
    fn local_rotations_compose() {
        let mut q = Quat::IDENTITY;
        for _ in 0..24 {
            q = rotate_local(q, RotateAxis::Pitch, 15f32.to_radians());
        }
        assert!((q * Vec3::Y - Vec3::Y).length() < 1e-3, "24 × 15° should be a full turn");
    }
}

/// World-space origin and local orientation of a machine connection.
#[derive(Clone, Copy, Debug)]
pub struct PortPose {
    pub origin: Vec3,
    pub rotation: Quat,
}
