//! Oriented boxes shared by the player collider and by solids that granular matter must avoid.

use glam::{IVec3, Vec2, Vec3};

/// Box with arbitrary orientation, world voxel coordinates.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct OrientedBox {
    pub center: Vec3,
    /// Orthonormal axes; `half[k]` is the half extent along `axes[k]`.
    pub axes: [Vec3; 3],
    pub half: Vec3,
}

impl OrientedBox {
    /// Half extents of the smallest world-axis box around this one.
    #[inline]
    pub fn aabb_half(&self) -> Vec3 {
        self.axes[0].abs() * self.half.x
            + self.axes[1].abs() * self.half.y
            + self.axes[2].abs() * self.half.z
    }

    /// Whether a block of `size`³ voxels with minimum corner `min` is touched by the box.
    ///
    /// Separating axes: the three world axes and the three box axes. The nine edge-edge axes are
    /// skipped, so near an edge the test may report a touch up to ~0.3 voxel early. It never
    /// misses a real overlap, which is what colliders and obstacles need.
    #[inline]
    pub fn overlaps_block(&self, min: IVec3, size: i32) -> bool {
        let h = size as f32 * 0.5;
        let d = min.as_vec3() + Vec3::splat(h) - self.center;
        if d.abs().cmpge(self.aabb_half() + Vec3::splat(h)).any() {
            return false;
        }
        for k in 0..3 {
            let a = self.axes[k];
            if d.dot(a).abs() >= self.half[k] + h * (a.x.abs() + a.y.abs() + a.z.abs()) {
                return false;
            }
        }
        true
    }

    /// Minimum translation that moves this box out of an axis-aligned voxel block.
    ///
    /// Uses all 15 separating axes, so unlike [`Self::overlaps_block`] the returned direction
    /// does not rely on the conservative edge approximation.
    #[inline]
    pub fn separation_from_block(&self, min: IVec3, size: i32) -> Option<Vec3> {
        let h = size as f32 * 0.5;
        let block_center = min.as_vec3() + Vec3::splat(h);
        let delta = self.center - block_center;
        let world_axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let mut least = f32::INFINITY;
        let mut correction = Vec3::ZERO;

        let mut test_axis = |axis: Vec3| -> bool {
            let length_squared = axis.length_squared();
            if length_squared < 1e-10 {
                return true;
            }
            let axis = axis / length_squared.sqrt();
            let box_radius = self.half.x * axis.dot(self.axes[0]).abs()
                + self.half.y * axis.dot(self.axes[1]).abs()
                + self.half.z * axis.dot(self.axes[2]).abs();
            let block_radius = h * (axis.x.abs() + axis.y.abs() + axis.z.abs());
            let signed_distance = delta.dot(axis);
            let penetration = box_radius + block_radius - signed_distance.abs();
            if penetration <= 0.0 {
                return false;
            }
            if penetration < least {
                least = penetration;
                correction = axis
                    * if signed_distance >= 0.0 {
                        penetration
                    } else {
                        -penetration
                    };
            }
            true
        };

        for axis in world_axes {
            if !test_axis(axis) {
                return None;
            }
        }
        for axis in self.axes {
            if !test_axis(axis) {
                return None;
            }
        }
        for box_axis in self.axes {
            for world_axis in world_axes {
                if !test_axis(box_axis.cross(world_axis)) {
                    return None;
                }
            }
        }
        Some(correction)
    }

    /// Single-voxel form of [`Self::overlaps_block`].
    #[inline]
    pub fn overlaps_cell(&self, cell: IVec3) -> bool {
        self.overlaps_block(cell, 1)
    }

    /// Same box grown by `by` voxels on every side.
    pub fn inflated(&self, by: f32) -> Self {
        Self {
            half: self.half + Vec3::splat(by),
            ..*self
        }
    }

    /// Extends the box along `-axes[1]` (its local down) by `by` voxels.
    pub fn extended_down(&self, by: f32) -> Self {
        Self {
            center: self.center - self.axes[1] * (by * 0.5),
            half: Vec3::new(self.half.x, self.half.y + by * 0.5, self.half.z),
            ..*self
        }
    }
}

/// Finite cylinder with an arbitrary axis, in world voxel coordinates.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct OrientedCylinder {
    pub center: Vec3,
    pub axis: Vec3,
    pub radius: f32,
    pub half_height: f32,
}

impl OrientedCylinder {
    /// Half extents of the cylinder's world-axis-aligned bounds.
    #[inline]
    pub fn aabb_half(&self) -> Vec3 {
        let axis = self.axis.normalize_or_zero();
        let radial = (Vec3::ONE - axis * axis).max(Vec3::ZERO);
        let radial = Vec3::new(radial.x.sqrt(), radial.y.sqrt(), radial.z.sqrt());
        axis.abs() * self.half_height + radial * self.radius
    }

    /// Minimum translation that separates this cylinder from an axis-aligned voxel block.
    ///
    /// The block is clipped to the cylinder's axial slab, then projected onto the plane normal
    /// to the cylinder axis. A disk/polygon distance test handles the circular side wall, while
    /// the axial intervals handle the flat caps.
    #[inline]
    pub fn separation_from_block(&self, min: IVec3, size: i32) -> Option<Vec3> {
        let axis = self.axis.normalize_or_zero();
        if axis.length_squared() < 0.99 || self.radius <= 0.0 || self.half_height <= 0.0 {
            return None;
        }
        let size = size as f32;
        let block_min = min.as_vec3();
        let block_center = block_min + Vec3::splat(size * 0.5);
        let block_half = size * 0.5;
        let delta = block_center - self.center;
        let axial_distance = delta.dot(axis);
        let block_axial_half = block_half * axis.abs().element_sum();
        let axial_penetration = self.half_height + block_axial_half - axial_distance.abs();
        if axial_penetration <= 0.0 {
            return None;
        }

        let corners = std::array::from_fn::<_, 8, _>(|i| {
            block_min
                + Vec3::new(
                    if i & 1 == 0 { 0.0 } else { size },
                    if i & 2 == 0 { 0.0 } else { size },
                    if i & 4 == 0 { 0.0 } else { size },
                )
        });
        let basis_x = axis.any_orthonormal_vector().normalize();
        let basis_y = axis.cross(basis_x).normalize();
        let mut projected = Vec::with_capacity(32);
        let half_height = self.half_height;

        let mut add_projected = |point: Vec3| {
            let relative = point - self.center;
            projected.push(Vec2::new(relative.dot(basis_x), relative.dot(basis_y)));
        };
        for &corner in &corners {
            let axial = (corner - self.center).dot(axis);
            if axial >= -half_height && axial <= half_height {
                add_projected(corner);
            }
        }
        for i in 0..8 {
            for bit in [1, 2, 4] {
                let j = i ^ bit;
                if j <= i {
                    continue;
                }
                let a = corners[i];
                let b = corners[j];
                let axial_a = (a - self.center).dot(axis);
                let axial_b = (b - self.center).dot(axis);
                let difference = axial_b - axial_a;
                if difference.abs() < 1e-8 {
                    continue;
                }
                for plane in [-half_height, half_height] {
                    let t = (plane - axial_a) / difference;
                    if (0.0..=1.0).contains(&t) {
                        add_projected(a.lerp(b, t));
                    }
                }
            }
        }

        let hull = convex_hull_2d(projected);
        let horizontal = disk_polygon_separation(&hull, self.radius)?;
        let horizontal_correction = basis_x * horizontal.x + basis_y * horizontal.y;
        let axial_sign = if axial_distance >= 0.0 { 1.0 } else { -1.0 };
        let vertical_correction = axis * axial_sign * axial_penetration;
        if vertical_correction.length_squared() < horizontal_correction.length_squared() {
            Some(vertical_correction)
        } else {
            Some(horizontal_correction)
        }
    }

    #[inline]
    pub fn overlaps_cell(&self, cell: IVec3) -> bool {
        self.separation_from_block(cell, 1).is_some()
    }
}

/// Capsule with a line segment of length `2 * half_segment` and spherical ends.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct OrientedCapsule {
    pub center: Vec3,
    pub axis: Vec3,
    pub radius: f32,
    pub half_segment: f32,
}

impl OrientedCapsule {
    pub fn aabb_half(&self) -> Vec3 {
        self.axis.abs() * self.half_segment + Vec3::splat(self.radius)
    }

    /// Exact segment/AABB distance, evaluated on its piecewise quadratic intervals.
    /// The rounded ends slide over voxel edges without a box-shaped foot catching them.
    pub fn separation_from_block(&self, min: IVec3, size: i32) -> Option<Vec3> {
        let lo = min.as_vec3();
        let hi = lo + Vec3::splat(size as f32);
        self.separation_from_aabb(lo, hi)
    }

    /// Separation from an oriented building collider, in world voxel coordinates.
    pub fn separation_from_box(&self, obstacle: &OrientedBox) -> Option<Vec3> {
        let to_local = |v: Vec3| Vec3::new(v.dot(obstacle.axes[0]), v.dot(obstacle.axes[1]), v.dot(obstacle.axes[2]));
        let local = Self {
            center: to_local(self.center - obstacle.center),
            axis: to_local(self.axis),
            radius: self.radius,
            half_segment: self.half_segment,
        };
        local.separation_from_aabb(-obstacle.half, obstacle.half).map(|v| {
            obstacle.axes[0] * v.x + obstacle.axes[1] * v.y + obstacle.axes[2] * v.z
        })
    }

    /// Separate the player's swept-sphere segment from a finite solid cylinder.
    /// A box proxy would block empty corners beside a wheel or flatten its rim.
    pub fn separation_from_cylinder(&self, obstacle: &OrientedCylinder) -> Option<Vec3> {
        let axis = obstacle.axis.normalize_or_zero();
        if axis.length_squared() < 0.99 || obstacle.radius <= 0.0 || obstacle.half_height <= 0.0 {
            return None;
        }
        if (self.center - obstacle.center).abs().cmpge(self.aabb_half() + obstacle.aabb_half()).any() {
            return None;
        }
        // The point-to-convex-solid squared distance is convex along a segment.
        // Its derivative is the projection residual dotted with the segment direction.
        // Locate its zero using a fixed number of bisections (no world-space sampling).
        let center = self.center - obstacle.center;
        let start = center - self.axis * self.half_segment;
        let direction = self.axis * (2.0 * self.half_segment);
        let residual = |t: f32| {
            let p = start + direction * t;
            let axial = p.dot(axis);
            let radial = p - axis * axial;
            let excess = (axial.abs() - obstacle.half_height).max(0.0);
            let radial_distance = radial.length();
            axis * (axial.signum() * excess)
                + if radial_distance > obstacle.radius {
                    radial * ((radial_distance - obstacle.radius) / radial_distance)
                } else { Vec3::ZERO }
        };
        let a = residual(0.0);
        let b = residual(1.0);
        let delta = if a.dot(direction) >= 0.0 {
            a
        } else if b.dot(direction) <= 0.0 {
            b
        } else {
            let mut lo = 0.0;
            let mut hi = 1.0;
            for _ in 0..24 {
                let mid = (lo + hi) * 0.5;
                if residual(mid).dot(direction) < 0.0 { lo = mid; } else { hi = mid; }
            }
            residual((lo + hi) * 0.5)
        };
        let distance = delta.length();
        if distance >= self.radius {
            return None;
        }
        if distance > 1e-5 {
            // At the closest pair of convex sets, this normal separates the entire
            // capsule, including the spherical caps, when moved by the penetration.
            return Some(delta * ((self.radius - distance) / distance));
        }
        // The segment crosses the cylinder itself. Use a valid separating support
        // plane rather than normalize a zero-length closest pair. Try both end caps
        // and several radial directions; the shortest valid correction wins.
        let mut correction = Vec3::splat(f32::INFINITY);
        let mut test = |normal: Vec3, support: f32| {
            let segment_min = center.dot(normal) - self.half_segment * self.axis.dot(normal).abs();
            let penetration = support + self.radius - segment_min;
            if penetration > 0.0 && penetration * penetration < correction.length_squared() {
                correction = normal * penetration;
            }
        };
        test(axis, obstacle.half_height);
        test(-axis, obstacle.half_height);
        let radial_center = center - axis * center.dot(axis);
        let radial_direction = self.axis - axis * self.axis.dot(axis);
        for candidate in [radial_center, axis.cross(radial_direction), radial_direction, axis.any_orthonormal_vector()] {
            let Some(normal) = candidate.try_normalize() else { continue };
            test(normal, obstacle.radius);
            test(-normal, obstacle.radius);
        }
        Some(correction)
    }

    fn separation_from_aabb(&self, lo: Vec3, hi: Vec3) -> Option<Vec3> {
        if (self.center - (lo + hi) * 0.5).abs()
            .cmpge(self.aabb_half() + (hi - lo) * 0.5).any()
        {
            return None;
        }
        let start = self.center - self.axis * self.half_segment;
        let direction = self.axis * (2.0 * self.half_segment);
        let mut cuts = [1.0_f32; 8];
        cuts[0] = 0.0;
        let mut count = 2;
        for k in 0..3 {
            if direction[k].abs() > 1e-8 {
                for plane in [lo[k], hi[k]] {
                    let t = (plane - start[k]) / direction[k];
                    if t > 0.0 && t < 1.0 {
                        cuts[count] = t;
                        count += 1;
                    }
                }
            }
        }
        cuts[..count].sort_unstable_by(f32::total_cmp);
        let mut closest = Vec3::splat(f32::INFINITY);
        for interval in cuts[..count].windows(2) {
            let middle = start + direction * ((interval[0] + interval[1]) * 0.5);
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for k in 0..3 {
                let plane = if middle[k] < lo[k] { lo[k] }
                    else if middle[k] > hi[k] { hi[k] } else { continue };
                numerator += direction[k] * (start[k] - plane);
                denominator += direction[k] * direction[k];
            }
            let t = if denominator > 1e-12 {
                (-numerator / denominator).clamp(interval[0], interval[1])
            } else { interval[0] };
            let point = start + direction * t;
            let delta = point - point.clamp(lo, hi);
            if delta.length_squared() < closest.length_squared() {
                closest = delta;
            }
        }
        let distance = closest.length();
        if distance >= self.radius {
            return None;
        }
        if distance > 1e-6 {
            return Some(closest * ((self.radius - distance) / distance));
        }
        // If the segment itself crosses the block, separate their projected intervals.
        let delta = self.center - (lo + hi) * 0.5;
        let half = (hi - lo) * 0.5;
        let mut correction = Vec3::splat(f32::INFINITY);
        for axis in [Vec3::X, Vec3::Y, Vec3::Z, self.axis] {
            let box_radius = if half.x == half.y && half.y == half.z {
                half.x * axis.abs().element_sum()
            } else {
                half.dot(axis.abs())
            };
            let radius = self.radius + self.half_segment * self.axis.dot(axis).abs()
                + box_radius;
            let signed = delta.dot(axis);
            let candidate = axis * (radius - signed.abs()) * if signed >= 0.0 { 1.0 } else { -1.0 };
            if candidate.length_squared() < correction.length_squared() {
                correction = candidate;
            }
        }
        Some(correction)
    }
}

/// A player or world obstacle with a box, cylinder or capsule collision boundary.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum CollisionShape {
    Box(OrientedBox),
    Cylinder(OrientedCylinder),
    Capsule(OrientedCapsule),
}

impl CollisionShape {
    #[inline]
    pub fn center(self) -> Vec3 {
        match self {
            Self::Box(shape) => shape.center,
            Self::Cylinder(shape) => shape.center,
            Self::Capsule(shape) => shape.center,
        }
    }

    #[inline]
    pub fn aabb_half(self) -> Vec3 {
        match self {
            Self::Box(shape) => shape.aabb_half(),
            Self::Cylinder(shape) => shape.aabb_half(),
            Self::Capsule(shape) => shape.aabb_half(),
        }
    }

    /// Support radius of the shape along a normalized world-space direction.
    #[inline]
    pub fn support_radius(self, direction: Vec3) -> f32 {
        match self {
            Self::Box(shape) => (0..3)
                .map(|axis| shape.half[axis] * direction.dot(shape.axes[axis]).abs())
                .sum(),
            Self::Cylinder(shape) => {
                let axis = shape.axis.normalize_or_zero();
                let axial = direction.dot(axis);
                shape.half_height * axial.abs()
                    + shape.radius * (1.0 - axial * axial).max(0.0).sqrt()
            }
            Self::Capsule(shape) => shape.radius + shape.half_segment * direction.dot(shape.axis).abs(),
        }
    }

    #[inline]
    pub fn separation_from_block(self, cell: IVec3, size: i32) -> Option<Vec3> {
        match self {
            Self::Box(shape) => shape.separation_from_block(cell, size),
            Self::Cylinder(shape) => shape.separation_from_block(cell, size),
            Self::Capsule(shape) => shape.separation_from_block(cell, size),
        }
    }

    #[inline]
    pub fn overlaps_cell(self, cell: IVec3) -> bool {
        self.separation_from_block(cell, 1).is_some()
    }
}

fn cross_2d(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

fn convex_hull_2d(mut points: Vec<Vec2>) -> Vec<Vec2> {
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    points.dedup_by(|a, b| (*a - *b).length_squared() < 1e-10);
    if points.len() <= 2 {
        return points;
    }

    let mut lower = Vec::with_capacity(points.len());
    for point in points.iter().copied() {
        while lower.len() >= 2 {
            let n = lower.len();
            if cross_2d(lower[n - 1] - lower[n - 2], point - lower[n - 1]) > 1e-7 {
                break;
            }
            lower.pop();
        }
        lower.push(point);
    }
    let mut upper = Vec::with_capacity(points.len());
    for point in points.into_iter().rev() {
        while upper.len() >= 2 {
            let n = upper.len();
            if cross_2d(upper[n - 1] - upper[n - 2], point - upper[n - 1]) > 1e-7 {
                break;
            }
            upper.pop();
        }
        upper.push(point);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn closest_on_segment(point: Vec2, a: Vec2, b: Vec2) -> Vec2 {
    let edge = b - a;
    let t = ((point - a).dot(edge) / edge.length_squared().max(1e-12)).clamp(0.0, 1.0);
    a + edge * t
}

fn disk_polygon_separation(hull: &[Vec2], radius: f32) -> Option<Vec2> {
    if hull.is_empty() {
        return None;
    }
    let origin = Vec2::ZERO;
    let inside = hull.len() >= 3
        && (0..hull.len()).all(|i| {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            cross_2d(b - a, origin - a) >= -1e-6
        });

    if inside {
        let mut nearest_distance = f32::INFINITY;
        let mut outward = Vec2::X;
        for i in 0..hull.len() {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            let edge = b - a;
            let length = edge.length();
            if length <= 1e-8 {
                continue;
            }
            let distance = cross_2d(edge, origin - a).max(0.0) / length;
            if distance < nearest_distance {
                nearest_distance = distance;
                outward = Vec2::new(edge.y, -edge.x) / length;
            }
        }
        return Some(outward * (radius + nearest_distance));
    }

    let mut closest = hull[0];
    let mut distance_squared = closest.length_squared();
    let edges = if hull.len() == 1 { 0 } else { hull.len() };
    for i in 0..edges {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let candidate = closest_on_segment(origin, a, b);
        let candidate_distance_squared = candidate.length_squared();
        if candidate_distance_squared < distance_squared {
            closest = candidate;
            distance_squared = candidate_distance_squared;
        }
    }
    let distance = distance_squared.sqrt();
    if distance >= radius {
        return None;
    }
    let direction = if distance > 1e-8 {
        -closest / distance
    } else if hull.len() >= 2 {
        let edge = hull[1] - hull[0];
        Vec2::new(edge.y, -edge.x).normalize_or_zero()
    } else {
        Vec2::X
    };
    Some(direction * (radius - distance))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capsule_separates_from_rotated_building_box() {
        let rotation = glam::Quat::from_rotation_y(0.7);
        let obstacle = OrientedBox {
            center: Vec3::new(4.0, 2.0, -3.0),
            axes: [rotation * Vec3::X, Vec3::Y, rotation * Vec3::Z],
            half: Vec3::new(2.0, 1.0, 0.5),
        };
        let mut capsule = OrientedCapsule {
            center: obstacle.center + obstacle.axes[2] * 0.7,
            axis: Vec3::Y,
            radius: 0.4,
            half_segment: 0.8,
        };
        let correction = capsule.separation_from_box(&obstacle).expect("overlap");
        assert!((correction.length() - 0.2).abs() < 1e-5);
        capsule.center += correction * 1.001;
        assert!(capsule.separation_from_box(&obstacle).is_none());
        capsule.center = obstacle.center + obstacle.axes[0] * 5.0;
        assert!(capsule.separation_from_box(&obstacle).is_none());
    }

    #[test]
    fn capsule_separates_from_cylinder_side_cap_and_edges_without_empty_corner_collision() {
        let wheel = OrientedCylinder { center: Vec3::ZERO, axis: Vec3::X, radius: 5.0, half_height: 1.5 };
        let capsule = OrientedCapsule { center: Vec3::new(0.0, 0.0, 5.2), axis: Vec3::Y, radius: 0.35, half_segment: 0.65 };
        let correction = capsule.separation_from_cylinder(&wheel).unwrap();
        assert!(correction.abs_diff_eq(Vec3::Z * 0.15, 1e-5));
        let cap = OrientedCapsule { center: Vec3::new(1.7, 0.0, 0.0), ..capsule };
        assert!(cap.separation_from_cylinder(&wheel).unwrap().abs_diff_eq(Vec3::X * 0.15, 1e-5));
        for center in [Vec3::new(1.7, 0.0, 5.2), Vec3::ZERO, Vec3::new(0.1, 4.7, 0.0)] {
            let touching = OrientedCapsule { center, ..capsule };
            let correction = touching.separation_from_cylinder(&wheel).expect("intersects solid cylinder");
            assert!(correction.is_finite());
            let shifted = OrientedCapsule { center: center + correction * 1.001, ..touching };
            assert!(shifted.separation_from_cylinder(&wheel).is_none(), "correction failed: {center:?} {correction:?}");
        }
        let gap = OrientedCapsule { center: Vec3::new(0.0, 4.5, 4.5), ..capsule };
        assert!(gap.separation_from_cylinder(&wheel).is_none(), "bounding box corner must stay empty");
        // Both shapes rotate together about a nonprincipal world axis.
        let q = glam::Quat::from_rotation_y(0.42) * glam::Quat::from_rotation_z(1.1);
        let offset = Vec3::new(100., 400., 25.);
        let wheel = OrientedCylinder { center: offset, axis: q * wheel.axis, ..wheel };
        let cap = OrientedCapsule { center: offset + q * cap.center, axis: q * cap.axis, ..cap };
        let correction = cap.separation_from_cylinder(&wheel).unwrap();
        assert!(correction.abs_diff_eq(q * (Vec3::X * 0.15), 5e-5));
    }

    fn upright(center: Vec3, half: Vec3) -> OrientedBox {
        OrientedBox {
            center,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
            half,
        }
    }

    #[test]
    fn capsule_has_rounded_caps_and_separates_voxel_edges() {
        let capsule = OrientedCapsule { center: Vec3::new(10.0, 15.0, 10.0), axis: Vec3::Y, radius: 2.0, half_segment: 3.0 };
        assert!(capsule.separation_from_block(IVec3::new(11, 9, 11), 1).is_none(), "outside the rounded bottom");
        assert!(capsule.separation_from_block(IVec3::new(9, 9, 9), 1).is_none(), "touching the sole");
        for cell in [IVec3::new(9, 10, 9), IVec3::new(11, 11, 10), IVec3::new(9, 14, 9)] {
            let correction = capsule.separation_from_block(cell, 1).unwrap();
            let shifted = OrientedCapsule { center: capsule.center + correction * 1.001, ..capsule };
            assert!(shifted.separation_from_block(cell, 1).is_none(), "failed separation at {cell:?}: {correction:?}");
        }
        let rotated = OrientedCapsule { axis: Vec3::new(0.3, 0.9, 0.3).normalize(), ..capsule };
        for cell in [IVec3::new(9, 14, 9), IVec3::new(11, 16, 10)] {
            let correction = rotated.separation_from_block(cell, 1).unwrap();
            let shifted = OrientedCapsule { center: rotated.center + correction * 1.001, ..rotated };
            assert!(shifted.separation_from_block(cell, 1).is_none());
        }
    }

    #[test]
    fn touching_faces_do_not_overlap_but_penetration_does() {
        let b = upright(Vec3::new(10.0, 10.0, 10.0), Vec3::new(2.0, 3.0, 2.0));
        assert!(
            !b.overlaps_cell(IVec3::new(10, 13, 10)),
            "cell resting on the top face"
        );
        assert!(b.overlaps_cell(IVec3::new(10, 12, 10)));
        assert!(
            !b.overlaps_cell(IVec3::new(12, 10, 10)),
            "cell touching the +x face"
        );
    }

    #[test]
    fn rotated_box_uses_its_own_axes() {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let b = OrientedBox {
            center: Vec3::splat(20.0),
            axes: [Vec3::new(s, 0.0, s), Vec3::Y, Vec3::new(-s, 0.0, s)],
            half: Vec3::new(8.0, 2.0, 0.5),
        };
        // Far along the long axis (the x=z diagonal) is inside; the same distance across it is not.
        assert!(b.overlaps_cell(IVec3::new(24, 20, 24)));
        assert!(!b.overlaps_cell(IVec3::new(24, 20, 16)));
    }

    #[test]
    fn extended_down_only_grows_below() {
        let b = upright(Vec3::new(5.0, 5.0, 5.0), Vec3::new(1.0, 2.0, 1.0)).extended_down(4.0);
        assert_eq!(b.center.y, 3.0);
        assert_eq!(b.half.y, 4.0);
        assert_eq!(b.center.y + b.half.y, 7.0, "top face stays put");
    }

    #[test]
    fn separation_from_block_pushes_out_by_smallest_penetration() {
        let b = upright(Vec3::new(10.0, 12.0, 10.0), Vec3::new(2.0, 2.0, 2.0));
        let correction = b.separation_from_block(IVec3::new(9, 10, 9), 1).unwrap();
        assert!(correction.y > 0.0);
        assert!((correction.y - 1.0).abs() < 1e-5);
        assert_eq!(correction.x, 0.0);
        assert_eq!(correction.z, 0.0);
        assert!(b.separation_from_block(IVec3::new(12, 10, 10), 1).is_none());
    }
}
