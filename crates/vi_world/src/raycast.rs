use glam::{IVec3, Vec3};
use vi_core::{MaterialId, AIR};

use crate::World;

/// First non-air voxel along a ray.
#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub cell: IVec3,
    /// Face normal of the entered side; `cell + normal` is the air cell in front.
    pub normal: IVec3,
    pub distance: f32,
    pub material: MaterialId,
}

/// Voxel DDA (Amanatides–Woo). `dir` need not be normalized; distances are in its units.
pub fn raycast(world: &World, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<RayHit> {
    let dir = dir.normalize_or_zero();
    if dir == Vec3::ZERO {
        return None;
    }
    let mut cell = origin.floor().as_ivec3();
    let step = IVec3::new(sign(dir.x), sign(dir.y), sign(dir.z));
    let inv = Vec3::new(safe_inv(dir.x), safe_inv(dir.y), safe_inv(dir.z));
    let next_boundary = cell.as_vec3() + step.max(IVec3::ZERO).as_vec3();
    let mut t_max = Vec3::new(
        if dir.x != 0.0 { (next_boundary.x - origin.x) * inv.x } else { f32::INFINITY },
        if dir.y != 0.0 { (next_boundary.y - origin.y) * inv.y } else { f32::INFINITY },
        if dir.z != 0.0 { (next_boundary.z - origin.z) * inv.z } else { f32::INFINITY },
    );
    let t_delta = inv.abs();
    let mut normal = IVec3::ZERO;
    let mut t = 0.0;

    while t <= max_distance {
        let material = world.get(cell);
        if material != AIR {
            return Some(RayHit { cell, normal, distance: t, material });
        }
        if t_max.x < t_max.y && t_max.x < t_max.z {
            cell.x += step.x;
            t = t_max.x;
            t_max.x += t_delta.x;
            normal = IVec3::new(-step.x, 0, 0);
        } else if t_max.y < t_max.z {
            cell.y += step.y;
            t = t_max.y;
            t_max.y += t_delta.y;
            normal = IVec3::new(0, -step.y, 0);
        } else {
            cell.z += step.z;
            t = t_max.z;
            t_max.z += t_delta.z;
            normal = IVec3::new(0, 0, -step.z);
        }
    }
    None
}

#[inline]
fn sign(v: f32) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

#[inline]
fn safe_inv(v: f32) -> f32 {
    if v != 0.0 {
        1.0 / v
    } else {
        f32::INFINITY
    }
}
