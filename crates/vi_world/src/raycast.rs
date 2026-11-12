use glam::{IVec3, Vec3};
use vi_core::{MaterialId, AIR};

use crate::VoxelWorld;

/// First non-air voxel along a ray.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct RayHit {
    pub cell: IVec3,
    /// Face normal of the entered side; `cell + normal` is the air cell in front.
    pub normal: IVec3,
    pub distance: f32,
    /// Exact point where the ray enters the voxel, world voxel coordinates.
    pub point: Vec3,
    pub material: MaterialId,
}

/// Voxel DDA (Amanatides–Woo). `dir` need not be normalized; distances are in its units.
pub fn raycast(world: &VoxelWorld, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<RayHit> {
    raycast_where(world, origin, dir, max_distance, |_, _| true)
}

/// Like [`raycast`], but passes through non-air voxels for which `stops` returns false.
pub fn raycast_where(
    world: &VoxelWorld,
    origin: Vec3,
    dir: Vec3,
    max_distance: f32,
    mut stops: impl FnMut(IVec3, MaterialId) -> bool,
) -> Option<RayHit> {
    let dir = dir.normalize_or_zero();
    if dir == Vec3::ZERO {
        return None;
    }
    let (_, exit) = world.path_world_interval(origin, dir, max_distance, 0.0)?;
    let max_distance = max_distance.min(exit);
    let mut cell = origin.floor().as_ivec3();
    let step = IVec3::new(sign(dir.x), sign(dir.y), sign(dir.z));
    let inv = Vec3::new(safe_inv(dir.x), safe_inv(dir.y), safe_inv(dir.z));
    let mut normal = IVec3::ZERO;
    let mut t = 0.0;
    while t <= max_distance {
        let size = world.air_skip_size(cell);
        if size == 1 {
            let material = world.get(cell);
            if material != AIR && stops(cell, material) {
                return Some(RayHit { cell, normal, distance: t, point: origin + dir * t, material });
            }
        }
        let min = cell.div_euclid(IVec3::splat(size)) * size;
        let boundary = min.as_vec3() + step.max(IVec3::ZERO).as_vec3() * size as f32;
        let mut times = (boundary - origin) * inv;
        for a in 0..3 { if dir[a] == 0.0 { times[a] = f32::INFINITY; } }
        let axis = if times.x < times.y && times.x < times.z { 0 } else if times.y < times.z { 1 } else { 2 };
        t = times[axis];
        cell = (origin + dir * t).floor().as_ivec3().clamp(min, min + IVec3::splat(size - 1));
        cell[axis] = if step[axis] > 0 { min[axis] + size } else { min[axis] - 1 };
        normal = IVec3::ZERO;
        normal[axis] = -step[axis];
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::small_world;

    #[test]
    fn filtered_ray_sees_through_rejected_voxels() {
        let mut world = small_world(640);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let rock = world.materials().require("regolith").unwrap();
        let eye = world.center() + Vec3::splat(0.5);
        let start = eye.floor().as_ivec3();
        for x in 0..8 {
            world.set(start + IVec3::X * x, AIR);
        }
        let (veil, wall) = (start + IVec3::X * 3, start + IVec3::X * 6);
        world.set(veil, sand);
        world.set(wall, rock);
        assert_eq!(raycast(&world, eye, Vec3::X, 20.0).unwrap().cell, veil);
        let hit = raycast_where(&world, eye, Vec3::X, 20.0, |cell, _| cell != veil).unwrap();
        assert_eq!(hit.cell, wall);
    }
}
