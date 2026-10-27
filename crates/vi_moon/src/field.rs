use std::sync::Arc;

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Pull of a spherically symmetric body, tabulated by radius so the granular simulation can
/// evaluate it per voxel without touching the mass profile.
#[derive(Clone, Debug)]
pub struct SphereGravity {
    voxel_m: f32,
    inv_step: f32,
    /// m/s² at `i * step` voxels.
    table: Arc<[f32]>,
    /// G·M of the whole profile, m³/s²; used beyond the table.
    gm: f32,
}

impl SphereGravity {
    pub fn new(table: Vec<f32>, step: f32, voxel_m: f32, gm: f64) -> Self {
        Self { voxel_m, inv_step: 1.0 / step, table: table.into(), gm: gm as f32 }
    }

    /// Acceleration towards the centre at `r` voxels from it, m/s².
    #[inline]
    pub fn accel(&self, r: f32) -> f32 {
        let x = r * self.inv_step;
        let i = x as usize;
        match (self.table.get(i), self.table.get(i + 1)) {
            (Some(&a), Some(&b)) => a + (b - a) * (x - i as f32),
            _ => {
                let metres = r * self.voxel_m;
                self.gm / (metres * metres).max(1e-6)
            }
        }
    }

    /// Pull at `p` for a body centred on `center`, pointing at the centre.
    #[inline]
    pub fn at(&self, center: Vec3, p: Vec3) -> Vec3 {
        let d = center - p;
        let r = d.length();
        if r < 1e-3 {
            return Vec3::ZERO;
        }
        d * (self.accel(r) / r)
    }
}

/// Artificial gravity source: a ball of uniform pull along `down` that fades out at its edge.
/// Lets industry keep loose rock, machines and cargo in place where the moon's own pull is gone.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GravityGenerator {
    /// World voxel coordinates.
    pub center: Vec3,
    /// Unit direction of the pull.
    pub down: Vec3,
    /// Reach, voxels.
    pub radius: f32,
    /// Pull at the centre, m/s².
    pub strength: f32,
}

impl GravityGenerator {
    /// Pull at `p`, m/s².
    #[inline]
    pub fn accel(&self, p: Vec3) -> Vec3 {
        let d = p.distance(self.center);
        if d >= self.radius {
            return Vec3::ZERO;
        }
        let t = 1.0 - d / self.radius;
        self.down * (self.strength * t * t * (3.0 - 2.0 * t))
    }

    /// Whether the field can reach a ball of `margin` voxels around `p`.
    #[inline]
    pub fn reaches(&self, p: Vec3, margin: f32) -> bool {
        p.distance(self.center) < self.radius + margin
    }
}
