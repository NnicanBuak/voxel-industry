use glam::Vec3;
use rayon::prelude::*;

/// Scalar field over directions, stored as six square faces.
/// Used for anything that depends only on direction from the moon centre (height, layer warp).
pub struct CubeMap {
    res: u32,
    data: Vec<f32>,
}

/// Face index and `[-1, 1]` face coordinates for a direction (need not be normalized).
#[inline]
pub fn dir_to_face_uv(d: Vec3) -> (usize, f32, f32) {
    let a = d.abs();
    if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 {
            (0, -d.z / a.x, d.y / a.x)
        } else {
            (1, d.z / a.x, d.y / a.x)
        }
    } else if a.y >= a.z {
        if d.y > 0.0 {
            (2, d.x / a.y, -d.z / a.y)
        } else {
            (3, d.x / a.y, d.z / a.y)
        }
    } else if d.z > 0.0 {
        (4, d.x / a.z, d.y / a.z)
    } else {
        (5, -d.x / a.z, d.y / a.z)
    }
}

/// Inverse of [`dir_to_face_uv`]; returns an unnormalized direction.
#[inline]
pub fn face_uv_to_dir(face: usize, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, v, -u),
        1 => Vec3::new(-1.0, v, u),
        2 => Vec3::new(u, 1.0, -v),
        3 => Vec3::new(u, -1.0, v),
        4 => Vec3::new(u, v, 1.0),
        _ => Vec3::new(-u, v, -1.0),
    }
}

impl CubeMap {
    pub fn data(&self) -> (u32, &[f32]) {
        (self.res, &self.data)
    }

    /// Evaluates `f` at every texel centre in parallel.
    pub fn build(res: u32, f: impl Fn(Vec3) -> f32 + Sync) -> Self {
        let res = res.max(2);
        let face_len = (res * res) as usize;
        let mut data = vec![0.0f32; 6 * face_len];
        data.par_chunks_mut(res as usize).enumerate().for_each(|(row_index, row)| {
            let face = row_index / res as usize;
            let y = (row_index % res as usize) as f32;
            let v = (y + 0.5) / res as f32 * 2.0 - 1.0;
            for (x, out) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / res as f32 * 2.0 - 1.0;
                *out = f(face_uv_to_dir(face, u, v).normalize());
            }
        });
        Self { res, data }
    }

    /// Bilinear sample. Texels are clamped per face, so seams are continuous to within one texel.
    #[inline]
    pub fn sample(&self, dir: Vec3) -> f32 {
        let (face, u, v) = dir_to_face_uv(dir);
        let res = self.res as f32;
        let max = res - 1.0;
        let tx = ((u * 0.5 + 0.5) * res - 0.5).clamp(0.0, max);
        let ty = ((v * 0.5 + 0.5) * res - 0.5).clamp(0.0, max);
        let x0 = tx.floor();
        let y0 = ty.floor();
        let fx = tx - x0;
        let fy = ty - y0;
        let x0 = x0 as usize;
        let y0 = y0 as usize;
        let x1 = (x0 + 1).min(self.res as usize - 1);
        let y1 = (y0 + 1).min(self.res as usize - 1);
        let base = face * (self.res * self.res) as usize;
        let row0 = base + y0 * self.res as usize;
        let row1 = base + y1 * self.res as usize;
        let a = self.data[row0 + x0] + (self.data[row0 + x1] - self.data[row0 + x0]) * fx;
        let b = self.data[row1 + x0] + (self.data[row1 + x1] - self.data[row1 + x0]) * fx;
        a + (b - a) * fy
    }

    pub fn min_max(&self) -> (f32, f32) {
        self.data
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    }

    pub fn heap_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_mapping_round_trips() {
        for face in 0..6 {
            for &(u, v) in &[(0.0, 0.0), (0.5, -0.3), (-0.9, 0.9)] {
                let d = face_uv_to_dir(face, u, v);
                let (f2, u2, v2) = dir_to_face_uv(d);
                assert_eq!(face, f2);
                assert!((u - u2).abs() < 1e-5 && (v - v2).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn samples_smooth_field() {
        let map = CubeMap::build(64, |d| d.y);
        for d in [Vec3::Y, Vec3::NEG_Y, Vec3::new(0.3, 0.5, -0.8).normalize()] {
            assert!((map.sample(d) - d.y).abs() < 0.05);
        }
    }
}
