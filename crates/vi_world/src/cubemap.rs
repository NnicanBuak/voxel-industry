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

    /// Weathers the field like loose rock on a slope: material moves from texels steeper than
    /// `talus` (rise over run, `radius` converts texel spacing to voxels) to their lower
    /// neighbours, and a faint creep rounds the crests. Mass is conserved except across seams.
    pub fn erode(&mut self, radius: f32, talus: f32, iterations: u32) {
        const FLOW: f32 = 0.1;
        const CREEP: f32 = 0.004;
        let res = self.res as usize;
        let face_len = res * res;
        let step = 2.0 / res as f32;
        // Mean distance between neighbouring texel centres at each texel, voxels.
        let spacing: Vec<f32> = (0..6 * face_len)
            .into_par_iter()
            .map(|i| {
                let (face, x, y) = (i / face_len, (i % face_len) % res, (i % face_len) / res);
                let u = (x as f32 + 0.5) * step - 1.0;
                let v = (y as f32 + 0.5) * step - 1.0;
                let here = face_uv_to_dir(face, u, v).normalize();
                let du = face_uv_to_dir(face, u + step, v).normalize();
                let dv = face_uv_to_dir(face, u, v + step).normalize();
                radius * ((du - here).length() + (dv - here).length()) * 0.5
            })
            .collect();
        const OFFSETS: [(i32, i32); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
        let neighbour = |i: usize, dx: i32, dy: i32| -> usize {
            let (face, x, y) = (i / face_len, ((i % face_len) % res) as i32, ((i % face_len) / res) as i32);
            let (nx, ny) = (x + dx, y + dy);
            if (0..res as i32).contains(&nx) && (0..res as i32).contains(&ny) {
                return i - (i % face_len) + ny as usize * res + nx as usize;
            }
            let u = (x as f32 + 0.5) * step - 1.0 + dx as f32 * step;
            let v = (y as f32 + 0.5) * step - 1.0 + dy as f32 * step;
            let (f, fu, fv) = dir_to_face_uv(face_uv_to_dir(face, u, v));
            let tx = (((fu * 0.5 + 0.5) * res as f32) as usize).min(res - 1);
            let ty = (((fv * 0.5 + 0.5) * res as f32) as usize).min(res - 1);
            f * face_len + ty * res + tx
        };
        let mut next = self.data.clone();
        for _ in 0..iterations {
            let data = &self.data;
            next.par_iter_mut().enumerate().for_each(|(i, out)| {
                let h = data[i];
                let mut net = 0.0;
                for (dx, dy) in OFFSETS {
                    let j = neighbour(i, dx, dy);
                    let diagonal = if dx != 0 && dy != 0 { std::f32::consts::SQRT_2 } else { 1.0 };
                    let distance = (spacing[i] + spacing[j]) * 0.5 * diagonal;
                    let drop = data[j] - h;
                    let allowed = talus * distance;
                    net += FLOW * ((drop - allowed).max(0.0) - (-drop - allowed).max(0.0)) + CREEP * drop;
                }
                *out = h + net;
            });
            std::mem::swap(&mut self.data, &mut next);
        }
    }

    /// Adds `f(direction)` to every texel.
    pub fn add_with(&mut self, f: impl Fn(Vec3) -> f32 + Sync) {
        let res = self.res as usize;
        self.data.par_chunks_mut(res).enumerate().for_each(|(row_index, row)| {
            let face = row_index / res;
            let v = ((row_index % res) as f32 + 0.5) / res as f32 * 2.0 - 1.0;
            for (x, out) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / res as f32 * 2.0 - 1.0;
                *out += f(face_uv_to_dir(face, u, v).normalize());
            }
        });
    }

    /// Lowers the field until no two neighbouring texels differ by more than `max_slope` times
    /// their distance on a sphere of `radius`. Peaks are shaved; valleys keep their depth.
    ///
    /// Each face is relaxed by forward and backward distance-transform sweeps; seams are then
    /// relaxed through bilinear lookups across the edge, and the two steps repeat until stable.
    pub fn limit_slope(&mut self, radius: f32, max_slope: f32) {
        let res = self.res as usize;
        for _ in 0..48 {
            let mut change = self
                .data
                .par_chunks_mut(res * res)
                .enumerate()
                .map(|(face, texels)| sweep_face(texels, face, res, radius, max_slope))
                .reduce(|| 0.0, f32::max);
            change = change.max(self.relax_seams(radius, max_slope));
            if change < 0.05 {
                break;
            }
        }
    }

    /// One Jacobi pass over border texels against the neighbours that lie on adjacent faces.
    fn relax_seams(&mut self, radius: f32, max_slope: f32) -> f32 {
        let res = self.res as usize;
        let step = 2.0 / res as f32;
        let mut updates = Vec::new();
        for face in 0..6 {
            for y in 0..res {
                for x in 0..res {
                    if x != 0 && y != 0 && x != res - 1 && y != res - 1 {
                        continue;
                    }
                    let u = (x as f32 + 0.5) * step - 1.0;
                    let v = (y as f32 + 0.5) * step - 1.0;
                    let here = face_uv_to_dir(face, u, v).normalize();
                    let index = face * res * res + y * res + x;
                    let mut best = self.data[index];
                    for (dx, dy) in [(-1i32, -1i32), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if (0..res as i32).contains(&nx) && (0..res as i32).contains(&ny) {
                            continue;
                        }
                        let there = face_uv_to_dir(face, u + dx as f32 * step, v + dy as f32 * step).normalize();
                        best = best.min(self.sample(there) + max_slope * radius * (there - here).length());
                    }
                    if best < self.data[index] {
                        updates.push((index, best));
                    }
                }
            }
        }
        let mut change = 0.0f32;
        for (index, value) in updates {
            change = change.max(self.data[index] - value);
            self.data[index] = value;
        }
        change
    }

    /// Upper bound of the surface slope (height change per unit of arc length) on a sphere of
    /// `radius`: the largest difference of neighbouring texels over their spacing, summed over the
    /// two face axes because bilinear filtering cannot exceed it. Sizes safe ray-marching steps.
    pub fn max_slope(&self, radius: f32) -> f32 {
        let res = self.res as usize;
        let step = 2.0 / res as f32;
        let (along_u, along_v) = (0..6usize)
            .into_par_iter()
            .map(|face| {
                let texels = &self.data[face * res * res..(face + 1) * res * res];
                let (mut gu, mut gv) = (0.0f32, 0.0f32);
                for y in 0..res {
                    let v = (y as f32 + 0.5) * step - 1.0;
                    for x in 0..res {
                        let u = (x as f32 + 0.5) * step - 1.0;
                        // Arc length per face-coordinate step of the normalized cube mapping.
                        let denominator = 1.0 + u * u + v * v;
                        let arc_u = step * (1.0 + v * v).sqrt() / denominator * radius;
                        let arc_v = step * (1.0 + u * u).sqrt() / denominator * radius;
                        let here = texels[y * res + x];
                        if x + 1 < res {
                            gu = gu.max((texels[y * res + x + 1] - here).abs() / arc_u);
                        }
                        if y + 1 < res {
                            gv = gv.max((texels[(y + 1) * res + x] - here).abs() / arc_v);
                        }
                    }
                }
                (gu, gv)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        along_u + along_v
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

/// Forward then backward chamfer sweep over one face; returns the largest height drop.
fn sweep_face(texels: &mut [f32], face: usize, res: usize, radius: f32, max_slope: f32) -> f32 {
    let step = 2.0 / res as f32;
    let dirs: Vec<Vec3> = (0..res * res)
        .map(|i| {
            let u = ((i % res) as f32 + 0.5) * step - 1.0;
            let v = ((i / res) as f32 + 0.5) * step - 1.0;
            face_uv_to_dir(face, u, v).normalize()
        })
        .collect();
    let rise = max_slope * radius;
    let mut change = 0.0f32;
    let mut relax = |texels: &mut [f32], x: i32, y: i32, dx: i32, dy: i32| {
        let (nx, ny) = (x + dx, y + dy);
        if nx < 0 || ny < 0 || nx >= res as i32 || ny >= res as i32 {
            return;
        }
        let i = y as usize * res + x as usize;
        let j = ny as usize * res + nx as usize;
        let limit = texels[j] + rise * (dirs[i] - dirs[j]).length();
        if limit < texels[i] {
            change = change.max(texels[i] - limit);
            texels[i] = limit;
        }
    };
    for y in 0..res as i32 {
        for x in 0..res as i32 {
            for (dx, dy) in [(-1, 0), (-1, -1), (0, -1), (1, -1)] {
                relax(texels, x, y, dx, dy);
            }
        }
    }
    for y in (0..res as i32).rev() {
        for x in (0..res as i32).rev() {
            for (dx, dy) in [(1, 0), (1, 1), (0, 1), (-1, 1)] {
                relax(texels, x, y, dx, dy);
            }
        }
    }
    change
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
    fn erosion_lowers_a_spike_and_keeps_most_of_its_mass() {
        let spike = Vec3::new(0.3, 0.5, -0.8).normalize();
        let radius = 1000.0;
        let mut map = CubeMap::build(96, |d| if d.dot(spike) > 0.995 { 300.0 } else { 0.0 });
        let sum = |m: &CubeMap| m.data().1.iter().sum::<f32>();
        let before = sum(&map);
        map.erode(radius, 0.7, 200);
        let (lo, hi) = map.min_max();
        assert!(hi < 250.0, "spike must be worn down, got {hi}");
        assert!(lo > -1.0, "no pit may appear, got {lo}");
        assert!((sum(&map) - before).abs() < before * 0.05, "mass drifted: {before} -> {}", sum(&map));
    }

    #[test]
    fn samples_smooth_field() {
        let map = CubeMap::build(64, |d| d.y);
        for d in [Vec3::Y, Vec3::NEG_Y, Vec3::new(0.3, 0.5, -0.8).normalize()] {
            assert!((map.sample(d) - d.y).abs() < 0.05);
        }
    }
}
