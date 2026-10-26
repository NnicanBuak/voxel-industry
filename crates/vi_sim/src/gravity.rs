use glam::{IVec3, Vec3};
use vi_world::cubemap::dir_to_face_uv;

/// The 26 neighbours of a voxel.
pub const NEIGHBORS: [IVec3; 26] = {
    let mut out = [IVec3::ZERO; 26];
    let mut n = 0;
    let mut z = -1;
    while z <= 1 {
        let mut y = -1;
        while y <= 1 {
            let mut x = -1;
            while x <= 1 {
                if x != 0 || y != 0 || z != 0 {
                    out[n] = IVec3::new(x, y, z);
                    n += 1;
                }
                x += 1;
            }
            y += 1;
        }
        z += 1;
    }
    out
};

/// Fall candidates for one gravity direction, as indices into [`NEIGHBORS`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FallCandidates {
    /// Neighbour most aligned with gravity.
    pub down: u8,
    /// Diagonal-ish neighbours used for sliding, roughly 35–60° off vertical.
    pub slides: [u8; 8],
    pub slide_count: u8,
}

/// Precomputed candidate lists over a cube map of gravity directions. Per-voxel sorting of 26
/// neighbours would dominate the automaton's cost; a lookup is a handful of instructions.
pub struct GravityTable {
    res: u32,
    entries: Vec<FallCandidates>,
}

impl GravityTable {
    pub fn new(res: u32) -> Self {
        let mut entries = Vec::with_capacity((6 * res * res) as usize);
        for face in 0..6 {
            for y in 0..res {
                for x in 0..res {
                    let u = (x as f32 + 0.5) / res as f32 * 2.0 - 1.0;
                    let v = (y as f32 + 0.5) / res as f32 * 2.0 - 1.0;
                    let g = vi_world::cubemap::face_uv_to_dir(face, u, v).normalize();
                    entries.push(Self::candidates(g));
                }
            }
        }
        Self { res, entries }
    }

    fn candidates(g: Vec3) -> FallCandidates {
        let mut order: Vec<(f32, u8)> = NEIGHBORS
            .iter()
            .enumerate()
            .map(|(i, o)| (o.as_vec3().normalize().dot(g), i as u8))
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut c = FallCandidates {
            down: order[0].1,
            ..Default::default()
        };
        for &(dot, index) in &order[1..] {
            if dot < 0.45 || c.slide_count as usize == c.slides.len() {
                break;
            }
            c.slides[c.slide_count as usize] = index;
            c.slide_count += 1;
        }
        c
    }

    /// Candidates for a gravity vector (any non-zero length).
    #[inline]
    pub fn lookup(&self, g: Vec3) -> &FallCandidates {
        let (face, u, v) = dir_to_face_uv(g);
        let res = self.res as f32;
        let x = (((u * 0.5 + 0.5) * res) as u32).min(self.res - 1);
        let y = (((v * 0.5 + 0.5) * res) as u32).min(self.res - 1);
        &self.entries[(face as u32 * self.res * self.res + y * self.res + x) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_gravity_falls_straight_and_slides_diagonally() {
        let table = GravityTable::new(32);
        let c = table.lookup(Vec3::NEG_Y);
        assert_eq!(NEIGHBORS[c.down as usize], IVec3::NEG_Y);
        assert_eq!(c.slide_count, 8);
        for &s in &c.slides[..c.slide_count as usize] {
            assert_eq!(NEIGHBORS[s as usize].y, -1);
        }
    }

    #[test]
    fn diagonal_gravity_uses_diagonal_down() {
        let table = GravityTable::new(32);
        let c = table.lookup(Vec3::new(1.0, -1.0, 0.0));
        assert_eq!(NEIGHBORS[c.down as usize], IVec3::new(1, -1, 0));
    }
}
