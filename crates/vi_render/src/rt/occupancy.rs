//! CPU side of the ray tracing mirror: which 8³ chunks of a 32³ region hold solid voxels, their
//! tight bounds and occupancy masks.
//!
//! The result matches what the DDA path sees in `--exact-voxels` mode: procedural regions are
//! empty, coarse proxies are uniform chunks, and voxels hidden by flying grains count as air.

use vi_core::{MaterialId, AIR};
use vi_world::{Brick, Chunk, BRICKS_PER_CHUNK, BRICK_VOLUME};

/// 8³ chunks per region side.
const PER_AXIS: usize = 4;

/// Solid voxels of one 8³ chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prim {
    /// Index of the chunk inside its region: `x + 4y + 16z`.
    pub chunk: u8,
    /// Tight bounds in voxels from the region corner (0–32); `max` is exclusive.
    pub min: [u8; 3],
    pub max: [u8; 3],
    /// Cell size the DDA reports for a hit: 8 for coarse far-field proxies, otherwise 1.
    pub lod: u8,
    /// Bit `x + 8y + 64z` of the chunk is set for a solid voxel.
    pub mask: [u32; 16],
}

impl Prim {
    fn corner(chunk: usize) -> [u8; 3] {
        [(chunk % PER_AXIS * 8) as u8, (chunk / PER_AXIS % PER_AXIS * 8) as u8, (chunk / (PER_AXIS * PER_AXIS) * 8) as u8]
    }

    /// Chunk filled with one solid material.
    fn full(chunk: usize) -> Self {
        let min = Self::corner(chunk);
        Self { chunk: chunk as u8, min, max: min.map(|v| v + 8), lod: 1, mask: [u32::MAX; 16] }
    }

    /// Chunk of a coarse proxy: solid as a whole, and shaded as one 8-voxel cell.
    fn coarse(chunk: usize) -> Self {
        Self { lod: 8, ..Self::full(chunk) }
    }

    /// Bounds and mask of the non-air voxels; `None` for an all-air chunk.
    fn from_dense(chunk: usize, data: &[MaterialId; BRICK_VOLUME]) -> Option<Self> {
        let (mut lo, mut hi) = ([u8::MAX; 3], [0u8; 3]);
        let mut mask = [0u32; 16];
        for (i, &m) in data.iter().enumerate() {
            if m == AIR {
                continue;
            }
            mask[i >> 5] |= 1 << (i & 31);
            let local = [i & 7, (i >> 3) & 7, i >> 6];
            for k in 0..3 {
                lo[k] = lo[k].min(local[k] as u8);
                hi[k] = hi[k].max(local[k] as u8 + 1);
            }
        }
        if hi[0] == 0 {
            return None;
        }
        let corner = Self::corner(chunk);
        Some(Self { chunk: chunk as u8, min: std::array::from_fn(|k| corner[k] + lo[k]), max: std::array::from_fn(|k| corner[k] + hi[k]), lod: 1, mask })
    }

    /// Number of solid voxels.
    pub fn solid_count(&self) -> u32 {
        self.mask.iter().map(|w| w.count_ones()).sum()
    }
}

/// `hidden` holds (chunk index, voxel index inside the chunk) pairs, as in `GpuWorld`.
fn brick_prim(chunk: usize, brick: &Brick, hidden: &[(u8, u16)]) -> Option<Prim> {
    let any_hidden = hidden.iter().any(|&(b, _)| b as usize == chunk);
    match brick {
        Brick::Uniform(m) if *m == AIR => None,
        Brick::Uniform(_) if !any_hidden => Some(Prim::full(chunk)),
        Brick::Dense(data) if !any_hidden => Prim::from_dense(chunk, data),
        _ => {
            let mut data = Box::new([AIR; BRICK_VOLUME]);
            for (i, m) in data.iter_mut().enumerate() {
                *m = brick.get(i);
            }
            for &(b, v) in hidden {
                if b as usize == chunk {
                    data[v as usize] = AIR;
                }
            }
            Prim::from_dense(chunk, &data)
        }
    }
}

/// Primitives of one region in chunk order. Empty for air and procedural regions.
pub fn region_prims(region: &Chunk, hidden: &[(u8, u16)]) -> Vec<Prim> {
    region_prims_with(region, hidden, true)
}

/// [`region_prims`] with a choice about coarse proxies for standalone exact-occupancy probes.
/// Rendering includes coarse proxies: their conservative bounds must enclose every resident LOD.
pub fn region_prims_with(region: &Chunk, hidden: &[(u8, u16)], coarse: bool) -> Vec<Prim> {
    match region {
        Chunk::Coarse(_) if !coarse => Vec::new(),
        Chunk::Procedural => Vec::new(),
        Chunk::Uniform(m) if *m == AIR => Vec::new(),
        Chunk::Uniform(m) => (0..BRICKS_PER_CHUNK).filter_map(|c| brick_prim(c, &Brick::Uniform(*m), hidden)).collect(),
        Chunk::Coarse(samples) => samples.iter().enumerate().filter(|(_, &m)| m != AIR).map(|(c, _)| Prim::coarse(c)).collect(),
        Chunk::Bricked(bricks) => bricks.iter().enumerate().filter_map(|(c, brick)| brick_prim(c, brick, hidden)).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK: MaterialId = 3;

    fn bricked(f: impl Fn(usize) -> Brick) -> Chunk {
        Chunk::Bricked(std::sync::Arc::new(std::array::from_fn(f)))
    }

    #[test]
    fn air_and_procedural_regions_have_no_primitives() {
        assert!(region_prims(&Chunk::Procedural, &[]).is_empty());
        assert!(region_prims(&Chunk::Uniform(AIR), &[]).is_empty());
        assert!(region_prims(&bricked(|_| Brick::Uniform(AIR)), &[]).is_empty());
    }

    #[test]
    fn solid_region_is_sixty_four_full_chunks() {
        let prims = region_prims(&Chunk::Uniform(ROCK), &[]);
        assert_eq!(prims.len(), 64);
        assert!(prims.iter().all(|p| p.solid_count() == 512 && p.lod == 1));
        let last = prims.last().unwrap();
        assert_eq!((last.chunk, last.min, last.max), (63, [24, 24, 24], [32, 32, 32]));
    }

    #[test]
    fn coarse_samples_become_full_chunks() {
        let mut samples = [AIR; BRICKS_PER_CHUNK];
        samples[5] = ROCK;
        samples[17] = ROCK;
        let prims = region_prims(&Chunk::Coarse(Box::new(samples)), &[]);
        assert_eq!(prims.iter().map(|p| p.chunk).collect::<Vec<_>>(), [5, 17]);
        assert_eq!((prims[0].min, prims[0].max), ([8, 8, 0], [16, 16, 8]));
        assert_eq!((prims[1].min, prims[1].max), ([8, 0, 8], [16, 8, 16]));
        assert!(prims.iter().all(|p| p.lod == 8 && p.solid_count() == 512));
    }

    #[test]
    fn coarse_proxies_can_be_left_to_the_dda() {
        let samples = Box::new([ROCK; BRICKS_PER_CHUNK]);
        assert!(region_prims_with(&Chunk::Coarse(samples), &[], false).is_empty());
        assert_eq!(region_prims_with(&Chunk::Uniform(ROCK), &[], false).len(), 64);
    }

    #[test]
    fn dense_chunk_gets_tight_bounds_and_bit_order() {
        let mut data = Box::new([AIR; BRICK_VOLUME]);
        data[2 + 3 * 8 + 5 * 64] = ROCK;
        data[6 + 4 * 8 + 5 * 64] = ROCK;
        let region = bricked(|c| if c == 21 { Brick::Dense(data.clone().into()) } else { Brick::Uniform(AIR) });
        let prims = region_prims(&region, &[]);
        assert_eq!(prims.len(), 1);
        let p = &prims[0];
        // Chunk 21 = (1, 1, 1): corner (8, 8, 8).
        assert_eq!((p.min, p.max), ([10, 11, 13], [15, 13, 14]));
        assert_eq!(p.solid_count(), 2);
        let bit = |x: usize, y: usize, z: usize| {
            let i = x + y * 8 + z * 64;
            p.mask[i >> 5] >> (i & 31) & 1
        };
        assert_eq!((bit(2, 3, 5), bit(6, 4, 5), bit(0, 0, 0)), (1, 1, 0));
    }

    #[test]
    fn hidden_voxels_count_as_air_and_can_empty_a_chunk() {
        let region = bricked(|c| if c == 0 { Brick::Uniform(ROCK) } else { Brick::Uniform(AIR) });
        let one = region_prims(&region, &[(0, 0)]);
        assert_eq!((one.len(), one[0].solid_count(), one[0].min), (1, 511, [0, 0, 0]));
        let all: Vec<(u8, u16)> = (0..512).map(|v| (0, v)).collect();
        assert!(region_prims(&region, &all).is_empty());
        // Hidden cells in other chunks do not touch this one.
        assert_eq!(region_prims(&region, &[(1, 7)])[0].solid_count(), 512);
    }

    #[test]
    fn hidden_cell_in_solid_region_expands_only_its_chunk() {
        let prims = region_prims(&Chunk::Uniform(ROCK), &[(63, 511)]);
        assert_eq!(prims.len(), 64);
        assert_eq!(prims.iter().filter(|p| p.solid_count() < 512).count(), 1);
        let last = prims.last().unwrap();
        assert_eq!((last.solid_count(), last.max), (511, [32, 32, 32]));
    }
}
