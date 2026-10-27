use crate::chunk::{brick_index, voxel_index, Brick, Chunk, BRICKS_PER_CHUNK};
use vi_core::MaterialId;

const VOLUME: usize = 32 * 32 * 32;

/// Lossless cold storage. Incompressible edits use raw bytes, never an oversized RLE stream.
#[derive(Clone)]
pub(crate) enum Archive {
    Runs(Vec<(u16, MaterialId)>),
    Raw(Box<[MaterialId; VOLUME]>),
}

impl Archive {
    pub fn has_granular(&self, materials: &vi_core::MaterialRegistry) -> bool {
        match self {
            Self::Runs(runs) => runs.iter().any(|&(_, m)| materials.is_granular(m)),
            Self::Raw(raw) => raw.iter().any(|&m| materials.is_granular(m)),
        }
    }

    pub fn new(chunk: &Chunk) -> Self {
        Self::from_raw(Box::new(std::array::from_fn(|i| {
            chunk.get((i % 32) as i32, (i / 32 % 32) as i32, (i / 1024) as i32).unwrap()
        })))
    }

    /// Cells in x-fastest order, as [`Self::get`] indexes them.
    pub fn from_raw(raw: Box<[MaterialId; VOLUME]>) -> Self {
        let mut runs = Vec::new();
        let mut value = raw[0];
        for i in 1..=VOLUME {
            if i == VOLUME || raw[i] != value {
                runs.push((i as u16, value));
                if i < VOLUME { value = raw[i]; }
            }
        }
        if runs.len() * std::mem::size_of::<(u16, MaterialId)>() < VOLUME {
            runs.shrink_to_fit();
            Self::Runs(runs)
        } else {
            Self::Raw(raw)
        }
    }

    pub fn get(&self, x: i32, y: i32, z: i32) -> MaterialId {
        let i = (x + y * 32 + z * 1024) as usize;
        match self {
            Self::Raw(raw) => raw[i],
            Self::Runs(runs) => runs[runs.partition_point(|&(end, _)| end as usize <= i)].1,
        }
    }

    /// Every cell in x-fastest order; the inverse of [`Self::from_raw`].
    pub fn to_raw(&self) -> Vec<MaterialId> {
        match self {
            Self::Raw(raw) => raw.to_vec(),
            Self::Runs(runs) => {
                let mut out = Vec::with_capacity(VOLUME);
                for &(end, m) in runs {
                    out.resize(end as usize, m);
                }
                out
            }
        }
    }

    pub fn restore(&self) -> Chunk {
        let mut bricks = Box::new(std::array::from_fn::<_, BRICKS_PER_CHUNK, _>(|_| Brick::Uniform(0)));
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    bricks[brick_index(x, y, z)].set(voxel_index(x, y, z), self.get(x, y, z));
                }
            }
        }
        let mut chunk = Chunk::Bricked(bricks);
        chunk.compact();
        chunk
    }

    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Runs(runs) => runs.capacity() * std::mem::size_of::<(u16, MaterialId)>(),
            Self::Raw(_) => VOLUME,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_survive_cold_storage_including_the_last_cell() {
        let mut chunk = Chunk::Uniform(3);
        chunk.set(0, 0, 0, 0);
        chunk.set(17, 22, 9, 7);
        chunk.set(31, 31, 31, 11);
        let archive = Archive::new(&chunk);
        assert!(archive.heap_bytes() < crate::BRICK_VOLUME);
        let restored = archive.restore();
        for z in 0..32 { for y in 0..32 { for x in 0..32 {
            assert_eq!(restored.get(x, y, z), chunk.get(x, y, z));
        }}}
    }
}
