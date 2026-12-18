use crate::chunk::{brick_index, voxel_index, Brick, Chunk, BRICKS_PER_CHUNK};
use vi_core::MaterialId;

const VOLUME: usize = 32 * 32 * 32;

/// Lossless cold storage. Incompressible edits use raw bytes, never an oversized RLE stream.
#[derive(Clone)]
pub(crate) enum Archive {
    Runs(Vec<(u16, MaterialId)>),
    Raw(Box<[MaterialId; VOLUME]>),
    Dag {
        data: std::sync::Arc<crate::svdag::Svdag>,
        root: u32,
    },
}

impl Archive {
    pub fn has_granular(&self, materials: &vi_core::MaterialRegistry) -> bool {
        match self {
            Self::Runs(runs) => runs.iter().any(|&(_, m)| materials.is_granular(m)),
            Self::Raw(raw) => raw.iter().any(|&m| materials.is_granular(m)),
            Self::Dag { data, root } => data.has_material(*root, &|m| materials.is_granular(m)),
        }
    }

    /// Reads an aligned 8³ chunk directly from cold storage, without restoring the region.
    pub fn copy_brick(&self, p: [i32; 3], out: &mut [MaterialId; 512]) {
        let [x, y, z] = p.map(|v| (v & 24) as usize);
        if let Self::Dag { data, root } = self {
            for dz in 0..8 {
                for dy in 0..8 {
                    for dx in 0..8 {
                        out[dx + dy * 8 + dz * 64] = data
                            .material(*root, [(x + dx) as u8, (y + dy) as u8, (z + dz) as u8])
                            .expect("validated SVDAG");
                    }
                }
            }
            return;
        }
        for dz in 0..8 {
            for dy in 0..8 {
                let start = x + (y + dy) * 32 + (z + dz) * 1024;
                let row = &mut out[dy * 8 + dz * 64..dy * 8 + dz * 64 + 8];
                match self {
                    Self::Raw(raw) => row.copy_from_slice(&raw[start..start + 8]),
                    Self::Runs(runs) => {
                        let mut run = runs.partition_point(|&(end, _)| end as usize <= start);
                        let mut cursor = start;
                        while cursor < start + 8 {
                            let (end, material) = runs[run];
                            let end = (end as usize).min(start + 8);
                            row[cursor - start..end - start].fill(material);
                            cursor = end;
                            run += 1;
                        }
                    }
                    Self::Dag { .. } => unreachable!(),
                }
            }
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
            Self::Dag { data, root } => data
                .material(*root, [x as u8, y as u8, z as u8])
                .expect("validated SVDAG"),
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
            Self::Dag { data, root } => data.region_raw(*root),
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
        let mut chunk = Chunk::Bricked(bricks.into());
        chunk.compact();
        chunk
    }

    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Runs(runs) => runs.capacity() * std::mem::size_of::<(u16, MaterialId)>(),
            Self::Raw(_) => VOLUME,
            Self::Dag { data, .. } => data.heap_bytes() / std::sync::Arc::strong_count(data).max(1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archived_chunk_reads_preserve_raw_and_run_boundaries() {
        let data = Box::new(std::array::from_fn(|i| ((i * 17 + i / 32) % 256) as u8));
        for archive in [
            Archive::Raw(data),
            Archive::Runs(vec![(1, 255), (9, 0), (1023, 7), (32768, 0)]),
        ] {
            for z in (0..32).step_by(8) {
                for y in (0..32).step_by(8) {
                    for x in (0..32).step_by(8) {
                        let mut out = [99; 512];
                        archive.copy_brick([x + 3, y + 7, z + 1], &mut out);
                        for dz in 0..8 {
                            for dy in 0..8 {
                                for dx in 0..8 {
                                    assert_eq!(
                                        out[(dx + dy * 8 + dz * 64) as usize],
                                        archive.get(x + dx, y + dy, z + dz)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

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
