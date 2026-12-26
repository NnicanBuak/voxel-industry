use vi_core::MaterialId;
use std::sync::Arc;

/// Chunk edge, voxels.
pub const CHUNK_SIZE: i32 = 32;
pub const CHUNK_BITS: i32 = 5;
/// Brick edge, voxels. Bricks are the unit of sparse storage and GPU upload.
pub const BRICK_SIZE: i32 = 8;
pub const BRICK_BITS: i32 = 3;
pub const BRICKS_PER_AXIS: i32 = CHUNK_SIZE / BRICK_SIZE;
pub const BRICKS_PER_CHUNK: usize = (BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize;
pub const BRICK_VOLUME: usize = (BRICK_SIZE * BRICK_SIZE * BRICK_SIZE) as usize;

/// 8³ block of voxels: either one material or explicit per-voxel data.
#[derive(Clone, Debug)]
pub enum Brick {
    Uniform(MaterialId),
    Dense(Box<[MaterialId; BRICK_VOLUME]>),
}

impl Brick {
    #[inline]
    pub fn get(&self, index: usize) -> MaterialId {
        match self {
            Brick::Uniform(m) => *m,
            Brick::Dense(data) => data[index],
        }
    }

    /// Writes a voxel; returns `true` if the value changed.
    #[inline]
    pub fn set(&mut self, index: usize, value: MaterialId) -> bool {
        match self {
            Brick::Uniform(m) => {
                if *m == value {
                    return false;
                }
                let mut data = Box::new([*m; BRICK_VOLUME]);
                data[index] = value;
                *self = Brick::Dense(data);
                true
            }
            Brick::Dense(data) => {
                let changed = data[index] != value;
                data[index] = value;
                changed
            }
        }
    }

    /// The single material of this brick, if all voxels match.
    pub fn uniform_value(&self) -> Option<MaterialId> {
        match self {
            Brick::Uniform(m) => Some(*m),
            Brick::Dense(data) => {
                let first = data[0];
                data.iter().all(|&v| v == first).then_some(first)
            }
        }
    }

    /// Collapses a dense brick whose voxels are all equal.
    pub fn compact(&mut self) {
        if let Brick::Dense(_) = self {
            if let Some(m) = self.uniform_value() {
                *self = Brick::Uniform(m);
            }
        }
    }
}

/// Storage for one 32³ chunk.
#[derive(Clone, Debug)]
pub enum Chunk {
    /// Every voxel is the same material (air, or a deep homogeneous layer).
    Uniform(MaterialId),
    /// Not materialized: voxels are evaluated from the generator on read.
    /// Used for buried chunks nobody has touched; saves most of the memory.
    Procedural,
    /// Render-only 4³ silhouette; exact CPU reads use the generator or an archived edit.
    Coarse(Box<[MaterialId; BRICKS_PER_CHUNK]>),
    /// 4×4×4 bricks. Read-only worker/render/prediction snapshots share the
    /// region; the first real write takes an independent copy.
    Bricked(Arc<[Brick; BRICKS_PER_CHUNK]>),
}

/// Brick index for chunk-local coordinates.
#[inline]
pub fn brick_index(x: i32, y: i32, z: i32) -> usize {
    ((x >> BRICK_BITS) + (y >> BRICK_BITS) * BRICKS_PER_AXIS + (z >> BRICK_BITS) * BRICKS_PER_AXIS * BRICKS_PER_AXIS)
        as usize
}

/// Voxel index inside its brick for chunk-local coordinates.
#[inline]
pub fn voxel_index(x: i32, y: i32, z: i32) -> usize {
    let m = BRICK_SIZE - 1;
    ((x & m) + (y & m) * BRICK_SIZE + (z & m) * BRICK_SIZE * BRICK_SIZE) as usize
}

impl Chunk {
    /// Exact region bytes in x-fastest order. Copy complete brick rows rather
    /// than materializing an RLE archive only to decompress it again.
    pub(crate) fn raw_cells(&self) -> Option<Vec<MaterialId>> {
        const VOLUME: usize = CHUNK_SIZE as usize * CHUNK_SIZE as usize * CHUNK_SIZE as usize;
        match self {
            Self::Uniform(material) => Some(vec![*material; VOLUME]),
            Self::Bricked(bricks) => {
                let mut raw = vec![0; VOLUME];
                for z in 0..CHUNK_SIZE {
                    for y in 0..CHUNK_SIZE {
                        for x in (0..CHUNK_SIZE).step_by(BRICK_SIZE as usize) {
                            let start = (x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE) as usize;
                            let row = &mut raw[start..start + BRICK_SIZE as usize];
                            match &bricks[brick_index(x, y, z)] {
                                Brick::Uniform(material) => row.fill(*material),
                                Brick::Dense(cells) => {
                                    let offset = voxel_index(x, y, z);
                                    row.copy_from_slice(&cells[offset..offset + BRICK_SIZE as usize]);
                                }
                            }
                        }
                    }
                }
                Some(raw)
            }
            Self::Coarse(_) | Self::Procedural => None,
        }
    }

    /// Coarse silhouette: per 8³ chunk, its dominant non-air material when at least half of
    /// it is filled, otherwise air. A single centre sample flipped between air and a full
    /// block on every surface chunk, which showed as missing chunks in the distance.
    /// Procedural and coarse regions have no exact data and yield air.
    pub fn coarse_proxy(&self) -> Box<[MaterialId; BRICKS_PER_CHUNK]> {
        Box::new(std::array::from_fn(|b| self.coarse_sample(b)))
    }

    fn coarse_sample(&self, brick: usize) -> MaterialId {
        match self {
            Chunk::Uniform(m) => *m,
            Chunk::Bricked(bricks) => match &bricks[brick] {
                Brick::Uniform(m) => *m,
                Brick::Dense(data) => {
                    let mut counts = [0u16; 256];
                    for &m in data.iter() {
                        counts[m as usize] += 1;
                    }
                    let solid = data.len() as u16 - counts[vi_core::AIR as usize];
                    if solid * 2 < data.len() as u16 {
                        return vi_core::AIR;
                    }
                    counts[vi_core::AIR as usize] = 0;
                    (0..256).max_by_key(|&m| counts[m]).unwrap_or(0) as MaterialId
                }
            },
            Chunk::Procedural | Chunk::Coarse(_) => vi_core::AIR,
        }
    }

    /// Reads a chunk-local voxel. `None` for procedural chunks.
    #[inline]
    pub fn get(&self, x: i32, y: i32, z: i32) -> Option<MaterialId> {
        match self {
            Chunk::Uniform(m) => Some(*m),
            Chunk::Procedural | Chunk::Coarse(_) => None,
            Chunk::Bricked(bricks) => Some(bricks[brick_index(x, y, z)].get(voxel_index(x, y, z))),
        }
    }

    /// Writes a chunk-local voxel, splitting uniform storage as needed.
    /// Returns `true` if the value changed.
    ///
    /// # Panics
    /// On procedural chunks; materialize them first.
    #[inline]
    pub fn set(&mut self, x: i32, y: i32, z: i32, value: MaterialId) -> bool {
        match self {
            Chunk::Uniform(m) => {
                if *m == value {
                    return false;
                }
                let fill = *m;
                let mut bricks: Box<[Brick; BRICKS_PER_CHUNK]> =
                    Box::new(std::array::from_fn(|_| Brick::Uniform(fill)));
                bricks[brick_index(x, y, z)].set(voxel_index(x, y, z), value);
                *self = Chunk::Bricked(bricks.into());
                true
            }
            Chunk::Procedural | Chunk::Coarse(_) => panic!("write to unmaterialized chunk"),
            Chunk::Bricked(bricks) => {
                let b = brick_index(x, y, z);
                let v = voxel_index(x, y, z);
                if bricks[b].get(v) == value { return false; }
                Arc::make_mut(bricks)[b].set(v, value)
            }
        }
    }

    /// Brick accessor for bricked chunks.
    pub fn brick(&self, index: usize) -> Option<&Brick> {
        match self {
            Chunk::Bricked(bricks) => Some(&bricks[index]),
            _ => None,
        }
    }

    /// Exact 8-cube change mask between two materialized regions. A
    /// residency/representation change without voxel changes is not dirty;
    /// unknown procedural versus exact data is conservatively full dirty.
    pub fn changed_bricks(&self, previous: &Self) -> u64 {
        fn same(a: &Brick, b: &Brick) -> bool {
            match (a, b) {
                (Brick::Uniform(x), Brick::Uniform(y)) => x == y,
                (Brick::Dense(x), Brick::Dense(y)) => x == y,
                (Brick::Uniform(x), Brick::Dense(y)) | (Brick::Dense(y), Brick::Uniform(x)) =>
                    y.iter().all(|v| v == x),
            }
        }
        match (self, previous) {
            (Self::Uniform(a), Self::Uniform(b)) => if a == b { 0 } else { u64::MAX },
            (Self::Procedural, Self::Procedural) => 0,
            (Self::Bricked(a), Self::Bricked(b)) => {
                if Arc::ptr_eq(a, b) { return 0; }
                a.iter().zip(b.iter()).enumerate().fold(0, |mask, (i, (a, b))|
                    if same(a,b) { mask } else { mask | (1 << i) })
            }
            (Self::Uniform(m), Self::Bricked(b)) | (Self::Bricked(b), Self::Uniform(m)) => {
                b.iter().enumerate().fold(0, |mask, (i, brick)|
                    if brick.uniform_value() == Some(*m) { mask } else { mask | (1 << i) })
            }
            _ => u64::MAX,
        }
    }

    /// Compacts bricks and collapses the chunk to `Uniform` when possible.
    pub fn compact(&mut self) {
        if let Chunk::Bricked(bricks) = self {
            for brick in Arc::make_mut(bricks).iter_mut() {
                brick.compact();
            }
            let first = match bricks[0] {
                Brick::Uniform(m) => m,
                Brick::Dense(_) => return,
            };
            if bricks.iter().all(|b| matches!(b, Brick::Uniform(m) if *m == first)) {
                *self = Chunk::Uniform(first);
            }
        }
    }

    /// Approximate heap usage, bytes.
    pub fn heap_bytes(&self) -> usize {
        match self {
            Chunk::Coarse(_) => BRICKS_PER_CHUNK,
            Chunk::Bricked(bricks) => {
                std::mem::size_of::<[Brick; BRICKS_PER_CHUNK]>()
                    + bricks.iter().filter(|b| matches!(b, Brick::Dense(_))).count() * BRICK_VOLUME
            }
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_splits_and_compacts_back() {
        let mut chunk = Chunk::Uniform(3);
        assert!(!chunk.set(1, 2, 3, 3));
        assert!(chunk.set(1, 2, 3, 7));
        assert_eq!(chunk.get(1, 2, 3), Some(7));
        assert_eq!(chunk.get(31, 31, 31), Some(3));
        assert!(chunk.set(1, 2, 3, 3));
        chunk.compact();
        assert!(matches!(chunk, Chunk::Uniform(3)));
    }

    #[test]
    fn indices_cover_chunk_once() {
        let mut seen = vec![false; BRICKS_PER_CHUNK * BRICK_VOLUME];
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let i = brick_index(x, y, z) * BRICK_VOLUME + voxel_index(x, y, z);
                    assert!(!seen[i]);
                    seen[i] = true;
                }
            }
        }
    }

    #[test]
    fn raw_cells_match_archive_and_x_fastest_voxel_reads() {
        let mut chunk = Chunk::Uniform(3);
        assert_eq!(chunk.raw_cells().unwrap(), vec![3; 32768]);
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    if (x + y + z) % 7 == 0 {
                        chunk.set(x, y, z, ((x + 5*y + 11*z) % 256) as u8);
                    }
                }
            }
        }
        chunk.set(31, 31, 31, 17);
        let raw = chunk.raw_cells().unwrap();
        assert_eq!(raw, crate::archive::Archive::new(&chunk).to_raw());
        for (index, material) in raw.into_iter().enumerate() {
            assert_eq!(Some(material), chunk.get((index % 32) as i32, (index / 32 % 32) as i32, (index / 1024) as i32));
        }
        assert!(Chunk::Procedural.raw_cells().is_none());
        assert!(Chunk::Coarse(Box::new([1; BRICKS_PER_CHUNK])).raw_cells().is_none());
    }
}

#[cfg(test)]
mod delta_tests {
    use super::*;
    #[test]
    fn correction_mask_marks_only_changed_bricks_and_ignores_equal_representations() {
        let base = Chunk::Uniform(1);
        let mut edited = base.clone();
        edited.set(3, 5, 6, 2);
        edited.set(9, 17, 25, 3);
        let mask = (1u64 << brick_index(3,5,6)) | (1u64 << brick_index(9,17,25));
        assert_eq!(edited.changed_bricks(&base), mask);
        assert_eq!(base.changed_bricks(&edited), mask);
        assert_eq!(edited.changed_bricks(&edited.clone()), 0);
        edited.set(3,5,6,1); edited.set(9,17,25,1);
        assert_eq!(edited.changed_bricks(&base), 0);
        assert_eq!(edited.changed_bricks(&Chunk::Procedural), u64::MAX);
    }
}
