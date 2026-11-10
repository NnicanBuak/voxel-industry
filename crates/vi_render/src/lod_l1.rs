//! Hybrid storage of the level-1 LOD (2-voxel cells, 16³ per region).
//!
//! A region's 4096 level-1 cells split into 64 chunks of 4³ cells (8³ voxels). Each chunk is
//! empty, uniform or dense. Only dense chunks occupy a 1 KiB slot (64 cells × 16 B) in a shared
//! pool; the region owns a 64-word index block (`NONE`, `UNIFORM | material`, or a slot id).
//! The shader reads `index[chunk]` and then one cell: O(1), no pointer chasing beyond that.
//!
//! * `NONE`: all 64 cells are empty (`[0; 4]`).
//! * `UNIFORM | m`: all 64 cells equal [`uniform_cell`] of material `m` (8 solid voxels, no exposed
//!   face). The shader rebuilds the cell from the `materials` table.
//! * slot id: the 64 packed cells, chunk-local order `x + y * 4 + z * 16`.
//!
//! Index blocks are quarter-slots (256 B), so four regions share one pool slot.

use std::ops::Range;

/// Cells per chunk (4³).
pub const CHUNK_CELLS: usize = 64;
/// Chunks per region (4³).
pub const CHUNKS: usize = 64;
/// Cells per region (16³).
pub const REGION_CELLS: usize = CHUNK_CELLS * CHUNKS;
/// Words of one pool slot: 64 cells × 4 words = 1 KiB.
pub const SLOT_WORDS: usize = CHUNK_CELLS * 4;
/// Words of one region index block (one entry per chunk).
pub const INDEX_WORDS: usize = CHUNKS;
const BLOCKS_PER_SLOT: u32 = (SLOT_WORDS / INDEX_WORDS) as u32;
/// Index entry of a chunk without any occupied cell.
pub const NONE: u32 = u32::MAX;
/// Index entry flag of a uniform solid chunk; the low byte holds the material.
pub const UNIFORM: u32 = 0x8000_0000;

/// One packed level-1 cell (see `pack_lod`).
pub type Cell = [u32; 4];

/// Storage class of a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Empty,
    Uniform(u32),
    Dense,
}

/// Packed cell of 8 solid voxels of `material` without any exposed face. The shader builds the
/// same value: `floor(c * 255 + 0.5)` per channel, zero normal and area.
pub fn uniform_cell(material: u32, color: [f32; 3]) -> Cell {
    let q = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u32;
    [8 | material << 16, q(color[0]) | q(color[1]) << 8 | q(color[2]) << 16, 0, 0]
}

/// Level-1 cell index (`x + y * 16 + z * 256`) → (chunk index, cell index inside the chunk).
#[inline]
pub fn locate(cell: usize) -> (usize, usize) {
    let (x, y, z) = (cell & 15, (cell >> 4) & 15, cell >> 8);
    ((x >> 2) + (y >> 2) * 4 + (z >> 2) * 16, (x & 3) + (y & 3) * 4 + (z & 3) * 16)
}

/// Level-1 cell index of cell `local` of chunk `chunk`.
#[inline]
pub fn cell_of(chunk: usize, local: usize) -> usize {
    let (cx, cy, cz) = (chunk & 3, (chunk >> 2) & 3, chunk >> 4);
    let (lx, ly, lz) = (local & 3, (local >> 2) & 3, local >> 4);
    (cx * 4 + lx) + (cy * 4 + ly) * 16 + (cz * 4 + lz) * 256
}

/// Classifies the 64 cells of a chunk. `color_of` returns the registry colour of a material.
pub fn classify(cells: &[Cell], color_of: impl Fn(u32) -> [f32; 3]) -> Kind {
    debug_assert_eq!(cells.len(), CHUNK_CELLS);
    let first = cells[0];
    if cells.iter().any(|&c| c != first) { return Kind::Dense; }
    if first == [0; 4] { return Kind::Empty; }
    let material = first[0] >> 16;
    if first[0] & 0xFFFF == 8 && material < 256 && first == uniform_cell(material, color_of(material)) {
        Kind::Uniform(material)
    } else {
        Kind::Dense
    }
}

/// Free list over pool slots and index blocks plus the CPU copy of the pool, in fixed segments
/// so growing it never reallocates and copies the whole array in the frame.
pub struct Pool {
    segments: Vec<Box<[u32]>>,
    next: u32,
    capacity: u32,
    free_slots: Vec<u32>,
    free_blocks: Vec<u32>,
    blocks_in_use: u32,
    /// Word ranges written since the last [`Pool::take_writes`].
    writes: Vec<Range<usize>>,
}

impl Pool {
    /// Slots per segment; 16 MiB.
    const SEGMENT_SLOTS: usize = 16384;
    const SEGMENT_WORDS: usize = Self::SEGMENT_SLOTS * SLOT_WORDS;

    pub fn new(capacity: u32) -> Self {
        let mut pool = Self {
            segments: Vec::new(), next: 0, capacity, free_slots: Vec::new(), free_blocks: Vec::new(),
            blocks_in_use: 0, writes: Vec::new(),
        };
        pool.ensure_shadow(capacity as usize);
        pool
    }

    fn ensure_shadow(&mut self, slots: usize) {
        while self.segments.len() * Self::SEGMENT_SLOTS < slots {
            self.segments.push(vec![0u32; Self::SEGMENT_WORDS].into_boxed_slice());
        }
    }

    pub fn capacity(&self) -> u32 { self.capacity }

    /// Raises the slot capacity after the GPU buffer grew.
    pub fn set_capacity(&mut self, capacity: u32) {
        self.ensure_shadow(capacity as usize);
        self.capacity = capacity;
    }

    /// Slots a grant or update may still take without growing the buffer.
    pub fn room(&self) -> u32 {
        self.capacity - self.next + self.free_slots.len() as u32
    }

    fn slots_in_use(&self) -> u32 { self.next - self.free_slots.len() as u32 }

    /// Pool bytes holding live data: dense chunk slots plus index blocks.
    pub fn bytes_in_use(&self) -> u64 {
        self.dense_chunks() as u64 * SLOT_WORDS as u64 * 4 + self.blocks_in_use as u64 * INDEX_WORDS as u64 * 4
    }

    /// Dense chunk slots in use (index-block slots excluded).
    pub fn dense_chunks(&self) -> u32 {
        let index_slots = (self.free_blocks.len() as u32 + self.blocks_in_use).div_ceil(BLOCKS_PER_SLOT);
        self.slots_in_use() - index_slots
    }

    fn alloc_slot(&mut self) -> Option<u32> {
        if let Some(slot) = self.free_slots.pop() { return Some(slot); }
        if self.next < self.capacity {
            self.next += 1;
            return Some(self.next - 1);
        }
        None
    }

    fn alloc_block(&mut self) -> Option<u32> {
        if self.free_blocks.is_empty() {
            let slot = self.alloc_slot()?;
            // Pop order hands out the lowest block of the slot first.
            self.free_blocks.extend((0..BLOCKS_PER_SLOT).rev().map(|q| slot * BLOCKS_PER_SLOT + q));
        }
        let block = self.free_blocks.pop()?;
        self.blocks_in_use += 1;
        Some(block)
    }

    fn range(&self, range: Range<usize>) -> &[u32] {
        let base = range.start / Self::SEGMENT_WORDS * Self::SEGMENT_WORDS;
        &self.segments[range.start / Self::SEGMENT_WORDS][range.start - base..range.end - base]
    }

    fn range_mut(&mut self, range: Range<usize>) -> &mut [u32] {
        let base = range.start / Self::SEGMENT_WORDS * Self::SEGMENT_WORDS;
        &mut self.segments[range.start / Self::SEGMENT_WORDS][range.start - base..range.end - base]
    }

    fn write(&mut self, start: usize, words: &[u32]) {
        let store = self.range_mut(start..start + words.len());
        if store != words {
            store.copy_from_slice(words);
            self.writes.push(start..start + words.len());
        }
    }

    /// Pool words of a range inside one segment (see [`Pool::split`]).
    pub fn words(&self, range: Range<usize>) -> &[u32] { self.range(range) }

    /// Written word ranges since the last call (merge them, then [`Pool::split`] each).
    pub fn take_writes(&mut self) -> Vec<Range<usize>> {
        std::mem::take(&mut self.writes)
    }

    /// Splits a word range at segment boundaries.
    pub fn split(range: Range<usize>) -> impl Iterator<Item = Range<usize>> {
        let mut start = range.start;
        std::iter::from_fn(move || {
            if start >= range.end { return None; }
            let end = ((start / Self::SEGMENT_WORDS + 1) * Self::SEGMENT_WORDS).min(range.end);
            let piece = start..end;
            start = end;
            Some(piece)
        })
    }

    /// Index entry of `chunk` in index block `block`.
    pub fn entry(&self, block: u32, chunk: usize) -> u32 {
        let i = block as usize * INDEX_WORDS + chunk;
        self.range(i..i + 1)[0]
    }

    fn set_entry(&mut self, block: u32, chunk: usize, entry: u32) {
        self.write(block as usize * INDEX_WORDS + chunk, &[entry]);
    }

    /// Builds the index block and dense slots of a region from its 4096 packed cells. Fails (and
    /// leaves nothing allocated) when the pool lacks room; callers check [`Pool::room`] for 65 first.
    pub fn grant(&mut self, cells: impl Fn(usize) -> Cell, color_of: impl Fn(u32) -> [f32; 3]) -> Option<u32> {
        let block = self.alloc_block()?;
        for chunk in 0..CHUNKS { self.set_entry(block, chunk, NONE); }
        for chunk in 0..CHUNKS {
            if self.update_chunk(block, chunk, &cells, &color_of).is_err() {
                self.release(block);
                return None;
            }
        }
        Some(block)
    }

    /// Re-stores one chunk from the current packed cells; `Err` when a dense slot is needed and
    /// the pool is full (the entry is then left unchanged).
    pub fn update_chunk(&mut self, block: u32, chunk: usize, cells: &impl Fn(usize) -> Cell,
        color_of: &impl Fn(u32) -> [f32; 3]) -> Result<(), ()> {
        let mut packed = [[0u32; 4]; CHUNK_CELLS];
        for (local, cell) in packed.iter_mut().enumerate() { *cell = cells(cell_of(chunk, local)); }
        let old = self.entry(block, chunk);
        let kind = classify(&packed, color_of);
        let entry = match kind {
            Kind::Empty => NONE,
            Kind::Uniform(m) => UNIFORM | m,
            Kind::Dense if old != NONE && old & UNIFORM == 0 => old,
            Kind::Dense => self.alloc_slot().ok_or(())?,
        };
        if entry != old && old != NONE && old & UNIFORM == 0 { self.free_slots.push(old); }
        if kind == Kind::Dense {
            self.write(entry as usize * SLOT_WORDS, packed.as_flattened());
        }
        self.set_entry(block, chunk, entry);
        Ok(())
    }

    /// Frees a region's dense slots and index block.
    pub fn release(&mut self, block: u32) {
        for chunk in 0..CHUNKS {
            let entry = self.entry(block, chunk);
            if entry != NONE && entry & UNIFORM == 0 { self.free_slots.push(entry); }
        }
        self.blocks_in_use -= 1;
        self.free_blocks.push(block);
    }

    /// Cell `cell` (level-1 index) of the region with index block `block`, decoded exactly like
    /// the shader does.
    #[cfg(test)]
    pub fn cell(&self, block: u32, cell: usize, color_of: impl Fn(u32) -> [f32; 3]) -> Cell {
        let (chunk, local) = locate(cell);
        match self.entry(block, chunk) {
            NONE => [0; 4],
            e if e & UNIFORM != 0 => uniform_cell(e & 255, color_of(e & 255)),
            slot => {
                let i = slot as usize * SLOT_WORDS + local * 4;
                let w = self.range(i..i + 4);
                [w[0], w[1], w[2], w[3]]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn color(m: u32) -> [f32; 3] { [m as f32 / 255.0, 0.5, 1.0 - m as f32 / 255.0] }

    fn dense(i: usize) -> Cell { [3 | 7 << 16, i as u32, 1, 2] }

    #[test]
    fn locate_and_cell_of_are_inverse() {
        for cell in 0..REGION_CELLS {
            let (chunk, local) = locate(cell);
            assert_eq!(cell_of(chunk, local), cell);
        }
    }

    #[test]
    fn classify_recognises_empty_uniform_and_dense() {
        let empty = [[0u32; 4]; 64];
        assert_eq!(classify(&empty, color), Kind::Empty);
        let solid = [uniform_cell(9, color(9)); 64];
        assert_eq!(classify(&solid, color), Kind::Uniform(9));
        // A face-exposing cell, or a colour that is not the registry's, keeps the chunk dense.
        let mut exposed = solid;
        exposed[5][3] = 1;
        assert_eq!(classify(&exposed, color), Kind::Dense);
        assert_eq!(classify(&solid, |_| [0.0; 3]), Kind::Dense);
    }

    #[test]
    fn pool_round_trips_every_cell_and_reuses_slots() {
        let mut pool = Pool::new(256);
        // Chunk 0 empty, chunk 1 uniform, chunk 2.. dense.
        let cells = |c: usize| match locate(c).0 {
            0 => [0; 4],
            1 => uniform_cell(4, color(4)),
            _ => dense(c),
        };
        let block = pool.grant(cells, color).unwrap();
        for c in 0..REGION_CELLS { assert_eq!(pool.cell(block, c, color), cells(c), "cell {c}"); }
        assert_eq!(pool.dense_chunks(), 62);
        assert_eq!(pool.bytes_in_use(), 62 * 1024 + 256);

        // Dense chunk becomes uniform: its slot is freed and reused by a new dense chunk.
        let edited = |c: usize| match locate(c).0 {
            2 => uniform_cell(4, color(4)),
            0 => dense(c),
            _ => cells(c),
        };
        for chunk in [0, 2] { pool.update_chunk(block, chunk, &edited, &color).unwrap(); }
        for c in 0..REGION_CELLS { assert_eq!(pool.cell(block, c, color), edited(c), "cell {c}"); }
        assert_eq!(pool.dense_chunks(), 62);

        pool.release(block);
        assert_eq!(pool.dense_chunks(), 0);
        assert_eq!(pool.bytes_in_use(), 0);
    }

    #[test]
    fn full_pool_fails_without_leaking() {
        let mut pool = Pool::new(10);
        assert!(pool.grant(dense, color).is_none());
        assert_eq!(pool.dense_chunks(), 0);
        assert_eq!(pool.bytes_in_use(), 0);
        // Everything but the slot that holds index blocks is free again.
        assert_eq!(pool.room(), 9);
        let small = |c: usize| if locate(c).0 < 4 { dense(c) } else { [0; 4] };
        assert!(pool.grant(small, color).is_some());
    }
}
