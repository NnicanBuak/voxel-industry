//! GPU page table: one `u32` array holding stack headers, tile descriptors and page entries.
//!
//! Layout of a stack at `header` (the value stored in `MaterialUniform::switches.z`):
//! - `header`: `cols | rows << 8 | repeat << 16`;
//! - `header + 1 + col + row * cols`: tile descriptor index, 0 for a missing UDIM tile;
//! - descriptor: `width, height, levels, 0, entry offset of each level`;
//! - entries: `VALID | mapped_level << 24 | slot`, finest level first, row-major pages.
//!
//! Every entry always names the nearest *resident* page among its ancestors (itself included),
//! so the shader needs one lookup and never walks the mip chain. Index 0 is reserved.
use super::asset::{mip_size, VtStackMeta};
use super::{PhysicalPageId, PAGE_TEXELS};
use std::ops::Range;

pub(crate) const ENTRY_VALID: u32 = 1 << 31;
const SLOT_MASK: u32 = (1 << 24) - 1;
/// Words before the level offsets in a tile descriptor.
pub(crate) const DESCRIPTOR_WORDS: u32 = 4;

pub(crate) fn encode_entry(slot: PhysicalPageId, level: u32) -> u32 {
    debug_assert!(slot.0 <= SLOT_MASK && level < 32);
    ENTRY_VALID | level << 24 | slot.0
}

/// `(slot, mapped level)` of a valid entry.
pub(crate) fn decode_entry(value: u32) -> Option<(PhysicalPageId, u32)> {
    (value & ENTRY_VALID != 0).then(|| (PhysicalPageId(value & SLOT_MASK), (value >> 24) & 31))
}

/// CPU mirror of the GPU table with a range allocator and dirty tracking, so only changed
/// words are uploaded.
pub(crate) struct PageTable {
    words: Vec<u32>,
    dirty: Option<(u32, u32)>,
    free: Vec<Range<u32>>,
}

impl PageTable {
    pub fn new() -> Self {
        Self { words: vec![0], dirty: Some((0, 1)), free: Vec::new() }
    }

    pub fn len(&self) -> u32 {
        self.words.len() as u32
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn get(&self, index: u32) -> u32 {
        self.words[index as usize]
    }

    pub fn set(&mut self, index: u32, value: u32) {
        if self.words[index as usize] != value {
            self.words[index as usize] = value;
            self.mark(index..index + 1);
        }
    }

    fn mark(&mut self, range: Range<u32>) {
        let (lo, hi) = self.dirty.unwrap_or((range.start, range.end));
        self.dirty = Some((lo.min(range.start), hi.max(range.end)));
    }

    /// Changed words since the last call; one contiguous range keeps the upload a single copy.
    pub fn take_dirty(&mut self) -> Option<Range<u32>> {
        self.dirty.take().map(|(lo, hi)| lo..hi)
    }

    /// Marks the whole table, e.g. after the GPU buffer was recreated.
    pub fn mark_all(&mut self) {
        self.dirty = Some((0, self.len()));
    }

    /// First fit among released ranges, else appended.
    pub fn alloc(&mut self, len: u32) -> u32 {
        if let Some(i) = self.free.iter().position(|r| r.len() as u32 >= len) {
            let start = self.free[i].start;
            self.free[i].start += len;
            if self.free[i].is_empty() {
                self.free.remove(i);
            }
            return start;
        }
        let start = self.len();
        self.words.resize((start + len) as usize, 0);
        self.mark(start..start + len);
        start
    }

    /// Zeroes and frees `range`. Zeroed headers make stale material references sample defaults.
    pub fn release(&mut self, range: Range<u32>) {
        self.words[range.start as usize..range.end as usize].fill(0);
        self.mark(range.clone());
        self.free.push(range);
        self.free.sort_by_key(|r| r.start);
        let mut merged: Vec<Range<u32>> = Vec::with_capacity(self.free.len());
        for r in self.free.drain(..) {
            match merged.last_mut() {
                Some(last) if last.end == r.start => last.end = r.end,
                _ => merged.push(r),
            }
        }
        self.free = merged;
    }
}

/// Page geometry of one UDIM tile and where its entries live in the table.
#[derive(Clone, Debug)]
pub(crate) struct TileLayout {
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    /// Absolute index of the descriptor.
    pub desc: u32,
    /// Absolute index of the first entry of each level.
    pub level_offsets: Vec<u32>,
}

impl TileLayout {
    pub fn new(width: u32, height: u32, levels: u32, desc: u32) -> Self {
        let mut next = desc + DESCRIPTOR_WORDS + levels;
        let level_offsets = (0..levels)
            .map(|level| {
                let at = next;
                let (gx, gy) = grid(width, height, level);
                next += gx * gy;
                at
            })
            .collect();
        Self { width, height, levels, desc, level_offsets }
    }

    /// Descriptor plus entries.
    pub fn words(&self) -> u32 {
        DESCRIPTOR_WORDS + self.levels + self.page_count()
    }

    pub fn descriptor(&self) -> Vec<u32> {
        let mut words = vec![self.width, self.height, self.levels, 0];
        words.extend(&self.level_offsets);
        words
    }

    pub fn page_count(&self) -> u32 {
        (0..self.levels).map(|l| self.grid(l).0 * self.grid(l).1).sum()
    }

    pub fn grid(&self, level: u32) -> (u32, u32) {
        grid(self.width, self.height, level)
    }

    pub fn entry(&self, level: u32, x: u32, y: u32) -> u32 {
        self.level_offsets[level as usize] + y * self.grid(level).0 + x
    }

    /// Index into per-tile residency arrays.
    pub fn local(&self, entry: u32) -> usize {
        (entry - self.level_offsets[0]) as usize
    }

    pub fn entries(&self) -> Range<u32> {
        self.level_offsets[0]..self.level_offsets[0] + self.page_count()
    }

    pub fn locate(&self, entry: u32) -> Option<(u32, u32, u32)> {
        if !self.entries().contains(&entry) {
            return None;
        }
        let level = self.level_offsets.partition_point(|&o| o <= entry) as u32 - 1;
        let local = entry - self.level_offsets[level as usize];
        let gx = self.grid(level).0;
        Some((level, local % gx, local / gx))
    }

    /// Page at coarser level `to` covering page `(x, y)` of `level`. The shader uses the same
    /// clamped shift, which stays consistent for non-power-of-two sizes.
    pub fn ancestor(&self, level: u32, x: u32, y: u32, to: u32) -> (u32, u32) {
        let (gx, gy) = self.grid(to);
        let d = to - level;
        ((x >> d).min(gx - 1), (y >> d).min(gy - 1))
    }

    /// Pages of finer level `to` whose ancestor at `level` is `(x, y)`.
    pub fn footprint(&self, level: u32, x: u32, y: u32, to: u32) -> (Range<u32>, Range<u32>) {
        let (gx, gy) = self.grid(level);
        let (tx, ty) = self.grid(to);
        let d = level - to;
        let span = |p: u32, g: u32, t: u32| (p << d).min(t)..if p + 1 == g { t } else { ((p + 1) << d).min(t) };
        (span(x, gx, tx), span(y, gy, ty))
    }
}

pub(crate) fn grid(width: u32, height: u32, level: u32) -> (u32, u32) {
    (mip_size(width, level).div_ceil(PAGE_TEXELS), mip_size(height, level).div_ceil(PAGE_TEXELS))
}

/// Words a stack needs and the layouts of its tiles (in meta order) once placed at `header`.
pub(crate) fn layout_stack(meta: &VtStackMeta, header: u32) -> (u32, Vec<TileLayout>) {
    let mut next = header + 1 + meta.cols as u32 * meta.rows as u32;
    let tiles: Vec<_> = meta
        .tiles
        .iter()
        .map(|t| {
            let tile = TileLayout::new(t.width, t.height, t.levels.len() as u32, next);
            next += tile.words();
            tile
        })
        .collect();
    (next - header, tiles)
}

/// Writes the header, tile pointers and descriptors; entries stay invalid until mapped.
pub(crate) fn write_stack(table: &mut PageTable, meta: &VtStackMeta, header: u32, tiles: &[TileLayout]) {
    table.set(header, meta.cols as u32 | (meta.rows as u32) << 8 | (meta.repeat as u32) << 16);
    for (tile, layout) in meta.tiles.iter().zip(tiles) {
        let (col, row) = super::asset::udim_cell(tile.udim).expect("validated meta");
        table.set(header + 1 + col + row * meta.cols as u32, layout.desc);
        for (i, word) in layout.descriptor().into_iter().enumerate() {
            table.set(layout.desc + i as u32, word);
        }
    }
}

/// Page `(level, x, y)` became resident in `slot`: it and every finer entry whose nearest
/// resident ancestor was coarser now point at it.
pub(crate) fn map_page(table: &mut PageTable, tile: &TileLayout, level: u32, x: u32, y: u32, slot: PhysicalPageId) {
    let value = encode_entry(slot, level);
    table.set(tile.entry(level, x, y), value);
    for to in (0..level).rev() {
        let (xs, ys) = tile.footprint(level, x, y, to);
        for py in ys {
            for px in xs.clone() {
                let entry = tile.entry(to, px, py);
                if decode_entry(table.get(entry)).is_none_or(|(_, mapped)| mapped > level) {
                    table.set(entry, value);
                }
            }
        }
    }
}

/// Page `(level, x, y)` was evicted (already cleared in `resident`): entries that pointed at it
/// fall back to their nearest remaining resident ancestor.
pub(crate) fn unmap_page(table: &mut PageTable, tile: &TileLayout, resident: &[u32], level: u32, x: u32, y: u32) {
    for to in (0..=level).rev() {
        let (xs, ys) = tile.footprint(level, x, y, to);
        for py in ys {
            for px in xs.clone() {
                let entry = tile.entry(to, px, py);
                if to == level || decode_entry(table.get(entry)).is_some_and(|(_, mapped)| mapped == level) {
                    table.set(entry, best_entry(tile, resident, to, px, py));
                }
            }
        }
    }
}

/// Entry value for `(level, x, y)` given `resident` (slot + 1 per page, 0 when absent).
pub(crate) fn best_entry(tile: &TileLayout, resident: &[u32], level: u32, x: u32, y: u32) -> u32 {
    for to in level..tile.levels {
        let (ax, ay) = tile.ancestor(level, x, y, to);
        let slot = resident[tile.local(tile.entry(to, ax, ay))];
        if slot != 0 {
            return encode_entry(PhysicalPageId(slot - 1), to);
        }
    }
    0
}
