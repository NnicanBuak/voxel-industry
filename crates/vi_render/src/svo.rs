//! Sparse voxel octree over the regions of the planet, mirrored word for word on the GPU.
//!
//! A node holds eight child words plus one info word ([`NODE_WORDS`]). A child word is either a
//! leaf covering its whole cell or a pointer to the node one level down:
//! - [`PROCEDURAL_FLAG`]: the cell holds no explicit data, only the generator's surface;
//! - [`UNIFORM_FLAG`] | material: the whole cell is one material;
//! - [`PTR_FLAG`] | node (| [`COARSE_FLAG`] on a region): a child node.
//!
//! Heights count in chunks (8³ voxels): a node of height `h` covers `2^h` chunks per axis, and its
//! words are cells of height `h - 1`. Height 2 is a region (32³ voxels, 64 chunks). A region node's
//! words are 2³-chunk cells; their nodes (height 1) hold the chunk words directly: a uniform chunk
//! word or the slot of a dense brick. The info word of a region node is its LOD table slot.
//! Equal uniform or procedural siblings collapse into one leaf of the parent, so empty space and
//! solid interiors are crossed with a single step at any scale.

use std::ops::Range;

use glam::IVec3;

pub const UNIFORM_FLAG: u32 = 0x8000_0000;
pub const PROCEDURAL_FLAG: u32 = 0x4000_0000;
pub const COARSE_FLAG: u32 = 0x2000_0000;
pub const PTR_FLAG: u32 = 0x1000_0000;
pub const NODE_MASK: u32 = 0x0FFF_FFFF;
/// Words per node: eight children and the info word.
pub const NODE_WORDS: usize = 9;
const INFO: usize = 8;
/// Height of a region node.
pub const REGION_HEIGHT: u32 = 2;
/// Nodes allocated up front; one region needs at most 9 plus the split path.
const INITIAL_NODES: usize = 1 << 15;

/// Whether equal siblings of this word may merge into one parent leaf.
#[inline]
pub fn collapsible(word: u32) -> bool {
    word == PROCEDURAL_FLAG || word & (UNIFORM_FLAG | PTR_FLAG | PROCEDURAL_FLAG) == UNIFORM_FLAG
}

/// Root height for `dims` regions per axis: the root must cover them and sit above region level.
pub fn root_height(dims: u32) -> u32 {
    (REGION_HEIGHT + dims.max(1).next_power_of_two().trailing_zeros()).max(REGION_HEIGHT + 1)
}

/// Child index of the cell at region coordinate `r` inside a node of height `h` (> 2).
#[inline]
fn child_index(r: IVec3, h: u32) -> usize {
    let s = h - REGION_HEIGHT - 1;
    (((r.x >> s) & 1) | (((r.y >> s) & 1) << 1) | (((r.z >> s) & 1) << 2)) as usize
}

pub struct Svo {
    pub nodes: Vec<u32>,
    free: Vec<u32>,
    next: u32,
    height: u32,
    writes: Vec<Range<usize>>,
}

impl Svo {
    pub fn new(dims: u32) -> Self {
        let mut svo = Self {
            nodes: vec![PROCEDURAL_FLAG; INITIAL_NODES * NODE_WORDS],
            free: Vec::new(),
            next: 1,
            height: root_height(dims),
            writes: Vec::new(),
        };
        // Node 0 is the root and is never freed.
        svo.nodes[..NODE_WORDS].fill(PROCEDURAL_FLAG);
        svo
    }

    pub fn height(&self) -> u32 { self.height }

    #[cfg(test)]
    pub fn nodes_in_use(&self) -> u32 { self.next - self.free.len() as u32 }

    /// Makes room for `count` more nodes. Returns whether the backing array grew; the GPU buffer
    /// must then be reallocated before the next [`Self::take_writes`] is uploaded.
    pub fn reserve(&mut self, count: usize) -> bool {
        let needed = (self.next as usize + count) * NODE_WORDS;
        if needed <= self.nodes.len() { return false; }
        let words = (self.nodes.len() * 3 / 2).max(needed).next_multiple_of(NODE_WORDS);
        self.nodes.resize(words, PROCEDURAL_FLAG);
        true
    }

    /// Pending changed word ranges since the last call.
    pub fn take_writes(&mut self) -> Vec<Range<usize>> { std::mem::take(&mut self.writes) }

    fn set_word(&mut self, node: u32, i: usize, word: u32) {
        let at = node as usize * NODE_WORDS + i;
        if self.nodes[at] != word {
            self.nodes[at] = word;
            self.writes.push(at..at + 1);
        }
    }

    fn alloc(&mut self) -> u32 {
        let node = self.free.pop().unwrap_or_else(|| {
            self.next += 1;
            self.next - 1
        });
        assert!((node as usize + 1) * NODE_WORDS <= self.nodes.len(), "octree node pool exhausted; call reserve first");
        let base = node as usize * NODE_WORDS;
        // A recycled node may hold stale pointers; the caller overwrites all words.
        self.writes.push(base..base + NODE_WORDS);
        node
    }

    fn free_node(&mut self, node: u32) {
        debug_assert!(node != 0);
        self.free.push(node);
    }

    fn free_subtree(&mut self, node: u32, height: u32) {
        if height > 1 {
            for i in 0..8 {
                let w = self.nodes[node as usize * NODE_WORDS + i];
                if w & PTR_FLAG != 0 {
                    self.free_subtree(w & NODE_MASK, height - 1);
                }
            }
        }
        self.free_node(node);
    }

    /// Word of the region at coordinate `r`: a leaf of whatever size covers it, or a region pointer.
    pub fn get(&self, r: IVec3) -> u32 {
        let (mut node, mut h) = (0u32, self.height);
        while h > REGION_HEIGHT {
            let w = self.nodes[node as usize * NODE_WORDS + child_index(r, h)];
            if w & PTR_FLAG == 0 || h == REGION_HEIGHT + 1 { return w; }
            node = w & NODE_MASK;
            h -= 1;
        }
        unreachable!("root height is above region level")
    }

    /// Node index of the region at `r`, if it is a pointer.
    pub fn region_node(&self, r: IVec3) -> Option<u32> {
        let w = self.get(r);
        (w & PTR_FLAG != 0).then_some(w & NODE_MASK)
    }

    /// Stores `word` for the region at `r`, splitting collapsed leaves on the way down and merging
    /// equal siblings on the way up. A replaced region node (other than the one in `word`) is freed.
    pub fn set_region(&mut self, r: IVec3, word: u32) {
        let mut path: Vec<(u32, usize)> = Vec::with_capacity(self.height as usize);
        let (mut node, mut h) = (0u32, self.height);
        while h > REGION_HEIGHT + 1 {
            let idx = child_index(r, h);
            let w = self.nodes[node as usize * NODE_WORDS + idx];
            let child = if w & PTR_FLAG != 0 {
                w & NODE_MASK
            } else {
                if w == word { return; }
                let n = self.alloc();
                for i in 0..8 { self.nodes[n as usize * NODE_WORDS + i] = w; }
                self.nodes[n as usize * NODE_WORDS + INFO] = PROCEDURAL_FLAG;
                self.set_word(node, idx, PTR_FLAG | n);
                n
            };
            path.push((node, idx));
            node = child;
            h -= 1;
        }
        let idx = child_index(r, h);
        let old = self.nodes[node as usize * NODE_WORDS + idx];
        if old == word { return; }
        let same_node = word & PTR_FLAG != 0 && word & NODE_MASK == old & NODE_MASK;
        if old & PTR_FLAG != 0 && !same_node {
            self.free_subtree(old & NODE_MASK, REGION_HEIGHT);
        }
        self.set_word(node, idx, word);
        // Merge upwards while a node became a single leaf.
        while let Some((parent, pidx)) = path.pop() {
            let base = node as usize * NODE_WORDS;
            let first = self.nodes[base];
            if !collapsible(first) || self.nodes[base..base + 8].iter().any(|&w| w != first) { break; }
            self.free_node(node);
            self.set_word(parent, pidx, first);
            node = parent;
        }
    }

    /// Builds or updates the node of a region from its 64 chunk words (index `x + 4y + 16z`) and
    /// returns the word to store with [`Self::set_region`]. `old` is the region's current node, which
    /// is reused in place. A coarse region never collapses, so it keeps its flag and LOD table.
    pub fn build_region(&mut self, old: Option<u32>, chunks: &[u32; 64], coarse: bool, slot: u32) -> u32 {
        let group = |s: usize| -> [u32; 8] {
            let (sx, sy, sz) = (s & 1, s >> 1 & 1, s >> 2 & 1);
            std::array::from_fn(|c| {
                let (cx, cy, cz) = (c & 1, c >> 1 & 1, c >> 2 & 1);
                chunks[(2 * sx + cx) + (2 * sy + cy) * 4 + (2 * sz + cz) * 16]
            })
        };
        let leaf_of = |g: &[u32; 8]| (collapsible(g[0]) && g.iter().all(|&w| w == g[0])).then_some(g[0]);
        let groups: [[u32; 8]; 8] = std::array::from_fn(group);
        let leaves: [Option<u32>; 8] = std::array::from_fn(|s| leaf_of(&groups[s]));
        if !coarse {
            if let Some(first) = leaves[0] {
                if leaves.iter().all(|&l| l == Some(first)) { return first; }
            }
        }
        let node = old.unwrap_or_else(|| self.alloc());
        if old.is_none() { self.nodes[node as usize * NODE_WORDS..(node as usize + 1) * NODE_WORDS].fill(PROCEDURAL_FLAG); }
        for s in 0..8 {
            let previous = self.nodes[node as usize * NODE_WORDS + s];
            let word = match leaves[s] {
                Some(leaf) => {
                    if previous & PTR_FLAG != 0 { self.free_node(previous & NODE_MASK); }
                    leaf
                }
                None => {
                    let sub = if previous & PTR_FLAG != 0 { previous & NODE_MASK } else { self.alloc() };
                    for (c, &w) in groups[s].iter().enumerate() { self.set_word(sub, c, w); }
                    PTR_FLAG | sub
                }
            };
            self.set_word(node, s, word);
        }
        self.set_word(node, INFO, slot);
        PTR_FLAG | if coarse { COARSE_FLAG } else { 0 } | node
    }

    #[cfg(test)]
    /// Chunk word (uniform entry or dense brick slot) of chunk `local` (0..4 per axis) of a region node.
    pub fn chunk_word(&self, region: u32, local: IVec3) -> u32 {
        let w = self.nodes[region as usize * NODE_WORDS + ((local.x >> 1) | ((local.y >> 1) << 1) | ((local.z >> 1) << 2)) as usize];
        if w & PTR_FLAG == 0 { return w; }
        self.nodes[(w & NODE_MASK) as usize * NODE_WORDS + ((local.x & 1) | ((local.y & 1) << 1) | ((local.z & 1) << 2)) as usize]
    }

    /// LOD table slot stored in a region node.
    #[cfg(test)]
    pub fn slot(&self, region: u32) -> u32 { self.nodes[region as usize * NODE_WORDS + INFO] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svo() -> Svo {
        let mut s = Svo::new(40);
        s.reserve(1024);
        s
    }

    fn region(s: &mut Svo, r: IVec3, material: u32) {
        let chunks = std::array::from_fn(|i| if i == 5 { 7 } else { UNIFORM_FLAG | material });
        s.reserve(64);
        let w = s.build_region(s.region_node(r), &chunks, false, 3);
        s.set_region(r, w);
    }

    #[test]
    fn height_covers_all_regions() {
        assert_eq!(root_height(1), 3);
        assert_eq!(root_height(4), 4);
        assert_eq!(root_height(40), 8);
        assert!(1u32 << (root_height(40) - REGION_HEIGHT) >= 40);
    }

    #[test]
    fn empty_tree_is_one_procedural_root() {
        let s = svo();
        assert_eq!(s.get(IVec3::new(39, 3, 17)), PROCEDURAL_FLAG);
        assert_eq!(s.nodes_in_use(), 1);
    }

    #[test]
    fn regions_split_and_merge_back() {
        let mut s = svo();
        let a = IVec3::new(5, 6, 7);
        s.set_region(a, UNIFORM_FLAG | 3);
        assert_eq!(s.get(a), UNIFORM_FLAG | 3);
        assert_eq!(s.get(a + IVec3::X), PROCEDURAL_FLAG);
        assert!(s.nodes_in_use() > 1);
        s.set_region(a, PROCEDURAL_FLAG);
        assert_eq!(s.nodes_in_use(), 1, "all splits merge again");
    }

    #[test]
    fn uniform_block_collapses_to_one_leaf() {
        let mut s = svo();
        for z in 0..4 { for y in 0..4 { for x in 0..4 { s.set_region(IVec3::new(x, y, z), UNIFORM_FLAG | 9); } } }
        // Aligned 4³ regions form one cell of the octree.
        assert_eq!(s.get(IVec3::new(2, 1, 3)), UNIFORM_FLAG | 9);
        let in_use = s.nodes_in_use();
        s.set_region(IVec3::new(0, 0, 0), PROCEDURAL_FLAG);
        assert!(s.nodes_in_use() > in_use, "an edit splits the merged cell");
        assert_eq!(s.get(IVec3::new(1, 0, 0)), UNIFORM_FLAG | 9);
        assert_eq!(s.get(IVec3::new(0, 0, 0)), PROCEDURAL_FLAG);
    }

    #[test]
    fn region_node_stores_chunks_and_slot() {
        let mut s = svo();
        let r = IVec3::new(9, 2, 30);
        region(&mut s, r, 4);
        let node = s.region_node(r).unwrap();
        assert_eq!(s.slot(node), 3);
        for z in 0..4 { for y in 0..4 { for x in 0..4 {
            let i = (x + y * 4 + z * 16) as usize;
            assert_eq!(s.chunk_word(node, IVec3::new(x, y, z)), if i == 5 { 7 } else { UNIFORM_FLAG | 4 }, "chunk {i}");
        } } }
    }

    #[test]
    fn uniform_region_has_no_node_and_coarse_keeps_one() {
        let mut s = svo();
        let r = IVec3::new(1, 1, 1);
        let same = [UNIFORM_FLAG | 2; 64];
        assert_eq!(s.build_region(None, &same, false, 0), UNIFORM_FLAG | 2);
        let w = s.build_region(None, &same, true, 5);
        assert_eq!(w & (PTR_FLAG | COARSE_FLAG), PTR_FLAG | COARSE_FLAG);
        s.set_region(r, w);
        assert_eq!(s.get(r), w);
    }

    #[test]
    fn replacing_regions_recycles_nodes() {
        let mut s = svo();
        let r = IVec3::new(12, 20, 3);
        region(&mut s, r, 4);
        let used = s.nodes_in_use();
        for m in 5..20 { region(&mut s, r, m); }
        assert_eq!(s.nodes_in_use(), used, "in-place updates leak nothing");
        s.set_region(r, PROCEDURAL_FLAG);
        assert_eq!(s.nodes_in_use(), 1);
    }

    #[test]
    fn writes_cover_every_changed_word() {
        let mut s = svo();
        s.take_writes();
        let mirror = s.nodes.clone();
        region(&mut s, IVec3::new(7, 8, 9), 2);
        region(&mut s, IVec3::new(8, 8, 9), 3);
        s.set_region(IVec3::new(7, 8, 9), PROCEDURAL_FLAG);
        let mut gpu = mirror;
        for w in s.take_writes() { gpu[w.clone()].copy_from_slice(&s.nodes[w]); }
        assert_eq!(gpu, s.nodes);
    }
}
