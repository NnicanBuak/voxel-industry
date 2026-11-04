//! Material-aware, immutable DAG nodes derived from exact Brickmap regions.
//!
//! CPU canonicalization and packed deltas feed the software GPU HashDAG backend.
//! Owned snapshots also establish the basis for the future save codec.
//! Simulation storage remains Brickmap.
//! References belong to roots and parent edges, never to world-space occurrences:
//! editing a shared subtree builds a new path before releasing the previous root.
use std::collections::{BTreeSet, HashMap};

use anyhow::{bail, Result};
use glam::IVec3;
use vi_core::MaterialId;

use crate::chunk::{brick_index, voxel_index, Brick, Chunk, BRICK_VOLUME, CHUNK_SIZE};

const REGION_HEIGHT: u8 = 5;
const CHUNK_HEIGHT: u8 = 3;

/// Packed ABI: a material leaf, otherwise an index of an eight-word node.
pub const DAG_UNIFORM: u32 = 0x8000_0000;
pub const DAG_NODE_WORDS: usize = 8;

/// Owned copy; recycling CPU slots cannot invalidate a published snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagSnapshot {
    pub revision: u64,
    pub nodes: Vec<[u32; DAG_NODE_WORDS]>,
    pub regions: Vec<(u32, u32)>,
}

/// Final contents of touched slots; multiple edits before publication coalesce.
#[derive(Debug)]
pub struct DagDelta {
    pub revision: u64,
    pub allocated_slots: usize,
    pub nodes: Vec<(usize, [u32; DAG_NODE_WORDS])>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Entry {
    Uniform(MaterialId),
    Node(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct NodeKey {
    height: u8,
    children: [Entry; 8],
}

struct Node {
    key: NodeKey,
    references: usize,
}

/// Node counts, not GPU-memory or performance estimates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagStats {
    pub regions: usize,
    pub live_nodes: usize,
    pub allocated_slots: usize,
    pub free_slots: usize,
}

/// Work selected from the supplied activity mask; this does not measure elapsed time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagUpdate {
    pub rebuilt_chunks: u32,
    pub changed: bool,
}

/// Optional derived geometry; create it only for consumers that need a DAG.
///
/// Region IDs are caller-owned spatial identities. Internal node slots may be recycled;
/// retain an owned snapshot, not a raw packed root, across mutations. LOD selection
/// and lighting are deliberately absent from node identity: shared contents do not
/// imply the same world position, requested detail or illumination.
#[derive(Default)]
pub struct MaterialDag {
    regions: HashMap<u32, Entry>,
    nodes: Vec<Option<Node>>,
    free: Vec<usize>,
    interned: HashMap<NodeKey, usize>,
    dirty_nodes: BTreeSet<usize>,
    revision: u64,
}

impl MaterialDag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stats(&self) -> DagStats {
        DagStats {
            regions: self.regions.len(),
            live_nodes: self.interned.len(),
            allocated_slots: self.nodes.len(),
            free_slots: self.free.len(),
        }
    }

    /// Root of the current revision. Consume with its delta before drawing;
    /// use `snapshot` when retaining data across mutations.
    pub fn packed_root(&self, id: u32) -> Option<u32> {
        self.regions.get(&id).copied().map(pack_entry)
    }

    pub fn snapshot(&self) -> DagSnapshot {
        let mut regions: Vec<_> = self
            .regions
            .iter()
            .map(|(&id, &e)| (id, pack_entry(e)))
            .collect();
        regions.sort_unstable_by_key(|&(id, _)| id);
        DagSnapshot {
            revision: self.revision,
            nodes: (0..self.nodes.len()).map(|i| self.packed_node(i)).collect(),
            regions,
        }
    }

    pub fn take_delta(&mut self) -> DagDelta {
        let nodes = std::mem::take(&mut self.dirty_nodes)
            .into_iter()
            .map(|i| (i, self.packed_node(i)))
            .collect();
        DagDelta {
            revision: self.revision,
            allocated_slots: self.nodes.len(),
            nodes,
        }
    }

    fn packed_node(&self, index: usize) -> [u32; DAG_NODE_WORDS] {
        self.nodes[index]
            .as_ref()
            .map_or([DAG_UNIFORM; DAG_NODE_WORDS], |node| {
                node.key.children.map(pack_entry)
            })
    }

    /// Mirrors exact data in changed 8³ chunks of a 32³ region. A new region always
    /// builds all its chunks. For an existing region a zero mask is a no-op.
    ///
    /// Procedural and coarse data must be materialized by the owner first. Rejecting
    /// them preserves the previous root: unavailable exact data is not empty space.
    pub fn update_region(&mut self, id: u32, region: &Chunk, mask: u64) -> Result<DagUpdate> {
        if matches!(region, Chunk::Procedural | Chunk::Coarse(_)) {
            bail!("DAG updates require an exact, materialized region");
        }
        let old = self.regions.get(&id).copied();
        let mask = if old.is_some() { mask } else { u64::MAX };
        if mask == 0 {
            return Ok(DagUpdate {
                rebuilt_chunks: 0,
                changed: false,
            });
        }
        let root = self.build_region(region, IVec3::ZERO, REGION_HEIGHT, old, mask);
        self.regions.insert(id, root);
        if old != Some(root) {
            self.revision = self.revision.wrapping_add(1);
        }
        if let Some(old) = old {
            self.release(old);
        }
        Ok(DagUpdate {
            rebuilt_chunks: mask.count_ones(),
            changed: old != Some(root),
        })
    }

    /// Shares exact contents while keeping the two region identities independent.
    /// Returns false if the source is not resident; the destination then stays intact.
    pub fn copy_region(&mut self, from: u32, to: u32) -> bool {
        let Some(root) = self.regions.get(&from).copied() else {
            return false;
        };
        self.retain(root);
        let old = self.regions.insert(to, root);
        if old != Some(root) {
            self.revision = self.revision.wrapping_add(1);
        }
        if let Some(old) = old {
            self.release(old);
        }
        true
    }

    pub fn remove_region(&mut self, id: u32) -> bool {
        let Some(root) = self.regions.remove(&id) else {
            return false;
        };
        self.release(root);
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Exact material, including air. `None` means a missing region or invalid local
    /// coordinate; it never means an empty voxel.
    pub fn get(&self, id: u32, local: IVec3) -> Option<MaterialId> {
        if local.cmplt(IVec3::ZERO).any() || local.cmpge(IVec3::splat(CHUNK_SIZE)).any() {
            return None;
        }
        let mut entry = *self.regions.get(&id)?;
        loop {
            match entry {
                Entry::Uniform(material) => return Some(material),
                Entry::Node(index) => {
                    let node = self.nodes[index].as_ref().expect("live DAG reference");
                    let shift = node.key.height - 1;
                    let child = ((local.x >> shift) & 1)
                        | (((local.y >> shift) & 1) << 1)
                        | (((local.z >> shift) & 1) << 2);
                    entry = node.key.children[child as usize];
                }
            }
        }
    }

    fn retain(&mut self, entry: Entry) {
        if let Entry::Node(index) = entry {
            let node = self.nodes[index].as_mut().expect("live DAG reference");
            node.references = node
                .references
                .checked_add(1)
                .expect("DAG reference overflow");
        }
    }

    fn release(&mut self, entry: Entry) {
        let Entry::Node(index) = entry else {
            return;
        };
        let node = self.nodes[index].as_mut().expect("live DAG reference");
        node.references -= 1;
        if node.references != 0 {
            return;
        }
        let key = node.key;
        self.interned.remove(&key);
        self.nodes[index] = None;
        self.dirty_nodes.insert(index);
        self.free.push(index);
        for child in key.children {
            self.release(child);
        }
    }

    /// Consumes one owned reference per child and returns one owned reference.
    fn intern(&mut self, height: u8, children: [Entry; 8]) -> Entry {
        if matches!(children[0], Entry::Uniform(_)) && children.iter().all(|e| *e == children[0]) {
            return children[0];
        }
        let key = NodeKey { height, children };
        // HashMap compares the full key on hash collisions, including materials and height.
        if let Some(&index) = self.interned.get(&key) {
            let entry = Entry::Node(index);
            self.retain(entry);
            for child in children {
                self.release(child);
            }
            return entry;
        }
        let node = Node { key, references: 1 };
        let index = if let Some(index) = self.free.pop() {
            self.nodes[index] = Some(node);
            index
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        };
        assert!(
            index < DAG_UNIFORM as usize,
            "DAG packed address space exhausted"
        );
        self.dirty_nodes.insert(index);
        self.interned.insert(key, index);
        Entry::Node(index)
    }

    fn build_region(
        &mut self,
        region: &Chunk,
        origin: IVec3,
        height: u8,
        previous: Option<Entry>,
        mask: u64,
    ) -> Entry {
        let subtree_mask = chunk_mask(origin, height);
        let affected = subtree_mask & mask;
        if affected == 0 {
            let entry = previous.expect("unchanged subtree has a previous root");
            self.retain(entry);
            return entry;
        }
        if height == CHUNK_HEIGHT {
            return match region {
                Chunk::Uniform(material) => Entry::Uniform(*material),
                Chunk::Bricked(chunks) => {
                    match &chunks[brick_index(origin.x, origin.y, origin.z)] {
                        Brick::Uniform(material) => Entry::Uniform(*material),
                        Brick::Dense(data) => self.build_dense(data, IVec3::ZERO, CHUNK_HEIGHT),
                    }
                }
                _ => unreachable!("region validated before mutation"),
            };
        }
        if affected == subtree_mask {
            if let Chunk::Uniform(material) = region {
                return Entry::Uniform(*material);
            }
        }
        let old_children = previous.map(|entry| match entry {
            Entry::Uniform(material) => [Entry::Uniform(material); 8],
            Entry::Node(index) => {
                self.nodes[index]
                    .as_ref()
                    .expect("live DAG reference")
                    .key
                    .children
            }
        });
        let children = std::array::from_fn(|i| {
            let at = origin + child_offset(i) * (1 << (height - 1));
            self.build_region(region, at, height - 1, old_children.map(|c| c[i]), mask)
        });
        self.intern(height, children)
    }

    fn build_dense(
        &mut self,
        cells: &[MaterialId; BRICK_VOLUME],
        origin: IVec3,
        height: u8,
    ) -> Entry {
        if height == 0 {
            return Entry::Uniform(cells[voxel_index(origin.x, origin.y, origin.z)]);
        }
        let children = std::array::from_fn(|i| {
            self.build_dense(
                cells,
                origin + child_offset(i) * (1 << (height - 1)),
                height - 1,
            )
        });
        self.intern(height, children)
    }
}

fn pack_entry(entry: Entry) -> u32 {
    match entry {
        Entry::Uniform(material) => DAG_UNIFORM | material as u32,
        Entry::Node(index) => u32::try_from(index).expect("packed DAG index"),
    }
}

fn child_offset(i: usize) -> IVec3 {
    IVec3::new((i & 1) as i32, ((i >> 1) & 1) as i32, ((i >> 2) & 1) as i32)
}

fn chunk_mask(origin: IVec3, height: u8) -> u64 {
    let side = 1 << (height - CHUNK_HEIGHT);
    let start = origin >> CHUNK_HEIGHT;
    let mut mask = 0;
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let p = start + IVec3::new(x, y, z);
                mask |= 1u64 << (p.x + p.y * 4 + p.z * 16);
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(dag: &MaterialDag, id: u32, region: &Chunk) {
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    assert_eq!(
                        dag.get(id, IVec3::new(x, y, z)),
                        region.get(x, y, z),
                        "region {id}: {x},{y},{z}"
                    );
                }
            }
        }
    }

    fn check_references(dag: &MaterialDag) {
        let mut counts = vec![0; dag.nodes.len()];
        let mut count = |entry| {
            if let Entry::Node(i) = entry {
                counts[i] += 1;
            }
        };
        for root in dag.regions.values() {
            count(*root);
        }
        for node in dag.nodes.iter().flatten() {
            for child in node.key.children {
                count(child);
            }
        }
        for (i, node) in dag.nodes.iter().enumerate() {
            if let Some(node) = node {
                assert_eq!(node.references, counts[i]);
                assert!(counts[i] > 0);
                assert_eq!(dag.interned.get(&node.key), Some(&i));
            } else {
                assert_eq!(counts[i], 0);
            }
        }
        let mut free = dag.free.clone();
        free.sort_unstable();
        free.dedup();
        assert_eq!(free.len(), dag.free.len());
        assert_eq!(dag.stats().live_nodes + free.len(), dag.nodes.len());
    }

    fn packed_get(snapshot: &DagSnapshot, id: u32, p: IVec3) -> Option<MaterialId> {
        let mut word = snapshot.regions.iter().find(|(r, _)| *r == id)?.1;
        for h in (0u32..5).rev() {
            if word & DAG_UNIFORM != 0 {
                return Some(word as u8);
            }
            let q = (p >> h) & IVec3::ONE;
            word = snapshot.nodes[word as usize][(q.x + q.y * 2 + q.z * 4) as usize];
        }
        assert_ne!(word & DAG_UNIFORM, 0);
        Some(word as u8)
    }

    #[test]
    fn packed_deltas_match_snapshots_through_recycling_and_keep_old_copies_alive() {
        let mut dag = MaterialDag::new();
        let mut region = Chunk::Uniform(0);
        region.set(7, 8, 31, 255);
        dag.update_region(9, &region, u64::MAX).unwrap();
        let old = dag.snapshot();
        let mut mirror = Vec::new();
        for i in 0..100 {
            region.set(7, 8, 31, (i % 4) as u8);
            dag.update_region(9, &region, 1 << brick_index(7, 8, 31))
                .unwrap();
            // Several edits, frees and reuses before publication must expose final contents.
            if i % 3 != 0 {
                continue;
            }
            let delta = dag.take_delta();
            mirror.resize(delta.allocated_slots, [DAG_UNIFORM; 8]);
            for (slot, words) in delta.nodes {
                mirror[slot] = words;
            }
            let current = dag.snapshot();
            assert_eq!(current.revision, delta.revision);
            assert_eq!(mirror, current.nodes);
            assert_eq!(
                packed_get(&current, 9, IVec3::new(7, 8, 31)),
                Some((i % 4) as u8)
            );
        }
        assert_eq!(packed_get(&old, 9, IVec3::new(7, 8, 31)), Some(255));
        dag.take_delta();
        let revision = dag.snapshot().revision;
        assert!(!dag.update_region(9, &region, u64::MAX).unwrap().changed);
        assert_eq!(dag.snapshot().revision, revision);
        assert!(dag.take_delta().nodes.is_empty());
        assert!(dag.copy_region(9, 2));
        assert!(
            dag.take_delta().nodes.is_empty(),
            "alias roots need no node uploads"
        );
        assert!(dag.snapshot().revision > revision);
    }

    #[test]
    fn homogeneous_regions_need_no_nodes_regardless_of_material() {
        let mut dag = MaterialDag::new();
        for material in 0..=u8::MAX {
            dag.update_region(material as u32, &Chunk::Uniform(material), u64::MAX)
                .unwrap();
            assert_eq!(dag.get(material as u32, IVec3::splat(31)), Some(material));
        }
        assert_eq!(dag.stats().regions, 256);
        assert_eq!(dag.stats().allocated_slots, 0);
        assert_eq!(dag.get(300, IVec3::ZERO), None);
        assert_eq!(dag.get(0, IVec3::new(32, 0, 0)), None);
        assert_eq!(dag.get(0, IVec3::new(-1, 0, 0)), None);
        check_references(&dag);
    }

    #[test]
    fn deduplication_and_edits_keep_independent_regions_and_materials() {
        let mut dag = MaterialDag::new();
        let mut region = Chunk::Uniform(1);
        region.set(3, 20, 31, 255);
        dag.update_region(0, &region, 0).unwrap(); // New regions require a complete build.
        let nodes = dag.stats().live_nodes;
        dag.update_region(1, &region, u64::MAX).unwrap();
        assert_eq!(dag.regions[&0], dag.regions[&1]);
        assert_eq!(dag.stats().live_nodes, nodes);
        assert!(dag.copy_region(0, 2));
        assert!(dag.copy_region(0, 0));
        assert!(!dag.copy_region(99, 0));
        let original = region.clone();
        region.set(3, 20, 31, 2);
        let update = dag
            .update_region(1, &region, 1 << brick_index(3, 20, 31))
            .unwrap();
        assert_eq!(update.rebuilt_chunks, 1);
        assert!(update.changed);
        assert_ne!(dag.regions[&0], dag.regions[&1]);
        compare(&dag, 0, &original);
        compare(&dag, 1, &region);
        compare(&dag, 2, &original);
        check_references(&dag);
        for id in 0..3 {
            assert!(dag.remove_region(id));
        }
        assert!(!dag.remove_region(0));
        assert_eq!(dag.stats().live_nodes, 0);
        check_references(&dag);
    }

    #[test]
    fn partial_updates_touch_only_the_selected_chunks() {
        let mut dag = MaterialDag::new();
        let mut source = Chunk::Uniform(1);
        dag.update_region(0, &source, u64::MAX).unwrap();
        source.set(0, 0, 0, 2);
        source.set(31, 31, 31, 3);
        let mut expected = Chunk::Uniform(1);
        expected.set(0, 0, 0, 2);
        dag.update_region(0, &source, 1).unwrap();
        compare(&dag, 0, &expected);
        let before = dag.stats();
        assert!(!dag.update_region(0, &source, 0).unwrap().changed);
        assert_eq!(before, dag.stats());
        dag.update_region(0, &source, 1 << 63).unwrap();
        compare(&dag, 0, &source);
        assert!(!dag.update_region(0, &source, u64::MAX).unwrap().changed);
        check_references(&dag);
    }

    #[test]
    fn dense_material_patterns_share_content_but_never_confuse_node_heights() {
        let mut dag = MaterialDag::new();
        let mut fine = Chunk::Uniform(3);
        let mut coarse = Chunk::Uniform(3);
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    fine.set(x, y, z, if (x + y + z) & 1 == 0 { 3 } else { 7 });
                    coarse.set(
                        x,
                        y,
                        z,
                        if ((x >> 4) + (y >> 4) + (z >> 4)) & 1 == 0 {
                            3
                        } else {
                            7
                        },
                    );
                }
            }
        }
        dag.update_region(0, &fine, u64::MAX).unwrap();
        assert_eq!(dag.stats().live_nodes, 5, "one repeated pattern per level");
        dag.update_region(1, &coarse, u64::MAX).unwrap();
        assert_eq!(
            dag.stats().live_nodes,
            6,
            "equal material children at different heights are distinct"
        );
        compare(&dag, 0, &fine);
        compare(&dag, 1, &coarse);
        check_references(&dag);
        dag.remove_region(0);
        dag.remove_region(1);
        assert_eq!(dag.stats().live_nodes, 0);
        check_references(&dag);
    }

    #[test]
    fn unavailable_exact_data_does_not_replace_a_resident_region_with_air() {
        let mut dag = MaterialDag::new();
        dag.update_region(0, &Chunk::Uniform(7), u64::MAX).unwrap();
        for source in [Chunk::Procedural, Chunk::Coarse(Box::new([0; 64]))] {
            assert!(dag.update_region(0, &source, u64::MAX).is_err());
            assert!(dag.update_region(1, &source, u64::MAX).is_err());
            assert_eq!(dag.get(0, IVec3::ZERO), Some(7));
            assert_eq!(dag.get(1, IVec3::ZERO), None);
        }
        check_references(&dag);
    }

    #[test]
    fn randomized_incremental_updates_match_brickmap_and_reclaim_nodes() {
        let mut dag = MaterialDag::new();
        let mut regions: Vec<_> = (0..4).map(|_| Chunk::Uniform(0)).collect();
        for (i, region) in regions.iter().enumerate() {
            dag.update_region(i as u32, region, u64::MAX).unwrap();
        }
        let mut seed = 12345u64;
        for _ in 0..300 {
            let mut random = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 32) as u32
            };
            let id = random() % 4;
            let p = IVec3::new(
                (random() % 32) as i32,
                (random() % 32) as i32,
                (random() % 32) as i32,
            );
            let material = random() as u8;
            regions[id as usize].set(p.x, p.y, p.z, material);
            dag.update_region(id, &regions[id as usize], 1 << brick_index(p.x, p.y, p.z))
                .unwrap();
            assert_eq!(dag.get(id, p), Some(material));
            check_references(&dag);
        }
        for (id, region) in regions.iter().enumerate() {
            compare(&dag, id as u32, region);
        }
        for id in 0..4 {
            dag.remove_region(id);
        }
        assert_eq!(dag.stats().live_nodes, 0);
        check_references(&dag);
    }

    #[test]
    fn repeated_edits_reuse_slots_instead_of_retaining_dead_paths() {
        let mut dag = MaterialDag::new();
        let mut region = Chunk::Uniform(0);
        for i in 0..200 {
            region.set(4, 9, 30, (i % 3) as u8);
            dag.update_region(0, &region, 1 << brick_index(4, 9, 30))
                .unwrap();
            assert_eq!(dag.get(0, IVec3::new(4, 9, 30)), Some((i % 3) as u8));
            assert!(
                dag.stats().allocated_slots <= 10,
                "only two five-level paths can coexist"
            );
            check_references(&dag);
        }
        dag.update_region(0, &Chunk::Uniform(0), u64::MAX).unwrap();
        assert_eq!(dag.stats().live_nodes, 0);
        compare(&dag, 0, &Chunk::Uniform(0));
    }
}
