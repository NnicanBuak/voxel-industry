//! Immutable, compact disk DAG. Indices are local to this file, independent of runtime slots.
use std::collections::HashMap;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use vi_core::MaterialId;

const LEAF: u32 = 0x8000_0000;
const HEIGHT: u8 = 5;
const VOLUME: usize = 32 * 32 * 32;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Svdag {
    nodes: Vec<[u32; 8]>,
    roots: Vec<(u32, u32)>,
}

impl Svdag {
    /// Portable little-endian layout: root count, node count, (region,root) pairs,
    /// then eight-u32 nodes. Independent of serde and Rust structure layouts.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.roots.len() * 8 + self.nodes.len() * 32);
        out.extend_from_slice(&(self.roots.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for &(id, root) in &self.roots {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&root.to_le_bytes());
        }
        for node in &self.nodes {
            for word in node {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8], region_count: usize) -> Result<Self> {
        ensure!(bytes.len() >= 8, "truncated SVDAG header");
        let roots = u32::from_le_bytes(bytes[..4].try_into()?) as usize;
        let nodes = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
        ensure!(
            roots <= region_count && nodes <= roots.saturating_mul(4681),
            "oversized SVDAG"
        );
        let root_bytes = roots
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("SVDAG length overflow"))?;
        let expected = nodes
            .checked_mul(32)
            .and_then(|n| n.checked_add(root_bytes))
            .and_then(|n| n.checked_add(8));
        ensure!(expected == Some(bytes.len()), "SVDAG length mismatch");
        let word = |v: &[u8]| u32::from_le_bytes(v.try_into().unwrap());
        let roots = bytes[8..8 + root_bytes]
            .chunks_exact(8)
            .map(|v| (word(&v[..4]), word(&v[4..])))
            .collect();
        let nodes = bytes[8 + root_bytes..]
            .chunks_exact(32)
            .map(|v| std::array::from_fn(|i| word(&v[i * 4..i * 4 + 4])))
            .collect();
        let dag = Self { nodes, roots };
        dag.validate(region_count)?;
        Ok(dag)
    }

    /// Canonicalize materials and level, with complete equality checks after hashing.
    pub fn encode(regions: &[(u32, Vec<MaterialId>)]) -> Result<Self> {
        fn build(
            raw: &[u8],
            p: [usize; 3],
            height: u8,
            nodes: &mut Vec<[u32; 8]>,
            intern: &mut HashMap<(u8, [u32; 8]), u32>,
        ) -> u32 {
            if height == 0 {
                return LEAF | raw[p[0] + p[1] * 32 + p[2] * 1024] as u32;
            }
            let half = 1 << (height - 1);
            let children = std::array::from_fn(|i| {
                build(
                    raw,
                    [
                        p[0] + (i & 1) * half,
                        p[1] + ((i >> 1) & 1) * half,
                        p[2] + ((i >> 2) & 1) * half,
                    ],
                    height - 1,
                    nodes,
                    intern,
                )
            });
            if children[0] & LEAF != 0 && children.iter().all(|c| *c == children[0]) {
                return children[0];
            }
            *intern.entry((height, children)).or_insert_with(|| {
                let index = nodes.len() as u32;
                nodes.push(children);
                index
            })
        }
        let mut nodes = Vec::new();
        let mut roots = Vec::with_capacity(regions.len());
        let mut intern = HashMap::new();
        let mut sorted: Vec<_> = regions.iter().collect();
        sorted.sort_unstable_by_key(|(id, _)| *id);
        for (id, raw) in sorted {
            ensure!(raw.len() == VOLUME, "region {id} has {} cells", raw.len());
            ensure!(
                roots.last().is_none_or(|&(previous, _)| previous != *id),
                "duplicate region {id}"
            );
            roots.push((*id, build(raw, [0; 3], HEIGHT, &mut nodes, &mut intern)));
        }
        Ok(Self { nodes, roots })
    }

    /// Reject cycles, dangling references, mismatched levels and malformed material leaves.
    /// Each unique node is inspected once even when many spatial regions share it.
    pub fn validate(&self, region_count: usize) -> Result<()> {
        fn visit(dag: &Svdag, entry: u32, height: u8, seen: &mut [Option<u8>]) -> Result<()> {
            if entry & LEAF != 0 {
                ensure!(entry & !LEAF <= 255, "invalid material leaf");
                return Ok(());
            }
            ensure!(height > 0, "branch below voxel level");
            let index = entry as usize;
            let children = dag
                .nodes
                .get(index)
                .ok_or_else(|| anyhow::anyhow!("invalid node {entry}"))?;
            if let Some(previous) = seen[index] {
                ensure!(previous == height, "node used at different levels");
                return Ok(());
            }
            seen[index] = Some(height);
            for &child in children {
                ensure!(
                    child & LEAF != 0 || child < entry,
                    "non-topological reference"
                );
                visit(dag, child, height - 1, seen)?;
            }
            Ok(())
        }
        ensure!(self.roots.len() <= region_count, "too many regions");
        ensure!(
            self.nodes.len() <= self.roots.len().saturating_mul(4681),
            "too many nodes"
        );
        let mut seen = vec![None; self.nodes.len()];
        let mut previous = None;
        for &(id, root) in &self.roots {
            ensure!((id as usize) < region_count, "region {id} outside world");
            ensure!(
                previous.is_none_or(|p| p < id),
                "unordered or duplicate regions"
            );
            previous = Some(id);
            visit(self, root, HEIGHT, &mut seen)?;
        }
        ensure!(seen.iter().all(Option::is_some), "unreachable nodes");
        Ok(())
    }

    pub fn roots(&self) -> &[(u32, u32)] {
        &self.roots
    }
    pub fn heap_bytes(&self) -> usize {
        self.nodes.capacity() * 32 + self.roots.capacity() * 8
    }

    fn histogram(&self, entry: u32, height: u8, counts: &mut [u16; 256]) {
        if entry & LEAF != 0 {
            counts[(entry & 255) as usize] += 1u16 << (3 * height);
        } else {
            for child in self.nodes[entry as usize] {
                self.histogram(child, height - 1, counts);
            }
        }
    }

    /// Derive only the 8³ chunk summaries; no dense region or simulation activity is created.
    pub fn coarse(&self, root: u32) -> [MaterialId; 64] {
        std::array::from_fn(|i| {
            let p = [(i % 4 * 8) as u8, (i / 4 % 4 * 8) as u8, (i / 16 * 8) as u8];
            let mut entry = root;
            for bit in [4, 3] {
                if entry & LEAF != 0 {
                    break;
                }
                let child =
                    ((p[0] >> bit) & 1) | (((p[1] >> bit) & 1) << 1) | (((p[2] >> bit) & 1) << 2);
                entry = self.nodes[entry as usize][child as usize];
            }
            let mut counts = [0; 256];
            self.histogram(entry, 3, &mut counts);
            if (512 - counts[0]) * 2 < 512 {
                return 0;
            }
            counts[0] = 0;
            (0..256).max_by_key(|&m| counts[m]).unwrap() as u8
        })
    }

    pub fn has_material(&self, entry: u32, predicate: &impl Fn(MaterialId) -> bool) -> bool {
        if entry & LEAF != 0 {
            predicate((entry & 255) as u8)
        } else {
            self.nodes[entry as usize]
                .iter()
                .any(|&child| self.has_material(child, predicate))
        }
    }

    pub fn material(&self, mut entry: u32, p: [u8; 3]) -> Option<MaterialId> {
        if p.iter().any(|&v| v >= 32) {
            return None;
        }
        for bit in (0..HEIGHT).rev() {
            if entry & LEAF != 0 {
                return u8::try_from(entry & !LEAF).ok();
            }
            let i = ((p[0] >> bit) & 1) | (((p[1] >> bit) & 1) << 1) | (((p[2] >> bit) & 1) << 2);
            entry = *self.nodes.get(entry as usize)?.get(i as usize)?;
        }
        if entry & LEAF == 0 {
            None
        } else {
            u8::try_from(entry & !LEAF).ok()
        }
    }

    pub fn region_raw(&self, root: u32) -> Vec<MaterialId> {
        (0..VOLUME)
            .map(|i| {
                self.material(
                    root,
                    [(i % 32) as u8, (i / 32 % 32) as u8, (i / 1024) as u8],
                )
                .expect("validated SVDAG")
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_material_regions_round_trip_and_independent_edits_diverge() {
        let mut raw: Vec<_> = (0..VOLUME)
            .map(|i| ((i % 32 / 4 + i / 1024 / 4) % 3) as u8)
            .collect();
        let mut edits = vec![(9, raw.clone()), (2, raw.clone()), (5, vec![255; VOLUME])];
        let before = Svdag::encode(&edits).unwrap();
        before.validate(10).unwrap();
        assert_eq!(before.roots[0].1, before.roots[2].1);
        assert!(before.heap_bytes() < VOLUME);
        for &(id, root) in before.roots() {
            assert_eq!(
                before.region_raw(root),
                edits.iter().find(|(i, _)| *i == id).unwrap().1
            );
        }
        raw[VOLUME - 1] = 7;
        edits[0].1 = raw.clone();
        let after = Svdag::encode(&edits).unwrap();
        after.validate(10).unwrap();
        assert_ne!(after.roots[0].1, after.roots[2].1);
        assert_ne!(after.region_raw(after.roots[0].1), raw);
        assert_eq!(
            before.material(before.roots[2].1, [31; 3]),
            Some(edits[1].1[VOLUME - 1])
        );
    }

    #[test]
    fn malformed_graphs_and_regions_are_rejected() {
        assert!(Svdag::encode(&[(0, vec![0; 3])]).is_err());
        assert!(Svdag::encode(&[(0, vec![0; VOLUME]), (0, vec![1; VOLUME])]).is_err());
        for dag in [
            Svdag {
                nodes: vec![],
                roots: vec![(0, 0)],
            },
            Svdag {
                nodes: vec![[0; 8]],
                roots: vec![(0, 0)],
            },
            Svdag {
                nodes: vec![],
                roots: vec![(0, LEAF | 256)],
            },
            Svdag {
                nodes: vec![],
                roots: vec![(2, LEAF)],
            },
            Svdag {
                nodes: vec![],
                roots: vec![(0, LEAF), (0, LEAF)],
            },
            Svdag {
                nodes: vec![[LEAF; 8]],
                roots: vec![],
            },
        ] {
            assert!(dag.validate(2).is_err(), "{dag:?}");
        }
    }

    #[test]
    fn incompressible_materials_and_coarse_summaries_match_dense_counts() {
        let mut seed = 17u64;
        let raw: Vec<_> = (0..VOLUME)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 56) as u8
            })
            .collect();
        let dag = Svdag::encode(&[(0, raw.clone())]).unwrap();
        dag.validate(1).unwrap();
        let root = dag.roots()[0].1;
        let packed = dag.to_bytes();
        let portable = Svdag::from_bytes(&packed, 1).unwrap();
        assert_eq!(portable.region_raw(portable.roots()[0].1), raw);
        assert!(Svdag::from_bytes(&packed[..packed.len() - 1], 1).is_err());
        assert_eq!(dag.region_raw(root), raw);
        for (i, actual) in dag.coarse(root).into_iter().enumerate() {
            let p = [i % 4 * 8, i / 4 % 4 * 8, i / 16 * 8];
            let mut counts = [0u16; 256];
            for z in 0..8 {
                for y in 0..8 {
                    for x in 0..8 {
                        counts[raw[p[0] + x + (p[1] + y) * 32 + (p[2] + z) * 1024] as usize] += 1;
                    }
                }
            }
            let expected = if counts[0] > 256 {
                0
            } else {
                counts[0] = 0;
                (0..256).max_by_key(|&m| counts[m]).unwrap() as u8
            };
            assert_eq!(actual, expected, "chunk {i}");
        }
    }

    #[test]
    fn loaded_roots_stay_cold_and_edits_do_not_mutate_shared_regions() {
        use crate::{Chunk, VoxelWorld};
        use glam::IVec3;
        let mut world = crate::test_util::small_world(64);
        let a = (world.center() + glam::Vec3::Y * (world.radius() + 16.0))
            .floor()
            .as_ivec3()
            & IVec3::splat(-32);
        let b = a + IVec3::X * 32;
        let ids = [a, b].map(|p| world.chunk_index(VoxelWorld::chunk_of(p)).unwrap() as u32);
        let sand = world.materials().require("regolith").unwrap();
        let mut raw = vec![0; VOLUME];
        raw[1 + 2 * 32 + 3 * 1024] = sand;
        raw[VOLUME - 1] = sand;
        let dag = std::sync::Arc::new(Svdag::encode(&ids.map(|id| (id, raw.clone()))).unwrap());
        world.drain_wake_bricks();
        world.import_svdag(dag.clone()).unwrap();
        assert!(
            world.drain_wake_bricks().is_empty(),
            "loading must not wake loose material"
        );
        for id in ids {
            assert!(matches!(world.chunk(id as usize), Chunk::Coarse(_)));
        }
        let local = IVec3::new(1, 2, 3);
        assert_eq!(world.get(a + local), sand);
        assert!(
            matches!(world.chunk(ids[0] as usize), Chunk::Coarse(_)),
            "read must stay cold"
        );
        world.set(a + local, 0);
        assert_eq!(world.get(b + local), sand);
        assert!(matches!(world.chunk(ids[1] as usize), Chunk::Coarse(_)));
        assert_eq!(dag.material(dag.roots()[0].1, [1, 2, 3]), Some(sand));
        assert_eq!(
            world
                .export_edits()
                .into_iter()
                .find(|(id, _)| *id == ids[1])
                .unwrap()
                .1,
            raw
        );
        let mut chunk = [99; 512];
        assert!(world.copy_archived_brick(b, &mut chunk));
        assert_eq!(chunk[1 + 2 * 8 + 3 * 64], sand);
    }
}
