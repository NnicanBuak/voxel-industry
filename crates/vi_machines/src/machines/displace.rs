//! Terrain pushed out of the way by a new building.
//!
//! A building does not delete the voxels it covers: they are moved to the nearest free air cells
//! around it, so the material stays in the world (and in the mass ledger). Loose matter keeps its
//! material; rock that has a loose fracture product is crushed into it, since it cannot be placed
//! back as solid rock without floating in the air.

use std::collections::{HashSet, VecDeque};

use glam::IVec3;
use vi_core::{MaterialId, AIR};
use vi_world::VoxelWorld;

use super::MachineSystem;

/// Most cells one outward search visits. Bounds the cost when the building is buried in a
/// solid mass with no air within reach; whatever finds no room by then is not placed.
const MAX_SEARCH_CELLS: usize = 600_000;

const FACES: [IVec3; 6] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// What a displaced voxel of `material` becomes once it lies on the surface again.
fn displaced_material(world: &VoxelWorld, material: MaterialId) -> MaterialId {
    let materials = world.materials();
    if materials.is_granular(material) {
        return material;
    }
    let product = materials.get(material).fracture_product;
    if materials.is_granular(product) { product } else { material }
}

impl MachineSystem {
    /// Places each displaced voxel in a free air cell near where it was, found by an outward
    /// breadth-first search from the displaced cells. `footprint` is every cell the building
    /// keeps free (hull and cleared outlets); those, other buildings' cells and non-air cells
    /// are never used. Returns how many voxels found no room.
    pub(super) fn displace_voxels(&self, world: &mut VoxelWorld, footprint: &HashSet<IVec3>, displaced: &[(IVec3, MaterialId)]) -> usize {
        if displaced.is_empty() {
            return 0;
        }
        let mut visited: HashSet<IVec3> = displaced.iter().map(|&(cell, _)| cell).collect();
        let mut queue: VecDeque<IVec3> = displaced.iter().map(|&(cell, _)| cell).collect();
        let mut rest = displaced.iter();
        let mut next = rest.next();
        while let (Some(&(_, material)), Some(cell)) = (next, queue.pop_front()) {
            for offset in FACES {
                let neighbour = cell + offset;
                if !world.in_bounds(neighbour) || !visited.insert(neighbour) {
                    continue;
                }
                queue.push_back(neighbour);
            }
            // Cells popped from the queue are in order of distance: the first free one is the
            // nearest. Sources themselves are never free (they held the displaced matter or lie
            // in the footprint), so the check below only accepts cells outside the building.
            if cell_is_free(self, world, footprint, cell) {
                world.set(cell, displaced_material(world, material));
                next = rest.next();
            }
            if visited.len() > MAX_SEARCH_CELLS {
                break;
            }
        }
        usize::from(next.is_some()) + rest.count()
    }
}

fn cell_is_free(machines: &MachineSystem, world: &VoxelWorld, footprint: &HashSet<IVec3>, cell: IVec3) -> bool {
    !footprint.contains(&cell) && world.get(cell) == AIR && !machines.occupied.contains_key(&cell)
}
