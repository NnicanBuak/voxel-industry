//! Player-built machines and rock breaking.
//!
//! Every building is one 0.5 m block (an elevator is a column of them) in its own grid with a
//! free position and orientation; rows of them are built in one drag. They are drawn as smooth
//! boxes; the planet's voxel grid only receives an invisible hull of the block, so the granular
//! simulation, the player and sunlight still collide with them. Everything they move is real
//! voxels: drills turn rock into rubble and suck it up, belts carry loose voxels resting on
//! them, elevator buckets scoop them up at the foot and throw them out at the top, and hoppers
//! store them for sale.

pub mod machines;
pub mod mining;
pub mod placement;

pub use machines::{
    DrillStatus, LineSpec, MachineBudget, MachineKind, MachineStats, MachineSystem, Obb, PlaceError, Placement, Visual, BELT_SPEED, BLOCK_M,
    GENERATOR_RADIUS_M, GENERATOR_STRENGTH, HOVER_DRILL_EFFICIENCY, MAX_LINE_BLOCKS,
};
pub use mining::{explode, fracture, MineOutcome, Miner};
pub use placement::{basis_rotation, dominant_axis, gravity_rotation, rotate_local, RotateAxis};

#[cfg(test)]
mod tests;

