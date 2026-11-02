//! Hardware ray tracing mirror of the voxel world.
//!
//! One AABB per non-empty 8³ chunk with a 512-bit occupancy mask, one BLAS per 32³ region and
//! a single TLAS over the regions. Code names differ from the UI: a 32³ region is `vi_world::Chunk`,
//! an 8³ chunk is `vi_world::Brick`.

pub mod accel;
pub mod occupancy;
#[cfg(test)]
mod tests;

pub use accel::{RtBuildStats, RtScene, RtStats};
pub use occupancy::{region_prims, Prim};
