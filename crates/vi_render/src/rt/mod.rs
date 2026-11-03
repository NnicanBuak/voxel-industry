//! Hardware ray tracing mirror of the voxel world.
//!
//! One AABB per non-empty 8³ chunk with a 512-bit occupancy mask, one BLAS per 32³ region and
//! a single TLAS over the regions. Code names differ from the UI: a 32³ region is `vi_world::Chunk`,
//! an 8³ chunk is `vi_world::Brick`.

pub mod accel;
pub mod caps;
pub mod frame;
pub mod gi;
pub mod occupancy;
pub mod probe;
pub mod runtime;
#[cfg(test)]
mod frame_tests;
#[cfg(test)]
mod tests;

pub use accel::{RtBuildStats, RtScene, RtStats};
pub use frame::RtFrame;
pub use gi::RtGi;
pub use runtime::{RenderMode, RtRuntime, RtSlot, RtStatus};
pub use occupancy::{region_prims, region_prims_with, Prim};
