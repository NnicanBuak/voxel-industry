//! Hardware ray tracing mirror of the voxel world.
//!
//! Rendering uses conservative region AABBs and the shared material/LOD intersection contract.
//! The independent diagnostic probe uses tight 8³ chunk AABBs with 512-bit occupancy masks.
//! A single TLAS indexes the BLAS blocks. A 32³ region is `vi_world::Chunk`,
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

pub(crate) use frame::{DdaFrame, DdaPipelines, RtPipelines};

pub(crate) use gi::GiPipelines;
