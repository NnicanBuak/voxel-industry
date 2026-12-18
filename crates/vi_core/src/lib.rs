//! Shared foundation: materials, world configuration, deterministic noise and asset lookup.

pub mod assets;
pub mod config;
pub mod determinism;
pub mod lockstep;
pub mod prediction;
#[cfg(test)]
mod determinism_lint;
pub mod material;
pub mod noise;
pub mod pressure;
pub mod shape;
pub mod units;
pub mod version;

pub use glam;
pub use material::{Material, MaterialId, MaterialRegistry, MaterialState, SurfaceLook, AIR};
pub use pressure::{FootPressure, Impact};
pub use shape::{CollisionShape, OrientedBox, OrientedCapsule, OrientedCylinder};
