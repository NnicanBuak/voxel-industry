//! Player-built machines and rock breaking.
//!
//! Buildings use a free 0.5 m placement grid; elevators are columns of blocks. Belts
//! reserve a full building block, with a one-world-voxel bed at its bottom and no pedestal.
//! Smooth oriented bases and moving treads fit inside each building block at any angle;
//! invisible voxel hulls provide conservative granular collisions and shadows. Belts carry
//! whole contiguous piles along gravity, including on tilted beds. Everything they move is real material: drills
//! turn rock into rubble, belts carry it, elevator buckets lift it, and the cargo rocket flies it off for sale.

pub mod machines;
pub mod mining;
pub mod placement;
pub mod progression;
pub mod route;

pub use machines::{
    BuildSurface, Clearance, Port, PortKind, AUTOLIFT_MARGIN_M, LEGACY_BLOCK_M, PAD_PLATFORM_M, PLATFORM_EDGE_M, PLATFORM_HEIGHT_M, PLATFORM_M, PLATFORM_MAX_LEG_M, PLATFORM_MAX_RISE_M, platform_edge_m, PlatformAim, MachineInventory, MachineModelPlacement, SiteModelPose, DrillModelPose, DrillStatus, LineSpec, MachineBudget, MachineKind, MachineStats, MachineSystem, MachinesSave, Obb, PlaceError, Placement, QuotaRequirement, RocketPhase, RocketStatus, Visual,
    BELT_HEIGHT_M, BELT_SPEED, BLOCK_M, DECK_HEIGHT_M, DRILL_MODEL_SCALE, ELEVATOR_MIN_BLOCKS, FLIGHT_S, LAUNCH_MODEL_SCALE, PAD_MODEL_OFFSET_M, PAD_RADIUS_M, PLANET_PROJECTOR_LOCAL, ROCKET_HALF_M, ROCKET_HEIGHT_M, MAX_LINE_BLOCKS,
};
pub use mining::{blast_energy_j, explode, explode_energy, fracture, MineOutcome, Miner};
pub use placement::{basis_rotation, dominant_axis, gravity_rotation, rotate_local, snap_right_angles, RotateAxis};
pub use progression::{CampaignProgress, CardInfo, JetLevel, ProgressionConfig, Reward, RewardParcel, BUILDING_ORDER};

#[cfg(test)]
mod tests;

