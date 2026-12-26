//! Player-built machines and rock breaking.
//!
//! Drills turn rock into rubble; storage and compressors handle material inventories,
//! and the cargo rocket ships resources for sale.

pub mod machines;
pub mod mining;
pub mod placement;
pub mod progression;
pub mod research;
pub mod rail;
pub mod rail_geometry;

pub use machines::{
    BucketVisual, EXCAVATOR_BUCKET_COUNT, RigControl, RigPose,
    BuildSurface, BuildingInProgress, build_ticks_for, Clearance, Port, PortKind, AUTOLIFT_MARGIN_M, MAX_AIR_FRACTION, MAX_BURIED_FRACTION, LEGACY_BLOCK_M, PAD_PLATFORM_M, PLATFORM_EDGE_M, PLATFORM_HEIGHT_M, PLATFORM_M, PLATFORM_MAX_LEG_M, PLATFORM_MAX_RISE_M, platform_edge_m, PlatformAim, MachineInventory, MachineModelPlacement, SiteModelPose, DrillModelPose, DrillStatus, LineSpec, MachineBudget, MachineKind, MachineStats, MachineSystem, MachinesSave, Obb, PlaceError, Placement, QuotaRequirement, RocketPhase, RocketStatus, Visual,
    BLOCK_M, DECK_HEIGHT_M, DRILL_BORE_M, DRILL_HEAD_OFFSETS_M, DRILL_MODEL_SCALE, EXCAVATOR_INNER_RADIUS_M, EXCAVATOR_OUTER_RADIUS_M, FLIGHT_S, LAUNCH_MODEL_SCALE, PAD_RADIUS_M, PLANET_PROJECTOR_LOCAL, ROCKET_HALF_M, ROCKET_HEIGHT_M, MAX_LINE_BLOCKS,
};
pub use mining::{blast_energy_j, explode, explode_energy, fracture, pick, BoreSpec, MineOutcome, Miner};
pub use vi_physics::fracture::{ImpactEvent, StrikeOutcome};
pub use placement::{basis_rotation, dominant_axis, gravity_rotation, rotate_local, snap_right_angles, RotateAxis};
pub use progression::{CampaignProgress, CardInfo, JetLevel, ProductionProgress, ProgressionConfig, Reward, RewardParcel, BUILDING_ORDER};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod rail_tests;

