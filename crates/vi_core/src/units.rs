//! Engine-wide units. World files choose their extent, never the size of a grid cell.

/// One world voxel in metres. This scale is shared by every loaded world.
pub const WORLD_VOXEL_SIZE_M: f32 = 0.1;
pub const VOXELS_PER_METRE: f32 = 1.0 / WORLD_VOXEL_SIZE_M;
/// Root-node scale authored in the rail, support, depot and cart asset exports.
pub const RAIL_SCALE: f32 = 2.899_395_2;
/// Size of player-built buildings relative to their original (1.0) design. The starting
/// launch site (pad, rocket, capsule) keeps the original size.
pub const BUILDING_SCALE: f32 = 1.0;
/// Buildings have their own local grid, independent of the world's voxel grid. Foundations
/// (and the starting pad) draw it, and they keep their size, so it does not follow `BUILDING_SCALE`.
pub const BUILDING_BLOCK_SIZE_M: f32 = 1.0;
pub const BUILDING_BLOCK_VOXELS: f32 = BUILDING_BLOCK_SIZE_M * VOXELS_PER_METRE;
