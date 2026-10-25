//! Engine-wide units. World files choose their extent, never the size of a grid cell.

/// One world voxel in metres. This scale is shared by every loaded world.
pub const WORLD_VOXEL_SIZE_M: f32 = 0.025;
pub const VOXELS_PER_METRE: f32 = 1.0 / WORLD_VOXEL_SIZE_M;
/// Buildings have their own local grid, independent of the world's voxel grid.
pub const BUILDING_BLOCK_SIZE_M: f32 = 0.5;
pub const BUILDING_BLOCK_VOXELS: f32 = BUILDING_BLOCK_SIZE_M * VOXELS_PER_METRE;
