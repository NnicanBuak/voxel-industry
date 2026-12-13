# Per-voxel normals: historical optimization

Historical reference. The [original dated document](https://github.com/NnicanBuak/voxel-industry/blob/dd4f5652b404d099f9ef311f57ceec52e4729d32/docs/VOXEL_NORMALS_PLAN.md) is preserved in Git history. It is not a task queue or evidence of current implementation. Consult it only for details relevant to the assigned goal.

The prior plan records VoxelNormalCache/NormalSettings and shader refactoring. See [normal cache source](../crates/vi_render/src/voxel_normals.rs) and [cache documentation](../crates/vi_render/docs/VOXEL_NORMAL_CACHE.md). Its reported image matches and GPU tests are historical; motion, caves, destruction and building were not verified in that report.
