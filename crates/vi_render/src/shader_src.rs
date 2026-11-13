//! WGSL sources shared by every pipeline.

/// `common.wgsl` plus the modules it depends on and that depend on it (WGSL module scope is
/// order-independent). Every pipeline that included `common.wgsl` includes this instead.
pub(crate) const COMMON: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/voxel_normal_cache.wgsl"),
    "\n",
    include_str!("shaders/voxel_normals.wgsl"),
    "\n",
    include_str!("shaders/material_detail.wgsl"),
);

/// WGSL module source with unreachable top-level declarations removed (see `shader_shake`).
pub(crate) fn wgsl(source: &str) -> wgpu::ShaderSource<'static> {
    wgpu::ShaderSource::Wgsl(crate::shader_shake::shake(source).into())
}
