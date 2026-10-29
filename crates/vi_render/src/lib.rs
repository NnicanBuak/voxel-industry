//! GPU voxel raymarcher.

mod gpu;
mod model;
mod model_gpu;
pub use model::{ModelAsset, ModelInstance, ModelPbrSettings, AnimationClip};
#[cfg(test)]
mod model_tests;
mod clipmaps;
mod cached;
pub use cached::CacheStats;
mod near_raster;
mod renderer;
mod sample_budget;
mod sample_lighting;
mod shader_cache;
mod smooth_volume;
mod startup_preview;
mod voxel_buffers;

pub use gpu::{read_texture_rgba8, Gpu, GraphicsBackend};
pub use renderer::{Camera, ShadowMode, ObjectInstance, PassTimes, PreviewBox, PreviewKind, SceneParams, VoxelRenderer, PROGRESSIVE_SAMPLES, MIN_RENDER_SCALE, SUN_ANGULAR_RADIUS};
pub use near_raster::{RasterStats, DEFAULT_RASTER_RADIUS};
pub use startup_preview::StartupPreview;
pub use sample_budget::SamplesStats;
pub use shader_cache::ShaderCache;
pub use voxel_buffers::UploadStats;
pub use wgpu;

// Browser GPU handles stay on the main thread; native compilation keeps its workers.
#[cfg(not(target_arch = "wasm32"))]
fn spawn_pipeline(name: &str, job: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    std::thread::Builder::new().name(name.into()).spawn(job).map(|_| ())
}

#[cfg(target_arch = "wasm32")]
fn spawn_pipeline(_name: &str, job: impl FnOnce() + 'static) -> std::io::Result<()> {
    job();
    Ok(())
}
