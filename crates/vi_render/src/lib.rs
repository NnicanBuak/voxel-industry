//! GPU voxel raymarcher.

mod gpu;
mod stream_plan;
mod box_models;
mod model;
mod model_gpu;
pub mod impostor;
#[cfg(feature = "impostor-bake")]
pub mod impostor_bake;
mod impostor_gpu;
pub use impostor::{ImpostorAsset, ImpostorView, ImpostorQuality, ImpostorGeometry, ImpostorLodSettings, ImpostorLodPolicy, ModelLodPolicy};
mod scene_shadows;
#[cfg(test)]
mod scene_shadow_tests;
mod vortex;
pub use vortex::{VacuumVortex, VortexSettings};
pub use box_models::{unit_box_glb, BoxModels};
pub use model::{BIND_POSE, AnimationClip, ClipBlend, LowerClip, ModelAsset, ModelInstance, ModelLayer, ModelPbrSettings, PoseMirror, PoseTweak};
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod sun_occlusion_tests;
mod clipmaps;
mod cached;
pub use cached::CacheStats;
mod hvic;
mod taa;
pub use hvic::HvicStats;
mod renderer;
pub mod rt;
mod sample_budget;
mod sample_lighting;
mod shader_cache;
mod shader_src;
mod startup_preview;
mod svo;
mod voxel_buffers;
mod voxel_normals;
pub mod vt;
pub use vt::{SvtDebugView, SvtSettings, SvtStats, VirtualTextureSet};

pub use gpu::{read_texture_rgba8, Gpu, GraphicsBackend};
pub use rt::{RenderMode, RtStatus};
pub use voxel_normals::{NormalCacheStats, NormalSettings, VoxelNormalCache};
pub use renderer::{Camera, ShadowMode, ObjectInstance, PassTimes, GpuTimings, RenderFrameStats, LightingQuality, UploadPrepTimes, PreviewBox, PreviewKind, SceneParams, VoxelRenderer, PROGRESSIVE_SAMPLES, MIN_RENDER_SCALE, SUN_ANGULAR_RADIUS, DEFAULT_CAVE_AMBIENT, LEGACY_CAVE_AMBIENT};
pub use startup_preview::StartupPreview;
pub use sample_budget::SamplesStats;
pub use shader_cache::ShaderCache;
pub use voxel_buffers::UploadStats;
pub use wgpu;

fn spawn_pipeline(name: &str, job: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    std::thread::Builder::new().name(name.into()).spawn(job).map(|_| ())
}

pub use rt::RtBuildStats;
