//! GPU voxel raymarcher.

mod gpu;
mod stream_plan;
pub mod cave_ambient;
mod cave_stream_fog;
mod box_models;
pub mod debris_gpu;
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
mod dynamic_light;
pub use dynamic_light::DynamicLight;
pub use vortex::{VacuumVortex, VortexSettings};
pub use box_models::{unit_box_glb, BoxModels};
pub use model::{BIND_POSE, AnimationClip, ClipBlend, LowerClip, ModelAsset, ModelInstance, ModelLayer, ModelPbrSettings, PoseMirror, PoseTweak};
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod sun_occlusion_tests;
mod far_shading;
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
mod lod_l1;
mod svo;
mod voxel_buffers;
mod voxel_normals;
pub mod vt;
pub use vt::{SvtDebugView, SvtSettings, SvtStats, VirtualTextureSet};

pub use gpu::{read_texture_rgba8, Gpu, GraphicsBackend};
pub use rt::{RenderMode, RtStatus};
pub use voxel_normals::{NormalCacheStats, NormalSettings, VoxelNormalCache};
pub use debris_gpu::DebrisBody;
pub use renderer::{Camera, RangeOverrides, RangeReport, ShadowMode, ObjectInstance, PassTimes, GpuTimings, RenderFrameStats, LightingQuality, UploadPrepTimes, PreviewBox, PreviewKind, SceneParams, VoxelRenderer, PROGRESSIVE_SAMPLES, MIN_RENDER_SCALE, SUN_ANGULAR_RADIUS, DEFAULT_CAVE_AMBIENT, CAVE_AMBIENT_UNIT};
pub use startup_preview::StartupPreview;
pub use sample_budget::SamplesStats;
pub use shader_cache::ShaderCache;
pub use voxel_buffers::UploadStats;
pub use wgpu;

static PIPELINE_JOBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn spawn_pipeline(name: &str, job: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    use std::sync::atomic::Ordering;
    struct Running;
    impl Drop for Running {
        fn drop(&mut self) { PIPELINE_JOBS.fetch_sub(1, Ordering::AcqRel); }
    }
    PIPELINE_JOBS.fetch_add(1, Ordering::AcqRel);
    let result = std::thread::Builder::new().name(name.into()).spawn(move || {
        let _running = Running;
        job();
    });
    if result.is_err() {
        PIPELINE_JOBS.fetch_sub(1, Ordering::AcqRel);
    }
    result.map(|_| ())
}

/// Blocks until background pipeline compilation threads finish, or `timeout` passes.
/// The RT self-test builds ray-query pipelines and acceleration structures; running it while
/// other threads compile pipelines or serialize the shared pipeline cache crashed the Intel
/// Vulkan driver (igvk64.dll, 0xc0000005) at startup, so it waits for a quiet moment.
pub(crate) fn wait_for_pipeline_jobs(timeout: std::time::Duration) {
    let started = std::time::Instant::now();
    while PIPELINE_JOBS.load(std::sync::atomic::Ordering::Acquire) > 0 && started.elapsed() < timeout {
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

/// Whether driver pipeline compilation is serialized across threads; see [`PipelineGate`].
static SERIALIZE_PIPELINES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PIPELINE_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Chooses serialized pipeline creation for the adapter. Intel's Vulkan driver (igvk64.dll) crashed
/// with an access violation at one fixed offset when several threads created pipelines at once
/// (menu/optional/shadow/RT pipeline threads plus the main thread, all inside igc-default64.dll),
/// so on Intel only one `create_*_pipeline` runs at a time. `VI_SERIAL_PIPELINES=0|1` overrides.
pub(crate) fn configure_pipeline_gate(vendor: u32) {
    let forced = std::env::var("VI_SERIAL_PIPELINES").ok().map(|v| v != "0");
    let on = forced.unwrap_or(vendor == 0x8086);
    SERIALIZE_PIPELINES.store(on, std::sync::atomic::Ordering::Release);
    log::info!("pipeline creation serialized across threads: {on}");
}

/// `create_render_pipeline` / `create_compute_pipeline` that take the process-wide gate when it is on.
pub(crate) trait PipelineGate {
    fn create_render_pipeline_gated(&self, desc: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline;
    fn create_compute_pipeline_gated(&self, desc: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline;
}

fn pipeline_gate() -> Option<std::sync::MutexGuard<'static, ()>> {
    SERIALIZE_PIPELINES.load(std::sync::atomic::Ordering::Acquire)
        .then(|| PIPELINE_GATE.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
}

impl PipelineGate for wgpu::Device {
    fn create_render_pipeline_gated(&self, desc: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        let _gate = pipeline_gate();
        self.create_render_pipeline(desc)
    }
    fn create_compute_pipeline_gated(&self, desc: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline {
        let _gate = pipeline_gate();
        self.create_compute_pipeline(desc)
    }
}

pub use rt::RtBuildStats;

#[cfg(test)]
mod pipeline_jobs_tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn waiting_returns_after_jobs_finish_and_respects_the_timeout() {
        let done = Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        super::spawn_pipeline("test-pipeline-job", move || {
            std::thread::sleep(Duration::from_millis(150));
            flag.store(true, Ordering::Release);
        }).unwrap();
        super::wait_for_pipeline_jobs(Duration::from_secs(10));
        assert!(done.load(Ordering::Acquire));

        let release = Arc::new(AtomicBool::new(false));
        let gate = release.clone();
        super::spawn_pipeline("test-pipeline-blocked", move || {
            while !gate.load(Ordering::Acquire) { std::thread::sleep(Duration::from_millis(5)); }
        }).unwrap();
        let started = std::time::Instant::now();
        super::wait_for_pipeline_jobs(Duration::from_millis(100));
        assert!(started.elapsed() < Duration::from_secs(5));
        release.store(true, Ordering::Release);
        super::wait_for_pipeline_jobs(Duration::from_secs(10));
    }
}
