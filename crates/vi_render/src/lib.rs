//! GPU voxel raymarcher.

mod gpu;
mod stream_plan;
pub mod cave_ambient;
mod cave_stream_fog;
mod box_models;
pub mod debris_gpu;
mod model;
mod model_gpu;
mod model_mip;
mod model_reflection;
mod scene_shadows;
#[cfg(test)]
mod scene_shadow_tests;
#[cfg(test)]
mod shadow_stability_tests;
mod vortex;
mod dynamic_light;
pub use dynamic_light::DynamicLight;
pub use vortex::{VacuumVortex, VortexSettings};
pub use box_models::{unit_box_glb, BoxModels};
pub use model::{BIND_POSE, AnimationClip, BuildFx, ClipBlend, LowerClip, ModelAsset, ModelInstance, ModelLayer, ModelPbrSettings, TerrainCargoAtlas, PoseMirror, PoseTweak};
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod sun_occlusion_tests;
#[cfg(test)]
mod far_shading;
mod clipmaps;
mod cached;
pub use cached::CacheStats;
mod hvic;
mod taa;
mod bloom;
#[cfg(test)]
mod post_tests;
#[cfg(test)]
mod art_tests;
pub use hvic::HvicStats;
mod renderer;
pub mod rt;
mod sample_budget;
mod sample_lighting;
mod shader_cache;
mod shader_shake;
#[cfg(test)]
mod shader_shake_tests;
mod shader_src;
mod startup_preview;
mod lod_l1;
mod svo;
mod voxel_buffers;
mod voxel_normals;
pub mod work_ledger;

pub use gpu::{read_texture_rgba8, read_texture_rgba8_on, Gpu, GraphicsBackend};
pub use rt::{RenderMode, RtStatus};
pub use voxel_normals::{NormalCacheStats, NormalSettings, VoxelNormalCache};
pub use debris_gpu::DebrisBody;
pub use renderer::{Camera, VIEWMODEL_FOV_Y, RangeOverrides, RangeReport, ShadowMode, ObjectInstance, PassTimes, GpuTimings, RenderFrameStats, LightingQuality, UploadPrepTimes, PreviewBox, PreviewKind, SceneParams, VoxelRenderer, PROGRESSIVE_SAMPLES, MIN_RENDER_SCALE, SUN_ANGULAR_RADIUS, DEFAULT_CAVE_AMBIENT, CAVE_AMBIENT_UNIT, DEFAULT_BLOOM_STRENGTH, DEFAULT_VIGNETTE, DEFAULT_SATURATION, DEFAULT_CONTRAST, DEFAULT_FOG_COLOR, DEFAULT_FOG_DENSITY};
pub use startup_preview::StartupPreview;
pub use sample_budget::SamplesStats;
pub use shader_cache::{exit_cancelled_preflight, set_shader_preflight_failures, seed_previous_shader_crash, set_shader_cache_profile, set_shader_recovery_scope, mark_shader_preflight_complete, DriverCacheState, PipelinePreparation, PrecompileDetails, PrecompileProgress, PrecompileSelection, ShaderCache};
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

/// Nonblocking check used before switching the process-local native crash journal.
pub fn pipeline_jobs_pending() -> bool { PIPELINE_JOBS.load(std::sync::atomic::Ordering::Acquire) != 0 }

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

/// Like [`wait_for_pipeline_jobs`], for callers that are themselves a pipeline job.
pub(crate) fn wait_for_other_pipeline_jobs(timeout: std::time::Duration) {
    let started = std::time::Instant::now();
    while PIPELINE_JOBS.load(std::sync::atomic::Ordering::Acquire) > 1 && started.elapsed() < timeout {
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

/// Whether driver pipeline compilation is serialized across threads; see [`PipelineGate`].
static SERIALIZE_PIPELINES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PIPELINE_GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Startup can issue independent requests on every adapter. Recovery and
/// VI_SERIAL_PIPELINES=1 also serialize unrelated background requests.
pub(crate) fn configure_pipeline_gate(_vendor: u32) {
    let serial = std::env::var("VI_SERIAL_PIPELINES").is_ok_and(|v| v != "0");
    SERIALIZE_PIPELINES.store(serial, std::sync::atomic::Ordering::Release);
    log::info!("pipeline creation serialized across threads: {serial}");
}

pub(crate) fn enable_pipeline_recovery_serial() {
    SERIALIZE_PIPELINES.store(true, std::sync::atomic::Ordering::Release);
    log::info!("shader recovery: pipeline creation serialized across threads: true");
}

pub(crate) fn serial_pipelines() -> bool {
    SERIALIZE_PIPELINES.load(std::sync::atomic::Ordering::Acquire)
}

/// `create_render_pipeline` / `create_compute_pipeline` that take the process-wide gate when it is on.
pub(crate) trait PipelineGate {
    fn create_render_pipeline_gated(&self, desc: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline;
    fn create_compute_pipeline_gated(&self, desc: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline;
}

// Cache extraction always requires exclusive access, even during parallel startup.
fn exclusive_pipeline_gate() -> std::sync::RwLockWriteGuard<'static, ()> {
    PIPELINE_GATE.write().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn pipeline_gate() -> Result<std::sync::RwLockReadGuard<'static, ()>, std::sync::RwLockWriteGuard<'static, ()>> {
    if serial_pipelines() {
        Err(exclusive_pipeline_gate())
    } else {
        Ok(PIPELINE_GATE.read().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }
}

/// Set once start-up precompilation has finished; later pipeline creation is a regression.
static PIPELINES_FROZEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CACHE_PIPELINES_COMPLETED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PIPELINES_CREATED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PIPELINES_AFTER_FREEZE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Number of `create_*_pipeline` calls made through the gate since start (or the last test reset).
pub(crate) fn cache_pipelines_completed() -> usize {
    CACHE_PIPELINES_COMPLETED.load(std::sync::atomic::Ordering::Acquire)
}

pub fn pipelines_created() -> usize { PIPELINES_CREATED.load(std::sync::atomic::Ordering::Acquire) }

/// Pipelines created after [`freeze_pipelines`]; the game expects zero.
pub fn pipelines_created_after_freeze() -> usize { PIPELINES_AFTER_FREEZE.load(std::sync::atomic::Ordering::Acquire) }

/// Whether start-up precompilation declared all pipelines built.
pub fn pipelines_frozen() -> bool { PIPELINES_FROZEN.load(std::sync::atomic::Ordering::Acquire) }

/// Declares precompilation complete: from now on creating a pipeline is a bug (hitch or driver
/// stall during play). Debug builds panic with the pipeline label, release builds log an error.
pub fn freeze_pipelines() {
    PIPELINES_FROZEN.store(true, std::sync::atomic::Ordering::Release);
    log::info!("pipeline precompilation complete: {} pipelines created, creation frozen", pipelines_created());
}

/// Lifts the freeze (tests and world re-creation in tools that rebuild everything).
pub fn unfreeze_pipelines() {
    PIPELINES_FROZEN.store(false, std::sync::atomic::Ordering::Release);
}

fn note_pipeline_created(label: Option<&str>) {
    use std::sync::atomic::Ordering;
    PIPELINES_CREATED.fetch_add(1, Ordering::AcqRel);
    if PIPELINES_FROZEN.load(Ordering::Acquire) {
        PIPELINES_AFTER_FREEZE.fetch_add(1, Ordering::AcqRel);
        let label = label.unwrap_or("<unlabeled>");
        log::error!("pipeline '{label}' created after precompilation: add it to ShaderCache::precompile_all");
        debug_assert!(false, "pipeline '{label}' created after precompilation: add it to ShaderCache::precompile_all");
    }
}

impl PipelineGate for wgpu::Device {
    fn create_render_pipeline_gated(&self, desc: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        note_pipeline_created(desc.label);
        let _gate = pipeline_gate();
        let _trace = shader_cache::PipelineTrace::begin(format!("{} [render: {} / {}]",
            desc.label.unwrap_or("unlabeled"), desc.vertex.entry_point.unwrap_or("auto"),
            desc.fragment.as_ref().and_then(|f| f.entry_point).unwrap_or("none")), desc.cache.is_some());
        let pipeline = self.create_render_pipeline(desc);
        if desc.cache.is_some() {
            CACHE_PIPELINES_COMPLETED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        pipeline
    }
    fn create_compute_pipeline_gated(&self, desc: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline {
        note_pipeline_created(desc.label);
        let _gate = pipeline_gate();
        let _trace = shader_cache::PipelineTrace::begin(format!("{} [compute: {}]",
            desc.label.unwrap_or("unlabeled"), desc.entry_point.unwrap_or("auto")), desc.cache.is_some());
        let pipeline = self.create_compute_pipeline(desc);
        if desc.cache.is_some() {
            CACHE_PIPELINES_COMPLETED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        pipeline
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

#[cfg(test)]
mod pipeline_freeze_tests {
    use std::sync::Mutex;

    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn creation_before_the_freeze_is_counted_and_allowed() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        super::unfreeze_pipelines();
        let before = super::pipelines_created();
        let late = super::pipelines_created_after_freeze();
        super::note_pipeline_created(Some("early"));
        assert!(super::pipelines_created() > before);
        assert_eq!(super::pipelines_created_after_freeze(), late);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn creation_after_the_freeze_panics_with_the_pipeline_label() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        super::freeze_pipelines();
        let result = std::panic::catch_unwind(|| super::note_pipeline_created(Some("late-effect")));
        super::unfreeze_pipelines();
        let message = *result.expect_err("late creation must fail in debug").downcast::<String>().unwrap();
        assert!(message.contains("late-effect") && message.contains("precompile_all"), "{message}");
        assert!(super::pipelines_created_after_freeze() >= 1);
    }
}
