//! Device-level pipeline registry and persistent driver cache.
use std::collections::{BTreeMap, HashMap};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use sha2::{Digest, Sha256};

use crate::renderer::{BasePipelines, VoxelRenderer};
#[path = "shader_cache_provenance.rs"]
mod provenance;

/// The persistent cache is opaque: a loaded blob is not evidence of a per-pipeline hit.
#[derive(Clone, Debug, Default)]
pub enum DriverCacheState {
    #[default]
    Unavailable,
    Disabled(String),
    Cold(String),
    Loaded { path: String, bytes: usize },
    ReadFailed { path: String, error: String },
    Rejected { path: String, error: String },
}

#[derive(Clone, Copy, Debug)]
pub enum PipelinePreparation {
    DriverRequest { cache_offered: bool },
    RegistryReuse,
}

#[derive(Clone, Debug)]
pub struct PipelineReport {
    pub name: String,
    pub preparation: PipelinePreparation,
    pub elapsed_ms: Option<u64>,
    pub failed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct PrecompileDetails {
    pub cache: DriverCacheState,
    pub cache_diagnostics: Vec<String>,
    pub stage: String,
    pub pipelines: Vec<PipelineReport>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
    pub elapsed_ms: u64,
}

thread_local! {
    static ACTIVE_REPORT: std::cell::RefCell<Option<Arc<PrecompileProgress>>> = const { std::cell::RefCell::new(None) };
}

/// Only the startup worker's calls are attributed to its report, not unrelated GPU work.
struct ReportScope(Option<Arc<PrecompileProgress>>);
impl ReportScope {
    fn enter(report: Arc<PrecompileProgress>) -> Self {
        Self(ACTIVE_REPORT.with(|slot| slot.replace(Some(report))))
    }
}
impl Drop for ReportScope {
    fn drop(&mut self) { ACTIVE_REPORT.with(|slot| *slot.borrow_mut() = self.0.take()); }
}

fn active_report() -> Option<Arc<PrecompileProgress>> {
    ACTIVE_REPORT.with(|slot| slot.borrow().clone())
}

/// Keep the process-local registry and progress shared across a bounded set
/// of workers. A join always drains both branches before propagating a panic.
pub(crate) fn startup_join<A: Send, B: Send>(
    left: impl FnOnce() -> A + Send, right: impl FnOnce() -> B + Send,
) -> (A, B) {
    let Some(report) = active_report().filter(|_| !crate::serial_pipelines()) else {
        return (left(), right());
    };
    static WORKERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = WORKERS.get_or_init(|| {
        let count = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 4));
        log::info!("shader startup: preparing independent pipelines on {count} workers");
        rayon::ThreadPoolBuilder::new().num_threads(count)
            .thread_name(|i| format!("precompile-pipelines-{i}"))
            .build().map_err(|error| log::warn!("shader pool unavailable: {error}")).ok()
    });
    let Some(pool) = pool else { return (left(), right()) };
    let other = report.clone();
    pool.join(
        move || { let _scope = ReportScope::enter(report); left() },
        move || { let _scope = ReportScope::enter(other); right() },
    )
}

pub(crate) fn report_registry_reuse(name: &str) {
    log::info!("shader pipeline {name}: reused from process registry (0 ms)");
    if let Some(report) = active_report() {
        report.details.lock().unwrap_or_else(|e| e.into_inner()).pipelines.push(PipelineReport {
            name: name.into(), preparation: PipelinePreparation::RegistryReuse,
            elapsed_ms: Some(0), failed: false,
        });
    }
}

fn report_warning(message: String) {
    if let Some(report) = active_report() {
        report.details.lock().unwrap_or_else(|e| e.into_inner()).warnings.push(message);
    }
}

// The crash journal describes interrupted driver calls, not inferred cache hits. A native
// exception cannot unwind Rust; after restart its unclosed entry is our recovery signal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum RecoveryMode {
    #[default]
    Normal,
    ParallelRetry,
    Serial,
    IsolatedCache,
    NoCache,
    // Legacy persisted variant from before the live full-world shader was split.
    FastWorld,
    Exhausted,
}
impl RecoveryMode {
    fn after_interruption(self, _active: &BTreeMap<u64, String>) -> Self {
        match self {
            Self::Normal => Self::ParallelRetry,
            Self::ParallelRetry => Self::Serial,
            Self::Serial => Self::IsolatedCache,
            Self::IsolatedCache => Self::NoCache,
            Self::NoCache | Self::FastWorld | Self::Exhausted => Self::Exhausted,
        }
    }
    fn with_failures(self, failures: u64) -> Self {
        match (self, failures) {
            (Self::Normal, 1) => Self::ParallelRetry,
            (Self::Normal | Self::ParallelRetry, 2..) => Self::Serial,
            _ => self,
        }
    }
    fn serial(self) -> bool { !matches!(self, Self::Normal | Self::ParallelRetry) }
    fn no_cache(self) -> bool { matches!(self, Self::NoCache | Self::FastWorld | Self::Exhausted) }
    fn description(self) -> &'static str {
        match self {
            Self::Normal => "normal compilation",
            Self::ParallelRetry => "second parallel compilation attempt",
            Self::Serial => "serialized pipeline compilation",
            Self::IsolatedCache => "serialized compilation with a separate driver cache",
            Self::NoCache => "serialized compilation without a wgpu pipeline cache",
            Self::FastWorld => "legacy recovery mode: serialized without a wgpu pipeline cache",
            Self::Exhausted => "all automatic compilation retries exhausted",
        }
    }
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct RecoveryState {
    mode: RecoveryMode,
    active: BTreeMap<u64, String>,
    #[serde(default)]
    last_interrupted: Vec<String>,
}
struct RecoveryJournal {
    path: PathBuf,
    // OS releases this lock on process exit, including native driver exceptions.
    _lock: std::fs::File,
    state: Mutex<RecoveryState>,
    sequence: AtomicU64,
}

impl RecoveryJournal {
    fn read(path: &std::path::Path) -> RecoveryState {
        std::fs::read(path).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default()
    }

    fn open(path: PathBuf, reset: bool, seed: Option<RecoveryMode>) -> io::Result<(Self, bool)> {
        let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false)
            .open(path.with_extension("lock"))?;
        lock.try_lock().map_err(|error| io::Error::other(format!("{error:?}")))?;
        let initial = !reset && !path.exists();
        let mut state = if reset { RecoveryState::default() } else { Self::read(&path) };
        if initial {
            if let Some(mode) = seed {
                state.mode = mode;
                log::warn!("shader recovery: previous diagnostic log shows a native compiler crash; starting with {mode:?}");
            }
        }
        let mut fresh_isolated = initial && state.mode == RecoveryMode::IsolatedCache;
        if !state.active.is_empty() {
            let previous = state.mode;
            state.mode = previous.after_interruption(&state.active);
            fresh_isolated = state.mode == RecoveryMode::IsolatedCache && previous != state.mode;
            state.last_interrupted = std::mem::take(&mut state.active).into_values().collect();
            log::warn!("shader recovery: interrupted driver call(s): {:?}; {:?} -> {:?}",
                state.last_interrupted, previous, state.mode);
        }
        state.mode = state.mode.with_failures(PREFLIGHT_FAILURES.load(Ordering::Acquire));
        let journal = Self { path, _lock: lock, state: Mutex::new(state), sequence: AtomicU64::new(0) };
        {
            let state = journal.state.lock().unwrap_or_else(|e| e.into_inner());
            journal.persist(&state)?;
        }
        Ok((journal, fresh_isolated))
    }

    fn persist(&self, state: &RecoveryState) -> io::Result<()> {
        let seq = self.sequence.fetch_add(1, Ordering::Relaxed);
        let temp = self.path.with_extension(format!("{}.{}.tmp", std::process::id(), seq));
        let result = (|| {
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
            serde_json::to_writer(&mut file, state).map_err(io::Error::other)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp, &self.path)
        })();
        if result.is_err() { let _ = std::fs::remove_file(temp); }
        result
    }

    fn begin(&self, label: &str) -> u64 {
        let token = self.sequence.fetch_add(1, Ordering::Relaxed);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active.insert(token, label.to_owned());
        if let Err(error) = self.persist(&state) { log::warn!("shader recovery journal write failed: {error}"); }
        token
    }

    fn cancel(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active.clear();
        if let Err(error) = self.persist(&state) { log::warn!("shader cancellation journal write failed: {error}"); }
    }

    fn finish(&self, token: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active.remove(&token);
        if let Err(error) = self.persist(&state) { log::warn!("shader recovery journal write failed: {error}"); }
    }
}

static ACTIVE_RECOVERY: Mutex<Option<Arc<RecoveryJournal>>> = Mutex::new(None);
static PREVIOUS_COMPILER_CRASH: OnceLock<(String, RecoveryMode)> = OnceLock::new();
static RECOVERY_SCOPE: Mutex<Option<String>> = Mutex::new(None);
static PREFLIGHT_COMPLETE: AtomicBool = AtomicBool::new(false);

// A timeout or ordinary worker failure can leave no open driver call.
static PREFLIGHT_FAILURES: AtomicU64 = AtomicU64::new(0);

/// The parent explicitly cancelled this isolated process. Hold the registry
/// until exit to prevent workers from starting another journaled call.
pub fn exit_cancelled_preflight() -> ! {
    let active = ACTIVE_RECOVERY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(journal) = active.as_ref() { journal.cancel(); }
    std::process::exit(2)
}

/// Set before device creation, including in the game after a successful retry.
pub fn set_shader_preflight_failures(failures: usize) {
    PREFLIGHT_FAILURES.store(failures as u64, Ordering::Release);
}

/// Select a distinct startup recovery journal for the requested render configuration.
/// Call before creating the GPU, in both the preflight child and the game.
pub fn set_shader_recovery_scope(scope: &str) {
    *RECOVERY_SCOPE.lock().unwrap_or_else(|e| e.into_inner()) = Some(scope.to_owned());
}

/// The startup preflight child already applied any explicit journal reset.
pub fn mark_shader_preflight_complete() {
    PREFLIGHT_COMPLETE.store(true, Ordering::Release);
}

/// Seed recovery for an older executable that crashed before the journal existed.
/// Only use explicit native Vulkan compiler exceptions in the startup worker.
pub fn seed_previous_shader_crash(log: &str) {
    if !log.lines().any(|line| line.contains("GPU: ") && line.ends_with("(Vulkan)")) { return; }
    let Some((_, exception)) = log.rsplit_once("=== NATIVE EXCEPTION") else { return };
    let compiler = exception.lines().any(|line| {
        let line = line.to_ascii_lowercase();
        line.contains("faulting module:") && (line.contains("nvgpucomp64.dll") || line.contains("igvk64.dll") || line.contains("igc-default64.dll"))
    });
    if !compiler || !exception.lines().any(|line| line.contains("(precompile-pipelines)")) { return; }
    let Some(gpu) = log.lines().rev().find_map(|line| line.split_once("GPU details: ").map(|(_, details)| details.to_owned())) else { return };
    let serial = log.lines().rev().find_map(|line| line.split_once("pipeline creation serialized across threads: ").map(|(_, value)| value.trim() == "true")).unwrap_or(false);
    let mode = if serial { RecoveryMode::IsolatedCache } else { RecoveryMode::ParallelRetry };
    let _ = PREVIOUS_COMPILER_CRASH.set((gpu, mode));
}

struct RecoveryAttempt { journal: Arc<RecoveryJournal>, token: u64 }
impl RecoveryAttempt {
    fn begin(label: &str) -> Option<Self> {
        let active = ACTIVE_RECOVERY.lock().unwrap_or_else(|e| e.into_inner());
        let journal = active.clone()?;
        let token = journal.begin(label);
        Some(Self { journal, token })
    }
}
impl Drop for RecoveryAttempt {
    fn drop(&mut self) { self.journal.finish(self.token); }
}

struct RecoveryPlan { mode: RecoveryMode, fingerprint: String, fresh_isolated: bool }

fn configure_recovery(info: &wgpu::AdapterInfo, path: Option<&std::path::Path>, explicit_cache: bool) -> RecoveryPlan {
    *ACTIVE_RECOVERY.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let baseline = RecoveryMode::Normal.with_failures(PREFLIGHT_FAILURES.load(Ordering::Acquire));
    if baseline.serial() { crate::enable_pipeline_recovery_serial(); }
    let normal = RecoveryPlan { mode: baseline, fingerprint: String::new(), fresh_isolated: false };
    if !cfg!(target_os = "windows") || cfg!(test) || info.backend != wgpu::Backend::Vulkan || CACHE_PROFILE.get().is_some() {
        return normal;
    }
    let Some(path) = path else { return normal };
    // A changed adapter/driver/source contract gets a clean strategy. The primary cache is
    // deliberately NOT deleted or renamed when attempting another compilation strategy.
    let adapter = format!("{:?} {:04x}:{:04x} {} / {} / {}", info.backend, info.vendor, info.device, info.name, info.driver, info.driver_info);
    let source = provenance::Provenance::current(&[0; 32], adapter, "startup-recovery-v1".into());
    let Ok(bytes) = provenance::serialize(&source) else { return normal };
    // Keep retry history outside Cache/Shaders so clearing shader caches does not
    // restart the crash loop. Explicit cache-directory overrides retain separate identities.
    let mut identity = bytes;
    if let Some(scope) = &*RECOVERY_SCOPE.lock().unwrap_or_else(|e| e.into_inner()) {
        identity.extend_from_slice(b"\0render-selection\0");
        identity.extend_from_slice(scope.as_bytes());
    }
    if explicit_cache {
        identity.extend_from_slice(path.to_string_lossy().as_bytes());
    }
    if let Some(source) = std::env::var_os("VI_SHADER_SOURCE") {
        identity.extend_from_slice(b"\0shader-source\0");
        identity.extend_from_slice(source.to_string_lossy().as_bytes());
    }
    let fingerprint: String = cache_digest(&identity).iter().take(12).map(|byte| format!("{byte:02x}")).collect();
    let recovery_dir = std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
        .filter(|root| root.is_absolute()).map(|root| root.join("VoxelIndustry").join("ShaderRecovery"));
    let journal_path = match recovery_dir {
        Some(dir) if std::fs::create_dir_all(&dir).is_ok() => dir.join(format!("retry-state-{fingerprint}.json")),
        _ => path.with_extension(format!("retry-state-{fingerprint}.json")),
    };
    let reset = !PREFLIGHT_COMPLETE.load(Ordering::Acquire)
        && std::env::var("VI_SHADER_RECOVERY_RESET").is_ok_and(|value| value == "1");
    let details = format!("type={:?}; vendor=0x{:04x}; device=0x{:04x}; driver={:?}; driver_info={:?}",
        info.device_type, info.vendor, info.device, info.driver, info.driver_info);
    let seed = PREVIOUS_COMPILER_CRASH.get().filter(|(gpu, _)| gpu == &details).map(|(_, mode)| *mode);
    let (mode, fresh_isolated) = match RecoveryJournal::open(journal_path.clone(), reset, seed) {
        Ok((journal, fresh)) => {
            let mode = journal.state.lock().unwrap_or_else(|e| e.into_inner()).mode;
            *ACTIVE_RECOVERY.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(journal));
            (mode, fresh)
        }
        Err(error) => {
            // A second game process may be compiling. It must not interpret a live marker
            // as a crash or overwrite the first process's journal.
            log::warn!("shader recovery journal unavailable (another process or file error): {error}");
            (RecoveryJournal::read(&journal_path).mode.with_failures(PREFLIGHT_FAILURES.load(Ordering::Acquire)), false)
        }
    };
    if mode.serial() && !crate::serial_pipelines() { crate::enable_pipeline_recovery_serial(); }
    log::info!("shader recovery: {}", mode.description());
    RecoveryPlan { mode, fingerprint, fresh_isolated }
}

pub(crate) struct PipelineTrace {
    report: Option<(Arc<PrecompileProgress>, usize)>,
    _recovery: Option<RecoveryAttempt>,
    name: String,
    started: Instant,
}
impl PipelineTrace {
    pub(crate) fn begin(name: String, cache_offered: bool) -> Self {
        let started = Instant::now();
        let mut reason = "no startup report".to_owned();
        let report = active_report().map(|report| {
            let index = {
                let mut details = report.details.lock().unwrap_or_else(|e| e.into_inner());
                reason = details.cache_diagnostics.first().map(|text| text.chars().take(200).collect())
                    .unwrap_or_else(|| match &details.cache {
                        DriverCacheState::Unavailable => "cache unavailable",
                        DriverCacheState::Disabled(_) => "cache disabled",
                        DriverCacheState::Cold(_) => "cold cache",
                        DriverCacheState::Loaded { .. } => "cache loaded; provenance unknown",
                        DriverCacheState::ReadFailed { .. } => "cache read failed",
                        DriverCacheState::Rejected { .. } => "cache rejected",
                    }.into());
                let index = details.pipelines.len();
                details.pipelines.push(PipelineReport {
                    name: name.clone(), preparation: PipelinePreparation::DriverRequest { cache_offered },
                    elapsed_ms: None, failed: false,
                });
                index
            };
            (report, index)
        });
        log::info!("shader pipeline {name}: requesting driver creation (cache offered: {cache_offered}; reason: {reason}; driver cache hit unknown)");
        let recovery = RecoveryAttempt::begin(&name);
        Self { report, _recovery: recovery, name, started }
    }
}
impl Drop for PipelineTrace {
    fn drop(&mut self) {
        let elapsed_ms = self.started.elapsed().as_millis() as u64;
        let failed = std::thread::panicking();
        log::info!("shader pipeline {}: {} after {} ms (driver cache hit unknown)",
            self.name, if failed { "failed" } else { "created" }, elapsed_ms);
        if let Some((report, index)) = &self.report {
            let mut details = report.details.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(record) = details.pipelines.get_mut(*index) {
                record.elapsed_ms = Some(elapsed_ms);
                record.failed = failed;
            }
        }
    }
}

const STAGES: [&str; 11] = [
    "Base shader modules and layouts", "World, sky and objects", "Composition and history",
    "Terrain clipmaps", "Voxel normal cache", "World and smoke variants", "Wireframe",
    "Scene shadows", "TAA and bloom", "Vortex", "glTF models",
];

/// The active startup render configuration. Exhaustive shader tooling uses
/// `precompile_all` instead; normal launch does not touch unused mode variants.
#[derive(Clone, Copy, Debug)]
pub struct PrecompileSelection {
    pub mode: crate::RenderMode,
    pub cached: bool,
    pub gi: bool,
    pub hvic: bool,
    pub dust: bool,
    pub taa: bool,
    pub bloom: bool,
}

impl PrecompileSelection {
    fn plan(self, cached_supported: bool) -> (bool, bool, bool, bool, bool) {
        use crate::RenderMode;
        let rt = self.mode == RenderMode::Rt;
        let cached = !rt && self.cached && cached_supported;
        let standard = !rt && !cached;
        (standard, cached, rt, cached && self.gi, rt && self.gi)
    }
}

/// Progress of [`ShaderCache::precompile_all`] or [`ShaderCache::precompile_selected`],
/// readable from the UI thread.
#[derive(Default)]
pub struct PrecompileProgress {
    done: std::sync::atomic::AtomicU32,
    total: std::sync::atomic::AtomicU32,
    finished: AtomicBool,
    details: Mutex<PrecompileDetails>,
    started: OnceLock<Instant>,
    checkpoint_ms: AtomicU64,
}

impl PrecompileProgress {
    // A warm startup used to extract and hash the entire driver blob at each
    // stage. Keep checkpoints on long compiles, and always flush at completion.
    fn checkpoint_due(&self, elapsed_ms: u64) -> bool {
        let last = self.checkpoint_ms.load(Ordering::Relaxed);
        if elapsed_ms.saturating_sub(last) < 3000 { return false; }
        self.checkpoint_ms.compare_exchange(last, elapsed_ms, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    }

    /// Progress fixture for UI tests.
    pub fn with_counts(done: u32, total: u32, finished: bool) -> Arc<Self> {
        let progress = Self::default();
        progress.done.store(done, Ordering::Release);
        progress.total.store(total, Ordering::Release);
        progress.finished.store(finished, Ordering::Release);
        Arc::new(progress)
    }
    /// Completed steps and the total, `(done, total)`.
    pub fn counts(&self) -> (u32, u32) {
        let total = self.total.load(Ordering::Acquire);
        (self.done.load(Ordering::Acquire).min(total), total)
    }
    pub fn details(&self) -> PrecompileDetails {
        let mut details = self.details.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if !self.is_finished() {
            details.elapsed_ms = self.started.get().map_or(0, |t| t.elapsed().as_millis() as u64);
        }
        details
    }

    fn stage(&self, name: &str) {
        self.details.lock().unwrap_or_else(|e| e.into_inner()).stage = name.into();
    }

    fn fail(&self, error: String) {
        self.details.lock().unwrap_or_else(|e| e.into_inner()).error = Some(error);
    }

    /// True once the worker has ended, normally or after a panic.
    pub fn is_finished(&self) -> bool { self.finished.load(Ordering::Acquire) }
}

#[derive(Default)]
struct SavedCache {
    digest: Option<[u8; 32]>,
    pipeline_count: Option<usize>,
}

pub struct ShaderCache {
    pub(crate) pipeline: Option<wgpu::PipelineCache>,
    path: Option<PathBuf>,
    recovery_mode: RecoveryMode,
    cache_state: DriverCacheState,
    /// Fingerprint of the actual on-disk blob, protected by the save lock. Drivers may
    /// replace or evict entries without changing the serialized size.
    saved: Mutex<SavedCache>,
    cache_diagnostics: Vec<String>,
    provenance_adapter: String,
    provenance_profile: String,
    write_denied: AtomicBool,
    base: Mutex<HashMap<wgpu::TextureFormat, BasePipelines>>,
    previews: Mutex<HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>>,
    rt: OnceLock<crate::rt::RtPipelines>,
    rt_started: AtomicBool,
    pub(crate) rt_self_test: OnceLock<Result<crate::rt::caps::SelfTest, String>>,
    rt_gi: OnceLock<crate::rt::GiPipelines>,
    cached: OnceLock<crate::cached::CachedPipelines>,
    cached_started: AtomicBool,
    pub(crate) hvic: OnceLock<crate::hvic::HvicPipelines>,
    pub(crate) cached_gi: OnceLock<wgpu::RenderPipeline>,
    pub(crate) models: OnceLock<crate::model_gpu::ModelPipelines>,
    pub(crate) wireframe: OnceLock<crate::renderer::WireframePipelines>,
    pub(crate) vortex: OnceLock<wgpu::RenderPipeline>,
    pub(crate) taa: OnceLock<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    pub(crate) bloom: OnceLock<crate::bloom::BloomPipelines>,
    pub(crate) full_world: OnceLock<crate::rt::DdaPipelines>,
    pub(crate) smoke: OnceLock<wgpu::RenderPipeline>,
    modes: Mutex<HashMap<u8, Arc<OnceLock<crate::renderer::PreparedModePipelines>>>>,
    pub(crate) shadowed_scene: OnceLock<crate::renderer::ScenePipelines>,
}

/// Temp files of interrupted saves older than this are removed at load. A younger one may
/// belong to another process saving right now. Seconds.
const STALE_TEMP_SECS: u64 = 600;

static CACHE_PROFILE: OnceLock<String> = OnceLock::new();

/// Keeps a separate driver cache for non-player runs (tests, screenshots, benchmarks), so they
/// do not overwrite the player's cache with pipelines of other shader versions. Call before the
/// GPU is created. `VI_SHADER_CACHE_DIR` overrides both.
pub fn set_shader_cache_profile(profile: &str) {
    let _ = CACHE_PROFILE.set(profile.to_string());
}

fn cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VI_SHADER_CACHE_DIR").filter(|dir| !dir.is_empty()) {
        return Some(PathBuf::from(dir)).filter(|path| path.is_absolute());
    }
    #[cfg(target_os = "windows")]
    let base = PathBuf::from(std::env::var_os("LOCALAPPDATA")?);
    #[cfg(target_os = "macos")]
    let base = PathBuf::from(std::env::var_os("HOME")?).join("Library").join("Caches");
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let base = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".cache")))?;
    let profile = if cfg!(test) { Some("test") } else { CACHE_PROFILE.get().map(String::as_str) };
    let name = profile.map_or_else(|| "Shaders".to_string(), |p| format!("Shaders-{p}"));
    base.is_absolute().then(|| base.join("VoxelIndustry").join("Cache").join(name))
}

/// Removes temp files left by saves that were interrupted (crash, killed process).
fn remove_stale_temps(dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|ext| ext != "tmp") { continue; }
        let stale = entry.metadata().and_then(|m| m.modified()).ok()
            .and_then(|modified| modified.elapsed().ok())
            .is_some_and(|age| age.as_secs() > STALE_TEMP_SECS);
        if stale && std::fs::remove_file(&path).is_ok() {
            log::info!("shader cache removed stale temp {}", path.display());
        }
    }
}

fn cache_digest(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

impl ShaderCache {
    /// Opens the driver pipeline cache of this adapter; `None` when the device or the cache directory does not support one.
    pub fn load(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Option<Arc<Self>> {
        Self::load_impl(device, info, cache_dir(), std::env::var_os("VI_SHADER_CACHE_DIR").is_some())
    }

    /// The base-only child and local base renderer use a separate persistent cache
    /// and journal; the selected-mode child may safely write the regular cache.
    pub fn base_preflight_cache_dir() -> Option<PathBuf> {
        let path = cache_dir()?;
        let name = path.file_name()?.to_string_lossy();
        Some(path.with_file_name(format!("{name}-base")))
    }

    pub fn load_base_preflight(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Option<Arc<Self>> {
        Self::load_impl(device, info, Self::base_preflight_cache_dir(), true)
    }

    fn load_impl(device: &wgpu::Device, info: &wgpu::AdapterInfo, directory: Option<PathBuf>, explicit_cache: bool) -> Option<Arc<Self>> {
        let supported = device.features().contains(wgpu::Features::PIPELINE_CACHE);
        let key = wgpu::util::pipeline_cache_key(info);
        let mut cache_state = DriverCacheState::Unavailable;
        let mut path = if let (true, Some(key), Some(dir)) = (supported, key, directory) {
            match std::fs::create_dir_all(&dir) {
                Ok(()) => {
                    remove_stale_temps(&dir);
                    Some(dir.join(format!("{key}-wgpu30-v1.bin")))
                }
                Err(error) => {
                    log::warn!("shader cache disabled at {}: {error}", dir.display());
                    cache_state = DriverCacheState::Disabled(format!("{}: {error}", dir.display()));
                    None
                }
            }
        } else {
            log::info!("persistent shader cache unavailable on {:?} or cache directory unset", info.backend);
            cache_state = DriverCacheState::Disabled(if !supported {
                format!("{:?}: PIPELINE_CACHE is not supported", info.backend)
            } else { format!("{:?}: no compatible cache key or absolute cache directory", info.backend) });
            None
        };
        let recovery = configure_recovery(info, path.as_deref(), explicit_cache);
        if recovery.mode == RecoveryMode::IsolatedCache {
            path = path.map(|path| path.with_extension(format!("isolated-{}.bin", recovery.fingerprint)));
        } else if recovery.mode.no_cache() {
            path = None;
            cache_state = DriverCacheState::Disabled(recovery.mode.description().into());
        }
        // The cache is shared by game versions. Discarding it at a size threshold makes
        // switching versions repeatedly recompile every pipeline, including unchanged ones.
        let read_started = Instant::now();
        let data = path.as_ref().and_then(|path| {
            if recovery.fresh_isolated {
                cache_state = DriverCacheState::Cold(path.display().to_string());
                return None;
            }
            match std::fs::read(path) {
            Ok(data) => {
                log::info!("shader cache read {} bytes in {} ms from {}", data.len(), read_started.elapsed().as_millis(), path.display());
                cache_state = DriverCacheState::Loaded { path: path.display().to_string(), bytes: data.len() };
                Some(data)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                log::info!("shader cache cold at {}", path.display());
                cache_state = DriverCacheState::Cold(path.display().to_string());
                None
            }
            Err(error) => {
                log::warn!("shader cache read failed at {}: {error}", path.display());
                cache_state = DriverCacheState::ReadFailed { path: path.display().to_string(), error: error.to_string() };
                None
            }
        }});
        // Do not silently substitute an empty cache for rejected disk data. A successful
        // strict load means wgpu accepted the blob, not that every driver lookup will hit.
        // SAFETY: this file is populated only by PipelineCache::get_data().
        let pipeline = path.as_ref().map(|path| {
            let _recovery = RecoveryAttempt::begin("driver pipeline cache creation");
            if let Some(bytes) = data.as_deref() {
                let accept_started = Instant::now();
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let candidate = unsafe {
                    device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                        label: Some("persistent renderer shaders"),
                        data: Some(bytes),
                        fallback: false,
                    })
                };
                if let Some(error) = pollster::block_on(scope.pop()) {
                    let error = error.to_string();
                    log::warn!("shader cache rejected at {} after {} ms: {error}", path.display(), accept_started.elapsed().as_millis());
                    cache_state = DriverCacheState::Rejected { path: path.display().to_string(), error };
                } else {
                    log::info!("shader cache accepted by wgpu in {} ms: {} bytes from {}", accept_started.elapsed().as_millis(), bytes.len(), path.display());
                    return candidate;
                }
            }
            unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("persistent renderer shaders"),
                    data: None,
                    fallback: true,
                })
            }
        });
        let provenance_adapter = format!("{:?} {:04x}:{:04x} {} / {} / {}", info.backend, info.vendor, info.device, info.name, info.driver, info.driver_info);
        let provenance_profile = if cfg!(test) { "test".to_owned() } else { CACHE_PROFILE.get().cloned().unwrap_or_else(|| "default".into()) };
        let mut metadata_current = false;
        let mut cache_diagnostics = Vec::new();
        let loaded_digest = data.as_deref().filter(|_| matches!(cache_state, DriverCacheState::Loaded { .. })).map(|bytes| {
            let started = Instant::now();
            let digest = cache_digest(bytes);
            log::info!("shader cache loaded digest in {} ms", started.elapsed().as_millis());
            digest
        });
        if let (Some(path), Some(digest)) = (&path, &loaded_digest) {
            let current = provenance::Provenance::current(digest, provenance_adapter.clone(), provenance_profile.clone());
            let metadata_started = Instant::now();
            let reasons = provenance::compare(&path.with_extension("json"), &current);
            log::info!("shader cache metadata compared in {} ms", metadata_started.elapsed().as_millis());
            metadata_current = reasons.is_empty();
            if reasons.is_empty() { log::info!("shader cache provenance matches; driver hits remain unknown"); }
            for reason in &reasons { log::info!("shader cache provenance: {reason}"); }
            cache_diagnostics = reasons.into_iter().map(|reason| {
                if reason == "метаданные отсутствуют" {
                    "метаданные отсутствуют; первое сравнение недоступно".into()
                } else { reason }
            }).collect();
            if metadata_current {
                cache_diagnostics.push("Шейдеры, исходный код конвейеров и устройство совпадают с последним сохранением; драйвер всё ещё может выполнять компиляцию".into());
            }
        }
        if matches!(cache_state, DriverCacheState::Rejected { .. }) {
            cache_diagnostics.push("кэш отклонён драйвером или wgpu".into());
        }
        if recovery.mode != RecoveryMode::Normal {
            cache_diagnostics.push(format!("Восстановление после прерванной компиляции: {}", recovery.mode.description()));
        }
        let saved = Mutex::new(if metadata_current {
            SavedCache { digest: loaded_digest, pipeline_count: Some(crate::cache_pipelines_completed()) }
        } else {
            SavedCache::default()
        });
        Some(Arc::new(Self {
            pipeline,
            path,
            recovery_mode: recovery.mode,
            cache_state,
            saved,
            cache_diagnostics,
            provenance_adapter,
            provenance_profile,
            write_denied: AtomicBool::new(false),
            base: Mutex::new(HashMap::new()),
            previews: Mutex::new(HashMap::new()),
            rt: OnceLock::new(),
            rt_started: AtomicBool::new(false),
            rt_self_test: OnceLock::new(),
            rt_gi: OnceLock::new(),
            cached: OnceLock::new(),
            cached_started: AtomicBool::new(false),
            hvic: OnceLock::new(),
            cached_gi: OnceLock::new(),
            models: OnceLock::new(),
            wireframe: OnceLock::new(),
            vortex: OnceLock::new(),
            taa: OnceLock::new(),
            bloom: OnceLock::new(),
            full_world: OnceLock::new(),
            smoke: OnceLock::new(),
            modes: Mutex::new(HashMap::new()),
            shadowed_scene: OnceLock::new(),
        }))
    }

    pub fn recovery_exhausted(&self) -> bool { self.recovery_mode == RecoveryMode::Exhausted }

    /// Reuse process-local base handles from the same device, so the selected
    /// cache never rebuilds an incompatible bind-group layout on a live world.
    /// Call only after all base jobs have finished.
    pub fn adopt_base_registry(&self, base: &Self) {
        if std::ptr::eq(self, base) { return; }
        let source = base.base.lock().unwrap();
        let mut target = self.base.lock().unwrap();
        for (format, pipelines) in source.iter() {
            target.entry(*format).or_insert_with(|| pipelines.clone());
        }
        if let Some(models) = base.models.get() { let _ = self.models.set(models.clone()); }
        if let Some(scene) = base.shadowed_scene.get() { let _ = self.shadowed_scene.set(scene.clone()); }
    }

    /// Prepare just the initial view without compiling optional render modes.
    pub fn warm_base(&self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        self.base_pipelines(device, format);
    }

    pub(crate) fn base_pipelines(&self, device: &wgpu::Device, format: wgpu::TextureFormat) -> BasePipelines {
        self.base_pipelines_with_progress(device, format, |_| {})
    }

    fn base_pipelines_with_progress(
        &self, device: &wgpu::Device, format: wgpu::TextureFormat, stage_done: impl Fn(u8),
    ) -> BasePipelines {
        let mut base = self.base.lock().unwrap();
        if base.contains_key(&format) { report_registry_reuse("Base pipelines"); }
        base.entry(format).or_insert_with(|| {
            let pipelines = VoxelRenderer::compile_base_pipelines(device, format, self.pipeline.as_ref(), stage_done);
            self.save();
            pipelines
        }).clone()
    }

    /// Builds every pipeline the game can request later, on a background thread, so nothing is
    /// compiled during play. Covers all graphics-setting variants that can change on the fly
    /// (RT on/off, cached GI/HVIC, TAA, dust, wireframe, models, vortex). The
    /// driver cache makes repeat runs fast. Creation is frozen when the work finishes
    /// ([`crate::freeze_pipelines`]); any later `create_*_pipeline` is reported as a bug.
    ///
    /// `rt` is whether the device can run ray queries (not whether RT is currently selected).
    pub fn precompile_all(
        self: &Arc<Self>, device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, rt: bool,
    ) -> Option<Arc<PrecompileProgress>> {
        self.precompile_impl(device, queue, format, rt, None, false)
    }

    /// Build only the mode and effects needed for the initial frame. A later
    /// settings change can request a new pipeline through the registry.
    pub fn precompile_selected(
        self: &Arc<Self>, device: &wgpu::Device, queue: &wgpu::Queue,
        format: wgpu::TextureFormat, selection: PrecompileSelection,
    ) -> Option<Arc<PrecompileProgress>> {
        log::info!("shader startup selection: {selection:?}");
        self.precompile_impl(device, queue, format, false, Some(selection), false)
    }

    /// Compiles just the fast world, object/debris, compositing and glTF
    /// pipelines needed for actual interaction. Optional mode validation runs
    /// in a second isolated process and does not delay this base receipt.
    pub fn precompile_base(
        self: &Arc<Self>, device: &wgpu::Device, queue: &wgpu::Queue,
        format: wgpu::TextureFormat, selection: PrecompileSelection,
    ) -> Option<Arc<PrecompileProgress>> {
        self.precompile_impl(device, queue, format, false, Some(selection), true)
    }

    fn precompile_impl(
        self: &Arc<Self>, device: &wgpu::Device, queue: &wgpu::Queue,
        format: wgpu::TextureFormat, exhaustive_rt: bool, selection: Option<PrecompileSelection>, base_only: bool,
    ) -> Option<Arc<PrecompileProgress>> {
        let cached_supported = crate::cached::CachedRenderer::supported(device, (1, 1));
        let (standard, cached, rt, cached_gi, rt_gi) = if base_only {
            (false, false, false, false, false)
        } else {
            selection.map(|s| s.plan(cached_supported))
                .unwrap_or((true, cached_supported, exhaustive_rt, cached_supported, exhaustive_rt))
        };
        let progress = Arc::new(PrecompileProgress::default());
        progress.total.store(Self::precompile_steps(rt, cached, rt_gi, cached_gi), Ordering::Release);
        let _ = progress.started.set(Instant::now());
        {
            let mut details = progress.details.lock().unwrap_or_else(|e| e.into_inner());
            details.cache = self.cache_state.clone();
            details.cache_diagnostics = self.cache_diagnostics.clone();
            if !cached_supported && selection.is_none_or(|s| s.cached) {
                details.warnings.push("Cached geometry/GI skipped: insufficient GPU limits".into());
            }
            if selection.is_none() && !rt {
                details.warnings.push("Hardware RT skipped: ray queries unavailable or disabled".into());
            }
        }
        let (cache, device, queue, report) = (self.clone(), device.clone(), queue.clone(), progress.clone());
        if let Err(error) = crate::spawn_pipeline("precompile-pipelines", move || {
            let _scope = ReportScope::enter(report.clone());
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut stages = STAGES.to_vec();
            // The order of completion is unknown once independent groups run.
            // Report a shared phase and the actual in-flight pipeline names.
            if cached { stages.push("Cached geometry"); }
            if cached_gi { stages.push("Cached GI / HVIC"); }
            if rt { stages.push("Hardware RT"); }
            if rt_gi { stages.push("Hardware RT GI"); }
            if !crate::serial_pipelines() { stages[5..].fill("Independent pipelines"); }
            if rt { stages.push("RT self-test"); }
            let set_stage = |done: u32| {
                report.stage(stages.get(done as usize).copied().unwrap_or("Saving driver cache"));
            };
            let step = || {
                report.done.fetch_add(1, Ordering::AcqRel);
                if crate::serial_pipelines() { set_stage(report.done.load(Ordering::Acquire)); }
            };
            set_stage(0);
            let started = Instant::now();
            let base = cache.base_pipelines_with_progress(&device, format, |completed| {
                report.done.fetch_max(u32::from(completed), Ordering::AcqRel);
                set_stage(u32::from(completed));
            });
            report.done.fetch_max(5, Ordering::AcqRel);
            set_stage(5);
            let scene = || {
                if base_only {
                    VoxelRenderer::precompile_selected_scene_variants(&device, &cache, &base,
                        false, false, false, false, &step);
                } else if let Some(s) = selection {
                    VoxelRenderer::precompile_selected_scene_variants(&device, &cache, &base,
                        standard, s.dust, s.taa && standard, s.bloom, &step);
                } else {
                    VoxelRenderer::precompile_scene_variants(&device, &cache, &base, &step);
                }
            };
            let models = || {
                let scene_shadows = crate::scene_shadows::SceneShadows::new(&device);
                if cache.models.get().is_some() { report_registry_reuse("glTF models"); }
                crate::model_gpu::ModelRenderer::precompile(&device, &base.layout, &scene_shadows.layout, &cache);
                step();
            };
            let geometry = || {
                if cached {
                    cache.cached_started.store(true, Ordering::Release);
                    let pipelines = cache.compile_cached_once(&device, &base.layout).clone();
                    step();
                    if cached_gi {
                        let mut renderer = crate::cached::CachedRenderer::new(
                            &device, (64, 64), &base.layout, Some(cache.clone()), pipelines);
                        if let Some(s) = selection {
                            renderer.precompile_selected_indirect(&device, s.hvic);
                        } else {
                            renderer.precompile_optional(&device);
                        }
                        cache.save();
                        step();
                    }
                }
            };
            let ray_tracing = || {
                if rt {
                    cache.rt_started.store(true, Ordering::Release);
                    let trace_layout = cache.compile_rt_once(&device, &base.layout).trace_layout().clone();
                    step();
                    if rt_gi {
                        cache.rt_gi_pipelines(&device, &base.layout, &trace_layout);
                        cache.save();
                        step();
                    }
                }
            };
            startup_join(|| startup_join(scene, models), || startup_join(geometry, ray_tracing));
            // All startup workers have joined before the RT probe and the final save.
            set_stage(report.done.load(Ordering::Acquire));
            if rt {
                crate::wait_for_other_pipeline_jobs(std::time::Duration::from_secs(120));
                crate::rt::caps::run_self_test_once(&cache, &device, &queue);
                if let Some(Err(error)) = cache.rt_self_test.get() {
                    report_warning(format!("RT self-test failed: {error}"));
                }
                step();
                set_stage(report.done.load(Ordering::Acquire));
            }
            cache.flush_cache();
            log::info!("shader precompilation finished in {:.1}s ({} pipelines)",
                started.elapsed().as_secs_f32(), crate::pipelines_created());
            if selection.is_none() { crate::freeze_pipelines(); }
            }));
            if let Err(payload) = result {
                let message = payload.downcast_ref::<String>().cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_else(|| "Unknown pipeline worker panic".into());
                log::error!("shader precompilation failed: {message}");
                report.fail(message);
            }
            report.details.lock().unwrap_or_else(|e| e.into_inner()).elapsed_ms =
                report.started.get().map_or(0, |t| t.elapsed().as_millis() as u64);
            report.finished.store(true, Ordering::Release);
        }) {
            log::warn!("could not start pipeline precompilation: {error}");
            progress.fail(format!("Could not start pipeline worker: {error}"));
            progress.finished.store(true, Ordering::Release);
        }
        Some(progress)
    }

    /// Five base stages, five scene groups, models, then only selected mode work.
    fn precompile_steps(rt: bool, cached: bool, rt_gi: bool, cached_gi: bool) -> u32 {
        11 + u32::from(cached) + u32::from(cached_gi)
            + 2 * u32::from(rt) + u32::from(rt_gi)
    }

    fn compile_rt_once(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> &crate::rt::RtPipelines {
        if self.rt.get().is_some() { report_registry_reuse("Hardware RT"); }
        self.rt.get_or_init(|| {
            let pipelines = VoxelRenderer::compile_rt_pipelines(device, layout, self.pipeline.as_ref());
            self.save();
            pipelines
        })
    }

    fn compile_cached_once(
        self: &Arc<Self>, device: &wgpu::Device, layout: &wgpu::BindGroupLayout,
    ) -> &crate::cached::CachedPipelines {
        if self.cached.get().is_some() { report_registry_reuse("Cached geometry"); }
        self.cached.get_or_init(|| {
            let persistent = Some(self.clone());
            let _stage = Self::stage(&persistent, "cached geometry");
            crate::cached::CachedRenderer::compile(device, layout, self.pipeline.as_ref())
        })
    }

    pub(crate) fn request_rt(
        self: &Arc<Self>,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
    ) -> Option<crate::rt::RtPipelines> {
        if let Some(pipelines) = self.rt.get() { return Some(pipelines.clone()); }
        if !self.rt_started.swap(true, Ordering::AcqRel) {
            let cache = self.clone();
            let worker_device = device.clone();
            let worker_layout = layout.clone();
            if let Err(error) = crate::spawn_pipeline("rt-pipelines", move || {
                cache.compile_rt_once(&worker_device, &worker_layout);
            }) {
                log::warn!("could not start RT pipeline compilation: {error}");
                return Some(self.compile_rt_once(device, layout).clone());
            }
        }
        None
    }

    pub(crate) fn preview_pipeline(
        &self,
        format: wgpu::TextureFormat,
        compile: impl FnOnce() -> wgpu::RenderPipeline,
    ) -> wgpu::RenderPipeline {
        self.previews.lock().unwrap().entry(format).or_insert_with(compile).clone()
    }

    pub(crate) fn mode_pipelines(
        &self,
        variant: u8,
        compile: impl FnOnce() -> crate::renderer::PreparedModePipelines,
    ) -> crate::renderer::PreparedModePipelines {
        let entry = self.modes.lock().unwrap().entry(variant).or_default().clone();
        if entry.get().is_some() { report_registry_reuse(&format!("World variant {variant}")); }
        entry.get_or_init(compile).clone()
    }

    pub(crate) fn rt_gi_ready(&self) -> bool { self.rt_gi.get().is_some() }

    pub(crate) fn rt_gi_pipelines(
        &self,
        device: &wgpu::Device,
        scene: &wgpu::BindGroupLayout,
        trace: &wgpu::BindGroupLayout,
    ) -> crate::rt::GiPipelines {
        if self.rt_gi.get().is_some() { report_registry_reuse("Hardware RT GI"); }
        self.rt_gi.get_or_init(|| crate::rt::RtGi::compile(device, scene, trace, self.pipeline.as_ref())).clone()
    }

    pub(crate) fn request_cached(
        self: &Arc<Self>,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
    ) -> Option<crate::cached::CachedPipelines> {
        if let Some(pipelines) = self.cached.get() { return Some(pipelines.clone()); }
        if !self.cached_started.swap(true, Ordering::AcqRel) {
            let cache = self.clone();
            let worker_device = device.clone();
            let worker_layout = layout.clone();
            if let Err(error) = crate::spawn_pipeline("cached-geometry-pipelines", move || {
                cache.compile_cached_once(&worker_device, &worker_layout);
            }) {
                log::warn!("could not start cached pipeline compilation: {error}");
                return Some(self.compile_cached_once(device, layout).clone());
            }
        }
        None
    }

    pub(crate) fn cached_pending(&self) -> bool {
        self.cached_started.load(Ordering::Acquire) && self.cached.get().is_none()
    }

    pub(crate) fn save_background(self: &Arc<Self>) {
        if self.path.is_none() || self.write_denied.load(Ordering::Relaxed) { return; }
        let cache = self.clone();
        if let Err(error) = crate::spawn_pipeline("save-pipeline-cache", move || cache.save()) {
            log::warn!("could not start shader cache save: {error}");
        }
    }

    /// Called by compilation workers; keep the previous file on a failed write.
    pub(crate) fn save(&self) {
        if let Some(report) = active_report() {
            if let Some(started) = report.started.get() {
                if !report.checkpoint_due(started.elapsed().as_millis() as u64) { return; }
            }
        }
        self.flush_cache();
    }

    fn flush_cache(&self) {
        let (Some(path), Some(pipeline)) = (&self.path, &self.pipeline) else { return };
        let Ok(mut saved) = self.saved.lock() else { return };
        if self.write_denied.load(Ordering::Relaxed) { return; }
        // Read the completed count before extracting bytes. A pipeline created during
        // extraction on an ungated driver is picked up by the next save.
        let pipeline_count = crate::cache_pipelines_completed();
        if saved.pipeline_count == Some(pipeline_count) { return; }
        let extract_started = Instant::now();
        // All vendors share the same exclusion boundary for cache extraction.
        let data = {
            let _gate = crate::exclusive_pipeline_gate();
            let extract = Instant::now();
            let _recovery = RecoveryAttempt::begin("driver pipeline cache extraction");
            let data = pipeline.get_data();
            log::info!("shader cache driver extraction took {} ms (gate wait {} ms)",
                extract.elapsed().as_millis(), (extract - extract_started).as_millis());
            data
        };
        let Some(data) = data else { return };
        let hash_started = Instant::now();
        let digest = cache_digest(&data);
        log::info!("shader cache save digest took {} ms", hash_started.elapsed().as_millis());
        if saved.digest == Some(digest) {
            // Equal-length blobs can contain changed entries. Skip writes only for equal digests.
            saved.pipeline_count = Some(pipeline_count);
            return;
        }
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let temp = path.with_extension(format!("{}.{}.{}.tmp", std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()));
        let write_started = Instant::now();
        let result = (|| -> io::Result<bool> {
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
            file.write_all(&data)?;
            file.sync_all()?;
            drop(file);
            // std::fs::rename replaces an existing file on Windows as well as Unix.
            std::fs::rename(&temp, path)?;
            let metadata_path = path.with_extension("json");
            let metadata_temp = temp.with_extension("metadata.tmp");
            let metadata = provenance::Provenance::current(&digest, self.provenance_adapter.clone(), self.provenance_profile.clone());
            let result = (|| -> io::Result<()> {
                let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&metadata_temp)?;
                file.write_all(&provenance::serialize(&metadata)?)?;
                file.sync_all()?;
                drop(file);
                std::fs::rename(&metadata_temp, &metadata_path)
            })();
            if let Err(error) = result {
                let _ = std::fs::remove_file(&metadata_temp);
                log::warn!("shader cache metadata write failed at {}: {error}", metadata_path.display());
                report_warning(format!("Cache metadata write failed at {}: {error}", metadata_path.display()));
                return Ok(false);
            }
            Ok(true)
        })();
        match result {
            Ok(metadata_saved) => {
                saved.digest = metadata_saved.then_some(digest);
                saved.pipeline_count = metadata_saved.then_some(pipeline_count);
                log::info!("shader cache saved {} bytes in {} ms to {}", data.len(),
                    write_started.elapsed().as_millis(), path.display());
            }
            Err(error) => {
                let _ = std::fs::remove_file(&temp);
                if error.kind() == io::ErrorKind::PermissionDenied {
                    self.write_denied.store(true, Ordering::Relaxed);
                }
                log::warn!("shader cache write failed at {}: {error}", path.display());
                report_warning(format!("Cache write failed at {}: {error}", path.display()));
            }
        }
    }

    /// Times one background compilation stage and saves the cache when the stage ends, so a
    /// game closed during a long cold compile keeps the stages that already finished.
    pub(crate) fn stage<'a>(cache: &'a Option<Arc<Self>>, name: &'static str) -> CompileStage<'a> {
        CompileStage { cache: cache.as_deref(), name, started: Instant::now() }
    }
}

pub(crate) struct CompileStage<'a> {
    cache: Option<&'a ShaderCache>,
    name: &'static str,
    started: Instant,
}

impl Drop for CompileStage<'_> {
    fn drop(&mut self) {
        let compiled = self.started.elapsed().as_secs_f32();
        if let Some(cache) = self.cache {
            cache.save();
        }
        log::info!("render pipelines: {} compiled in {compiled:.2}s", self.name);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn short_stages_share_one_final_save_and_long_stages_checkpoint() {
        let report = super::PrecompileProgress::default();
        for ms in [0, 100, 500, 1400, 2999] { assert!(!report.checkpoint_due(ms)); }
        assert!(report.checkpoint_due(3000));
        assert!(!report.checkpoint_due(3100));
        assert!(report.checkpoint_due(12000));
        assert!(!report.checkpoint_due(12001));
    }

    #[test]
    fn startup_selection_does_not_schedule_unselected_modes() {
        use super::PrecompileSelection;
        use crate::RenderMode;
        let selection = PrecompileSelection {
            mode: RenderMode::Rt, cached: true, gi: false, hvic: false,
            dust: false, taa: false, bloom: false,
        };
        assert_eq!(selection.plan(true), (false, false, true, false, false));
        assert_eq!(PrecompileSelection { mode: RenderMode::Dda, cached: false, ..selection }.plan(true),
            (true, false, false, false, false));
        assert_eq!(PrecompileSelection { mode: RenderMode::Standard, gi: true, ..selection }.plan(true),
            (false, true, false, true, false));
        assert_eq!(PrecompileSelection { mode: RenderMode::Standard, ..selection }.plan(false),
            (true, false, false, false, false));
    }

    #[test]
    fn preflight_without_a_driver_marker_retries_parallel_then_serial() {
        use super::RecoveryMode::*;
        assert_eq!([0, 1, 2].map(|n| Normal.with_failures(n).serial()), [false, false, true]);
        assert_eq!(ParallelRetry.with_failures(2), Serial);
        for mode in [Serial, IsolatedCache, NoCache, Exhausted] {
            for failures in 0..=4 { assert_eq!(mode.with_failures(failures), mode); }
        }
    }

    #[test]
    fn startup_workers_overlap_and_share_diagnostics_until_join() {
        use super::*;
        if crate::serial_pipelines() { return; }
        let report = Arc::new(PrecompileProgress::default());
        let _scope = ReportScope::enter(report.clone());
        let (sender, receiver) = std::sync::mpsc::sync_channel(0);
        let (first, second) = startup_join(
            move || {
                let other = receiver.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                report_registry_reuse("first branch");
                (std::thread::current().id(), other)
            },
            move || {
                let id = std::thread::current().id();
                sender.send(id).unwrap();
                report_registry_reuse("second branch");
                id
            },
        );
        assert_ne!(first.0, second);
        assert_eq!(first.1, second);
        assert_eq!(report.details().pipelines.len(), 2);
        assert!(Arc::ptr_eq(&active_report().unwrap(), &report));
    }

    #[test]
    fn cancelled_parallel_calls_do_not_advance_recovery() {
        use super::*;
        let path = std::env::temp_dir().join(format!("vi-cancel-test-{}.json", std::process::id()));
        for reset in [true, false, false] {
            let (journal, _) = RecoveryJournal::open(path.clone(), reset, None).unwrap();
            assert_eq!(journal.state.lock().unwrap().mode, RecoveryMode::Normal);
            journal.begin("world");
            journal.begin("models");
            journal.cancel();
        }
        let _ = std::fs::remove_file(path.with_extension("lock"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn recovery_modes_advance_only_after_an_unfinished_driver_call() {
        use super::*;
        let path = std::env::temp_dir().join(format!("vi-recovery-test-{}-{}.json", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut expected = RecoveryMode::Normal;
        for next in [RecoveryMode::ParallelRetry, RecoveryMode::Serial, RecoveryMode::IsolatedCache, RecoveryMode::NoCache, RecoveryMode::Exhausted] {
            let (journal, _) = RecoveryJournal::open(path.clone(), false, None).unwrap();
            assert_eq!(journal.state.lock().unwrap().mode, expected);
            // Dropping the journal without finishing this token simulates a native process
            // exit: the OS lock releases but the marker survives.
            let _token = journal.begin("DDA material light [render: vs_fullscreen / fs_world_dda]");
            drop(journal);
            expected = next;
        }
        let (journal, _) = RecoveryJournal::open(path.clone(), false, None).unwrap();
        assert_eq!(journal.state.lock().unwrap().mode, RecoveryMode::Exhausted);
        drop(journal);
        let _ = std::fs::remove_file(path.with_extension("lock"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn successful_driver_call_does_not_escalate_recovery() {
        use super::*;
        let path = std::env::temp_dir().join(format!("vi-recovery-clean-{}-{}.json", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let (journal, _) = RecoveryJournal::open(path.clone(), false, Some(RecoveryMode::Serial)).unwrap();
        let token = journal.begin("successful shader");
        journal.finish(token);
        drop(journal);
        let (journal, _) = RecoveryJournal::open(path.clone(), false, None).unwrap();
        assert_eq!(journal.state.lock().unwrap().mode, RecoveryMode::Serial);
        drop(journal);
        let _ = std::fs::remove_file(path.with_extension("lock"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn cache_fingerprint_distinguishes_changed_bytes_of_equal_length() {
        use super::cache_digest;
        let old = b"driver cache A";
        let new = b"driver cache B";
        assert_eq!(old.len(), new.len());
        assert_ne!(cache_digest(old), cache_digest(new));
        assert_eq!(cache_digest(old), cache_digest(old));
    }

    #[test]
    fn diagnostics_distinguish_driver_requests_registry_reuse_and_panics() {
        use super::*;
        let report = Arc::new(PrecompileProgress::default());
        let _scope = ReportScope::enter(report.clone());
        report_registry_reuse("already ready");
        drop(PipelineTrace::begin("driver request".into(), true));
        let _ = std::panic::catch_unwind(|| {
            let _trace = PipelineTrace::begin("invalid pipeline".into(), false);
            panic!("validation failed");
        });
        report.fail("validation failed".into());
        let details = report.details();
        assert!(matches!(details.pipelines[0].preparation, PipelinePreparation::RegistryReuse));
        assert!(matches!(details.pipelines[1].preparation, PipelinePreparation::DriverRequest { cache_offered: true }));
        assert!(!details.pipelines[1].failed);
        assert!(details.pipelines[2].failed);
        assert_eq!(details.error.as_deref(), Some("validation failed"));
    }

    #[test]
    #[ignore = "requires Vulkan ray query; verifies full precompilation and the freeze"]
    fn precompile_all_finishes_and_freezes_pipeline_creation() {
        let gpu = pollster::block_on(crate::Gpu::with_ray_tracing(
            crate::GraphicsBackend::Vulkan.instance(), None,
        )).unwrap();
        let cache = gpu.pipeline_cache.clone().unwrap();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let progress = cache.precompile_all(&gpu.device, &gpu.queue, format, gpu.ray_tracing).unwrap();
        let started = std::time::Instant::now();
        while !progress.is_finished() {
            assert!(started.elapsed() < std::time::Duration::from_secs(600), "precompilation hung");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let (done, total) = progress.counts();
        assert_eq!(done, total);
        assert!(crate::pipelines_frozen());
        // A second run is served from the registry and must not create anything.
        let created = crate::pipelines_created();
        cache.precompile_all(&gpu.device, &gpu.queue, format, gpu.ray_tracing).unwrap();
        crate::wait_for_pipeline_jobs(std::time::Duration::from_secs(120));
        assert_eq!(crate::pipelines_created(), created, "registry-backed precompile created pipelines");
        assert_eq!(crate::pipelines_created_after_freeze(), 0);
        crate::unfreeze_pipelines();
    }
}
