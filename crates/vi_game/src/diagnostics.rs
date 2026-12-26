//! Persistent diagnostics, installed before argument parsing and graphics initialization.
use std::backtrace::Backtrace;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(windows)]
mod windows;

#[cfg(windows)]
pub(crate) fn cpu_name() -> String { windows::cpu_name() }

// A single atomic stamp contains both phase and progress sequence. The
// gameplay threads do not lock, allocate, format strings, or write a log on
// hot paths. Sampling the sequence distinguishes repeated short phases from
// one call that never returned, even when the phase name itself is identical.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum StallStage {
    Idle = 0, WindowEvent, Background, Lobby, GpuPoll, GraphicsSettings,
    SurfaceAcquire, GameUpdate, AudioVoice, GpuUploads, Models, RenderEncode,
    Ui, GpuSubmit, GpuPresent, Autosave, Shutdown, WorkerTick, Prediction,
    Canonical, Reconciliation, Hash, Checkpoint, Publish, ScenePrepare,
}
impl StallStage {
    fn name(stamp: u64) -> &'static str {
        match (stamp & 255) as u8 {
            0 => "idle", 1 => "window_event", 2 => "background", 3 => "lobby",
            4 => "gpu_poll", 5 => "graphics_settings", 6 => "surface_acquire",
            7 => "game_update", 8 => "audio_voice", 9 => "gpu_uploads", 10 => "models",
            11 => "render_encode", 12 => "ui", 13 => "gpu_submit", 14 => "gpu_present",
            15 => "autosave", 16 => "shutdown", 17 => "worker_tick", 18 => "prediction",
            19 => "canonical", 20 => "reconciliation", 21 => "hash", 22 => "checkpoint",
            23 => "publish", 24 => "scene_prepare", _ => "unknown",
        }
    }
}
static MAIN_STAGE: AtomicU64 = AtomicU64::new(0);
static SIM_STAGE: AtomicU64 = AtomicU64::new(0);
static WATCHDOG_ACTIVE: AtomicBool = AtomicBool::new(false);

fn mark_stage(slot: &AtomicU64, stage: StallStage) {
    if !WATCHDOG_ACTIVE.load(Ordering::Relaxed) { return; }
    let mut previous = slot.load(Ordering::Relaxed);
    loop {
        let next = (previous & !255).wrapping_add(256) | stage as u64;
        match slot.compare_exchange_weak(previous, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(value) => previous = value,
        }
    }
}
pub(crate) fn main_stage(stage: StallStage) { mark_stage(&MAIN_STAGE, stage); }
pub(crate) fn sim_stage(stage: StallStage) { mark_stage(&SIM_STAGE, stage); }
pub(crate) struct StallScope(&'static AtomicU64);
impl Drop for StallScope {
    fn drop(&mut self) { mark_stage(self.0, StallStage::Idle); }
}
pub(crate) fn main_scope(stage: StallStage) -> StallScope {
    main_stage(stage); StallScope(&MAIN_STAGE)
}
pub(crate) fn sim_scope(stage: StallStage) -> StallScope {
    sim_stage(stage); StallScope(&SIM_STAGE)
}

const STALL_WARN_MS: u64 = 1500;
const STALL_REPEAT_MS: u64 = 5000;
#[derive(Default)]
struct StallProbe { stamp: u64, since: u64, last_report: Option<u64> }
#[derive(Debug, PartialEq, Eq)]
enum StallNotice { Stalled(u64, u64), Recovered(u64, u64) }
impl StallProbe {
    fn observe(&mut self, stamp: u64, now: u64) -> Option<StallNotice> {
        if stamp != self.stamp {
            let notice = self.last_report.map(|_| StallNotice::Recovered(self.stamp, now.saturating_sub(self.since)));
            self.stamp = stamp;
            self.since = now;
            self.last_report = None;
            return notice;
        }
        if stamp & 255 == 0 { return None; } // Idle is intentional, including minimized windows.
        let elapsed = now.saturating_sub(self.since);
        if elapsed >= STALL_WARN_MS && self.last_report.is_none_or(|last| now.saturating_sub(last) >= STALL_REPEAT_MS) {
            self.last_report = Some(now);
            return Some(StallNotice::Stalled(stamp, elapsed));
        }
        None
    }
}
pub(crate) struct FrameWatchdog { thread: std::thread::JoinHandle<()> }
impl Drop for FrameWatchdog {
    fn drop(&mut self) {
        WATCHDOG_ACTIVE.store(false, Ordering::Release);
        self.thread.thread().unpark();
        // Never join the diagnostic writer from the gameplay thread. A broken
        // logging sink must not block normal application shutdown.
    }
}
pub(crate) fn start_frame_watchdog() -> Option<FrameWatchdog> {
    MAIN_STAGE.store(0, Ordering::Relaxed);
    SIM_STAGE.store(0, Ordering::Relaxed);
    WATCHDOG_ACTIVE.store(true, Ordering::Release);
    let thread = std::thread::Builder::new().name("frame-watchdog".into()).spawn(|| {
        let origin = Instant::now();
        let (mut main, mut sim) = (StallProbe::default(), StallProbe::default());
        while WATCHDOG_ACTIVE.load(Ordering::Acquire) {
            let now = origin.elapsed().as_millis() as u64;
            let a = MAIN_STAGE.load(Ordering::Relaxed);
            let b = SIM_STAGE.load(Ordering::Relaxed);
            for (name, notice) in [("main", main.observe(a, now)), ("simulation", sim.observe(b, now))] {
                match notice {
                    Some(StallNotice::Stalled(stamp, ms)) => log::warn!("stall watchdog: thread={name} stage={} observed_ms={ms} main_stage={} simulation_stage={}", StallStage::name(stamp), StallStage::name(a), StallStage::name(b)),
                    Some(StallNotice::Recovered(stamp, ms)) => log::info!("stall watchdog: thread={name} recovered_from={} observed_ms={ms}", StallStage::name(stamp)),
                    None => {},
                }
            }
            std::thread::park_timeout(Duration::from_millis(250));
        }
    });
    match thread {
        Ok(thread) => Some(FrameWatchdog { thread }),
        Err(error) => { WATCHDOG_ACTIVE.store(false, Ordering::Release); log::warn!("stall watchdog unavailable: {error}"); None }
    }
}

#[cfg(test)]
mod stall_tests {
    use super::*;
    fn stamp(sequence: u64, stage: StallStage) -> u64 { sequence * 256 | stage as u64 }
    #[test]
    fn stall_detection_and_bounded_reporting() {
        let mut p = StallProbe::default();
        let busy = stamp(1, StallStage::SurfaceAcquire);
        assert_eq!(p.observe(busy, 100), None);
        assert_eq!(p.observe(busy, 1599), None);
        assert_eq!(p.observe(busy, 1600), Some(StallNotice::Stalled(busy, 1500)));
        assert_eq!(p.observe(busy, 6599), None);
        assert_eq!(p.observe(busy, 6600), Some(StallNotice::Stalled(busy, 6500)));
        assert_eq!(p.observe(stamp(2, StallStage::Idle), 6700), Some(StallNotice::Recovered(busy, 6600)));
        assert_eq!(p.observe(stamp(2, StallStage::Idle), 80000), None);
    }
    #[test]
    fn different_sequence_in_same_stage_is_progress_not_a_stall() {
        let mut p = StallProbe::default();
        for i in 1..100 { assert_eq!(p.observe(stamp(i, StallStage::GpuPoll), i * 1000), None); }
        assert_eq!(StallStage::name(stamp(99, StallStage::GpuPoll)), "gpu_poll");
    }
}

const DEFAULT_FILTER: &str = "info,wgpu_core=warn,wgpu_hal=warn,naga=warn";
static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();
static BUILD_ID: OnceLock<String> = OnceLock::new();

/// SHA-256 of the running executable, lowercase hex; matches the `.sha256` file packaging writes.
fn executable_sha256() -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut file = File::open(std::env::current_exe().ok()?).ok()?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 16];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Some(format!("{:x}", hasher.finalize()))
}

/// Identifies the running build in every report: git commit (`+dirty` with uncommitted edits)
/// and the executable hash, so two logs can be matched to the same binary.
pub fn build_id() -> &'static str {
    BUILD_ID.get().map_or("build unknown", String::as_str)
}

struct FlushedFile(File);

impl Write for FlushedFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.0.write(bytes)?;
        self.0.flush()?;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

struct DiagnosticLogger {
    console: env_logger::Logger,
    file: env_logger::Logger,
}

impl log::Log for DiagnosticLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        self.console.enabled(metadata) || self.file.enabled(metadata)
    }

    fn log(&self, record: &log::Record<'_>) {
        self.file.log(record);
        self.console.log(record);
    }

    fn flush(&self) {
        self.file.flush();
        self.console.flush();
    }
}

fn format_record(buf: &mut env_logger::fmt::Formatter, record: &log::Record<'_>) -> io::Result<()> {
    let thread = std::thread::current();
    writeln!(
        buf,
        "[{} {:5} {}] [{}] {}",
        buf.timestamp_millis(),
        record.level(),
        record.target(),
        thread.name().unwrap_or("unnamed"),
        record.args()
    )
}

fn create_log() -> io::Result<(PathBuf, File)> {
    let mut directories = Vec::new();
    if let Some(path) = std::env::var_os("VI_LOG_DIR") {
        directories.push(PathBuf::from(path));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            directories.push(parent.join("logs"));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        directories.push(PathBuf::from(local).join("voxel-industry/logs"));
    }
    directories.push(std::env::temp_dir().join("voxel-industry/logs"));
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let name = format!("game-{stamp}-{}.log", std::process::id());
    let mut last_error = None;
    for directory in directories {
        let result = (|| {
            std::fs::create_dir_all(&directory)?;
            let path = directory.join(&name);
            // Append mode also preserves reports written by a panic/exception handler
            // using a separate file handle while the logger remains alive.
            let file = OpenOptions::new()
                .append(true)
                .create_new(true)
                .open(&path)?;
            Ok((path, file))
        })();
        match result {
            Ok(log) => return Ok(log),
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.unwrap_or_else(|| io::Error::other("no writable log directory")))
}

#[cfg(windows)]
fn seed_shader_recovery(current: &Path) {
    let Some(directory) = current.parent() else { return };
    let Ok(entries) = std::fs::read_dir(directory) else { return };
    let latest = entries.flatten().filter_map(|entry| {
        let path = entry.path();
        if path.as_path() == current || !path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with("game-") && name.ends_with(".log")) { return None; }
        let metadata = entry.metadata().ok()?;
        if metadata.len() > 2 * 1024 * 1024 { return None; }
        let modified = metadata.modified().ok()?;
        if modified.elapsed().ok()?.as_secs() > 2 * 24 * 60 * 60 { return None; }
        Some((modified, path))
    }).max_by_key(|(modified, _)| *modified);
    if let Some((_, path)) = latest {
        if let Ok(log) = std::fs::read_to_string(path) { vi_render::seed_previous_shader_crash(&log); }
    }
}

pub fn init() {
    let _ = BUILD_ID.set(format!(
        "commit={} sha256={}",
        env!("VI_GIT_COMMIT"),
        executable_sha256().as_deref().unwrap_or("unavailable")
    ));
    let mut console =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(DEFAULT_FILTER));
    console.format(format_record);
    match create_log() {
        Ok((path, file)) => {
            let mut file_logger = env_logger::Builder::new();
            // Disk diagnostics must retain errors and system information even if
            // RUST_LOG disables console output.
            file_logger
                .parse_filters(DEFAULT_FILTER)
                .format(format_record)
                .write_style(env_logger::WriteStyle::Never)
                .target(env_logger::Target::Pipe(Box::new(FlushedFile(file))));
            let file_logger = file_logger.build();
            let console = console.build();
            let max_level = console.filter().max(file_logger.filter());
            log::set_boxed_logger(Box::new(DiagnosticLogger {
                console,
                file: file_logger,
            }))
            .expect("diagnostic logger installed once");
            log::set_max_level(max_level);
            let _ = LOG_PATH.set(path);
        }
        Err(error) => {
            console.init();
            eprintln!("Could not create a diagnostic log: {error}");
        }
    }
    install_panic_hook();
    #[cfg(windows)]
    windows::install_exception_handler();
    if let Some(path) = LOG_PATH.get() {
        #[cfg(windows)]
        seed_shader_recovery(path);
        log::info!("diagnostic log: {}", path.display());
    }
    log::info!(
        "Voxel Industry {} | {} | {}-{} | debug={} | PID={}",
        env!("CARGO_PKG_VERSION"),
        build_id(),
        std::env::consts::OS,
        std::env::consts::ARCH,
        cfg!(debug_assertions),
        std::process::id()
    );
    log::info!(
        "executable: {:?}; arguments: {:?}",
        std::env::current_exe(),
        std::env::args_os().skip(1).collect::<Vec<_>>()
    );
    log::info!(
        "logical CPUs available: {}",
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(0)
    );
    #[cfg(windows)]
    windows::log_system_info();
    #[cfg(not(windows))]
    log::info!(
        "OS: {}; CPU architecture: {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
}

fn append_report(path: &Path, report: &str) {
    if let Ok(mut file) = OpenOptions::new().append(true).open(path) {
        let _ = file.write_all(report.as_bytes());
        let _ = file.flush();
    }
}

fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if let Some(path) = LOG_PATH.get() {
            let thread = std::thread::current();
            let report = format!(
                "\n=== RUST PANIC | {} | thread={} | time={:?} ===\n{info}\n{}\nstack backtrace:\n{}\n",
                build_id(),
                thread.name().unwrap_or("unnamed"),
                SystemTime::now(),
                crate::hardware::crash_memory_report(),
                Backtrace::force_capture()
            );
            // Do not enter the logger here: the panic may have occurred while it held a lock.
            append_report(path, &report);
        }
        previous(info);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    fn child_report(mode: &str) -> (PathBuf, String) {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "vi-diagnostics-{mode}-{}-{stamp}",
            std::process::id()
        ));
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "diagnostics::tests::diagnostic_child",
                "--ignored",
                "--nocapture",
            ])
            .env("VI_LOG_DIR", &directory)
            .env("VI_DIAGNOSTIC_CHILD", mode)
            .env("RUST_LOG", "off")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if std::time::Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!(
                    "diagnostic child timed out; reports: {}",
                    directory.display()
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(status.success(), mode == "error");
        let path = std::fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "log"))
            .unwrap();
        let report = std::fs::read_to_string(path).unwrap();
        assert!(report.contains("Voxel Industry") && report.contains("logical CPUs available:"));
        assert!(report.contains("commit=") && report.contains("sha256="));
        #[cfg(windows)]
        assert!(
            report.contains("OS: Windows") && report.contains("CPU:") && report.contains("RAM:")
        );
        (directory, report)
    }

    #[test]
    fn file_keeps_errors_when_console_logging_is_disabled() {
        let (directory, report) = child_report("error");
        assert!(report.contains("shader error sentinel X3500"));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn worker_panic_saves_message_thread_and_backtrace() {
        let (directory, report) = child_report("panic");
        assert!(
            report.contains("RUST PANIC | commit=")
                && report.contains("shader-worker")
                && report.contains("panic sentinel")
                && report.contains("memory snapshot (last sample age")
                && report.contains("GPU dedicated=9.00 MiB")
                && report.contains("GPU shared=10.00 MiB")
                && report.contains("RAM working set=8.00 MiB")
                && report.contains("stack backtrace:")
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[ignore = "requires a native GPU; checks the real wgpu error and panic path"]
    fn shader_validation_failure_saves_gpu_and_error() {
        let (directory, report) = child_report("shader");
        assert!(
            report.contains("GPU details:")
                && report.contains("driver=")
                && report.contains("diagnostic invalid shader")
                && report.contains("RUST PANIC")
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[cfg(windows)]
    fn native_exception_saves_code_and_minidump() {
        let (directory, report) = child_report("native");
        assert!(report.contains("NATIVE EXCEPTION | commit=") && report.contains("0xe0425649"));
        assert!(report.contains("memory snapshot (last sample age") && report.contains("GPU dedicated=9.00 MiB"));
        let dump = std::fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "dmp"))
            .unwrap();
        assert!(std::fs::read(dump).unwrap().starts_with(b"MDMP"));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[ignore = "subprocess helper for diagnostic tests"]
    fn diagnostic_child() {
        let Ok(mode) = std::env::var("VI_DIAGNOSTIC_CHILD") else {
            return;
        };
        init();
        crate::hardware::set_test_memory_snapshot();
        match mode.as_str() {
            "error" => log::error!("shader error sentinel X3500"),
            "panic" => {
                std::thread::Builder::new()
                    .name("shader-worker".into())
                    .spawn(|| panic!("panic sentinel"))
                    .unwrap()
                    .join()
                    .unwrap();
            }
            "shader" => {
                let gpu = pollster::block_on(vi_render::Gpu::new(
                    vi_render::GraphicsBackend::Auto.instance(),
                    None,
                ))
                .unwrap();
                let _shader = gpu
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("diagnostic invalid shader"),
                        source: wgpu::ShaderSource::Wgsl(
                            "this is intentionally invalid WGSL;".into(),
                        ),
                    });
            }
            #[cfg(windows)]
            "native" => unsafe {
                use windows_sys::Win32::System::Diagnostics::Debug::{
                    RaiseException, SetErrorMode, SEM_NOGPFAULTERRORBOX,
                };
                SetErrorMode(SEM_NOGPFAULTERRORBOX);
                RaiseException(0xe0425649, 1, 0, std::ptr::null());
            },
            other => panic!("unknown diagnostic child mode {other}"),
        }
    }
}
