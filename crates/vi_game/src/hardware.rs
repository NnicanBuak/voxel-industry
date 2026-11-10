//! Low-frequency OS telemetry. No counter collection or waiting on the window thread.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(windows)]
mod windows;

#[derive(Clone, Debug)]
pub struct HardwareStats {
    pub cpu_name: String,
    pub logical_cpus: usize,
    pub cpu_system: Option<f32>,
    /// Percentage of all logical CPUs used by the game process.
    pub cpu_game: Option<f32>,
    /// Busiest engine used by this process, not whole-device utilization.
    pub gpu_game: Option<f32>,
    /// Resident physical RAM used by the game process (working set).
    pub process_memory_bytes: Option<u64>,
    /// Dedicated GPU memory attributed to this process across adapters.
    pub gpu_memory_bytes: Option<u64>,
    /// System memory used by the GPU and attributed to this process.
    pub gpu_shared_memory_bytes: Option<u64>,
    pub sampled: bool,
}

impl Default for HardwareStats {
    fn default() -> Self {
        Self {
            cpu_name: "Detecting…".into(),
            logical_cpus: std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
            cpu_system: None,
            cpu_game: None,
            gpu_game: None,
            process_memory_bytes: None,
            gpu_memory_bytes: None,
            gpu_shared_memory_bytes: None,
            sampled: false,
        }
    }
}

// Zero means unavailable; values are encoded as bytes + 1. Independent atomics allow
// the crash handler to read the latest sample without taking a potentially poisoned lock.
static CRASH_RAM: AtomicU64 = AtomicU64::new(0);
static CRASH_GPU_DEDICATED: AtomicU64 = AtomicU64::new(0);
static CRASH_GPU_SHARED: AtomicU64 = AtomicU64::new(0);
static CRASH_SAMPLE_TIME: AtomicU64 = AtomicU64::new(0);

fn store_memory(target: &AtomicU64, value: Option<u64>) {
    target.store(value.and_then(|n| n.checked_add(1)).unwrap_or(0), Ordering::Relaxed);
}

pub(crate) fn crash_memory_report() -> String {
    let value = |counter: &AtomicU64| match counter.load(Ordering::Relaxed).checked_sub(1) {
        Some(bytes) => format!("{:.2} MiB", bytes as f64 / 1_048_576.0),
        None => "unavailable".to_owned(),
    };
    let timestamp = CRASH_SAMPLE_TIME.load(Ordering::Relaxed);
    let age = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .ok().and_then(|now| (timestamp != 0).then(|| now.as_secs().saturating_sub(timestamp)))
        .map_or_else(|| "unavailable".to_owned(), |seconds| format!("{seconds} s"));
    format!("memory snapshot (last sample age {age}; process, all GPUs): RAM working set={}; GPU dedicated={}; GPU shared={}",
        value(&CRASH_RAM), value(&CRASH_GPU_DEDICATED), value(&CRASH_GPU_SHARED))
}

#[cfg(test)]
pub(crate) fn set_test_memory_snapshot() {
    store_memory(&CRASH_RAM, Some(8 * 1_048_576));
    store_memory(&CRASH_GPU_DEDICATED, Some(9 * 1_048_576));
    store_memory(&CRASH_GPU_SHARED, Some(10 * 1_048_576));
}

pub struct HardwareMonitor {
    updates: Receiver<HardwareStats>,
    stop: Sender<()>,
}

impl HardwareMonitor {
    pub fn start() -> std::io::Result<Self> {
        let (send, updates) = mpsc::sync_channel(1);
        let (stop, shutdown) = mpsc::channel();
        std::thread::Builder::new()
            .name("hardware-stats".into())
            .spawn(move || {
                let mut stats = HardwareStats {
                    cpu_name: cpu_name(),
                    logical_cpus: logical_cpu_count(),
                    ..Default::default()
                };
                let _ = send.try_send(stats.clone());
                let mut previous = CpuSample::read();
                #[cfg(windows)]
                let mut gpu = windows::GpuCounter::load();
                #[cfg(windows)]
                let mut gpu_memory = windows::GpuCounter::memory();
                #[cfg(windows)]
                let mut gpu_shared_memory = windows::GpuCounter::shared_memory();
                let mut log_after = std::time::Instant::now();
                while matches!(
                    shutdown.recv_timeout(Duration::from_secs(1)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    stats.process_memory_bytes = process_memory();
                    let current = CpuSample::read();
                    (stats.cpu_system, stats.cpu_game) =
                        current.load_since(&previous, stats.logical_cpus);
                    previous = current;
                    #[cfg(windows)]
                    {
                        stats.gpu_game = gpu.as_mut().and_then(windows::GpuCounter::sample_load);
                        stats.gpu_memory_bytes = gpu_memory.as_mut().and_then(windows::GpuCounter::sample_memory);
                        stats.gpu_shared_memory_bytes = gpu_shared_memory.as_mut().and_then(windows::GpuCounter::sample_memory);
                    }
                    store_memory(&CRASH_RAM, stats.process_memory_bytes);
                    store_memory(&CRASH_GPU_DEDICATED, stats.gpu_memory_bytes);
                    store_memory(&CRASH_GPU_SHARED, stats.gpu_shared_memory_bytes);
                    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |time| time.as_secs());
                    CRASH_SAMPLE_TIME.store(now, Ordering::Relaxed);
                    if log_after.elapsed() >= Duration::from_secs(10) {
                        log::info!("{}", crash_memory_report());
                        log_after = std::time::Instant::now();
                    }
                    stats.sampled = true;
                    if let Err(mpsc::TrySendError::Disconnected(_)) = send.try_send(stats.clone()) {
                        break;
                    }
                }
            })?;
        Ok(Self { updates, stop })
    }

    pub fn poll(&self) -> Option<HardwareStats> {
        self.updates.try_iter().last()
    }
}

impl Drop for HardwareMonitor {
    fn drop(&mut self) {
        let _ = self.stop.send(());
    }
}

#[derive(Clone, Copy)]
struct SystemCpuTimes {
    total: u64,
    idle: u64,
}

struct CpuSample {
    sampled_at: Instant,
    process: Option<Duration>,
    system: Option<SystemCpuTimes>,
}

impl CpuSample {
    fn read() -> Self {
        Self {
            sampled_at: Instant::now(),
            process: process_cpu_time(),
            system: system_cpu_times(),
        }
    }

    fn load_since(&self, before: &Self, logical_cpus: usize) -> (Option<f32>, Option<f32>) {
        let system = self.system.zip(before.system).and_then(|(after, before)| {
            let total = after.total.checked_sub(before.total)?;
            let idle = after.idle.checked_sub(before.idle)?;
            let busy = total.checked_sub(idle)?;
            percentage(busy as f64 / total as f64 * 100.0)
        });
        let process = self.process.zip(before.process).and_then(|(after, process_before)| {
            let busy = after.checked_sub(process_before)?.as_secs_f64();
            let elapsed = self.sampled_at.checked_duration_since(before.sampled_at)?;
            let capacity = elapsed.as_secs_f64() * logical_cpus as f64;
            percentage(busy / capacity * 100.0)
        });
        (system, process)
    }
}

fn percentage(value: f64) -> Option<f32> {
    (value.is_finite() && value >= 0.0).then(|| value.min(100.0) as f32)
}

#[cfg(windows)]
fn cpu_name() -> String {
    crate::diagnostics::cpu_name()
}
#[cfg(windows)]
use windows::{logical_cpu_count, process_cpu_time, system_cpu_times};

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn logical_cpu_count() -> usize {
    // SAFETY: sysconf takes a valid selector and has no pointer arguments.
    usize::try_from(unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }).unwrap_or(0)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn process_cpu_time() -> Option<Duration> {
    let mut time = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_gettime initializes the writable timespec when it returns success.
    if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, time.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: the call above succeeded.
    let time = unsafe { time.assume_init() };
    Some(Duration::new(
        time.tv_sec.try_into().ok()?,
        time.tv_nsec.try_into().ok()?,
    ))
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn logical_cpu_count() -> usize {
    std::thread::available_parallelism().map(usize::from).unwrap_or(0)
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn process_cpu_time() -> Option<Duration> {
    None
}

#[cfg(windows)]
fn process_memory() -> Option<u64> { windows::process_memory() }

#[cfg(target_os = "linux")]
fn process_memory() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status").ok()?.lines()
        .find_map(|line| line.strip_prefix("VmRSS:")?.split_whitespace().next()?.parse::<u64>().ok())?
        .checked_mul(1024)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn process_memory() -> Option<u64> { None }

/// Physical system RAM, bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

/// Total and currently available physical RAM; `None` when the platform does not report it.
#[cfg(windows)]
pub fn system_memory() -> Option<SystemMemory> { windows::system_memory() }

#[cfg(target_os = "linux")]
pub fn system_memory() -> Option<SystemMemory> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |name: &str| -> Option<u64> {
        info.lines().find_map(|line| line.strip_prefix(name)?.split_whitespace().next()?.parse::<u64>().ok())?.checked_mul(1024)
    };
    Some(SystemMemory { total_bytes: field("MemTotal:")?, available_bytes: field("MemAvailable:")? })
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn system_memory() -> Option<SystemMemory> { None }

#[cfg(target_os = "linux")]
fn cpu_name() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|info| {
            info.lines().find_map(|line| {
                line.strip_prefix("model name")?
                    .split_once(':')
                    .map(|(_, name)| name.trim().to_owned())
            })
        })
        .unwrap_or_else(|| "Unknown CPU".into())
}

#[cfg(target_os = "linux")]
fn system_cpu_times() -> Option<SystemCpuTimes> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    // guest and guest_nice are already included in user/nice; do not count them twice.
    let values: Vec<u64> = stat
        .lines()
        .next()?
        .split_whitespace()
        .skip(1)
        .take(8)
        .map(str::parse)
        .collect::<Result<_, _>>()
        .ok()?;
    let total = values.iter().sum();
    let idle = values.get(3)? + values.get(4)?;
    Some(SystemCpuTimes { total, idle })
}

#[cfg(target_os = "macos")]
fn cpu_name() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "Unknown CPU".into())
}
#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn cpu_name() -> String {
    std::env::consts::ARCH.into()
}
#[cfg(not(any(windows, target_os = "linux")))]
fn system_cpu_times() -> Option<SystemCpuTimes> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn process_working_set_is_available() {
        assert!(process_memory().is_some_and(|bytes| bytes > 0));
    }

    #[test]
    fn cpu_load_uses_elapsed_time_and_all_logical_cpus_for_the_process() {
        let started = Instant::now();
        let before = CpuSample {
            sampled_at: started,
            process: Some(Duration::from_secs(10)),
            system: Some(SystemCpuTimes { total: 1000, idle: 300 }),
        };
        // Two busy logical CPUs over a 1.5 s interval use 12.5% of a 16-CPU machine.
        let after = CpuSample {
            sampled_at: started + Duration::from_millis(1500),
            process: Some(Duration::from_secs(13)),
            system: None,
        };
        assert_eq!(after.load_since(&before, 16), (None, Some(12.5)));
        assert_eq!(after.load_since(&before, 0), (None, None));

        let after = CpuSample {
            system: Some(SystemCpuTimes { total: 1400, idle: 500 }),
            ..after
        };
        assert_eq!(after.load_since(&before, 16), (Some(50.0), Some(12.5)));
    }

    #[test]
    fn failed_or_reset_counters_do_not_invent_load() {
        let started = Instant::now();
        let before = CpuSample {
            sampled_at: started,
            process: Some(Duration::from_secs(10)),
            system: Some(SystemCpuTimes { total: 100, idle: 10 }),
        };
        let after = CpuSample {
            sampled_at: started + Duration::from_secs(1),
            process: Some(Duration::from_secs(5)),
            system: Some(SystemCpuTimes { total: 110, idle: 30 }),
        };
        assert_eq!(after.load_since(&before, 16), (None, None));
        assert_eq!(before.load_since(&after, 16), (None, None));
        assert_eq!(percentage(f64::NAN), None);
        assert_eq!(percentage(-1.0), None);
        assert_eq!(percentage(110.0), Some(100.0));
    }

    #[test]
    #[ignore = "samples native hardware counters while exercising a GPU for three seconds"]
    fn native_hardware_sample() {
        use vi_render::{wgpu, Gpu, GraphicsBackend};
        let _ = env_logger::builder()
            .is_test(true)
            .filter_module("voxel_industry::hardware", log::LevelFilter::Debug)
            .try_init();
        let gpu = pollster::block_on(Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
        println!("GPU model: {}", gpu.adapter.get_info().name);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hardware telemetry probe"),
            size: 65536,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hardware telemetry workload"),
            source: wgpu::ShaderSource::Wgsl(r"
                @group(0) @binding(0) var<storage, read_write> words: array<u32>;
                @compute @workgroup_size(64)
                fn run(@builtin(global_invocation_id) id: vec3u) {
                    var value = id.x;
                    for (var i = 0u; i < 1024u; i++) { value = (value ^ (value >> 13u)) * 1664525u + 1013904223u; }
                    words[id.x] = value;
                }
            ".into()),
        });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hardware telemetry workload"),
                layout: None,
                module: &shader,
                entry_point: Some("run"),
                compilation_options: Default::default(),
                cache: None,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        let monitor = HardwareMonitor::start().unwrap();
        let started = std::time::Instant::now();
        let mut latest = None;
        while started.elapsed() < Duration::from_millis(3500) {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(256, 1, 1);
            }
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            if let Some(sample) = monitor.poll() {
                latest = Some(sample);
            }
        }
        let sample = latest.expect("hardware worker produced no sample");
        println!("{sample:?}");
        assert!(sample.sampled);
        assert!(!sample.cpu_name.is_empty() && sample.cpu_name != "Detecting…");
        #[cfg(any(windows, target_os = "linux"))]
        assert!(sample.cpu_system.is_some() && sample.cpu_game.is_some());
        #[cfg(windows)]
        assert!(
            sample.gpu_game.is_some(),
            "requires a Windows driver exposing GPU Engine counters"
        );
    }
}
