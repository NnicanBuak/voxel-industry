//! Low-frequency OS telemetry. No counter collection or waiting on the window thread.

use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

#[cfg(windows)]
mod windows;

#[derive(Clone, Debug)]
pub struct HardwareStats {
    pub cpu_name: String,
    pub logical_cpus: usize,
    pub cpu_system: Option<f32>,
    /// Share of total CPU capacity, not a sum of per-core percentages.
    pub cpu_game: Option<f32>,
    /// Busiest engine used by this process, not whole-device utilization.
    pub gpu_game: Option<f32>,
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
            sampled: false,
        }
    }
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
                    ..Default::default()
                };
                let _ = send.try_send(stats.clone());
                let mut previous = cpu_times();
                #[cfg(windows)]
                let mut gpu = windows::GpuCounter::new();
                while matches!(
                    shutdown.recv_timeout(Duration::from_secs(1)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    let current = cpu_times();
                    (stats.cpu_system, stats.cpu_game) = match (previous, current) {
                        (Some(before), Some(after)) => cpu_load(before, after),
                        _ => (None, None),
                    };
                    previous = current;
                    #[cfg(windows)]
                    {
                        stats.gpu_game = gpu.as_mut().and_then(windows::GpuCounter::sample);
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
struct CpuTimes {
    total: u64,
    idle: u64,
    process: u64,
}

fn cpu_load(before: CpuTimes, after: CpuTimes) -> (Option<f32>, Option<f32>) {
    let Some(total) = after.total.checked_sub(before.total).filter(|&n| n > 0) else {
        return (None, None);
    };
    let system = after
        .idle
        .checked_sub(before.idle)
        .and_then(|idle| total.checked_sub(idle))
        .map(|busy| busy as f64 / total as f64 * 100.0);
    let process = after
        .process
        .checked_sub(before.process)
        .map(|busy| busy as f64 / total as f64 * 100.0);
    (system.and_then(percentage), process.and_then(percentage))
}

fn percentage(value: f64) -> Option<f32> {
    (value.is_finite() && value >= 0.0).then(|| value.min(100.0) as f32)
}

#[cfg(windows)]
fn cpu_name() -> String {
    crate::diagnostics::cpu_name()
}
#[cfg(windows)]
fn cpu_times() -> Option<CpuTimes> {
    windows::cpu_times()
}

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
fn cpu_times() -> Option<CpuTimes> {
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
    let process = std::fs::read_to_string("/proc/self/stat").ok()?;
    let (_, rest) = process.rsplit_once(')')?;
    let fields: Vec<_> = rest.split_whitespace().collect();
    Some(CpuTimes {
        total,
        idle,
        process: fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?,
    })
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
fn cpu_times() -> Option<CpuTimes> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_load_uses_deltas_and_normalizes_the_process_to_total_capacity() {
        let before = CpuTimes {
            total: 1000,
            idle: 300,
            process: 100,
        };
        // Four cores contribute 400 units: one busy core is 25% of the whole CPU.
        let after = CpuTimes {
            total: 1400,
            idle: 500,
            process: 200,
        };
        assert_eq!(cpu_load(before, after), (Some(50.0), Some(25.0)));
        assert_eq!(cpu_load(before, before), (None, None));
        assert_eq!(cpu_load(after, before), (None, None));
    }

    #[test]
    fn failed_or_reset_counters_do_not_invent_load() {
        let before = CpuTimes {
            total: 100,
            idle: 10,
            process: 10,
        };
        let after = CpuTimes {
            total: 110,
            idle: 30,
            process: 5,
        };
        assert_eq!(cpu_load(before, after), (None, None));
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
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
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
