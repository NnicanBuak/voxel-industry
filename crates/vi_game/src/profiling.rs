//! Profiling modes and the CPU-side measurements behind the F3 screen and the benchmarks.
//!
//! CPU and GPU work overlap, so nothing here is summed across them: simulation times belong to
//! the worker thread, frame times to the window thread, and GPU times come from timestamp
//! queries in `vi_render`.

use std::collections::VecDeque;
use vi_render::{GpuTimings, RenderFrameStats};

/// What the game measures. `Off` costs nothing beyond a few integer counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProfilingMode {
    /// No GPU timestamps, no readback, no hardware monitor.
    #[default]
    Off,
    /// Interactive F3 screen: GPU timers, CPU timers and the hardware monitor.
    F3,
    /// Reproducible runs: GPU timers and CPU timers, independent of the F3 screen. The OS
    /// hardware monitor stays off because its counters add load of their own.
    Benchmark,
}

impl ProfilingMode {
    /// Deep profiling (GPU timers, CPU timers, hardware monitor) is debug-only; in release the
    /// F3 mode is a static overlay (FPS, camera, player, planet) with no measurement work.
    pub fn gpu_timers(self) -> bool {
        cfg!(debug_assertions) && self != Self::Off
    }

    pub fn hardware_monitor(self) -> bool {
        cfg!(debug_assertions) && self == Self::F3
    }

    /// F3 key: toggles the screen without touching a running benchmark.
    pub fn toggled_f3(self) -> Self {
        match self {
            Self::Off => Self::F3,
            Self::F3 => Self::Off,
            Self::Benchmark => Self::Benchmark,
        }
    }
}

/// Milliseconds spent by one simulation tick on the worker thread, by subsystem.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimTimings {
    pub granular_ms: f32,
    pub machines_ms: f32,
    pub debris_ms: f32,
    /// Streaming chunks, protecting active ones and draining updates for the render world.
    pub world_updates_ms: f32,
    /// Tools, inventory and progression work before the simulation steps.
    pub tools_ms: f32,
    /// Cloning machines, tools and flights into the result handed to the window thread.
    pub snapshot_ms: f32,
    /// Whole tick, including parts not listed above (meteors, moon body).
    pub tick_ms: f32,
    /// Time the worker waited for the next request after finishing the previous tick.
    pub wait_ms: f32,
}

/// One graph sample. GPU timestamps arrive asynchronously; this is the latest available
/// measurement, not necessarily the GPU work submitted by this CPU frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameSample {
    pub frame_ms: f32,
    /// Window-thread work from swapchain acquisition to submission, excluding presentation.
    pub cpu_ms: Option<f32>,
    pub gpu_ms: Option<f32>,
}

/// Window-thread CPU milliseconds of one frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameCpu {
    /// `Game::update`, without applying worker results.
    pub game_update_ms: f32,
    /// Applying finished worker ticks to the render world.
    pub world_apply_ms: f32,
    /// Preparing GPU uploads of voxel data (`VoxelRenderer::sync`).
    pub gpu_upload_prep_ms: f32,
    /// Posing glTF models and uploading their uniforms.
    pub model_prepare_ms: f32,
    /// Recording the frame's render passes.
    pub render_encode_ms: f32,
    pub ui_ms: f32,
}

impl FrameCpu {
    /// Sum of the window-thread stages: the CPU critical path of the frame, ms.
    pub fn critical_path_ms(&self) -> f32 {
        self.game_update_ms + self.world_apply_ms + self.gpu_upload_prep_ms
            + self.model_prepare_ms + self.render_encode_ms + self.ui_ms
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Percentiles {
    pub p50: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
}

pub fn percentiles(samples: impl Iterator<Item = f32>) -> Percentiles {
    let mut sorted: Vec<f32> = samples.filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return Percentiles::default();
    }
    sorted.sort_by(f32::total_cmp);
    let at = |q: f32| sorted[((sorted.len() - 1) as f32 * q).round() as usize];
    Percentiles { p50: at(0.50), p95: at(0.95), p99: at(0.99), max: *sorted.last().unwrap() }
}

/// What the F3 screen shows; replaced a few times per second.
#[derive(Clone, Debug, Default)]
pub struct PerfSnapshot {
    pub frame_ms: Percentiles,
    /// Window-thread CPU critical path over the same window of frames.
    pub critical_path_ms: Percentiles,
    pub cpu: FrameCpu,
    pub sim: SimTimings,
    /// Worker ticks averaged into `sim`; zero while the simulation is idle or paused.
    pub sim_ticks: u32,
    pub gpu: GpuTimings,
    pub render: RenderFrameStats,
    /// Average GPU upload per frame, bytes.
    pub upload_bytes: f64,
    pub valid: bool,
}

impl PerfSnapshot {
    /// Reuse the already-collected F3 interval data for persistent support logs.
    /// A GPU time of -1 means no timestamp sample was available, not zero work.
    pub(crate) fn log_sample(&self, tick: u64, fps: f32, tps: f32) {
        if !self.valid { return; }
        let gpu = self.gpu.latest;
        let cpu = self.cpu;
        let sim = self.sim;
        log::info!("performance sample: tick={tick} fps={fps:.2} tps={tps:.2} frame_p50_ms={:.2} frame_p95_ms={:.2} frame_p99_ms={:.2} frame_max_ms={:.2} cpu_p95_ms={:.2} game_ms={:.2} apply_ms={:.2} gpu_upload_ms={:.2} model_ms={:.2} encode_ms={:.2} ui_ms={:.2} gpu_frame_ms={:.2} gpu_world_ms={:.2} gpu_rt_trace_ms={:.2} gpu_gi_ms={:.2} gpu_samples={} sim_samples={} sim_tick_ms={:.2} granular_ms={:.2} machines_ms={:.2} debris_ms={:.2} world_updates_ms={:.2} tools_ms={:.2} snapshot_ms={:.2} sim_wait_ms={:.2} upload_bytes_mean={:.0}",
            self.frame_ms.p50, self.frame_ms.p95, self.frame_ms.p99, self.frame_ms.max, self.critical_path_ms.p95,
            cpu.game_update_ms, cpu.world_apply_ms, cpu.gpu_upload_prep_ms, cpu.model_prepare_ms, cpu.render_encode_ms, cpu.ui_ms,
            gpu.map_or(-1.0, |p| p.budget_ms()), gpu.map_or(-1.0, |p| p.world), gpu.map_or(-1.0, |p| p.rt_trace), gpu.map_or(-1.0, |p| p.gi), self.gpu.measured,
            self.sim_ticks, sim.tick_ms, sim.granular_ms, sim.machines_ms, sim.debris_ms, sim.world_updates_ms, sim.tools_ms, sim.snapshot_ms, sim.wait_ms, self.upload_bytes);
    }

    /// Fixed numbers for layout captures; not a measurement.
    #[cfg(any(debug_assertions, test))]
    pub fn demo() -> Self {
        Self {
            frame_ms: Percentiles { p50: 16.0, p95: 18.1, p99: 19.2, max: 24.0 },
            critical_path_ms: Percentiles { p50: 6.1, p95: 7.4, p99: 8.8, max: 12.0 },
            cpu: FrameCpu { game_update_ms: 1.1, world_apply_ms: 0.3, gpu_upload_prep_ms: 0.8, model_prepare_ms: 1.6, render_encode_ms: 2.2, ui_ms: 0.7 },
            sim: SimTimings { granular_ms: 4.8, machines_ms: 2.1, debris_ms: 1.3, world_updates_ms: 0.4, tools_ms: 0.1, snapshot_ms: 0.9, tick_ms: 9.6, wait_ms: 23.7 },
            sim_ticks: 15,
            gpu: GpuTimings {
                supported: true,
                latest: Some(vi_render::PassTimes { world: 5.1, models: 4.3, particles: 3.2, smoke: 1.7, composite: 0.4, clipmaps: 0.3, gi: 0.2, ..Default::default() }),
                measured: 120,
                skipped: 0,
            },
            render: RenderFrameStats { draw_calls: 412, models_drawn: 38, models_culled: 12, model_draw_calls: 190, flying_voxels: 12_400, smoke_puffs: 260, legacy_boxes: 0, upload_bytes: 0 },
            upload_bytes: 96_000.0,
            valid: true,
        }
    }
}

/// Window of recent frames used for percentiles: about ten seconds at 60 FPS.
const FRAME_WINDOW: usize = 600;

#[derive(Default)]
pub struct PerfCollector {
    frames: VecDeque<f32>,
    critical: VecDeque<f32>,
    cpu: FrameCpu,
    cpu_frames: u32,
    sim: SimTimings,
    sim_ticks: u32,
    upload_bytes: u64,
    pub snapshot: PerfSnapshot,
}

impl PerfCollector {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn frame(&mut self, frame_ms: f32, cpu: FrameCpu, render: RenderFrameStats) {
        if self.frames.len() == FRAME_WINDOW {
            self.frames.pop_front();
        }
        self.frames.push_back(frame_ms);
        if self.critical.len() == FRAME_WINDOW {
            self.critical.pop_front();
        }
        self.critical.push_back(cpu.critical_path_ms());
        self.cpu_frames += 1;
        self.cpu.game_update_ms += cpu.game_update_ms;
        self.cpu.world_apply_ms += cpu.world_apply_ms;
        self.cpu.gpu_upload_prep_ms += cpu.gpu_upload_prep_ms;
        self.cpu.model_prepare_ms += cpu.model_prepare_ms;
        self.cpu.render_encode_ms += cpu.render_encode_ms;
        self.cpu.ui_ms += cpu.ui_ms;
        self.upload_bytes += render.upload_bytes;
    }

    pub fn sim_tick(&mut self, tick: SimTimings) {
        self.sim_ticks += 1;
        self.sim.granular_ms += tick.granular_ms;
        self.sim.machines_ms += tick.machines_ms;
        self.sim.debris_ms += tick.debris_ms;
        self.sim.world_updates_ms += tick.world_updates_ms;
        self.sim.tools_ms += tick.tools_ms;
        self.sim.snapshot_ms += tick.snapshot_ms;
        self.sim.tick_ms += tick.tick_ms;
        self.sim.wait_ms += tick.wait_ms;
    }

    /// Averages everything gathered since the last publish into [`Self::snapshot`].
    pub fn publish(&mut self, gpu: GpuTimings, render: RenderFrameStats) {
        let frames = self.cpu_frames.max(1) as f32;
        let ticks = self.sim_ticks.max(1) as f32;
        self.snapshot = PerfSnapshot {
            frame_ms: percentiles(self.frames.iter().copied()),
            critical_path_ms: percentiles(self.critical.iter().copied()),
            cpu: FrameCpu {
                game_update_ms: self.cpu.game_update_ms / frames,
                world_apply_ms: self.cpu.world_apply_ms / frames,
                gpu_upload_prep_ms: self.cpu.gpu_upload_prep_ms / frames,
                model_prepare_ms: self.cpu.model_prepare_ms / frames,
                render_encode_ms: self.cpu.render_encode_ms / frames,
                ui_ms: self.cpu.ui_ms / frames,
            },
            sim: SimTimings {
                granular_ms: self.sim.granular_ms / ticks,
                machines_ms: self.sim.machines_ms / ticks,
                debris_ms: self.sim.debris_ms / ticks,
                world_updates_ms: self.sim.world_updates_ms / ticks,
                tools_ms: self.sim.tools_ms / ticks,
                snapshot_ms: self.sim.snapshot_ms / ticks,
                tick_ms: self.sim.tick_ms / ticks,
                wait_ms: self.sim.wait_ms / ticks,
            },
            sim_ticks: self.sim_ticks,
            gpu,
            render,
            upload_bytes: self.upload_bytes as f64 / frames as f64,
            valid: true,
        };
        self.cpu = FrameCpu::default();
        self.cpu_frames = 0;
        self.sim = SimTimings::default();
        self.sim_ticks = 0;
        self.upload_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f3_toggle_leaves_benchmark_mode_alone() {
        assert_eq!(ProfilingMode::Off.toggled_f3(), ProfilingMode::F3);
        assert_eq!(ProfilingMode::F3.toggled_f3(), ProfilingMode::Off);
        assert_eq!(ProfilingMode::Benchmark.toggled_f3(), ProfilingMode::Benchmark);
        assert_eq!(ProfilingMode::Benchmark.gpu_timers(), cfg!(debug_assertions));
        assert!(!ProfilingMode::Benchmark.hardware_monitor());
        assert!(!ProfilingMode::Off.gpu_timers() && !ProfilingMode::Off.hardware_monitor());
    }

    #[test]
    fn percentiles_pick_ranked_samples() {
        let p = percentiles((1..=100).map(|v| v as f32));
        assert_eq!((p.p50, p.p95, p.p99, p.max), (51.0, 95.0, 99.0, 100.0));
        assert_eq!(percentiles(std::iter::empty()).max, 0.0);
    }

    #[test]
    fn publish_averages_and_resets() {
        let mut collector = PerfCollector::default();
        for ms in [10.0, 20.0] {
            collector.frame(ms, FrameCpu { render_encode_ms: ms, ..Default::default() }, RenderFrameStats { upload_bytes: 100, ..Default::default() });
        }
        collector.sim_tick(SimTimings { granular_ms: 4.0, ..Default::default() });
        collector.sim_tick(SimTimings { granular_ms: 6.0, ..Default::default() });
        collector.publish(GpuTimings::default(), RenderFrameStats::default());
        assert_eq!(collector.snapshot.cpu.render_encode_ms, 15.0);
        assert_eq!(collector.snapshot.sim.granular_ms, 5.0);
        assert_eq!(collector.snapshot.upload_bytes, 100.0);
        collector.publish(GpuTimings::default(), RenderFrameStats::default());
        assert_eq!(collector.snapshot.sim_ticks, 0);
        assert_eq!(collector.snapshot.cpu.render_encode_ms, 0.0);
    }
}
