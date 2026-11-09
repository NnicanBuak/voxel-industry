//! Loading-screen warm-up: uploads the regions around the spawn to the GPU on the handover
//! thread, with a large per-sync budget, so the first seconds of play do not stall on streaming.
//! Interactive play only: replays, benches and scenarios never go through it.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use vi_render::VoxelRenderer;

use crate::game::Game;

/// Upload budget of one warm-up sync, ms. The thread is off the UI, so this only bounds the
/// granularity of progress updates.
pub const BUDGET_MS: f32 = 60.0;
/// The player is let in after this long even if the queue is not empty, s.
pub const TIME_LIMIT_S: f32 = 12.0;
/// Upper bound of the warmed zone around the spawn, voxels (clipped to the stream range).
pub const RADIUS_VOXELS: f32 = 256.0;
/// Steps without a shorter queue before warm-up gives up.
const STALL_STEPS: u32 = 60;
/// Consecutive empty-queue steps that end warm-up (streaming can queue more right after).
const QUIET_STEPS: u32 = 2;

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Turned off by `--no-warmup`, scenarios and anything that is not interactive play.
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// What warm-up did; stored in the recording header.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WarmupInfo {
    /// Wall time of the warm-up, ms.
    pub ms: f32,
    /// Regions uploaded during it.
    pub regions: u32,
    /// `drained`, `timeout` or `stalled`.
    pub reason: String,
}

/// Why warm-up ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Drained,
    TimedOut,
    Stalled,
}

impl Stop {
    pub fn label(self) -> &'static str {
        match self {
            Stop::Drained => "drained",
            Stop::TimedOut => "timeout",
            Stop::Stalled => "stalled",
        }
    }
}

/// End condition of the warm-up loop; pure so it can be tested without a GPU.
#[derive(Debug, Default)]
pub struct Tracker {
    best: Option<u32>,
    stalled: u32,
    quiet: u32,
}

impl Tracker {
    /// Feeds one step: regions still waiting in the zone and seconds since the start.
    pub fn step(&mut self, remaining: u32, elapsed_s: f32) -> Option<Stop> {
        if remaining == 0 {
            self.quiet += 1;
            if self.quiet >= QUIET_STEPS {
                return Some(Stop::Drained);
            }
        } else {
            self.quiet = 0;
        }
        if elapsed_s >= TIME_LIMIT_S {
            return Some(Stop::TimedOut);
        }
        if self.best.map_or(true, |best| remaining < best) {
            self.best = Some(remaining);
            self.stalled = 0;
        } else {
            self.stalled += 1;
            if remaining > 0 && self.stalled >= STALL_STEPS {
                return Some(Stop::Stalled);
            }
        }
        None
    }
}

/// Progress read by the UI thread.
#[derive(Debug, Default)]
pub struct Progress {
    uploaded: AtomicU32,
    waiting: AtomicU32,
    running: AtomicBool,
}

impl Progress {
    pub fn set(&self, uploaded: u32, waiting: u32) {
        self.uploaded.store(uploaded, Ordering::Relaxed);
        self.waiting.store(waiting, Ordering::Relaxed);
        self.running.store(true, Ordering::Relaxed);
    }

    /// Loading-screen line, or `None` before warm-up has started.
    pub fn text(&self) -> Option<String> {
        if !self.running.load(Ordering::Relaxed) {
            return None;
        }
        let uploaded = self.uploaded.load(Ordering::Relaxed);
        let total = uploaded + self.waiting.load(Ordering::Relaxed);
        Some(format!("Прогреваем мир вокруг посадки… {uploaded}/{total} регионов"))
    }
}

/// Warms the renderer around the camera of `game`; blocks the calling (non-UI) thread.
pub fn run(game: &mut Game, renderer: &mut VoxelRenderer, device: &wgpu::Device, queue: &wgpu::Queue, progress: &Progress) -> WarmupInfo {
    let started = Instant::now();
    let focus = game.render_camera().position;
    renderer.set_stream_budget_floor_ms(Some(BUDGET_MS));
    progress.set(0, 0);
    let mut tracker = Tracker::default();
    let mut regions = 0u32;
    let stop = loop {
        renderer.set_focus(focus);
        renderer.sync(device, queue, &mut game.world);
        let uploaded = renderer.upload_stats().merged_regions;
        regions += uploaded.saturating_sub(renderer.upload_stats().deferred_regions);
        let radius = RADIUS_VOXELS.min(renderer.stream_range());
        let remaining = renderer.waiting_within(radius);
        progress.set(regions, remaining);
        if let Some(stop) = tracker.step(remaining, started.elapsed().as_secs_f32()) {
            break stop;
        }
        if uploaded == 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    renderer.set_stream_budget_floor_ms(None);
    let info = WarmupInfo { ms: started.elapsed().as_secs_f32() * 1000.0, regions, reason: stop.label().to_owned() };
    log::info!("warm-up: {} regions in {:.0} ms ({})", info.regions, info.ms, info.reason);
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ends_after_queue_stays_empty() {
        let mut t = Tracker::default();
        assert_eq!(t.step(5, 0.1), None);
        assert_eq!(t.step(0, 0.2), None, "streaming may queue more right after");
        assert_eq!(t.step(0, 0.3), Some(Stop::Drained));
    }

    #[test]
    fn refill_resets_quiet_counter() {
        let mut t = Tracker::default();
        assert_eq!(t.step(0, 0.1), None);
        assert_eq!(t.step(3, 0.2), None);
        assert_eq!(t.step(0, 0.3), None);
        assert_eq!(t.step(0, 0.4), Some(Stop::Drained));
    }

    #[test]
    fn time_limit_lets_the_player_in() {
        let mut t = Tracker::default();
        assert_eq!(t.step(100, TIME_LIMIT_S - 0.1), None);
        assert_eq!(t.step(90, TIME_LIMIT_S), Some(Stop::TimedOut));
    }

    #[test]
    fn no_progress_ends_warmup() {
        let mut t = Tracker::default();
        let mut end = None;
        for i in 0..200 {
            end = t.step(10, i as f32 * 0.01);
            if end.is_some() {
                break;
            }
        }
        assert_eq!(end, Some(Stop::Stalled));
    }

    #[test]
    fn shrinking_queue_is_not_a_stall() {
        let mut t = Tracker::default();
        for remaining in (1..=500).rev() {
            assert_eq!(t.step(remaining, 1.0), None);
        }
    }

    #[test]
    fn progress_text_waits_for_start() {
        let p = Progress::default();
        assert_eq!(p.text(), None);
        p.set(30, 70);
        assert_eq!(p.text().unwrap(), "Прогреваем мир вокруг посадки… 30/100 регионов");
    }

    #[test]
    fn disabled_flag_round_trips() {
        let before = enabled();
        set_enabled(false);
        assert!(!enabled());
        set_enabled(before);
    }
}
