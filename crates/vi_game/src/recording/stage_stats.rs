//! Stage-0 baseline of the CPU render preparation over a list of frames: warm-up and steady
//! motion are reported apart, with p50/p95/p99/max of the full frame, of the window-thread CPU
//! critical path and of every preparation sub-timing, plus work totals by reason and the
//! resident region counts. Pure functions over recorded metric maps.

use std::collections::BTreeMap;
use std::fmt::Write;

use serde::Serialize;

use super::format::FrameRecord;
use super::report::Pct;
use crate::profiling::percentiles;

/// Warm-up never lasts longer than this many frames: a flight that keeps streaming has no
/// steady state, and calling every frame warm-up would hide the steady numbers.
pub const MAX_WARMUP_FRAMES: usize = 300;
/// Rows of the sub-timing table per phase.
const TOP_TIMINGS: usize = 14;

/// Window-thread stages whose sum is the CPU critical path of a frame.
pub const CRITICAL_PATH_KEYS: [&str; 6] = [
    "cpu.game_update_ms", "cpu.world_apply_ms", "cpu.gpu_upload_prep_ms",
    "cpu.model_prepare_ms", "cpu.render_encode_ms", "cpu.ui_ms",
];

/// Sum of the CPU stages of one metric map; `None` when none of them was recorded.
pub fn critical_path_ms(m: &BTreeMap<String, f32>) -> Option<f32> {
    let mut seen = false;
    let mut sum = 0.0;
    for key in CRITICAL_PATH_KEYS {
        if let Some(v) = m.get(key).filter(|v| v.is_finite()) {
            seen = true;
            sum += v;
        }
    }
    seen.then_some(sum)
}

/// First steady frame: the first frame with an empty streaming queue (nothing deferred, no
/// pyramid job running), after at least one frame and at most [`MAX_WARMUP_FRAMES`]. Recordings
/// without the queue counters count as steady from the start.
pub fn warmup_frames(frames: &[FrameRecord]) -> usize {
    let has_queue = frames.iter().any(|f| f.m.contains_key("upload.deferred_regions"));
    if !has_queue { return 0; }
    let drained = |f: &FrameRecord| {
        f.m.get("upload.deferred_regions").copied().unwrap_or(0.0) == 0.0
            && f.m.get("upload.pyramid_jobs").copied().unwrap_or(0.0) == 0.0
    };
    frames.iter().enumerate().skip(1).find(|(_, f)| drained(f)).map_or(frames.len(), |(i, _)| i).min(MAX_WARMUP_FRAMES).min(frames.len())
}

#[derive(Clone, Debug, Serialize)]
pub struct TimingRow {
    pub key: String,
    pub ms: Pct,
}

/// One phase (warm-up or steady motion).
#[derive(Clone, Debug, Default, Serialize)]
pub struct PhaseStats {
    pub frames: usize,
    pub frame_ms: Pct,
    /// Window-thread CPU: game update, world apply, GPU upload prep, models, encoding and UI.
    pub critical_path_ms: Pct,
    pub upload_prep_ms: Pct,
    /// Preparation sub-timings, largest p95 first.
    pub timings: Vec<TimingRow>,
    /// Sum over the phase of every `work.*` counter (executed / deferred / cancelled by reason).
    pub work_totals: BTreeMap<String, f64>,
    /// Smallest and largest resident region counts seen.
    pub resident: BTreeMap<String, (f32, f32)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StageReport {
    pub warmup_frames: usize,
    pub warmup: PhaseStats,
    pub steady: PhaseStats,
}

fn pct(values: impl Iterator<Item = f32>) -> Pct {
    let p = percentiles(values.filter(|v| v.is_finite()));
    Pct { p50: p.p50, p95: p.p95, p99: p.p99, max: p.max }
}

fn phase(frames: &[FrameRecord]) -> PhaseStats {
    if frames.is_empty() { return PhaseStats::default(); }
    let mut keys: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
    let mut work_totals: BTreeMap<String, f64> = BTreeMap::new();
    let mut resident: BTreeMap<String, (f32, f32)> = BTreeMap::new();
    for f in frames {
        for (k, &v) in &f.m {
            if !v.is_finite() { continue; }
            if k.starts_with("work.") {
                *work_totals.entry(k.clone()).or_default() += f64::from(v);
            } else if k.starts_with("resident.") {
                let e = resident.entry(k.clone()).or_insert((v, v));
                e.0 = e.0.min(v);
                e.1 = e.1.max(v);
            } else if (k.starts_with("prep.") || k.starts_with("upload.") || k.starts_with("rt.")) && k.ends_with("_ms") {
                keys.entry(k.as_str()).or_default().push(v);
            }
        }
    }
    let mut timings: Vec<TimingRow> = keys.into_iter().map(|(k, v)| TimingRow { key: k.to_owned(), ms: pct(v.into_iter()) }).collect();
    timings.sort_by(|a, b| b.ms.p95.total_cmp(&a.ms.p95));
    timings.truncate(TOP_TIMINGS);
    PhaseStats {
        frames: frames.len(),
        frame_ms: pct(frames.iter().map(|f| f.frame_ms)),
        critical_path_ms: pct(frames.iter().filter_map(|f| critical_path_ms(&f.m))),
        upload_prep_ms: pct(frames.iter().filter_map(|f| f.m.get("cpu.gpu_upload_prep_ms").copied())),
        timings,
        work_totals,
        resident,
    }
}

/// Splits `frames` into warm-up and steady motion and summarizes both.
pub fn analyze_stages(frames: &[FrameRecord]) -> StageReport {
    let split = warmup_frames(frames);
    StageReport { warmup_frames: split, warmup: phase(&frames[..split]), steady: phase(&frames[split..]) }
}

impl StageReport {
    pub fn text(&self) -> String {
        let mut s = String::from("\n### Базовые замеры CPU-подготовки (прогрев и стабильный режим раздельно)\n");
        let _ = writeln!(s, "Прогрев = кадры до пустой очереди загрузки (не больше {MAX_WARMUP_FRAMES}); здесь {} кадров.", self.warmup_frames);
        for (name, p) in [("Прогрев", &self.warmup), ("Стабильное движение", &self.steady)] {
            if p.frames == 0 {
                let _ = writeln!(s, "\n**{name}:** кадров нет.");
                continue;
            }
            let row = |label: &str, v: Pct| format!("{label} p50 {:.2} · p95 {:.2} · p99 {:.2} · max {:.2}", v.p50, v.p95, v.p99, v.max);
            let _ = writeln!(s, "\n**{name}** ({} кадров), мс", p.frames);
            let _ = writeln!(s, "- {}", row("полный кадр", p.frame_ms));
            let _ = writeln!(s, "- {}", row("CPU critical path", p.critical_path_ms));
            let _ = writeln!(s, "- {}", row("GPU Upload Prep", p.upload_prep_ms));
            for t in &p.timings {
                let _ = writeln!(s, "  - {}: p50 {:.2} · p95 {:.2} · p99 {:.2} · max {:.2}", t.key, t.ms.p50, t.ms.p95, t.ms.p99, t.ms.max);
            }
            if !p.resident.is_empty() {
                let parts: Vec<String> = p.resident.iter().map(|(k, (lo, hi))| format!("{} {lo:.0}…{hi:.0}", k.trim_start_matches("resident."))).collect();
                let _ = writeln!(s, "- резидентные регионы: {}", parts.join(" · "));
            }
            // Work totals: one line per kind, reasons with non-zero totals.
            for kind in ["executed", "deferred", "cancelled"] {
                let prefix = format!("work.{kind}.");
                let parts: Vec<String> = p.work_totals.iter().filter(|(k, v)| k.starts_with(&prefix) && **v > 0.0)
                    .map(|(k, v)| format!("{} {:.0}", k.trim_start_matches(&prefix), v)).collect();
                if !parts.is_empty() {
                    let _ = writeln!(s, "- работа ({kind}): {}", parts.join(" · "));
                }
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::Tool;
    use glam::Vec3;

    fn frame(i: u64, frame_ms: f32, m: &[(&str, f32)]) -> FrameRecord {
        FrameRecord {
            i, t_s: i as f64 / 60.0, tick: 0, frame_ms, pos: Vec3::ZERO, fwd: Vec3::X, up: Vec3::Y, fov_y: 1.0,
            yaw_deg: 0.0, pitch_deg: 0.0, feet: Vec3::ZERO, alt_m: 0.0, noclip: true, grounded: false,
            tool: Tool::Empty, lmb: false, rmb: false,
            m: m.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect(),
        }
    }

    #[test]
    fn critical_path_sums_window_thread_cpu_stages_only() {
        let m: BTreeMap<String, f32> = [("cpu.game_update_ms", 1.0), ("cpu.gpu_upload_prep_ms", 4.0), ("cpu.ui_ms", 0.5), ("gpu.world_ms", 99.0), ("sim.tick_ms", 50.0)]
            .into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
        assert_eq!(critical_path_ms(&m), Some(5.5));
        assert_eq!(critical_path_ms(&BTreeMap::new()), None);
    }

    #[test]
    fn warmup_ends_at_the_first_drained_queue() {
        let frames: Vec<_> = (0..10).map(|i| {
            let deferred = if i < 4 { 50.0 } else { 0.0 };
            frame(i, 10.0, &[("upload.deferred_regions", deferred), ("upload.pyramid_jobs", 0.0)])
        }).collect();
        assert_eq!(warmup_frames(&frames), 4);
        // No queue counters: everything is steady.
        let bare: Vec<_> = (0..5).map(|i| frame(i, 10.0, &[])).collect();
        assert_eq!(warmup_frames(&bare), 0);
        // A queue that never drains stops counting as warm-up after the cap.
        let busy: Vec<_> = (0..500).map(|i| frame(i, 10.0, &[("upload.deferred_regions", 9.0)])).collect();
        assert_eq!(warmup_frames(&busy), MAX_WARMUP_FRAMES);
    }

    #[test]
    fn phases_report_percentiles_and_sum_work_separately() {
        let mut frames = Vec::new();
        for i in 0..110u64 {
            let warm = i < 10;
            frames.push(frame(i, if warm { 100.0 } else { 10.0 + (i % 10) as f32 }, &[
                ("upload.deferred_regions", if warm { 30.0 } else { 0.0 }),
                ("cpu.gpu_upload_prep_ms", if warm { 80.0 } else { 2.0 }),
                ("cpu.render_encode_ms", 1.0),
                ("upload.update_ms", if warm { 40.0 } else { (i % 100) as f32 }),
                ("work.executed.visible-demand", if warm { 5.0 } else { 1.0 }),
                ("work.deferred.visible-demand", if warm { 25.0 } else { 0.0 }),
                ("resident.exact", i as f32),
            ]));
        }
        let r = analyze_stages(&frames);
        assert_eq!((r.warmup_frames, r.warmup.frames, r.steady.frames), (10, 10, 100));
        assert_eq!(r.warmup.frame_ms.p50, 100.0);
        assert_eq!(r.warmup.critical_path_ms.max, 81.0);
        assert_eq!(r.steady.critical_path_ms.p50, 3.0);
        assert!(r.steady.frame_ms.max <= 19.0 && r.steady.frame_ms.p99 <= r.steady.frame_ms.max);
        assert_eq!(r.warmup.work_totals["work.executed.visible-demand"], 50.0);
        assert_eq!(r.steady.work_totals["work.executed.visible-demand"], 100.0);
        assert_eq!(r.warmup.work_totals["work.deferred.visible-demand"], 250.0);
        assert_eq!(r.steady.work_totals["work.deferred.visible-demand"], 0.0);
        assert_eq!(r.steady.resident["resident.exact"], (10.0, 109.0));
        // Update timing ranks first in the warm-up table by p95.
        assert_eq!(r.warmup.timings[0].key, "upload.update_ms");
        let text = r.text();
        assert!(text.contains("Прогрев") && text.contains("Стабильное движение") && text.contains("CPU critical path"), "{text}");
        assert!(text.contains("работа (executed): visible-demand 50"));
    }

    #[test]
    fn empty_recordings_do_not_panic() {
        let r = analyze_stages(&[]);
        assert_eq!((r.warmup.frames, r.steady.frames), (0, 0));
        assert!(r.text().contains("кадров нет"));
    }
}
