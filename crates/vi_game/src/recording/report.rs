//! Profiling report over a list of frames (recorded or replayed): the slowest frames and what
//! they spent time on, which timings grow, and how frame time relates to where the player was,
//! how fast the camera moved and turned, and what the player was doing.

use std::collections::BTreeMap;
use std::fmt::Write;

use serde::Serialize;

use super::format::FrameRecord;
use crate::profiling::{percentiles, SimTimings};

const TOP_FRAMES: usize = 10;
const TOP_ROWS: usize = 8;
/// Slow frames closer than this belong to one episode, seconds.
const EPISODE_GAP_S: f64 = 0.5;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Pct {
    pub p50: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
}

fn pct(values: impl Iterator<Item = f32>) -> Pct {
    let p = percentiles(values);
    Pct { p50: p.p50, p95: p.p95, p99: p.p99, max: p.max }
}

/// A timing and its value in one frame, next to its typical value.
#[derive(Clone, Debug, Serialize)]
pub struct Part {
    pub key: String,
    pub ms: f32,
    pub median_ms: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlowFrame {
    pub i: u64,
    pub t_s: f64,
    pub tick: u64,
    pub frame_ms: f32,
    pub speed_m_s: f32,
    pub turn_deg_s: f32,
    pub alt_m: f32,
    pub tool: String,
    pub buttons: String,
    /// Timings with the largest excess over their median, biggest first.
    pub top: Vec<Part>,
}

/// Slow frames close together in time.
#[derive(Clone, Debug, Serialize)]
pub struct Episode {
    pub t_start_s: f64,
    pub t_end_s: f64,
    pub frames: usize,
    pub max_ms: f32,
    pub mean_speed_m_s: f32,
    pub alt_min_m: f32,
    pub alt_max_m: f32,
    pub tools: Vec<String>,
}

/// A timing that is larger in slow frames than in the rest.
#[derive(Clone, Debug, Serialize)]
pub struct Cause {
    pub key: String,
    pub slow_mean: f32,
    pub normal_mean: f32,
    /// Part of the extra frame time that this timing accounts for (may exceed 1 for nested timings).
    pub share: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Growth {
    pub key: String,
    pub first_third: f32,
    pub last_third: f32,
    pub per_minute: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Corr {
    pub target: String,
    pub with: String,
    pub r: f32,
    pub n: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Group {
    pub name: String,
    pub frames: usize,
    pub frame_ms: Pct,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub label: String,
    pub frames: usize,
    /// Intervals from one window frame acquisition to the next, aligned to preceding CPU work.
    pub presented_intervals: bool,
    pub duration_s: f64,
    pub frame_ms: Pct,
    pub slow_threshold_ms: f32,
    pub slow_frames: Vec<SlowFrame>,
    pub episodes: Vec<Episode>,
    pub causes: Vec<Cause>,
    pub growing_timings: Vec<Growth>,
    pub growing_counters: Vec<Growth>,
    pub correlations: Vec<Corr>,
    pub by_tool: Vec<Group>,
    pub by_action: Vec<Group>,
    /// Warm-up and steady-motion baseline of the CPU render preparation.
    pub stages: super::stage_stats::StageReport,
}

/// Per-frame values derived from consecutive frames.
struct Derived {
    speed_m_s: Vec<f32>,
    turn_deg_s: Vec<f32>,
    climb_m_s: Vec<f32>,
}

fn derive(frames: &[FrameRecord]) -> Derived {
    let n = frames.len();
    let (mut speed, mut turn, mut climb) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    for i in 1..n {
        let (a, b) = (&frames[i - 1], &frames[i]);
        let dt = (b.t_s - a.t_s) as f32;
        if dt <= 1e-4 { continue; }
        speed[i] = (b.pos - a.pos).length() * voxel_m / dt;
        let cos = a.fwd.normalize_or_zero().dot(b.fwd.normalize_or_zero()).clamp(-1.0, 1.0);
        turn[i] = cos.acos().to_degrees() / dt;
        climb[i] = (b.alt_m - a.alt_m) / dt;
    }
    Derived { speed_m_s: speed, turn_deg_s: turn, climb_m_s: climb }
}

fn series(frames: &[FrameRecord], key: &str) -> Vec<f32> {
    frames.iter().map(|f| if key == "frame_ms" { f.frame_ms } else { f.m.get(key).copied().unwrap_or(f32::NAN) }).collect()
}

fn median(values: &[f32]) -> f32 {
    percentiles(values.iter().copied().filter(|v| v.is_finite())).p50
}

fn mean(values: impl Iterator<Item = f32>) -> f32 {
    let (sum, n) = values.filter(|v| v.is_finite()).fold((0.0, 0), |(s, n), v| (s + v, n + 1));
    if n == 0 { 0.0 } else { sum / n as f32 }
}

pub fn pearson(a: &[f32], b: &[f32]) -> Option<(f32, usize)> {
    let pairs: Vec<(f64, f64)> = a.iter().zip(b).filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (f64::from(*x), f64::from(*y))).collect();
    let n = pairs.len();
    if n < 8 { return None; }
    let (mx, my) = (pairs.iter().map(|p| p.0).sum::<f64>() / n as f64, pairs.iter().map(|p| p.1).sum::<f64>() / n as f64);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in pairs {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx).powi(2);
        syy += (y - my).powi(2);
    }
    (sxx > 1e-12 && syy > 1e-12).then(|| ((sxy / (sxx * syy).sqrt()) as f32, n))
}

fn slope_per_minute(t: &[f64], v: &[f32]) -> f32 {
    let pts: Vec<(f64, f64)> = t.iter().zip(v).filter(|(_, v)| v.is_finite()).map(|(t, v)| (*t, f64::from(*v))).collect();
    let n = pts.len() as f64;
    if n < 3.0 { return 0.0; }
    let (mt, mv) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    let (num, den) = pts.iter().fold((0.0, 0.0), |(a, b), (t, v)| (a + (t - mt) * (v - mv), b + (t - mt).powi(2)));
    if den < 1e-9 { 0.0 } else { (num / den * 60.0) as f32 }
}

/// Timings are keys ending in `_ms`; the worker's idle time is not a cost.
fn is_timing(key: &str) -> bool {
    key.ends_with("_ms") && key != "sim.wait_ms"
}

fn buttons(f: &FrameRecord) -> &'static str {
    match (f.lmb, f.rmb) { (true, true) => "LMB+RMB", (true, false) => "LMB", (false, true) => "RMB", _ => "none" }
}

fn groups<'a>(frames: &'a [FrameRecord], key: impl Fn(&'a FrameRecord) -> String) -> Vec<Group> {
    let mut map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for f in frames { map.entry(key(f)).or_default().push(f.frame_ms); }
    let mut rows: Vec<Group> = map.into_iter()
        .map(|(name, v)| Group { name, frames: v.len(), frame_ms: pct(v.into_iter()) }).collect();
    rows.sort_by(|a, b| b.frame_ms.p95.total_cmp(&a.frame_ms.p95));
    rows
}

/// Analyzes `frames` in recorded order.
pub fn analyze(label: &str, frames: &[FrameRecord]) -> Report {
    analyze_impl(label, frames, false)
}

/// The interactive frame clock is sampled just after swapchain acquisition. Row N contains
/// CPU work for N, but its frame_ms is the interval ending at N, including the preceding
/// frame. Align each observed interval to the work that preceded it. The first interval
/// may start before recording, and the final row has no observed following interval.
pub fn analyze_presented(label: &str, frames: &[FrameRecord]) -> Report {
    let aligned: Vec<_> = frames.windows(2).filter_map(|pair| {
        let (previous, next) = (&pair[0], &pair[1]);
        if previous.i.checked_add(1) != Some(next.i) || !next.frame_ms.is_finite() || next.frame_ms <= 0.0 {
            return None;
        }
        let mut frame = previous.clone();
        frame.frame_ms = next.frame_ms;
        if super::stage_stats::CRITICAL_PATH_KEYS.iter().all(|key| frame.m.get(*key).is_some_and(|v| v.is_finite())) {
            if let Some(cpu) = super::stage_stats::critical_path_ms(&frame.m) {
                // Not a GPU or present timer: also includes uninstrumented CPU and scheduling.
                frame.m.insert("frame.unattributed_ms".into(), (frame.frame_ms - cpu).max(0.0));
            }
        }
        Some(frame)
    }).collect();
    let mut report = analyze_impl(label, &aligned, true);
    report.duration_s = frames.last().map_or(0.0, |f| f.t_s);
    report
}

fn analyze_impl(label: &str, frames: &[FrameRecord], presented_intervals: bool) -> Report {
    // GPU timestamps and finished worker ticks are asynchronous; their latest observed values
    // are useful context but not components of this exact window interval.
    let attributable = |key: &str| is_timing(key)
        && (!presented_intervals || (!key.starts_with("gpu.") && !key.starts_with("sim.")));
    let n = frames.len();
    let times = series(frames, "frame_ms");
    let frame_ms = pct(times.iter().copied());
    let slow_threshold_ms = frame_ms.p95.max(frame_ms.p50 * 2.0);
    let derived = derive(frames);
    let t: Vec<f64> = frames.iter().map(|f| f.t_s).collect();
    let mut keys: Vec<&String> = frames.iter().flat_map(|f| f.m.keys()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    keys.sort();
    let all: BTreeMap<&str, Vec<f32>> = keys.iter().map(|k| (k.as_str(), series(frames, k))).collect();
    let medians: BTreeMap<&str, f32> = all.iter().map(|(k, v)| (*k, median(v))).collect();

    // Slowest frames and their biggest timing excesses.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| times[b].total_cmp(&times[a]));
    let slow_frames = order.iter().take(TOP_FRAMES).map(|&i| {
        let f = &frames[i];
        let mut top: Vec<Part> = all.iter().filter(|(k, _)| attributable(k)).filter_map(|(k, v)| {
            let ms = v[i];
            ms.is_finite().then(|| Part { key: (*k).to_owned(), ms, median_ms: medians[k] })
        }).collect();
        top.sort_by(|a, b| (b.ms - b.median_ms).total_cmp(&(a.ms - a.median_ms)));
        top.truncate(6);
        SlowFrame {
            i: f.i, t_s: f.t_s, tick: f.tick, frame_ms: f.frame_ms, speed_m_s: derived.speed_m_s[i],
            turn_deg_s: derived.turn_deg_s[i], alt_m: f.alt_m, tool: format!("{:?}", f.tool), buttons: buttons(f).into(), top,
        }
    }).collect();

    // Episodes of slow frames.
    let mut episodes: Vec<Episode> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let close = |current: &mut Vec<usize>, episodes: &mut Vec<Episode>| {
        if current.is_empty() { return; }
        let fs: Vec<&FrameRecord> = current.iter().map(|&i| &frames[i]).collect();
        let mut tools: Vec<String> = fs.iter().map(|f| format!("{:?}", f.tool)).collect();
        tools.sort();
        tools.dedup();
        episodes.push(Episode {
            t_start_s: fs[0].t_s, t_end_s: fs[fs.len() - 1].t_s, frames: fs.len(),
            max_ms: fs.iter().map(|f| f.frame_ms).fold(0.0, f32::max),
            mean_speed_m_s: mean(current.iter().map(|&i| derived.speed_m_s[i])),
            alt_min_m: fs.iter().map(|f| f.alt_m).fold(f32::INFINITY, f32::min),
            alt_max_m: fs.iter().map(|f| f.alt_m).fold(f32::NEG_INFINITY, f32::max), tools,
        });
        current.clear();
    };
    for i in 0..n {
        if times[i] < slow_threshold_ms { continue; }
        if current.last().is_some_and(|&last| frames[i].t_s - frames[last].t_s > EPISODE_GAP_S) {
            close(&mut current, &mut episodes);
        }
        current.push(i);
    }
    close(&mut current, &mut episodes);
    episodes.sort_by(|a, b| b.max_ms.total_cmp(&a.max_ms));
    episodes.truncate(TOP_ROWS);

    // What is larger in slow frames.
    let slow: Vec<usize> = (0..n).filter(|&i| times[i] >= slow_threshold_ms).collect();
    let normal: Vec<usize> = (0..n).filter(|&i| times[i] < slow_threshold_ms).collect();
    let extra = mean(slow.iter().map(|&i| times[i])) - mean(normal.iter().map(|&i| times[i]));
    let mut causes: Vec<Cause> = Vec::new();
    if !slow.is_empty() && !normal.is_empty() && extra > 0.0 {
        causes = all.iter().filter(|(k, _)| attributable(k)).map(|(k, v)| {
            let (s, nm) = (mean(slow.iter().map(|&i| v[i])), mean(normal.iter().map(|&i| v[i])));
            Cause { key: (*k).to_owned(), slow_mean: s, normal_mean: nm, share: (s - nm) / extra }
        }).filter(|c| c.share > 0.02).collect();
        causes.sort_by(|a, b| b.share.total_cmp(&a.share));
        causes.truncate(TOP_ROWS);
    }

    // Growth between the first and last third of the recording.
    let third = (n / 3).max(1);
    let mut growing_timings = Vec::new();
    let mut growing_counters = Vec::new();
    if n >= 9 {
        for (k, v) in &all {
            let (a, b) = (mean(v[..third].iter().copied()), mean(v[n - third..].iter().copied()));
            let row = Growth { key: (*k).to_owned(), first_third: a, last_third: b, per_minute: slope_per_minute(&t, v) };
            if is_timing(k) && b - a >= 0.05 && b >= a * 1.2 { growing_timings.push(row); }
            else if !is_timing(k) && b - a >= 5.0 && b >= a * 1.5 { growing_counters.push(row); }
        }
        let by_gain = |a: &Growth, b: &Growth| (b.last_third - b.first_third).total_cmp(&(a.last_third - a.first_third));
        growing_timings.sort_by(by_gain);
        growing_counters.sort_by(by_gain);
        growing_timings.truncate(TOP_ROWS);
        growing_counters.truncate(TOP_ROWS);
    }

    // Correlations of frame time and upload prep with pose, motion and actions.
    let flag = |f: fn(&FrameRecord) -> bool| -> Vec<f32> { frames.iter().map(|x| f32::from(u8::from(f(x)))).collect() };
    let altitude: Vec<f32> = frames.iter().map(|f| f.alt_m).collect();
    let abs_climb: Vec<f32> = derived.climb_m_s.iter().map(|v| v.abs()).collect();
    let causes_of: [(&str, &Vec<f32>); 2] = [("frame_ms", &times), ("cpu.gpu_upload_prep_ms", all.get("cpu.gpu_upload_prep_ms").unwrap_or(&times))];
    let motion: Vec<(&str, Vec<f32>)> = vec![
        ("speed_m_s", derived.speed_m_s.clone()), ("turn_deg_s", derived.turn_deg_s.clone()), ("altitude_m", altitude),
        ("climb_m_s (abs)", abs_climb), ("LMB held", flag(|f| f.lmb)), ("RMB held", flag(|f| f.rmb)),
        ("grounded", flag(|f| f.grounded)), ("noclip", flag(|f| f.noclip)),
    ];
    let mut correlations = Vec::new();
    for (target, values) in causes_of {
        if target != "frame_ms" && !all.contains_key(target) { continue; }
        let mut rows: Vec<Corr> = motion.iter().filter_map(|(name, v)| {
            pearson(values, v).map(|(r, n)| Corr { target: target.into(), with: (*name).into(), r, n })
        }).collect();
        if target == "frame_ms" {
            rows.extend(all.iter().filter(|(k, _)| is_timing(k)).filter_map(|(k, v)| {
                pearson(values, v).map(|(r, n)| Corr { target: target.into(), with: (*k).into(), r, n })
            }));
        }
        rows.retain(|c| c.r.abs() >= 0.2);
        rows.sort_by(|a, b| b.r.abs().total_cmp(&a.r.abs()));
        rows.truncate(TOP_ROWS);
        correlations.extend(rows);
    }

    Report {
        label: label.into(), frames: n, presented_intervals, duration_s: frames.last().map_or(0.0, |f| f.t_s), frame_ms, slow_threshold_ms,
        slow_frames, episodes, causes, growing_timings, growing_counters, correlations,
        by_tool: groups(frames, |f| format!("{:?}", f.tool)),
        by_action: groups(frames, |f| buttons(f).to_owned()),
        stages: super::stage_stats::analyze_stages(frames),
    }
}

impl Report {
    pub fn text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "## Профиль кадров: {}", self.label);
        if self.frames == 0 {
            s.push_str("Кадров нет.\n");
            return s;
        }
        if self.presented_intervals {
            let _ = writeln!(s, "Интервалы между захватами кадров сопоставлены с предыдущей работой CPU; первый и последний неполные интервалы исключены. frame.unattributed_ms — ожидание или незамеренная работа, не доказательство задержки GPU. GPU и симуляция асинхронны; корреляции не доказывают причину.");
        }
        let p = self.frame_ms;
        let _ = writeln!(s, "{} кадров, {:.1} с; кадр p50 {:.1} · p95 {:.1} · p99 {:.1} · max {:.1} мс; медленный = от {:.1} мс\n",
            self.frames, self.duration_s, p.p50, p.p95, p.p99, p.max, self.slow_threshold_ms);
        let _ = writeln!(s, "### Самые медленные кадры");
        for f in &self.slow_frames {
            let _ = writeln!(s, "- #{} t={:.2}с тик {} — **{:.1} мс**; скорость {:.1} м/с, поворот {:.0}°/с, высота {:.1} м, {} [{}]",
                f.i, f.t_s, f.tick, f.frame_ms, f.speed_m_s, f.turn_deg_s, f.alt_m, f.tool, f.buttons);
            let parts: Vec<String> = f.top.iter().map(|p| format!("{} {:.1} (обычно {:.1})", p.key, p.ms, p.median_ms)).collect();
            if !parts.is_empty() {
                let _ = writeln!(s, "  {}", parts.join("; "));
            }
        }
        if !self.episodes.is_empty() {
            let _ = writeln!(s, "\n### Всплески (серии медленных кадров)");
            for e in &self.episodes {
                let _ = writeln!(s, "- {:.1}–{:.1} с: {} кадров, max {:.1} мс; скорость {:.1} м/с, высота {:.1}…{:.1} м; инструменты: {}",
                    e.t_start_s, e.t_end_s, e.frames, e.max_ms, e.mean_speed_m_s, e.alt_min_m, e.alt_max_m, e.tools.join(", "));
            }
        }
        if !self.causes.is_empty() {
            let _ = writeln!(s, "\n### Что растёт в медленных кадрах (доля лишнего времени)");
            for c in &self.causes {
                let _ = writeln!(s, "- {}: {:.1} мс против {:.1} (доля {:.0}%)", c.key, c.slow_mean, c.normal_mean, c.share * 100.0);
            }
        }
        for (title, rows) in [("Растущие тайминги (первая треть → последняя)", &self.growing_timings), ("Растущие счётчики", &self.growing_counters)] {
            if rows.is_empty() { continue; }
            let _ = writeln!(s, "\n### {title}");
            for g in rows {
                let _ = writeln!(s, "- {}: {:.2} → {:.2} ({:+.2} в минуту)", g.key, g.first_third, g.last_third, g.per_minute);
            }
        }
        if !self.correlations.is_empty() {
            let _ = writeln!(s, "\n### Корреляция (Пирсон r, |r| ≥ 0.2)");
            for c in &self.correlations {
                let _ = writeln!(s, "- {} ~ {}: r = {:+.2} (n = {})", c.target, c.with, c.r, c.n);
            }
        }
        for (title, rows) in [("По инструментам", &self.by_tool), ("По действию мыши", &self.by_action)] {
            if rows.len() < 2 { continue; }
            let _ = writeln!(s, "\n### {title}");
            for g in rows {
                let _ = writeln!(s, "- {}: {} кадров, p50 {:.1} · p95 {:.1} · max {:.1} мс", g.name, g.frames, g.frame_ms.p50, g.frame_ms.p95, g.frame_ms.max);
            }
        }
        s.push_str(&self.stages.text());
        s
    }
}

/// Worker tick timings of a replay.
#[derive(Clone, Debug, Serialize)]
pub struct TickReport {
    pub ticks: usize,
    pub tick_ms: Pct,
    /// Mean per subsystem, ms.
    pub mean_ms: BTreeMap<String, f32>,
    /// Slowest ticks: 1-based tick number and its time with the biggest subsystem.
    pub slowest: Vec<(usize, f32, String)>,
}

pub fn analyze_ticks(timings: &[SimTimings]) -> TickReport {
    let parts = |t: &SimTimings| [
        ("granular", t.granular_ms), ("machines", t.machines_ms), ("debris", t.debris_ms),
        ("world_updates", t.world_updates_ms), ("tools", t.tools_ms), ("snapshot", t.snapshot_ms),
    ];
    let mut mean_ms = BTreeMap::new();
    for (index, (name, _)) in parts(&SimTimings::default()).into_iter().enumerate() {
        mean_ms.insert(name.to_owned(), mean(timings.iter().map(|t| parts(t)[index].1)));
    }
    let mut order: Vec<usize> = (0..timings.len()).collect();
    order.sort_by(|&a, &b| timings[b].tick_ms.total_cmp(&timings[a].tick_ms));
    let slowest = order.iter().take(5).map(|&i| {
        let biggest = parts(&timings[i]).into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).map_or("-", |p| p.0);
        (i + 1, timings[i].tick_ms, biggest.to_owned())
    }).collect();
    TickReport { ticks: timings.len(), tick_ms: pct(timings.iter().map(|t| t.tick_ms)), mean_ms, slowest }
}

impl TickReport {
    pub fn text(&self) -> String {
        let mut s = String::from("## Тики симуляции (воспроизведение)\n");
        if self.ticks == 0 {
            s.push_str("Тиков нет.\n");
            return s;
        }
        let p = self.tick_ms;
        let _ = writeln!(s, "{} тиков; p50 {:.2} · p95 {:.2} · max {:.2} мс", self.ticks, p.p50, p.p95, p.max);
        let parts: Vec<String> = self.mean_ms.iter().map(|(k, v)| format!("{k} {v:.2}")).collect();
        let _ = writeln!(s, "Среднее по подсистемам, мс: {}", parts.join(" · "));
        let slow: Vec<String> = self.slowest.iter().map(|(n, ms, what)| format!("тик {n}: {ms:.2} мс ({what})")).collect();
        let _ = writeln!(s, "Самые медленные: {}", slow.join("; "));
        s
    }
}

/// What a world recording saw: peaks and means of every counter of the per-tick `sim` events,
/// and the messages of the game.
pub fn events_summary(events: &[super::format::EventRecord]) -> String {
    let mut s = String::new();
    if events.is_empty() { return s; }
    let sim: Vec<_> = events.iter().filter(|e| e.kind == "sim").collect();
    let _ = writeln!(s, "## События мира
{} событий состояния ({} тиков с результатом)", events.len(), sim.len());
    let mut keys: Vec<&String> = sim.iter().flat_map(|e| e.v.keys()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    keys.retain(|k| k.as_str() != "tick_id");
    for key in keys {
        let values: Vec<f32> = sim.iter().filter_map(|e| e.v.get(key)).map(|v| *v as f32).collect();
        let peak = values.iter().copied().fold(0.0, f32::max);
        if peak > 0.0 {
            let _ = writeln!(s, "- {key}: среднее {:.1}, максимум {:.1}", mean(values.iter().copied()), peak);
        }
    }
    let messages: Vec<&str> = events.iter().filter(|e| e.kind == "message").filter_map(|e| e.text.as_deref()).collect();
    if !messages.is_empty() {
        let _ = writeln!(s, "Сообщения игры: {}", messages.join(" | "));
    }
    s
}


#[cfg(test)]
mod presentation_tests {
    use super::*;
    use crate::tools::Tool;
    use glam::Vec3;

    fn frame(i: u64, interval: f32, cpu: f32) -> FrameRecord {
        FrameRecord {
            i, t_s: i as f64 / 60.0, tick: 0, frame_ms: interval,
            pos: Vec3::ZERO, fwd: Vec3::Z, up: Vec3::Y, fov_y: 1.0,
            yaw_deg: 0.0, pitch_deg: 0.0, feet: Vec3::ZERO, alt_m: 0.0,
            noclip: false, grounded: true, tool: Tool::Empty, lmb: false, rmb: false,
            m: [("cpu.gpu_upload_prep_ms".into(), cpu), ("gpu.world_ms".into(), 5.0)].into_iter().collect(),
        }
    }

    #[test]
    fn presentation_spike_is_attributed_to_preceding_cpu_frame() {
        let frames: Vec<_> = (0..20).map(|i| frame(i, if i == 9 { 90.0 } else { 10.0 }, if i == 8 { 80.0 } else { 1.0 })).collect();
        let r = analyze_presented("window", &frames);
        assert!(r.presented_intervals);
        assert_eq!(r.frames, 19);
        assert_eq!(r.slow_frames[0].i, 8);
        assert_eq!(r.slow_frames[0].frame_ms, 90.0);
        assert_eq!(r.slow_frames[0].top[0].key, "cpu.gpu_upload_prep_ms");
        assert_eq!(r.causes[0].key, "cpu.gpu_upload_prep_ms");
        assert!(!r.slow_frames[0].top.iter().any(|t| t.key.starts_with("gpu.")));
        assert_eq!(analyze("offscreen", &frames).slow_frames[0].i, 9);
        assert_eq!(analyze_presented("empty", &[]).frames, 0);
        assert_eq!(analyze_presented("one", &frames[..1]).frames, 0);
    }
}
