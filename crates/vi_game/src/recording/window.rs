//! Visible replay (`--replay-window`): the normal game window and render chain play a recording
//! back as a benchmark. Input is off; each window frame shows the next recorded camera pose after
//! the recorded ticks up to it were fed to the real simulation worker. The report is printed to
//! stdout (the F6 menu redirects it to a file) when the recording ends or Esc is pressed.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use egui::{Align2, Color32, RichText};
use vi_core::determinism::SIMULATION_RULES_VERSION;
use vi_render::VoxelRenderer;

use super::format::{FrameRecord, Mode, Recording};
use super::metrics::{self, Metrics};
use super::recorder::frame_record;
use super::replay::{self, HashTracker};
use super::report;
use super::store;
use crate::game::Game;
use crate::profiling::{FrameCpu, SimTimings};

/// Frames of the first pose drawn before measuring, at most (world and RT builds settle).
const WARMUP_MAX_FRAMES: u32 = 600;
/// Consecutive frames without uploads that end the warm-up.
const WARMUP_QUIET_FRAMES: u32 = 3;

/// Whether `args` ask for the visible replay.
pub fn requested(args: &[String]) -> bool {
    args.iter().any(|a| a == "--replay-window")
}

/// Loads the recording named by `--replay-window <file|name>` and checks it can be replayed.
pub fn load(args: &[String]) -> Result<(Recording, PathBuf)> {
    let at = args.iter().position(|a| a == "--replay-window").context("--replay-window")?;
    let target = args.get(at + 1).context("--replay-window needs a recording name or file")?;
    if let Some(extra) = args.iter().enumerate().find(|(i, _)| *i != at && *i != at + 1).map(|(_, a)| a) {
        bail!("unknown option {extra}\n{}", super::cli::USAGE);
    }
    let mut path = PathBuf::from(target);
    if !path.is_file() {
        let candidate = store::recording_path(&store::recordings_dir()?, target);
        if candidate.is_file() { path = candidate; }
    }
    let recording = Recording::load(&path)?;
    let header = &recording.header;
    if header.rules_version != SIMULATION_RULES_VERSION {
        bail!(
            "recorded under simulation rules v{} (game commit {}); this build has v{SIMULATION_RULES_VERSION}. \
             Check out that commit to replay it",
            header.rules_version, header.git_commit
        );
    }
    Ok((recording, path))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The first pose is drawn until the world and ray tracing structures are ready.
    Warmup,
    Running,
    Finished,
}

/// Feeds a recording into the live game, one recorded frame per window frame.
pub struct ReplayDriver {
    recording: Recording,
    path: PathBuf,
    tracker: HashTracker,
    phase: Phase,
    warm_frames: u32,
    quiet_frames: u32,
    next_cmd: usize,
    next_frame: usize,
    /// Recorded frame being shown; becomes a measured frame in `record_frame`.
    pending: Option<usize>,
    tick_timings: Vec<SimTimings>,
    sim_since_frame: Vec<SimTimings>,
    frames: Vec<FrameRecord>,
    /// Time the last frame spent feeding ticks to the worker; the next frame time includes it.
    last_step_ms: f32,
    started: Instant,
    /// Remark for the report and the overlay (ray tracing unavailable, …).
    pub notes: Vec<String>,
    adapter: String,
    summary: Option<String>,
    interrupted: bool,
}

impl ReplayDriver {
    pub fn new(recording: Recording, path: PathBuf) -> Self {
        Self {
            recording, path, tracker: HashTracker::default(), phase: Phase::Warmup, warm_frames: 0, quiet_frames: 0,
            next_cmd: 0, next_frame: 0, pending: None, tick_timings: Vec::new(), sim_since_frame: Vec::new(), frames: Vec::new(),
            last_step_ms: 0.0, started: Instant::now(), notes: Vec::new(), adapter: String::new(), summary: None, interrupted: false,
        }
    }

    pub fn set_adapter(&mut self, name: String) {
        self.adapter = name;
    }

    fn camera(frame: &FrameRecord) -> vi_render::Camera {
        vi_render::Camera { position: frame.pos, forward: frame.fwd, up: frame.up, fov_y: frame.fov_y }
    }

    fn step_to(&mut self, game: &mut Game, tick: usize) -> Result<()> {
        let tick = tick.min(self.recording.commands.len());
        while self.next_cmd < tick {
            self.next_cmd += 1;
            let n = self.next_cmd as u64;
            game.replay_step(self.recording.commands[self.next_cmd - 1].to_request())?;
            for timing in std::mem::take(&mut game.sim_timing_log) {
                self.tick_timings.push(timing);
                self.sim_since_frame.push(timing);
            }
            self.tracker.after_tick(&self.recording, n, game)?;
        }
        Ok(())
    }

    /// Before the frame is drawn: feeds the ticks due and points the camera at the recorded pose.
    /// `world_quiet`: the renderer has nothing left to upload; `rt_pending`: ray tracing still builds.
    pub fn advance(&mut self, game: &mut Game, world_quiet: bool, rt_pending: bool) -> Result<()> {
        self.pending = None;
        match self.phase {
            Phase::Warmup => {
                if let Some(first) = self.recording.frames.first() {
                    game.camera_override = Some(Self::camera(first));
                }
                self.warm_frames += 1;
                self.quiet_frames = if world_quiet && !rt_pending { self.quiet_frames + 1 } else { 0 };
                if self.quiet_frames >= WARMUP_QUIET_FRAMES || self.warm_frames >= WARMUP_MAX_FRAMES {
                    self.tracker.baseline(&self.recording, game)?;
                    self.phase = Phase::Running;
                    self.started = Instant::now();
                }
            }
            Phase::Running => {
                let step = Instant::now();
                if let Some(frame) = self.recording.frames.get(self.next_frame) {
                    let (tick, t_s) = (frame.tick as usize, frame.t_s);
                    self.step_to(game, tick)?;
                    game.time = t_s as _;
                    game.camera_override = Some(Self::camera(&self.recording.frames[self.next_frame]));
                    self.pending = Some(self.next_frame);
                    self.next_frame += 1;
                } else {
                    self.step_to(game, usize::MAX)?;
                    self.finish();
                }
                self.last_step_ms = step.elapsed().as_secs_f32() * 1000.0;
            }
            Phase::Finished => {}
        }
        Ok(())
    }

    /// Milliseconds of the previous frame spent waiting for ticks: not rendering, so frame time
    /// statistics leave them out.
    pub fn last_step_ms(&self) -> f32 {
        self.last_step_ms
    }

    /// After the frame is drawn: stores it with the metrics the recorder takes.
    pub fn record_frame(&mut self, game: &Game, dt_ms: f32, cpu: FrameCpu, renderer: Option<&VoxelRenderer>) {
        let Some(index) = self.pending.take() else { return };
        let recorded = &self.recording.frames[index];
        let camera = Self::camera(recorded);
        let mut m: Metrics = Metrics::new();
        metrics::add_cpu(&mut m, &cpu);
        metrics::add_sim(&mut m, &self.sim_since_frame);
        self.sim_since_frame.clear();
        if let Some(renderer) = renderer {
            metrics::add_renderer(&mut m, renderer, self.recording.header.mode == Mode::Render);
        }
        let mut frame = frame_record(game, recorded.i, recorded.t_s, recorded.tick, dt_ms, &camera, recorded.lmb, recorded.rmb, m);
        (frame.feet, frame.noclip, frame.grounded, frame.tool) = (recorded.feet, recorded.noclip, recorded.grounded, recorded.tool);
        self.frames.push(frame);
    }

    /// Ends the replay: writes the report to stdout once. `Esc` before the end marks it interrupted.
    pub fn finish(&mut self) {
        if self.summary.is_some() { return; }
        self.phase = Phase::Finished;
        let text = self.report_text();
        print!("{text}");
        use std::io::Write;
        let _ = std::io::stdout().flush();
        self.summary = Some(summary_text(&self.frames, self.started.elapsed().as_secs_f64()));
    }

    /// Esc: stop now, keeping the frames measured so far.
    pub fn interrupt(&mut self) {
        if self.summary.is_none() {
            self.interrupted = self.phase != Phase::Finished;
            self.finish();
        }
    }

    fn report_text(&self) -> String {
        let recording = &self.recording;
        let mut out = super::cli::header_text(&self.path, recording);
        out.push_str(&format!("Воспроизведение в окне на {}{}\n", if self.adapter.is_empty() { "?" } else { &self.adapter },
            if self.interrupted { ": ПРЕРВАНО по Esc, отчёт неполный" } else { "" }));
        for note in &self.notes {
            out.push_str(&format!("ВНИМАНИЕ: {note}\n"));
        }
        out.push('\n');
        out.push_str(&super::cli::hash_text(recording, &self.tracker.check));
        out.push_str(&format!("\nВоспроизведено {} из {} тиков, {} из {} кадров.\n\n", self.next_cmd, recording.commands.len(),
            self.frames.len(), recording.frames.len()));
        out.push_str(&report::analyze_ticks(&self.tick_timings).text());
        out.push('\n');
        out.push_str(&report::analyze("как записано у игрока", &recording.frames).text());
        out.push('\n');
        out.push_str(&report::events_summary(&recording.events));
        out.push('\n');
        out.push_str(&summary_text(&self.frames, self.started.elapsed().as_secs_f64()));
        out.push('\n');
        if !self.frames.is_empty() {
            out.push_str(&report::analyze("повторный рендер в окне", &self.frames).text());
            out.push('\n');
        }
        out
    }

    /// Progress and, after the end, the summary, drawn over the game picture.
    pub fn draw(&self, ctx: &egui::Context) {
        let total_frames = self.recording.frames.len();
        match (&self.summary, self.phase) {
            (Some(summary), _) => {
                egui::Window::new("Воспроизведение завершено")
                    .collapsible(false)
                    .resizable(false)
                    .anchor(Align2::CENTER_TOP, [0.0, 40.0])
                    .show(ctx, |ui| {
                        if self.interrupted {
                            ui.label(RichText::new("Прервано: отчёт неполный").color(Color32::from_rgb(255, 180, 90)));
                        }
                        let hash = &self.tracker.check;
                        let (text, color) = match &hash.first_divergence {
                            Some(d) => (format!("РАСХОЖДЕНИЕ хешей после тика {}: {}", d.n, d.subsystems.join(", ")), Color32::from_rgb(255, 120, 110)),
                            None if hash.verified() => ("Хеши состояния совпали".to_owned(), Color32::from_rgb(140, 220, 160)),
                            None => ("Хеши: проверка неполная".to_owned(), Color32::from_rgb(230, 210, 120)),
                        };
                        ui.label(RichText::new(text).color(color));
                        ui.label(RichText::new(summary).monospace().size(13.0));
                        ui.add_space(4.0);
                        ui.label(RichText::new("Полный отчёт записан в файл отчёта. Esc — выход.").weak());
                    });
            }
            _ => {
                egui::Area::new("replay_progress".into())
                    .anchor(Align2::CENTER_TOP, [0.0, 8.0])
                    .interactable(false)
                    .show(ctx, |ui| {
                        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                        let text = match self.phase {
                            Phase::Warmup => format!("▶ Воспроизведение: прогрев мира… (кадр {}) · Esc — выход", self.warm_frames),
                            _ => {
                                let t = self.recording.frames.get(self.next_frame.saturating_sub(1)).map_or(0.0, |f| f.t_s);
                                format!("▶ Воспроизведение: кадр {}/{} · {:.1}/{:.1} с · тик {}/{} · Esc — выход",
                                    self.next_frame, total_frames, t, self.recording.duration_s, self.next_cmd, self.recording.commands.len())
                            }
                        };
                        ui.label(RichText::new(text).color(Color32::from_rgb(120, 200, 255)).strong().size(15.0));
                        for note in &self.notes {
                            ui.label(RichText::new(note).color(Color32::from_rgb(255, 180, 90)));
                        }
                    });
            }
        }
    }
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() { return 0.0; }
    sorted[((sorted.len() - 1) as f32 * q).round() as usize]
}

fn sorted(values: impl Iterator<Item = f32>) -> Vec<f32> {
    let mut v: Vec<f32> = values.collect();
    v.sort_by(|a, b| a.total_cmp(b));
    v
}

/// Frame time and GPU pass summary of the measured frames. `wall_s`: measured wall time.
pub fn summary_text(frames: &[FrameRecord], wall_s: f64) -> String {
    if frames.is_empty() {
        return "## Итог\nКадров не измерено.\n".to_owned();
    }
    let ms = sorted(frames.iter().map(|f| f.frame_ms));
    let mean = ms.iter().sum::<f32>() / ms.len() as f32;
    let mut out = format!(
        "## Итог (окно, живой рендер)\nКадров: {} за {:.1} с · FPS среднее {:.1}\nКадр, мс: медиана {:.1} · p95 {:.1} · p99 {:.1} · max {:.1}\n",
        frames.len(), wall_s, 1000.0 / mean.max(0.001), percentile(&ms, 0.5), percentile(&ms, 0.95), percentile(&ms, 0.99), percentile(&ms, 1.0),
    );
    let mut gpu: Vec<(String, f32)> = Vec::new();
    let keys: std::collections::BTreeSet<&String> = frames.iter().flat_map(|f| f.m.keys()).filter(|k| k.starts_with("gpu.") && k.ends_with("_ms")).collect();
    for key in keys {
        let values = sorted(frames.iter().filter_map(|f| f.m.get(key).copied()));
        gpu.push((key.trim_start_matches("gpu.").trim_end_matches("_ms").to_owned(), percentile(&values, 0.5)));
    }
    gpu.retain(|(_, v)| *v > 0.0);
    gpu.sort_by(|a, b| b.1.total_cmp(&a.1));
    if !gpu.is_empty() {
        out.push_str("GPU, мс (медиана): ");
        out.push_str(&gpu.iter().take(7).map(|(k, v)| format!("{k} {v:.2}")).collect::<Vec<_>>().join(" · "));
        out.push('\n');
    }
    out
}

/// Entry of `--replay-window`: opens the game window and plays `recording` in it.
pub fn run(args: Vec<String>) -> Result<()> {
    let (recording, path) = load(&args)?;
    let materials = replay::load_materials()?;
    let assets = vi_core::assets::find_assets_dir(env!("VI_ASSET_BUILD_ID"))?;
    crate::svt::init(
        std::env::var("VI_SVT").map_or(true, |v| v != "0").then(|| assets.join("vt")),
        vi_render::SvtSettings::default(),
    );
    let mut game = replay::build_game(&recording, &path, materials.clone())?;
    // Saves, settings files and autosave stay untouched: the recorded settings only live in memory.
    game.tutorial.enter(crate::tutorial::Step::Complete);
    game.camera_override = recording.frames.first().map(|f| vi_render::Camera { position: f.pos, forward: f.fwd, up: f.up, fov_y: f.fov_y });
    let config = recording.header.config.clone();
    let worldgen = crate::worldgen::WorldGenPanel::new(materials, config, None);
    let driver = ReplayDriver::new(recording, path);
    crate::app::run_replay(game, worldgen, driver)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_is_separate_from_headless_replay() {
        let window = vec!["--replay-window".to_owned(), "x".to_owned()];
        assert!(requested(&window) && !super::super::cli::requested(&window));
        let headless = vec!["--replay".to_owned(), "x".to_owned(), "--render".to_owned()];
        assert!(!requested(&headless) && super::super::cli::requested(&headless));
    }

    #[test]
    fn summary_of_nothing_is_a_note() {
        assert!(summary_text(&[], 1.0).contains("не измерено"));
    }
}
