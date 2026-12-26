//! Quality presets, the measured cost of their settings and the automatic choice by hardware.
//!
//! The cost model is data measured with `docs/GRAPHICS_PRESETS.md`'s commands on the reference
//! GPU. The automatic choice does not trust it in absolute terms: it measures the real GPU time of
//! the running game once and scales the model by that ratio, so a slower or faster adapter picks a
//! different preset from the same table.

use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use vi_render::wgpu;

use crate::graphics::{GraphicsSettings, ModelQuality, SmoothnessQuality};
use vi_render::ShadowMode;

/// Frame budget the automatic choice aims for, in GPU milliseconds: 60 FPS with some room left for
/// the CPU, the interface and presentation.
pub const BUDGET_MS: f32 = 14.0;

/// GPU-only feedback. Keep the chosen resolution as a ceiling. Resizing recreates
/// history targets, so ignore isolated spikes and require sustained spare capacity.
#[derive(Default)]
pub struct AdaptiveScale {
    step: u8,
    measured: Option<u32>,
    samples: u32,
    slow: u32,
    fast: u32,
    spare_windows: u32,
}

impl AdaptiveScale {
    pub fn update(&mut self, ceiling: f32, measured: u32, ms: Option<f32>) -> f32 {
        let floor = ceiling.min(0.5);
        let scale = |step: u8| (ceiling - step as f32 * 0.125).max(floor);
        if self.measured.replace(measured) != Some(measured) {
            if let Some(ms) = ms.filter(|t| t.is_finite() && *t > 0.0) {
                self.samples += 1;
                self.slow += u32::from(ms > BUDGET_MS);
                let next = scale(self.step.saturating_sub(1));
                self.fast += u32::from(ms * (next / scale(self.step)).powi(2) < BUDGET_MS * 0.85);
            }
        }
        if self.samples == 60 {
            self.spare_windows = if self.fast >= 57 { self.spare_windows + 1 } else { 0 };
            if self.slow >= 7 && scale(self.step) > floor {
                self.step += 1;
            } else if self.spare_windows >= 4 {
                self.step = self.step.saturating_sub(1);
                self.spare_windows = 0;
            }
            self.samples = 0;
            self.slow = 0;
            self.fast = 0;
        }
        scale(self.step)
    }
}

#[test]
fn adaptive_scale_rejects_stale_samples_spikes_and_unstable_recovery() {
    let mut s = AdaptiveScale::default();
    for _ in 0..100 { assert_eq!(s.update(1., 1, Some(99.)), 1.); }
    for i in 2..=60 { assert_eq!(s.update(1., i, Some(12.)), 1.); }
    for i in 61..=120 { s.update(1., i, Some(19.)); }
    for i in 121..360 { assert_eq!(s.update(1., i, Some(7.)), 0.875); }
    assert_eq!(s.update(1., 360, Some(7.)), 1.);
    for i in 361..=900 { s.update(1., i, Some(25.)); }
    assert_eq!(s.update(1., 901, None), 0.5);
    assert_eq!(s.update(0.35, 902, None), 0.35);
}

/// Bound the first large ray-query dispatch. A 4K frame has four times the
/// pixels of 1080p: never submit it unmeasured straight out of world loading.
/// The requested resolution is a ceiling, not a setting this guard rewrites.
#[derive(Default)]
pub(crate) struct RtEntryScale {
    size: (u32, u32),
    scale: f32,
    measured: Option<u32>,
    streak: u8,
}

impl RtEntryScale {
    pub(crate) fn initial_ceiling(size: (u32, u32)) -> f32 {
        let pixels = (f64::from(size.0) * f64::from(size.1)).max(1.0);
        ((1920.0 * 1080.0 / pixels).sqrt() as f32).min(1.0)
    }

    pub(crate) fn update(&mut self, size: (u32, u32), ceiling: f32, measured: u32,
        ms: Option<f32>) -> f32 {
        let initial = ceiling.min(Self::initial_ceiling(size));
        if self.size != size || self.scale <= 0.0 {
            self.size = size;
            self.scale = initial;
            self.measured = Some(measured);
            self.streak = 0;
            return initial;
        }
        self.scale = self.scale.min(ceiling);
        if self.measured.replace(measured) != Some(measured) {
            let next = (self.scale + 0.125).min(ceiling);
            if let Some(ms) = ms.filter(|t| t.is_finite() && *t > 0.0) {
                // Leave substantial margin for a costly newly visible region.
                // This is a conservative safety guard, not a 60 FPS guarantee.
                if ms > 100.0 && self.scale > initial {
                    self.scale = (self.scale - 0.125).max(initial);
                    self.streak = 0;
                } else if next > self.scale && ms * (next / self.scale).powi(2) < 70.0 {
                    self.streak += 1;
                    if self.streak == 8 { self.scale = next; self.streak = 0; }
                } else { self.streak = 0; }
            } else { self.streak = 0; }
        }
        self.scale
    }
}

#[test]
fn large_rt_entry_waits_for_fresh_fast_gpu_frames() {
    let mut entry = RtEntryScale::default();
    let size = (3840, 2160);
    assert_eq!(entry.update(size, 1.0, 0, None), 0.5);
    for _ in 0..100 { assert_eq!(entry.update(size, 1.0, 0, Some(1.0)), 0.5); }
    for n in 1..8 { assert_eq!(entry.update(size, 1.0, n, Some(20.0)), 0.5); }
    assert_eq!(entry.update(size, 1.0, 8, Some(20.0)), 0.625);
    assert_eq!(entry.update(size, 1.0, 9, Some(120.0)), 0.5);
    for n in 10..42 { entry.update(size, 1.0, n, Some(10.0)); }
    assert_eq!(entry.update(size, 1.0, 42, None), 1.0);
    assert_eq!(entry.update(size, 0.5, 43, Some(10.0)), 0.5);
    assert_eq!(entry.update((1920, 1080), 1.0, 44, None), 1.0);
}

/// Maximum warm-up frames; slow frames use the wall-time limit instead.
pub const CALIBRATION_WARMUP_FRAMES: u32 = 150;
/// Target number of readings; slow trials can use MIN_SAMPLES after SAMPLE_TIME.
pub const CALIBRATION_SAMPLES: usize = 90;
// Frame counts alone make a slow preset take minutes to reject. Keep the normal
// sample count on fast GPUs, but bound each trial in wall time as well.
const WARMUP_TIME: Duration = Duration::from_secs(2);
const SAMPLE_TIME: Duration = Duration::from_secs(2);
const TRIAL_TIMEOUT: Duration = Duration::from_secs(8);
const MIN_SAMPLES: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Preset {
    Potato,
    Low,
    Medium,
    High,
    Ultra,
}

impl Preset {
    /// Measured presets eligible for automatic selection, in ascending cost.
    pub const ALL: [Preset; 4] = [Preset::Low, Preset::Medium, Preset::High, Preset::Ultra];

    pub fn label(self) -> &'static str {
        match self {
            Self::Potato => "Potato",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    /// Options set when a preset is applied. Potato also caps internal resolution and streaming
    /// range while selected.
    pub fn options(self) -> QualityOptions {
        // NOTE: sun shadows of models cost 30+ ms in the spawn scene at any resolution, so they
        // only come with High.
        // NOTE: measured on the reference adapter (docs/GRAPHICS_PRESETS.md), voxel detail Low and
        // Medium are not cheaper than High yet (Low is 1.1-1.5x slower: coarse cells still cost
        // the same traversal plus more LOD switching), and High normals cost +74 ms at 1080p. So
        // presets keep the standard LOD factor and never pick High normals.
        let (smoothness, shadows, gi, reflections, models, dust) = match self {
            Self::Potato => (SmoothnessQuality::Off, ShadowMode::Off, false, false, ModelQuality::Low, false),
            Self::Low => (SmoothnessQuality::Screen, ShadowMode::Off, false, false, ModelQuality::Low, false),
            Self::Medium => (SmoothnessQuality::Standard, ShadowMode::Off, false, false, ModelQuality::Medium, true),
            Self::High => (SmoothnessQuality::Standard, ShadowMode::Hard, false, true, ModelQuality::High, true),
            Self::Ultra => (SmoothnessQuality::Standard, ShadowMode::Hard, true, true, ModelQuality::High, true),
        };
        let lighting = match self {
            Self::Potato | Self::Low | Self::Medium => vi_render::LightingQuality::Low,
            Self::High => vi_render::LightingQuality::Medium,
            Self::Ultra => vi_render::LightingQuality::High,
        };
        QualityOptions { smoothness, shadows, gi, reflections, models, dust,
            reflection_quality: lighting, indirect_quality: lighting }
    }

    /// Preset used before any measurement, from the kind of adapter alone.
    pub fn for_device(kind: wgpu::DeviceType) -> Self {
        match kind {
            wgpu::DeviceType::DiscreteGpu => Self::High,
            _ => Self::Low,
        }
    }
}

/// How the quality options are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quality {
    /// The preset follows the measured speed of the current adapter.
    Auto,
    Preset(Preset),
    /// Options were edited by hand.
    Custom,
}

/// The settings a preset sets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QualityOptions {
    pub smoothness: SmoothnessQuality,
    pub shadows: ShadowMode,
    pub gi: bool,
    pub indirect_quality: vi_render::LightingQuality,
    pub reflection_quality: vi_render::LightingQuality,
    /// Reflections of the world in models (one ray per shiny pixel, +15 ms in the spawn scene).
    pub reflections: bool,
    pub models: ModelQuality,
    pub dust: bool,
}

impl QualityOptions {
    pub fn of(settings: &GraphicsSettings) -> Self {
        Self {
            smoothness: settings.smoothness,
            shadows: settings.shadows,
            gi: settings.gi,
            indirect_quality: settings.indirect_quality,
            reflection_quality: settings.reflection_quality,
            reflections: settings.reflections,
            models: settings.model_quality(),
            dust: settings.dust,
        }
    }

    pub fn apply(self, settings: &mut GraphicsSettings) {
        settings.smoothness = self.smoothness;
        settings.shadows = self.shadows;
        settings.gi = self.gi;
        settings.indirect_quality = self.indirect_quality;
        settings.reflection_quality = self.reflection_quality;
        settings.reflections = self.reflections;
        self.models.apply(settings);
        settings.dust = self.dust;
    }
}

/// GPU time of the setting groups at 1080p on the reference adapter (Intel Arc B580, terrain
/// scene `moon-surface`, `--bench-render --render-mode rt`). Pixel work scales with the pixel count (the square of
/// the render height at a fixed aspect); the remainder is the fixed cost of the composite pass.
/// Dust, fog, model quality and model shadows did not move the terrain scene by more than noise.
pub mod reference {
    pub const FIXED_MS: f32 = 0.17;
    /// Primary rays and shading without sun shadows, at High voxel detail (1 px cells) and no normals.
    pub const SURFACE_MS: f32 = 6.07;
    /// Sun shadow rays.
    pub const SHADOW_MS: f32 = 0.79;
    /// One diffuse bounce (measured 3.5-5.0 ms, the mean of two runs per side).
    pub const GI_MS: f32 = 4.2;
    /// Local normals, 3x3x3 filter, hardware RT path: +2.5 ms in `moon-surface`, +4.3 `cave`
    /// (the shadow and the lighting pass each evaluate them).
    pub const NORMALS_STANDARD_MS: f32 = 2.5;
    /// Screen-space normal blur pass; see docs/GRAPHICS_PRESETS.md for how it was obtained.
    pub const SMOOTHNESS_SCREEN_MS: f32 = 0.4;
    /// 5x5x5 filter with interpolation: +74 ms in `moon-surface`, +133 `cave`.
    pub const NORMALS_HIGH_MS: f32 = 74.0;
}

/// Predicted GPU milliseconds per frame on the reference adapter when the world is rendered
/// `render_px` pixels tall (the player's resolution choice, which presets do not change).
pub fn reference_cost_ms(options: &QualityOptions, render_px: f32) -> f32 {
    let ratio = render_px / 1080.0;
    let pixels = ratio * ratio;
    let shadows = if options.shadows == ShadowMode::Off { 0.0 } else { reference::SHADOW_MS };
    let gi = if options.gi { reference::GI_MS } else { 0.0 };
    let smoothness = match options.smoothness {
        SmoothnessQuality::Off => 0.0,
        SmoothnessQuality::Screen => reference::SMOOTHNESS_SCREEN_MS,
        SmoothnessQuality::Standard => reference::NORMALS_STANDARD_MS,
        SmoothnessQuality::High => reference::NORMALS_HIGH_MS,
    };
    reference::FIXED_MS + pixels * (reference::SURFACE_MS + shadows + gi + smoothness)
}

/// The highest preset whose predicted time fits the budget, given the measured GPU time under
/// `applied`. Falls back to the lowest preset when none fits.
pub fn choose_preset(measured_ms: f32, applied: &QualityOptions, render_px: f32, budget_ms: f32) -> Preset {
    let slowdown = measured_ms / reference_cost_ms(applied, render_px).max(f32::EPSILON);
    Preset::ALL
        .into_iter()
        .rev()
        .find(|preset| slowdown * reference_cost_ms(&preset.options(), render_px) <= budget_ms)
        .unwrap_or(Preset::Low)
}

/// Identifies the adapter a measurement belongs to; a different value triggers a new measurement.
/// FNV-1a over name, API and driver, so the saved value stays valid across builds (zero is never
/// returned and means "not measured").
pub fn adapter_key(info: &wgpu::AdapterInfo) -> u64 {
    let text = format!("{}|{:?}|{}", info.name, info.backend, format!("{}|lod-presets-v3-split-pipelines", info.driver));
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3));
    hash.max(1)
}

/// Keeps calibration in sync with menu choices, including Auto reselected and Defaults reset.
/// A zero adapter key invalidates an in-flight measurement as well as a saved result.
pub fn sync_calibration(graphics: &mut GraphicsSettings, calibration: &mut Option<Calibration>, key: u64, initial: Preset) {
    if graphics.quality != Quality::Auto {
        *calibration = None;
        return;
    }
    if graphics.auto_adapter == key {
        if let Some(preset) = graphics.auto_preset {
            preset.options().apply(graphics);
            *calibration = None;
            return;
        }
        if calibration.is_some() {
            return;
        }
    }
    log::info!("automatic quality: measuring adapter {key} (starting at {})", initial.label());
    initial.options().apply(graphics);
    graphics.auto_adapter = key;
    graphics.auto_preset = None;
    *calibration = Some(Calibration::default());
}

/// Measures the GPU time of the running game and settles on a preset by trial: it measures under
/// the preset in force, moves to the one the cost model predicts (or one step down when the frame
/// is over budget) and measures again, so a scene the model does not describe (heavy models,
/// shadows that ignore resolution) still ends on a preset that was seen to fit.
#[derive(Debug, Default)]
pub struct Calibration {
    started: Option<Instant>,
    sampling_started: Option<Instant>,
    frames: u32,
    last_measured: u32,
    samples: Vec<f32>,
    /// Lowest preset seen over budget and highest seen within it; trials stay strictly between.
    too_slow: Option<Preset>,
    fits: Option<Preset>,
    rounds: u32,
}

/// Rounds after which the measurement stops, however the trials went.
const MAX_ROUNDS: u32 = 4;
/// Warm-up of follow-up rounds after the requested lazy pipelines have become ready.
const FOLLOW_UP_WARMUP_FRAMES: u32 = 60;

impl Calibration {
    /// Discard this round's mixed/fallback samples while lazy render resources
    /// are incomplete. Keep already verified trials, but start a new warmup
    /// and timeout clock before measuring the selected pipeline configuration.
    pub fn defer_until_ready(&mut self, measured: u32) {
        self.started = None;
        self.sampling_started = None;
        self.frames = 0;
        self.last_measured = measured;
        self.samples.clear();
    }

    fn warmup_frames(&self) -> u32 {
        if self.rounds == 0 { CALIBRATION_WARMUP_FRAMES } else { FOLLOW_UP_WARMUP_FRAMES }
    }

    /// Feeds one frame. `measured` counts timestamp readbacks (a new reading when it changes),
    /// `total_ms` is the newest reading. Returns the 75th percentile once enough samples are in.
    #[cfg(test)]
    fn observe(&mut self, measured: u32, total_ms: Option<f32>) -> Option<f32> {
        self.observe_at(measured, total_ms, Instant::now())
    }

    fn observe_at(&mut self, measured: u32, total_ms: Option<f32>, now: Instant) -> Option<f32> {
        let started = *self.started.get_or_insert(now);
        self.frames += 1;
        if self.frames <= self.warmup_frames() && now.duration_since(started) < WARMUP_TIME {
            self.last_measured = measured;
            return None;
        }
        let sampling_started = *self.sampling_started.get_or_insert(now);
        if measured != self.last_measured {
            self.last_measured = measured;
            if let Some(ms) = total_ms.filter(|ms| ms.is_finite() && *ms > 0.0) {
                self.samples.push(ms);
            }
        }
        if self.samples.len() < CALIBRATION_SAMPLES
            && !(self.samples.len() >= MIN_SAMPLES && now.duration_since(sampling_started) >= SAMPLE_TIME) {
            return None;
        }
        self.samples.sort_by(f32::total_cmp);
        // NOTE: the 75th percentile, not the median: the player moves, streams LOD and destroys
        // terrain while this runs, and a preset has to hold through that, not only on a still view.
        Some(self.samples[self.samples.len() * 3 / 4])
    }

    /// Also handles a readback stream that stops after only a few samples.
    fn hopeless(&self, now: Instant) -> bool {
        self.started.is_some_and(|started| now.duration_since(started) >= TRIAL_TIMEOUT)
            || self.frames > self.warmup_frames() + 600
    }

    pub fn progress(&self) -> String {
        let seconds = self.started.map_or(0.0, |start| start.elapsed().as_secs_f32());
        if self.sampling_started.is_none() {
            format!("Прогрев: {:.1} с / 2 с. Проверка {} / {MAX_ROUNDS}", seconds.min(2.0), self.rounds + 1)
        } else {
            format!("Замер: {} / {CALIBRATION_SAMPLES} отсчётов, {:.1} с / 8 с. Проверка {} / {MAX_ROUNDS}", self.samples.len(), seconds, self.rounds + 1)
        }
    }

    fn next_round(&mut self) {
        self.frames = 0;
        self.started = None;
        self.sampling_started = None;
        self.samples.clear();
        self.rounds += 1;
    }

    /// The preset to try after a round under `current` took `ms`, or `None` when the search is over.
    fn next_trial(&mut self, current: Preset, ms: f32, applied: &QualityOptions, render_px: f32) -> Option<Preset> {
        let index = |preset: Preset| Preset::ALL.iter().position(|p| *p == preset).unwrap_or(0);
        let predicted = choose_preset(ms, applied, render_px, BUDGET_MS);
        if ms <= BUDGET_MS {
            self.fits = Some(self.fits.map_or(current, |best| if index(current) > index(best) { current } else { best }));
            // Faster than expected: try the next preset up, if it was not already seen to be too slow.
            let up = Preset::ALL.get(index(current) + 1).copied().filter(|_| index(predicted) > index(current));
            return up.filter(|up| self.too_slow.is_none_or(|slow| index(*up) < index(slow)));
        }
        self.too_slow = Some(self.too_slow.map_or(current, |slow| if index(current) < index(slow) { current } else { slow }));
        // Over budget: the model's pick, but at least one step down.
        let down = index(current).checked_sub(1)?;
        let target = index(predicted).min(down);
        Some(Preset::ALL[target]).filter(|target| self.fits.is_none_or(|best| index(*target) > index(best)))
    }

    /// One frame of the measurement. When it ends, sets the chosen preset and the automatic-choice
    /// fields of `graphics`; an adapter without GPU timing keeps the preset it started with.
    pub fn step(&mut self, graphics: &mut GraphicsSettings, window_height: u32, timers: bool, measured: u32, total_ms: Option<f32>) -> Option<Outcome> {
        self.step_at(graphics, window_height, timers, measured, total_ms, Instant::now())
    }

    fn step_at(&mut self, graphics: &mut GraphicsSettings, window_height: u32, timers: bool, measured: u32, total_ms: Option<f32>, now: Instant) -> Option<Outcome> {
        let applied = QualityOptions::of(graphics);
        let render_px = graphics.effective_scale(window_height) * window_height.max(1) as f32;
        let current = Preset::ALL.into_iter().find(|p| p.options() == applied).unwrap_or(Preset::Low);
        let ms = if timers { self.observe_at(measured, total_ms, now) } else { None };
        let (preset, note) = match ms {
            Some(ms) => match self.next_trial(current, ms, &applied, render_px).filter(|_| self.rounds + 1 < MAX_ROUNDS) {
                Some(trial) => {
                    log::info!("automatic quality: {} took {ms:.1} ms of GPU time per frame; trying {}", current.label(), trial.label());
                    trial.options().apply(graphics);
                    self.next_round();
                    return None;
                }
                None if ms <= BUDGET_MS => (current, format!("{ms:.1} ms of GPU time per frame")),
                // A trial above the budget failed and nothing below it is left to try.
                None => match self.fits {
                    Some(best) => (best, format!("{} was too slow at {ms:.1} ms", current.label())),
                    None => (current, format!("{ms:.1} ms of GPU time per frame, over the {BUDGET_MS:.0} ms budget even here")),
                },
            },
            None if !timers || self.hopeless(now) => (self.fits.unwrap_or(current), "GPU timing is unavailable or insufficient".to_owned()),
            None => return None,
        };
        preset.options().apply(graphics);
        graphics.auto_preset = Some(preset);
        Some(Outcome { preset, note })
    }
}

/// Result of a finished measurement.
#[derive(Debug)]
pub struct Outcome {
    pub preset: Preset,
    /// Why, for the log and the message shown to the player.
    pub note: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_pipeline_compilation_restarts_only_the_current_calibration_round() {
        let now = Instant::now();
        let mut calibration = Calibration {
            started: Some(now), sampling_started: Some(now), frames: 300,
            last_measured: 31, samples: vec![3.0, 4.0, 5.0],
            too_slow: Some(Preset::Ultra), fits: Some(Preset::Medium), rounds: 2,
        };
        calibration.defer_until_ready(45);
        assert!(calibration.started.is_none() && calibration.sampling_started.is_none());
        assert_eq!(calibration.frames, 0);
        assert_eq!(calibration.last_measured, 45);
        assert!(calibration.samples.is_empty());
        assert_eq!(calibration.rounds, 2);
        assert_eq!(calibration.fits, Some(Preset::Medium));
        assert_eq!(calibration.too_slow, Some(Preset::Ultra));
    }

    #[test]
    fn slow_frames_finish_a_trial_without_waiting_for_240_frames() {
        let mut settings = GraphicsSettings::default();
        Preset::Medium.options().apply(&mut settings);
        let mut calibration = Calibration::default();
        let start = Instant::now();
        let mut done = None;
        for frame in 0..=50 {
            done = calibration.step_at(&mut settings, 1080, true, frame + 1, Some(13.0), start + Duration::from_millis(frame as u64 * 100));
            if done.is_some() { break; }
        }
        assert_eq!(done.expect("10 FPS must finish within five seconds").preset, Preset::Medium);
        assert!(calibration.samples.len() >= MIN_SAMPLES);
    }

    #[test]
    fn missing_or_stalled_readbacks_end_within_the_trial_deadline() {
        for partial in [false, true] {
            let mut settings = GraphicsSettings::default();
            Preset::Medium.options().apply(&mut settings);
            let mut calibration = Calibration::default();
            let start = Instant::now();
            assert!(calibration.step_at(&mut settings, 1080, true, 0, None, start).is_none());
            if partial {
                assert!(calibration.step_at(&mut settings, 1080, true, 1, Some(12.0), start + WARMUP_TIME).is_none());
                assert_eq!(calibration.samples.len(), 1);
            }
            let done = calibration.step_at(&mut settings, 1080, true, u32::from(partial), Some(12.0), start + TRIAL_TIMEOUT)
                .expect("even a partially stalled timer must stop measuring");
            assert!(done.note.contains("unavailable"));
            assert_eq!(settings.auto_preset, Some(Preset::Medium));
        }
    }

    #[test]
    fn menu_auto_and_defaults_restart_calibration_and_manual_presets_cancel_it() {
        let mut graphics = GraphicsSettings::default();
        let mut calibration = None;
        let sync = |graphics: &mut GraphicsSettings, calibration: &mut Option<Calibration>| {
            sync_calibration(graphics, calibration, 42, Preset::High);
        };
        sync(&mut graphics, &mut calibration);
        assert_eq!(graphics.auto_adapter, 42);
        calibration.as_mut().unwrap().frames = 100;
        sync(&mut graphics, &mut calibration);
        assert_eq!(calibration.as_ref().unwrap().frames, 100, "ordinary frames keep progress");

        graphics.choose_auto_quality();
        sync(&mut graphics, &mut calibration);
        assert_eq!(calibration.as_ref().unwrap().frames, 0, "reselecting Auto starts over");

        calibration.as_mut().unwrap().frames = 100;
        graphics = GraphicsSettings::default();
        sync(&mut graphics, &mut calibration);
        assert_eq!(calibration.as_ref().unwrap().frames, 0, "Defaults starts a fresh measurement");
        assert_eq!(QualityOptions::of(&graphics), Preset::High.options());

        for preset in Preset::ALL {
            graphics.choose_preset(preset);
            sync(&mut graphics, &mut calibration);
            assert!(calibration.is_none());
            assert_eq!(QualityOptions::of(&graphics), preset.options());
        }
        graphics.choose_auto_quality();
        sync(&mut graphics, &mut calibration);
        assert!(calibration.is_some(), "Auto after a manual preset starts measuring");
        let mut finished = false;
        for frame in 1..20_000 {
            sync(&mut graphics, &mut calibration);
            if calibration.as_mut().unwrap().step(&mut graphics, 1080, true, frame, Some(6.0)).is_some() {
                finished = true;
                break;
            }
        }
        assert!(finished, "per-frame synchronization must let calibration finish");
        sync(&mut graphics, &mut calibration);
        assert!(calibration.is_none());
        // 6 ms under every preset: even Ultra fits, so it is the verified choice.
        assert_eq!(graphics.auto_preset, Some(Preset::Ultra));
    }

    #[test]
    fn saved_auto_result_is_reused_only_on_the_same_adapter() {
        let mut graphics = GraphicsSettings::default();
        graphics.auto_adapter = 42;
        graphics.auto_preset = Some(Preset::Medium);
        let mut calibration = None;
        sync_calibration(&mut graphics, &mut calibration, 42, Preset::High);
        assert!(calibration.is_none());
        assert_eq!(QualityOptions::of(&graphics), Preset::Medium.options());
        sync_calibration(&mut graphics, &mut calibration, 43, Preset::High);
        assert!(calibration.is_some());
        assert_eq!((graphics.auto_adapter, graphics.auto_preset), (43, None));
    }

    #[test]
    fn presets_are_ordered_by_predicted_cost() {
        let costs: Vec<f32> = Preset::ALL.iter().map(|p| reference_cost_ms(&p.options(), 1080.0)).collect();
        assert!(costs.windows(2).all(|pair| pair[0] < pair[1]), "{costs:?}");
    }

    #[test]
    fn cost_model_matches_the_measured_reference_points() {
        // Measured on the reference adapter (RT path): 7.03 ms at 100% with shadows.
        let mut legacy = Preset::High.options();
        legacy.smoothness = SmoothnessQuality::Off;
        let high = reference_cost_ms(&legacy, 1080.0);
        assert!((high - 7.03).abs() < 0.05, "{high}");
        // Resolution is the player's choice: Medium at 720p has 0.44 of the pixels of 1080p.
        let medium = reference_cost_ms(&Preset::Medium.options(), 720.0);
        assert!((medium - 3.98).abs() < 0.1, "{medium}");
    }

    #[test]
    fn normal_cost_grows_with_quality() {
        let mut options = Preset::High.options();
        options.smoothness = SmoothnessQuality::Off;
        let off = reference_cost_ms(&options, 1080.0);
        options.smoothness = SmoothnessQuality::Screen;
        let screen = reference_cost_ms(&options, 1080.0);
        options.smoothness = SmoothnessQuality::Standard;
        let standard = reference_cost_ms(&options, 1080.0);
        options.smoothness = SmoothnessQuality::High;
        let high = reference_cost_ms(&options, 1080.0);
        assert!(off < screen && screen < standard && standard < high);
        assert_eq!(Preset::Low.options().smoothness, SmoothnessQuality::Screen);
        assert_eq!(Preset::Medium.options().smoothness, SmoothnessQuality::Standard);
        assert_ne!(Preset::Ultra.options().smoothness, SmoothnessQuality::High, "High normals cost about 30 ms");
    }

    #[test]
    fn a_slower_adapter_gets_a_lower_preset() {
        let high = Preset::High.options();
        let reference = reference_cost_ms(&high, 1080.0);
        assert_eq!(choose_preset(reference * 0.25, &high, 1080.0, BUDGET_MS), Preset::Ultra);
        assert_eq!(choose_preset(reference * 1.3, &high, 1080.0, BUDGET_MS), Preset::High);
        assert_eq!(choose_preset(reference * 1.55, &high, 1080.0, BUDGET_MS), Preset::Medium);
        assert_eq!(choose_preset(reference * 2.0, &high, 1080.0, BUDGET_MS), Preset::Low);
        // Nothing fits: still the lowest preset.
        assert_eq!(choose_preset(500.0, &high, 1080.0, BUDGET_MS), Preset::Low);
    }

    #[test]
    fn the_choice_does_not_depend_on_the_preset_it_was_measured_under() {
        // The same adapter measured under Low and under Ultra picks the same preset.
        let slowdown = 1.7;
        let pick = |applied: Preset| {
            let options = applied.options();
            choose_preset(slowdown * reference_cost_ms(&options, 1080.0), &options, 1080.0, BUDGET_MS)
        };
        assert_eq!(pick(Preset::Low), pick(Preset::Ultra));
        assert_eq!(pick(Preset::Medium), pick(Preset::High));
    }

    #[test]
    fn calibration_waits_for_warm_up_and_ignores_short_spikes() {
        let mut calibration = Calibration::default();
        for frame in 1..=CALIBRATION_WARMUP_FRAMES {
            assert_eq!(calibration.observe(frame, Some(100.0)), None);
        }
        let mut result = None;
        for index in 0..CALIBRATION_SAMPLES as u32 {
            // Mostly 6 ms with a few spikes: the 75th percentile ignores them.
            let ms = if index % 10 == 0 { 40.0 } else { 6.0 };
            result = calibration.observe(1000 + index, Some(ms));
        }
        assert_eq!(result, Some(6.0));
    }

    #[test]
    fn calibration_ignores_frames_without_a_new_reading() {
        let mut calibration = Calibration::default();
        for _ in 0..CALIBRATION_WARMUP_FRAMES + 50 {
            assert_eq!(calibration.observe(7, Some(3.0)), None);
        }
        assert!(calibration.samples.is_empty());
    }

    /// Runs a measurement to its end against a GPU that takes `gpu_ms` for the options in force.
    fn settle(start: Preset, gpu_ms: impl Fn(&QualityOptions) -> f32) -> (Outcome, GraphicsSettings) {
        let mut settings = GraphicsSettings::default();
        start.options().apply(&mut settings);
        let mut calibration = Calibration::default();
        for frame in 1..20_000 {
            let ms = gpu_ms(&QualityOptions::of(&settings));
            if let Some(done) = calibration.step(&mut settings, 1080, true, frame, Some(ms)) {
                return (done, settings);
            }
        }
        panic!("the measurement never ended");
    }

    #[test]
    fn measurement_follows_the_model_on_hardware_it_describes() {
        // 1.55 times slower than the reference everywhere: Medium fits, High does not.
        let (done, settings) = settle(Preset::High, |o| 1.55 * reference_cost_ms(o, 1080.0));
        assert_eq!(done.preset, Preset::Medium);
        assert_eq!((settings.auto_preset, settings.quality), (Some(Preset::Medium), Quality::Auto));
        assert_eq!(QualityOptions::of(&settings), Preset::Medium.options());
        // Faster than the reference: moves up and verifies Ultra.
        let (done, _) = settle(Preset::High, |o| 0.25 * reference_cost_ms(o, 1080.0));
        assert_eq!(done.preset, Preset::Ultra);
    }

    #[test]
    fn measurement_steps_down_when_the_model_is_too_optimistic() {
        // Sun shadows on models cost a flat 30 ms at any resolution: only the shadowless presets fit,
        // and the cheaper of them is not needed when Medium already fits.
        let (done, settings) = settle(Preset::High, |o| if o.shadows == ShadowMode::Off { 6.0 } else { 30.0 });
        assert_eq!(done.preset, Preset::Medium);
        assert_eq!(QualityOptions::of(&settings), Preset::Medium.options());
    }

    #[test]
    fn measurement_falls_back_to_the_best_preset_seen_to_fit() {
        // Everything up to High fits; Ultra's GI turns out far costlier than modelled.
        let (done, _) = settle(Preset::High, |o| if o.gi { 40.0 } else { 0.5 * reference_cost_ms(o, 1080.0) });
        assert_eq!(done.preset, Preset::High);
    }

    #[test]
    fn measurement_ends_on_the_lowest_preset_when_nothing_fits() {
        let (done, _) = settle(Preset::High, |_| 80.0);
        assert_eq!(done.preset, Preset::Low);
        assert!(done.note.contains("budget"), "{}", done.note);
    }

    #[test]
    fn an_adapter_without_timers_keeps_its_starting_preset() {
        let mut settings = GraphicsSettings::default();
        Preset::Medium.options().apply(&mut settings);
        let done = Calibration::default().step(&mut settings, 1080, false, 0, None).expect("ends at once");
        assert_eq!(done.preset, Preset::Medium);
        assert_eq!(settings.auto_preset, Some(Preset::Medium));
    }

    #[test]
    fn a_preset_is_recognised_after_applying_it() {
        let mut settings = GraphicsSettings::default();
        for preset in Preset::ALL {
            preset.options().apply(&mut settings);
            assert_eq!(QualityOptions::of(&settings), preset.options());
        }
    }

    #[test]
    fn cost_follows_the_chosen_resolution_not_the_preset() {
        let high = Preset::High.options();
        let full = reference_cost_ms(&high, 1080.0);
        assert!(reference_cost_ms(&high, 720.0) < full * 0.5);
        // Presets leave the resolution alone, so a resolution edit is not a quality edit.
        let mut settings = GraphicsSettings { render_height: 720, render_scale: 0.5, ..Default::default() };
        for preset in Preset::ALL {
            preset.options().apply(&mut settings);
            assert_eq!((settings.render_height, settings.render_scale), (720, 0.5));
        }
        // The calibration reads the resolution in force: 720 of a 1080 window.
        let before = QualityOptions::of(&settings);
        settings.render_height = 540;
        assert_eq!(QualityOptions::of(&settings), before);
    }

    #[test]
    fn discrete_adapters_start_high_and_the_rest_low() {
        assert_eq!(Preset::for_device(wgpu::DeviceType::DiscreteGpu), Preset::High);
        assert_eq!(Preset::for_device(wgpu::DeviceType::IntegratedGpu), Preset::Low);
        assert_eq!(Preset::for_device(wgpu::DeviceType::Cpu), Preset::Low);
    }
}
