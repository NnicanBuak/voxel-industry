use std::path::PathBuf;

use anyhow::{bail, Context, Result};

/// Camera preset for offscreen captures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(debug_assertions, test))]
pub enum View {
    /// Standing on the surface at spawn.
    Surface,
    /// Hovering above spawn, looking at the horizon.
    High,
    /// Whole moon from orbit.
    Space,
    /// Standing at spawn, facing the sun.
    Sun,
    /// A few metres above spawn, looking at the horizon along `--yaw`.
    Ground,
}

/// Command-line options.
#[derive(Clone, Debug)]
pub struct Args {
    /// Polygon model to place in front of the player (glTF/GLB, metres).
    pub model: Option<PathBuf>,
    pub model_animation: Option<String>,
    pub model_time: f32,
    pub model_scale: f32,
    /// Render one frame offscreen to this PNG and exit.
    #[cfg(any(debug_assertions, test))]
    pub screenshot: Option<PathBuf>,
    /// Draw the in-game HUD (panels, rocket hologram) over the capture.
    #[cfg(any(debug_assertions, test))]
    pub hud: bool,
    /// Capture from the F5 third-person camera.
    #[cfg(any(debug_assertions, test))]
    pub third_person: bool,
    #[cfg(any(debug_assertions, test))]
    pub view: View,
    #[cfg(any(debug_assertions, test))]
    pub size: (u32, u32),
    /// Heading for `--view ground`, degrees clockwise from north.
    #[cfg(any(debug_assertions, test))]
    pub yaw: f32,
    /// Camera height for `--view ground`, metres above the surface.
    #[cfg(any(debug_assertions, test))]
    pub height: f32,
    /// Downward tilt for `--view ground`, 0 = horizon, 1 = straight down.
    #[cfg(any(debug_assertions, test))]
    pub tilt: f32,
    /// Look pitch for captures, degrees (negative looks down).
    #[cfg(any(debug_assertions, test))]
    pub pitch: Option<f32>,
    /// Seconds of scripted forward walking before a capture (after settling on the ground).
    #[cfg(any(debug_assertions, test))]
    pub walk: f32,
    /// Override `radius_voxels` of the default world.
    pub radius: Option<u32>,
    /// Simulation ticks to run before a capture.
    #[cfg(any(debug_assertions, test))]
    pub ticks: u32,
    /// Scripted setup before a capture: `explode`, `dig`, `chain`, `pit`, `factory`, `visual`, `dismantle`,
    /// `rocket`, `launch`, `cataclysm`.
    #[cfg(any(debug_assertions, test))]
    pub scenario: Option<String>,
    /// Print simulation timings for the scenario and exit.
    #[cfg(any(debug_assertions, test))]
    pub bench_sim: bool,
    /// Measure the offscreen frame loop with asynchronous simulation after 60 warm-up frames.
    #[cfg(any(debug_assertions, test))]
    pub bench_frames: u32,
    /// Measure a frozen render snapshot; no simulation or detail streaming during measurement.
    #[cfg(any(debug_assertions, test))]
    pub bench_render: u32,
    /// Load preset for the benchmarks: static-world, factory, many-models, voxel-flow, smoke,
    /// full-simulation. Overrides `--scenario` when that is not given.
    #[cfg(any(debug_assertions, test))]
    pub bench_scenario: Option<String>,
    /// Write the benchmark record to this file: `.csv` as CSV, anything else as JSON.
    #[cfg(any(debug_assertions, test))]
    pub bench_out: Option<PathBuf>,
    /// Renderer work measured by the benchmark, A-F (see `headless::Isolation`).
    #[cfg(any(debug_assertions, test))]
    pub bench_isolate: Option<crate::headless::Isolation>,
    /// Instrumentation during a benchmark: off, f3 or benchmark (default).
    #[cfg(any(debug_assertions, test))]
    pub profiling: crate::profiling::ProfilingMode,
    /// Overrides the saved graphics API for this launch.
    pub backend: Option<vi_render::GraphicsBackend>,
    /// Run all active simulation bricks, ignoring the interactive tick budget.
    #[cfg(any(debug_assertions, test))]
    pub sim_unlimited: bool,
    /// Size multiplier for stress scenarios (`factory`: production lines x N).
    #[cfg(any(debug_assertions, test))]
    pub scale: u32,
    /// World render resolution relative to the output, 0.25..1. Default: 1.
    pub render_scale: Option<f32>,
    /// Internal render height in pixels (`--render-height 720`).
    pub render_height: Option<u32>,
    /// Window frame rate cap without VSync, 0 = uncapped. Default: 60.
    pub fps_limit: Option<u32>,
    /// Override the saved VSync preference. Default: disabled.
    pub vsync: Option<bool>,
    /// Progressive world tracing block edge: 1 (off), 2 or 4.
    pub progressive: Option<u32>,
    /// Quality preset: `auto`, `low`, `medium`, `high` or `ultra`.
    pub quality: Option<crate::quality::Quality>,
    pub gi: Option<bool>,
    /// `--no-hvic`: screen-space GI instead of the world-space irradiance cache (reference).
    pub hvic: Option<bool>,
    /// `--taa` / `--no-taa`: temporal anti-aliasing and upscaling of the standard world pass.
    pub taa: Option<bool>,
    /// `--reflections` / `--no-reflections`.
    pub reflections: Option<bool>,
    /// Render the ray cost debug view.
    pub ray_cost: bool,
    /// `--debug-view normals|cost|tree|residency|hvic`: Alt+F3 view for offscreen captures.
    pub debug_view: Option<String>,
    /// `--bench-fly M/S`: the `--bench-frames` camera flies along the surface and turns.
    pub bench_fly: f32,
    /// Trace only resident voxels (no far field, clipmaps or smooth shading), for benchmarks.
    pub exact_voxels: bool,
    /// Tracer of the voxel world: the software DDA or hardware ray tracing (`--render-mode rt`).
    pub tracer: Option<vi_render::RenderMode>,
    /// Explicit sparse-octree opt-in, independent of quality presets.
    pub svo: Option<bool>,
    /// Diagnostic HashDAG geometry with software tracing.
    pub hashdag: bool,
    /// `--voxel-budget MIB`: GPU budget of exact voxel detail before regions use their coarse tier.
    pub voxel_budget_mib: Option<u32>,
    /// Blocks per region axis of the RT acceleration structure: 1, 2 or 4.
    pub rt_split: Option<u32>,
    /// `--shadows off|hard|smooth` override (`voxel` is an alias of hard).
    pub shadows: Option<vi_render::ShadowMode>,
    /// Dust accompanying voxel flights.
    pub dust: Option<bool>,
    /// `--no-warmup`: skip the loading-screen upload of the world around the spawn.
    pub warmup: bool,
    /// `--no-model-shadows`: profiling switch that skips the model depth-map pass.
    pub model_shadows: Option<bool>,
    /// `--dynamic-light off|low|high`: moving light quality.
    pub dynamic_light: Option<vi_render::DynamicLight>,
    pub fog_density: Option<f32>,
    /// `--voxel-lod-pixels N`: diagnostic override of the LOD cell size, 0.5..8 pixels.
    pub voxel_lod_pixels: Option<f32>,
    /// `--voxel-detail low|medium|high|ultra`.
    pub voxel_detail: Option<crate::graphics::VoxelDetail>,
    /// `--smoothness off|screen|standard|high` (`--normals` is the old name).
    pub smoothness: Option<crate::graphics::SmoothnessQuality>,
    /// Streaming virtual textures for models with baked packs; `None` follows `VI_SVT`.
    pub svt: Option<bool>,
    pub svt_budget_mib: Option<u32>,
    pub svt_debug: vi_render::SvtDebugView,
}

#[cfg(any(debug_assertions, test))]
const USAGE: &str = "usage: voxel-industry [--radius N] [--screenshot out.png] [--hud] [--third-person] [--view surface|high|space|sun|ground] [--yaw DEG] [--height M] [--tilt T] [--pitch DEG] [--walk SECONDS] [--size WxH] [--ticks N] [--scenario cataclysm|explode|vacuum-ball|dig|chain|pit|factory|visual|dismantle|rocket|launch] [--scale N] [--bench-sim] [--bench-frames N] [--bench-fly M/S] [--bench-render N] [--bench-scenario static-world|factory|many-models|voxel-flow|smoke|full-simulation|moon-surface|horizon|cave|underground|space|mass-destruction] [--bench-out FILE.json|FILE.csv] [--bench-isolate a|b|c|d|e|f] [--profiling off|f3|benchmark] [--backend auto|vulkan|metal] [--sim-unlimited] [--render-scale 0.25..1] [--render-height PIXELS] [--vsync|--no-vsync] [--fps-limit N (0 = off, without VSync)] [--render-mode standard|cached|dda|rt] [--gi|--no-gi] [--hvic|--no-hvic] [--taa|--no-taa] [--svo|--no-svo] [--hashdag] [--voxel-budget MIB] [--reflections|--no-reflections] [--progressive 0|1|2|4 (legacy)] [--ray-cost] [--debug-view normals|cost|tree|residency|hvic|light-sun|light-sky|light-shadow|light-ao|light-ambient] [--exact-voxels] [--rt-split 1|2|4] [--quality auto|low|medium|high|ultra] [--shadows off|hard|smooth] [--dust|--no-dust] [--no-warmup] [--model-shadows|--no-model-shadows] [--fog-density 0..1] [--voxel-detail low|medium|high|ultra] [--smoothness off|screen|standard|high] [--voxel-lod-pixels 0.5..8 (diagnostic)] [--svt on|off] [--svt-budget MIB] [--svt-debug VIEW]";

#[cfg(not(any(debug_assertions, test)))]
const USAGE: &str = "usage: voxel-industry [--radius N] [--backend auto|vulkan|metal] [--render-scale 0.25..1] [--render-height PIXELS] [--vsync|--no-vsync] [--fps-limit N] [--render-mode standard|cached|rt] [--gi|--no-gi] [--hvic|--no-hvic] [--taa|--no-taa] [--svo|--no-svo] [--hashdag] [--voxel-budget MIB] [--reflections|--no-reflections] [--quality auto|low|medium|high|ultra] [--shadows off|hard|smooth] [--dust|--no-dust] [--no-warmup] [--fog-density 0..1] [--voxel-detail low|medium|high|ultra] [--smoothness off|screen|standard|high] [--voxel-lod-pixels 0.5..8 (diagnostic)] [--svt on|off] [--svt-budget MIB] [--svt-debug VIEW]";

impl Args {
    /// Whether the run ends in the interactive window rather than a capture or benchmark.
    pub fn opens_window(&self) -> bool {
        #[cfg(any(debug_assertions, test))]
        { self.screenshot.is_none() && !self.bench_sim && self.bench_frames == 0 && self.bench_render == 0 }
        #[cfg(not(any(debug_assertions, test)))]
        { true }
    }

    /// Opens the window first for interactive play, including background-prepared scenarios.
    pub fn opens_before_world(&self) -> bool {
        #[cfg(any(debug_assertions, test))]
        { self.opens_window() && self.pitch.is_none() && self.walk <= 0.0 && self.model.is_none() }
        #[cfg(not(any(debug_assertions, test)))]
        { self.model.is_none() }
    }

    pub fn has_scenario(&self) -> bool {
        #[cfg(any(debug_assertions, test))]
        { self.scenario.is_some() }
        #[cfg(not(any(debug_assertions, test)))]
        { false }
    }

    /// Renderer SVT settings from `--svt-budget` and `--svt-debug`.
    pub fn svt_settings(&self) -> vi_render::SvtSettings {
        let mut settings = vi_render::SvtSettings { debug_view: self.svt_debug, ..Default::default() };
        if let Some(mib) = self.svt_budget_mib {
            settings.budget_mib = mib;
        }
        settings
    }

    pub fn parse() -> Result<Self> {
        Self::parse_from(std::env::args().skip(1))
    }

    fn parse_from(mut it: impl Iterator<Item = String>) -> Result<Self> {
        let mut args = Self {
            model: None,
            model_animation: None,
            model_time: 0.0,
            model_scale: 1.0,
            #[cfg(any(debug_assertions, test))]
            screenshot: None,
            #[cfg(any(debug_assertions, test))]
            hud: false,
            #[cfg(any(debug_assertions, test))]
            third_person: false,
            #[cfg(any(debug_assertions, test))]
            view: View::Surface,
            #[cfg(any(debug_assertions, test))]
            size: (1600, 900),
            #[cfg(any(debug_assertions, test))]
            yaw: 0.0,
            #[cfg(any(debug_assertions, test))]
            height: 3.0,
            #[cfg(any(debug_assertions, test))]
            tilt: 0.1,
            #[cfg(any(debug_assertions, test))]
            pitch: None,
            #[cfg(any(debug_assertions, test))]
            walk: 0.0,
            radius: None,
            #[cfg(any(debug_assertions, test))]
            ticks: 0,
            #[cfg(any(debug_assertions, test))]
            scenario: None,
            #[cfg(any(debug_assertions, test))]
            bench_sim: false,
            #[cfg(any(debug_assertions, test))]
            bench_frames: 0,
            #[cfg(any(debug_assertions, test))]
            bench_render: 0,
            #[cfg(any(debug_assertions, test))]
            bench_scenario: None,
            #[cfg(any(debug_assertions, test))]
            bench_out: None,
            #[cfg(any(debug_assertions, test))]
            bench_isolate: None,
            #[cfg(any(debug_assertions, test))]
            profiling: crate::profiling::ProfilingMode::Benchmark,
            backend: None,
            #[cfg(any(debug_assertions, test))]
            sim_unlimited: false,
            #[cfg(any(debug_assertions, test))]
            scale: 1,
            render_scale: None,
            render_height: None,
            fps_limit: None,
            vsync: None,
            progressive: None,
            gi: None,
            hvic: None,
            taa: None,
            reflections: None,
            ray_cost: false,
            debug_view: None,
            bench_fly: 0.0,
            exact_voxels: false,
            tracer: None,
            svo: None,
            hashdag: false,
            voxel_budget_mib: None,
            rt_split: None,
            shadows: None,
            dust: None,
            warmup: true,
            model_shadows: None,
            svt: None,
            svt_budget_mib: None,
            svt_debug: vi_render::SvtDebugView::Off,
            dynamic_light: None,
            quality: None,
            fog_density: None,
            voxel_lod_pixels: None,
            voxel_detail: None,
            smoothness: None,
        };
        while let Some(arg) = it.next() {
            let mut value = || it.next().with_context(|| format!("{arg} needs a value\n{USAGE}"));
            match arg.as_str() {
                "--model" => args.model = Some(PathBuf::from(value()?)),
                "--model-animation" => args.model_animation = Some(value()?),
                "--model-time" => args.model_time = value()?.parse()?,
                "--model-scale" => args.model_scale = value()?.parse()?,
                #[cfg(any(debug_assertions, test))]
                "--screenshot" => args.screenshot = Some(PathBuf::from(value()?)),
                #[cfg(any(debug_assertions, test))]
                "--view" => {
                    args.view = match value()?.as_str() {
                        "surface" => View::Surface,
                        "high" => View::High,
                        "space" => View::Space,
                        "sun" => View::Sun,
                        "ground" => View::Ground,
                        other => bail!("unknown view '{other}'\n{USAGE}"),
                    }
                }
                #[cfg(any(debug_assertions, test))]
                "--size" => {
                    let v = value()?;
                    let (w, h) = v.split_once('x').with_context(|| format!("bad size '{v}'"))?;
                    args.size = (w.parse()?, h.parse()?);
                }
                #[cfg(any(debug_assertions, test))]
                "--tilt" => args.tilt = value()?.parse()?,
                #[cfg(any(debug_assertions, test))]
                "--height" => args.height = value()?.parse()?,
                #[cfg(any(debug_assertions, test))]
                "--yaw" => args.yaw = value()?.parse()?,
                #[cfg(any(debug_assertions, test))]
                "--pitch" => args.pitch = Some(value()?.parse()?),
                #[cfg(any(debug_assertions, test))]
                "--walk" => args.walk = value()?.parse()?,
                "--radius" => args.radius = Some(value()?.parse()?),
                #[cfg(any(debug_assertions, test))]
                "--ticks" => args.ticks = value()?.parse()?,
                #[cfg(any(debug_assertions, test))]
                "--scenario" => args.scenario = Some(value()?),
                #[cfg(any(debug_assertions, test))]
                "--bench-sim" => args.bench_sim = true,
                #[cfg(any(debug_assertions, test))]
                "--hud" => args.hud = true,
                #[cfg(any(debug_assertions, test))]
                "--third-person" => args.third_person = true,
                #[cfg(any(debug_assertions, test))]
                "--bench-frames" => args.bench_frames = value()?.parse()?,
                #[cfg(any(debug_assertions, test))]
                "--bench-render" => args.bench_render = value()?.parse()?,
                #[cfg(any(debug_assertions, test))]
                "--bench-scenario" => {
                    let name = value()?;
                    crate::headless::bench_preset(&name)?;
                    args.bench_scenario = Some(name);
                }
                #[cfg(any(debug_assertions, test))]
                "--bench-out" => args.bench_out = Some(PathBuf::from(value()?)),
                #[cfg(any(debug_assertions, test))]
                "--bench-isolate" => args.bench_isolate = Some(crate::headless::Isolation::parse(&value()?)?),
                #[cfg(any(debug_assertions, test))]
                "--profiling" => args.profiling = match value()?.as_str() {
                    "off" => crate::profiling::ProfilingMode::Off,
                    "f3" => crate::profiling::ProfilingMode::F3,
                    "benchmark" => crate::profiling::ProfilingMode::Benchmark,
                    other => bail!("--profiling must be off, f3 or benchmark, not '{other}'"),
                },
                "--backend" => args.backend = Some(value()?.parse()?),
                #[cfg(any(debug_assertions, test))]
                "--sim-unlimited" => args.sim_unlimited = true,
                "--render-scale" => {
                    let v: f32 = value()?.parse()?;
                    if !(vi_render::MIN_RENDER_SCALE..=1.0).contains(&v) {
                        bail!("--render-scale must be in {}..1", vi_render::MIN_RENDER_SCALE);
                    }
                    args.render_scale = Some(v);
                }
                "--render-height" => args.render_height = Some(value()?.parse()?),
                "--fps-limit" => args.fps_limit = Some(value()?.parse()?),
                "--vsync" => args.vsync = Some(true),
                "--no-vsync" => args.vsync = Some(false),
                "--gi" => args.gi = Some(true),
                "--hvic" => args.hvic = Some(true),
                "--no-hvic" => args.hvic = Some(false),
                "--taa" => args.taa = Some(true),
                "--no-taa" => args.taa = Some(false),
                "--no-gi" => args.gi = Some(false),
                "--hashdag" => args.hashdag = true,
                "--voxel-budget" => {
                    let mib: u32 = value()?.parse()?;
                    if !(1..=65536).contains(&mib) { bail!("--voxel-budget must be 1..65536 MiB"); }
                    args.voxel_budget_mib = Some(mib);
                }
                "--svo" => args.svo = Some(true),
                "--no-svo" => args.svo = Some(false),
                "--reflections" => args.reflections = Some(true),
                "--no-reflections" => args.reflections = Some(false),
                "--render-mode" => {
                    let (block, tracer) = match value()?.as_str() {
                        "standard" => (1, vi_render::RenderMode::Standard),
                        "cached" => (2, vi_render::RenderMode::Standard),
                        "dda" => (1, vi_render::RenderMode::Dda),
                        "rt" => (1, vi_render::RenderMode::Rt),
                        other => bail!("unknown render mode '{other}': standard, cached, dda or rt"),
                    };
                    args.progressive = Some(block);
                    args.tracer = Some(tracer);
                }
                "--progressive" => {
                    let block = value()?.parse()?;
                    if ![0, 1, 2, 4].contains(&block) {
                        bail!("--progressive must be 0 (samples), 1, 2 or 4");
                    }
                    args.progressive = Some(block);
                }
                "--ray-cost" => args.ray_cost = true,
                "--bench-fly" => args.bench_fly = value()?.parse()?,
                "--debug-view" => {
                    let view = value()?;
                    if !["normals", "cost", "tree", "residency", "hvic", "light-sun", "light-sky", "light-shadow", "light-ao", "light-ambient"].contains(&view.as_str()) {
                        bail!("--debug-view must be normals, cost, tree, residency, hvic or light-sun|sky|shadow|ao|ambient");
                    }
                    args.debug_view = Some(view);
                }
                "--exact-voxels" => args.exact_voxels = true,
                "--rt-split" => {
                    let split: u32 = value()?.parse()?;
                    if ![1, 2, 4].contains(&split) {
                        bail!("--rt-split must be 1, 2 or 4");
                    }
                    args.rt_split = Some(split);
                }
                "--shadows" => {
                    args.shadows = Some(match value()?.as_str() {
                        "voxel" | "hard" => vi_render::ShadowMode::Hard,
                        "smooth" => vi_render::ShadowMode::Smooth,
                        "off" => vi_render::ShadowMode::Off,
                        other => bail!("--shadows must be off, hard or smooth, not '{other}'"),
                    });
                }
                "--quality" => {
                    use crate::quality::{Preset, Quality};
                    args.quality = Some(match value()?.as_str() {
                        "auto" => Quality::Auto,
                        "low" => Quality::Preset(Preset::Low),
                        "medium" => Quality::Preset(Preset::Medium),
                        "high" => Quality::Preset(Preset::High),
                        "ultra" => Quality::Preset(Preset::Ultra),
                        other => bail!("unknown --quality '{other}' (auto, low, medium, high, ultra)"),
                    });
                }
                "--dynamic-light" => {
                    use vi_render::DynamicLight;
                    args.dynamic_light = Some(match value()?.as_str() {
                        "off" => DynamicLight::Off,
                        "low" => DynamicLight::Low,
                        "high" => DynamicLight::High,
                        other => bail!("unknown --dynamic-light '{other}' (off, low, high)"),
                    });
                }
                "--object-shadows" => bail!("--object-shadows was removed: models and buildings follow --shadows off|hard|smooth"),
                "--svt" => args.svt = Some(match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => bail!("unknown --svt '{other}' (on, off)"),
                }),
                "--svt-budget" => {
                    let mib: u32 = value()?.parse()?;
                    if !(8..=4096).contains(&mib) { bail!("--svt-budget must be 8..4096 MiB"); }
                    args.svt_budget_mib = Some(mib);
                }
                "--svt-debug" => {
                    let name = value()?;
                    args.svt_debug = vi_render::SvtDebugView::ALL.into_iter()
                        .find(|view| view.label().replace([' ', '/'], "") == name.replace(['-', '_', '/'], ""))
                        .with_context(|| format!("unknown --svt-debug '{name}' (off, virtual-pages, physical-pages, resident-missing, mip-level, streaming-activity, page-faults)"))?;
                }
                "--model-shadows" => args.model_shadows = Some(true),
                "--no-model-shadows" => args.model_shadows = Some(false),
                "--dust" => args.dust = Some(true),
                "--no-dust" => args.dust = Some(false),
                "--no-warmup" => args.warmup = false,
                "--voxel-lod-pixels" => {
                    let pixels: f32 = value()?.parse()?;
                    if !pixels.is_finite() || !(0.5..=8.0).contains(&pixels) { bail!("--voxel-lod-pixels must be in 0.5..8"); }
                    args.voxel_lod_pixels = Some(pixels);
                }
                "--voxel-detail" => {
                    use crate::graphics::VoxelDetail;
                    args.voxel_detail = Some(match value()?.as_str() {
                        "low" => VoxelDetail::Low,
                        "medium" => VoxelDetail::Medium,
                        "high" => VoxelDetail::High,
                        "ultra" => VoxelDetail::Ultra,
                        other => bail!("unknown --voxel-detail '{other}' (low, medium, high, ultra)"),
                    });
                }
                "--smoothness" | "--normals" => {
                    use crate::graphics::SmoothnessQuality;
                    args.smoothness = Some(match value()?.as_str() {
                        "off" => SmoothnessQuality::Off,
                        "screen" => SmoothnessQuality::Screen,
                        "standard" => SmoothnessQuality::Standard,
                        "high" => SmoothnessQuality::High,
                        other => bail!("unknown --smoothness '{other}' (off, screen, standard, high)"),
                    });
                }
                "--fog-density" => {
                    let density: f32 = value()?.parse()?;
                    if !density.is_finite() || !(0.0..=1.0).contains(&density) { bail!("--fog-density must be in 0..1 per metre"); }
                    args.fog_density = Some(density);
                }
                #[cfg(any(debug_assertions, test))]
                "--scale" => args.scale = value()?.parse::<u32>()?.max(1),
                "-h" | "--help" => {
                    println!("{USAGE}\nModels: --model PATH.gltf|PATH.glb [--model-animation NAME] [--model-time SECONDS] [--model-scale FACTOR]");
                    std::process::exit(0);
                }
                other => bail!("unknown argument '{other}'\n{USAGE}"),
            }
        }
        if !args.model_time.is_finite() || args.model_time < 0.0 { bail!("--model-time must be finite and non-negative"); }
        if !args.model_scale.is_finite() || args.model_scale <= 0.0 { bail!("--model-scale must be finite and positive"); }
        if args.model.is_none() && (args.model_animation.is_some() || args.model_time != 0.0 || args.model_scale != 1.0) { bail!("model options require --model PATH"); }
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Args {
        Args::parse_from(args.iter().map(|s| s.to_string())).unwrap()
    }

    #[test]
    fn shadow_flags_take_off_hard_smooth_and_reject_the_removed_one() {
        use vi_render::ShadowMode;
        for (text, mode) in [("off", ShadowMode::Off), ("hard", ShadowMode::Hard), ("voxel", ShadowMode::Hard), ("smooth", ShadowMode::Smooth)] {
            assert_eq!(parse(&["--shadows", text]).shadows, Some(mode));
        }
        assert!(Args::parse_from(["--shadows", "soft"].iter().map(|s| s.to_string())).is_err());
        let error = Args::parse_from(["--object-shadows", "hard"].iter().map(|s| s.to_string())).unwrap_err();
        assert!(error.to_string().contains("--shadows"), "{error}");
    }

    #[test]
    fn hashdag_is_independent_of_tracer_and_presets() {
        assert!(!parse(&[]).hashdag);
        let args = parse(&["--hashdag", "--svo", "--render-mode", "rt"]);
        let mut settings = crate::graphics::GraphicsSettings::default();
        settings.apply_args(&args);
        assert!(settings.hashdag);
        assert_eq!(settings.resolve_tracer(true), vi_render::RenderMode::Rt);
        settings.choose_preset(crate::quality::Preset::Low);
        assert!(settings.hashdag);
        let saved = ron::to_string(&settings).unwrap();
        assert!(!saved.contains("hashdag"));
        assert!(Args::parse_from(["--hashdag", "--bench-isolate", "e"].into_iter().map(str::to_owned)).is_ok());
        let args = parse(&["--hashdag", "--render-mode", "dda"]);
        settings.apply_args(&args);
        assert_eq!(settings.resolve_tracer(true), vi_render::RenderMode::Dda);
    }

    #[test]
    fn svo_cli_override_is_explicit_and_applied_after_quality() {
        assert_eq!(parse(&[]).svo, None);
        for (flag, enabled) in [("--svo", true), ("--no-svo", false)] {
            let args = parse(&[flag, "--quality", "ultra"]);
            assert_eq!(args.svo, Some(enabled));
            let mut settings = crate::graphics::GraphicsSettings::default();
            settings.apply_args(&args);
            assert_eq!(settings.svo, enabled);
        }
        assert_eq!(parse(&["--svo", "--no-svo"]).svo, Some(false));
    }

    #[test]
    fn removed_modes_are_rejected() {
        assert!(Args::parse_from(["--smooth".to_owned()].into_iter()).is_err());
        assert!(Args::parse_from(["--greedy-meshing".to_owned()].into_iter()).is_err());
    }

    #[test]
    fn interactive_scenario_opens_its_window_before_precomputation() {
        let args = parse(&["--scenario", "cataclysm"]);
        assert!(args.has_scenario() && args.opens_window() && args.opens_before_world());
    }

    #[test]
    fn captures_and_benchmarks_remain_headless() {
        for extra in [vec!["--screenshot", "frame.png"], vec!["--bench-sim"], vec!["--bench-frames", "3"]] {
            let mut args = vec!["--scenario", "cataclysm"];
            args.extend(extra);
            let args = parse(&args);
            assert!(!args.opens_window() && !args.opens_before_world());
        }
    }

    #[test]
    fn ordinary_play_still_opens_the_window_first() {
        let args = parse(&[]);
        assert!(!args.has_scenario() && args.opens_before_world());
    }
}
