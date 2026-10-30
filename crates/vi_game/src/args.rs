use std::path::PathBuf;

use anyhow::{bail, Context, Result};

/// Camera preset for offscreen captures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    pub screenshot: Option<PathBuf>,
    /// Draw the in-game HUD (panels, rocket hologram) over the capture.
    pub hud: bool,
    pub view: View,
    pub size: (u32, u32),
    /// Heading for `--view ground`, degrees clockwise from north.
    pub yaw: f32,
    /// Camera height for `--view ground`, metres above the surface.
    pub height: f32,
    /// Downward tilt for `--view ground`, 0 = horizon, 1 = straight down.
    pub tilt: f32,
    /// Look pitch for captures, degrees (negative looks down).
    pub pitch: Option<f32>,
    /// Seconds of scripted forward walking before a capture (after settling on the ground).
    pub walk: f32,
    /// Override `radius_voxels` from world.ron.
    pub radius: Option<u32>,
    /// Simulation ticks to run before a capture.
    pub ticks: u32,
    /// Scripted setup before a capture: `explode`, `dig`, `chain`, `pit`, `factory`, `visual`, `dismantle`,
    /// `rocket`, `launch`, `cataclysm`.
    pub scenario: Option<String>,
    /// Print simulation timings for the scenario and exit.
    pub bench_sim: bool,
    /// Measure the offscreen frame loop with asynchronous simulation after 60 warm-up frames.
    pub bench_frames: u32,
    /// Measure a frozen render snapshot; no simulation or detail streaming during measurement.
    pub bench_render: u32,
    /// Overrides the saved graphics API for this launch.
    pub backend: Option<vi_render::GraphicsBackend>,
    /// Run all active simulation bricks, ignoring the interactive tick budget.
    pub sim_unlimited: bool,
    /// Size multiplier for stress scenarios (`factory`: production lines x N).
    pub scale: u32,
    /// World render resolution relative to the output, 0.25..1. Default: 1.
    pub render_scale: Option<f32>,
    /// Window frame rate cap without VSync, 0 = uncapped. Default: 60.
    pub fps_limit: Option<u32>,
    /// Override the saved VSync preference. Default: enabled.
    pub vsync: Option<bool>,
    /// Progressive world tracing block edge: 1 (off), 2 or 4.
    pub progressive: Option<u32>,
    pub gi: Option<bool>,
    /// Render the ray cost debug view.
    pub ray_cost: bool,
    /// Sun shadow quality override.
    pub shadows: Option<vi_render::ShadowMode>,
    /// Near rasterization radius in world voxels, 0 = off.
    pub raster_near: Option<u32>,
    /// Experimental smooth voxel surfaces.
    pub smooth_voxels: bool,
    /// Dust accompanying voxel flights, independently of Smooth.
    pub dust: Option<bool>,
    pub fog_density: Option<f32>,
}

const USAGE: &str = "usage: voxel-industry [--radius N] [--screenshot out.png] [--hud] [--view surface|high|space|sun|ground] [--yaw DEG] [--height M] [--tilt T] [--pitch DEG] [--walk SECONDS] [--size WxH] [--ticks N] [--scenario cataclysm|explode|dig|chain|pit|factory|visual|dismantle|rocket|launch] [--scale N] [--bench-sim] [--bench-frames N] [--bench-render N] [--backend auto|vulkan|metal|dx12] [--sim-unlimited] [--render-scale 0.25..1] [--vsync|--no-vsync] [--fps-limit N (0 = off, without VSync)] [--render-mode standard|cached] [--gi|--no-gi] [--progressive 0|1|2|4 (legacy)] [--ray-cost] [--shadows hard|off] [--raster-near VOXELS (0 = off)] [--smooth] [--dust|--no-dust] [--fog-density 0..1]";

impl Args {
    /// Whether the run ends in the interactive window rather than a capture or benchmark.
    pub fn opens_window(&self) -> bool {
        self.screenshot.is_none() && !self.bench_sim && self.bench_frames == 0 && self.bench_render == 0
    }

    /// Whether the window can open before the moon exists: no scripted setup needs the world.
    pub fn opens_before_world(&self) -> bool {
        self.opens_window() && self.scenario.is_none() && self.pitch.is_none() && self.walk <= 0.0 && self.model.is_none()
    }

    pub fn parse() -> Result<Self> {
        let mut args = Self {
            model: None,
            model_animation: None,
            model_time: 0.0,
            model_scale: 1.0,
            screenshot: None,
            hud: false,
            view: View::Surface,
            size: (1600, 900),
            yaw: 0.0,
            height: 3.0,
            tilt: 0.1,
            pitch: None,
            walk: 0.0,
            radius: None,
            ticks: 0,
            scenario: None,
            bench_sim: false,
            bench_frames: 0,
            bench_render: 0,
            backend: None,
            sim_unlimited: false,
            scale: 1,
            render_scale: None,
            fps_limit: None,
            vsync: None,
            progressive: None,
            gi: None,
            ray_cost: false,
            shadows: None,
            raster_near: None,
            smooth_voxels: false,
            dust: None,
            fog_density: None,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut value = || it.next().with_context(|| format!("{arg} needs a value\n{USAGE}"));
            match arg.as_str() {
                "--model" => args.model = Some(PathBuf::from(value()?)),
                "--model-animation" => args.model_animation = Some(value()?),
                "--model-time" => args.model_time = value()?.parse()?,
                "--model-scale" => args.model_scale = value()?.parse()?,
                "--screenshot" => args.screenshot = Some(PathBuf::from(value()?)),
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
                "--size" => {
                    let v = value()?;
                    let (w, h) = v.split_once('x').with_context(|| format!("bad size '{v}'"))?;
                    args.size = (w.parse()?, h.parse()?);
                }
                "--tilt" => args.tilt = value()?.parse()?,
                "--height" => args.height = value()?.parse()?,
                "--yaw" => args.yaw = value()?.parse()?,
                "--pitch" => args.pitch = Some(value()?.parse()?),
                "--walk" => args.walk = value()?.parse()?,
                "--radius" => args.radius = Some(value()?.parse()?),
                "--ticks" => args.ticks = value()?.parse()?,
                "--scenario" => args.scenario = Some(value()?),
                "--bench-sim" => args.bench_sim = true,
                "--hud" => args.hud = true,
                "--bench-frames" => args.bench_frames = value()?.parse()?,
                "--bench-render" => args.bench_render = value()?.parse()?,
                "--backend" => args.backend = Some(value()?.parse()?),
                "--sim-unlimited" => args.sim_unlimited = true,
                "--render-scale" => {
                    let v: f32 = value()?.parse()?;
                    if !(vi_render::MIN_RENDER_SCALE..=1.0).contains(&v) {
                        bail!("--render-scale must be in {}..1", vi_render::MIN_RENDER_SCALE);
                    }
                    args.render_scale = Some(v);
                }
                "--fps-limit" => args.fps_limit = Some(value()?.parse()?),
                "--vsync" => args.vsync = Some(true),
                "--no-vsync" => args.vsync = Some(false),
                "--gi" => args.gi = Some(true),
                "--no-gi" => args.gi = Some(false),
                "--render-mode" => args.progressive = Some(match value()?.as_str() {
                    "standard" => 1, "cached" => 2,
                    other => bail!("unknown render mode '{other}': standard or cached"),
                }),
                "--progressive" => {
                    let block = value()?.parse()?;
                    if ![0, 1, 2, 4].contains(&block) {
                        bail!("--progressive must be 0 (samples), 1, 2 or 4");
                    }
                    args.progressive = Some(block);
                }
                "--ray-cost" => args.ray_cost = true,
                "--shadows" => {
                    args.shadows = Some(match value()?.as_str() {
                        "hard" => vi_render::ShadowMode::Hard,
                        "off" => vi_render::ShadowMode::Off,
                        other => bail!("--shadows must be hard or off, not '{other}'"),
                    });
                }
                "--raster-near" => args.raster_near = Some(value()?.parse()?),
                "--smooth" => args.smooth_voxels = true,
                "--dust" => args.dust = Some(true),
                "--no-dust" => args.dust = Some(false),
                "--fog-density" => {
                    let density: f32 = value()?.parse()?;
                    if !density.is_finite() || !(0.0..=1.0).contains(&density) { bail!("--fog-density must be in 0..1 per metre"); }
                    args.fog_density = Some(density);
                }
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
