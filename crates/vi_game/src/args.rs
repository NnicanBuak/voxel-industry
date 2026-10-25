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
    /// Render one frame offscreen to this PNG and exit.
    pub screenshot: Option<PathBuf>,
    pub view: View,
    pub size: (u32, u32),
    /// Heading for `--view ground`, degrees clockwise from north.
    pub yaw: f32,
    /// Camera height for `--view ground`, metres above the surface.
    pub height: f32,
    /// Downward tilt for `--view ground`, 0 = horizon, 1 = straight down.
    pub tilt: f32,
    /// Override `radius_voxels` from world.ron.
    pub radius: Option<u32>,
    /// Simulation ticks to run before a capture.
    pub ticks: u32,
    /// Scripted setup before a capture: `explode`, `dig`, `chain`, `pit`, `factory`, `visual`.
    pub scenario: Option<String>,
    /// Print simulation timings for the scenario and exit.
    pub bench_sim: bool,
    /// Measure the offscreen frame loop with asynchronous simulation after 60 warm-up frames.
    pub bench_frames: u32,
    /// Measure a frozen render snapshot; no simulation or detail streaming during measurement.
    pub bench_render: u32,
    pub backend: vi_render::GraphicsBackend,
    /// Run all active simulation bricks, ignoring the interactive tick budget.
    pub sim_unlimited: bool,
    /// Size multiplier for stress scenarios (`factory`: production lines x N).
    pub scale: u32,
}

<<<<<<< HEAD
const USAGE: &str = "usage: voxel-industry [--radius N] [--screenshot out.png] [--view surface|high|space|sun] \
[--size WxH] [--ticks N] [--scenario explode|dig|chain|pit|factory|visual] [--scale N] [--bench-sim] [--bench-frames N] [--bench-render N] [--backend auto|vulkan|dx12|gl] [--sim-unlimited]";
=======
const USAGE: &str = "usage: voxel-industry [--radius N] [--screenshot out.png] [--view surface|high|space|sun|ground] [--yaw DEG] [--height M] [--tilt T] \
[--size WxH] [--ticks N] [--scenario explode|dig|chain] [--bench-sim]";
>>>>>>> claude/light-voxel-lighting-dae8ed

impl Args {
    pub fn parse() -> Result<Self> {
        let mut args = Self {
            screenshot: None,
            view: View::Surface,
            size: (1600, 900),
            yaw: 0.0,
            height: 3.0,
            tilt: 0.1,
            radius: None,
            ticks: 0,
            scenario: None,
            bench_sim: false,
            bench_frames: 0,
            bench_render: 0,
            backend: vi_render::GraphicsBackend::Auto,
            sim_unlimited: false,
            scale: 1,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut value = || it.next().with_context(|| format!("{arg} needs a value\n{USAGE}"));
            match arg.as_str() {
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
                "--radius" => args.radius = Some(value()?.parse()?),
                "--ticks" => args.ticks = value()?.parse()?,
                "--scenario" => args.scenario = Some(value()?),
                "--bench-sim" => args.bench_sim = true,
                "--bench-frames" => args.bench_frames = value()?.parse()?,
                "--bench-render" => args.bench_render = value()?.parse()?,
                "--backend" => args.backend = value()?.parse()?,
                "--sim-unlimited" => args.sim_unlimited = true,
                "--scale" => args.scale = value()?.parse::<u32>()?.max(1),
                "-h" | "--help" => {
                    println!("{USAGE}");
                    std::process::exit(0);
                }
                other => bail!("unknown argument '{other}'\n{USAGE}"),
            }
        }
        Ok(args)
    }
}
