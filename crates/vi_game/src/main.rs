//! Voxel Industry: destructible voxel moon with granular simulation and mining machines.

mod app;
mod args;
mod background;
mod build;
mod game;
mod headless;
mod hud;
mod moon_step;
mod player_model;
mod scenarios;
mod scene;
mod sim_worker;
mod tool_model;
mod tools;
mod worldgen;

use std::sync::Arc;

use anyhow::Result;
use vi_core::config::WorldConfig;
use vi_core::MaterialRegistry;

use crate::args::Args;
use crate::game::Game;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"))
        .init();
    let args = Args::parse()?;

    let assets = vi_core::assets::find_assets_dir()?;
    let materials = Arc::new(MaterialRegistry::load(&assets.join("materials.ron"))?);
    let files = worldgen::WorldFiles::new(&assets);
    let (mut config, source): (WorldConfig, _) = files.load()?;
    log::info!("world settings from {}", source.display());
    if let Some(radius) = args.radius {
        config.radius_voxels = radius;
    }

    if args.opens_before_world() {
        return open_window_first(&args, files, materials, config);
    }

    let mut game = Game::new(config.clone(), materials.clone())?;
    game.graphics_backend = args.backend;
    game.render_scale = args.render_scale.unwrap_or(1.0);
    game.progressive = args.progressive;
    game.ray_cost_view = args.ray_cost;
    if args.sim_unlimited {
        game.sim_budget = None;
    }

    if let Some(name) = &args.scenario {
        scenarios::run(&mut game, name, args.ticks, args.scale)?;
    }
    if args.pitch.is_some() || args.walk > 0.0 {
        headless::pose_player(&mut game, args.pitch, args.walk)?;
    }
    if args.bench_render > 0 {
        return headless::benchmark_render(&mut game, args.view, args.size, args.bench_render, args.screenshot.as_deref());
    }
    if args.bench_frames > 0 {
        headless::benchmark_frames(&mut game, args.view, args.size, args.bench_frames)?;
    }
    if let Some(path) = &args.screenshot {
        return headless::capture(&mut game, args.view, args.yaw, args.height, args.tilt, args.size, path);
    }
    if args.bench_sim || args.bench_frames > 0 {
        return Ok(());
    }
    // The full-resolution raymarch saturates the GPU and starves the desktop compositor;
    // the window starts at half resolution unless asked otherwise (F4 cycles it).
    game.render_scale = args.render_scale.unwrap_or(app::DEFAULT_RENDER_SCALE);
    let worldgen = worldgen::WorldGenPanel::new(files, materials, config);
    app::run(game, worldgen, args.fps_limit.unwrap_or(app::DEFAULT_FPS_LIMIT), false)
}

/// Radius of the stand-in moon shown while the real one is generated, voxels.
const STAND_IN_RADIUS_VOXELS: u32 = 128;

/// Opens the window on a tiny stand-in moon and renders at once; the configured moon is
/// generated and uploaded in the background and replaces the stand-in when ready.
fn open_window_first(
    args: &Args,
    files: worldgen::WorldFiles,
    materials: Arc<MaterialRegistry>,
    config: WorldConfig,
) -> Result<()> {
    let mut small = config.clone();
    small.radius_voxels = STAND_IN_RADIUS_VOXELS;
    small.margin_voxels = STAND_IN_RADIUS_VOXELS;
    small.heightmap_resolution = None;
    let mut game = Game::new(small, materials.clone())?;
    game.graphics_backend = args.backend;
    game.render_scale = args.render_scale.unwrap_or(app::DEFAULT_RENDER_SCALE);
    if args.sim_unlimited {
        game.sim_budget = None;
    }
    game.progressive = args.progressive;
    game.ray_cost_view = args.ray_cost;
    let worldgen = worldgen::WorldGenPanel::new(files, materials, config);
    app::run(game, worldgen, args.fps_limit.unwrap_or(app::DEFAULT_FPS_LIMIT), true)
}
