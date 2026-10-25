//! Voxel Industry: destructible voxel moon with granular simulation and mining machines.

mod app;
mod args;
mod game;
mod headless;
mod hud;
mod scenarios;
mod scene;
mod tools;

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
    let mut config: WorldConfig = vi_core::assets::load_ron(&assets.join("world.ron"))?;
    if let Some(radius) = args.radius {
        config.radius_voxels = radius;
    }

    let mut game = Game::new(config, materials)?;

    if let Some(name) = &args.scenario {
        scenarios::run(&mut game, name, args.ticks)?;
    }
    if let Some(path) = &args.screenshot {
        return headless::capture(&mut game, args.view, args.yaw, args.height, args.tilt, args.size, path);
    }
    if args.bench_sim {
        return Ok(());
    }
    app::run(game)
}
