//! Voxel Industry: destructible voxel moon with granular simulation and mining machines.

// The browser shares the simulation and graphics types with native builds, but does not use
// several native-only entry points (CLI, save worker, hardware monitor, and debug controls).
// Keep those paths available to native builds without flooding the WASM build with dead-code
// warnings for intentionally dormant APIs.
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

#[cfg(not(target_arch = "wasm32"))]
mod app;
mod args;
mod cataclysm;
mod vibrations;
mod blast;
mod sound_captions;
#[cfg(not(target_arch = "wasm32"))]
mod audio;
#[cfg(target_arch = "wasm32")]
#[path = "web_audio.rs"]
mod audio;
#[cfg(not(target_arch = "wasm32"))]
mod background;
mod build;
#[cfg(not(target_arch = "wasm32"))]
mod diagnostics;
mod game;
mod graphics;
mod hardware;
#[cfg(not(target_arch = "wasm32"))]
mod headless;
mod hud;
mod meteors;
mod moon_step;
mod player_model;
mod save;
#[cfg(not(target_arch = "wasm32"))]
mod scenarios;
mod scene;
mod sim_worker;
mod tool_model;
mod tools;
mod suction;
#[cfg(not(target_arch = "wasm32"))]
mod worldgen;

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use anyhow::{Context, Result};
#[cfg(not(target_arch = "wasm32"))]
use vi_core::config::WorldConfig;
#[cfg(not(target_arch = "wasm32"))]
use vi_core::MaterialRegistry;

#[cfg(not(target_arch = "wasm32"))]
use crate::args::Args;
#[cfg(not(target_arch = "wasm32"))]
use crate::game::Game;
#[cfg(not(target_arch = "wasm32"))]
use crate::graphics::GraphicsSettings;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<()> {
    diagnostics::init();
    let result = run();
    match &result {
        Ok(()) => log::info!("normal shutdown"),
        Err(error) => log::error!("fatal error: {error:#}\n{}", std::backtrace::Backtrace::force_capture()),
    }
    log::logger().flush();
    result
}

#[cfg(not(target_arch = "wasm32"))]
fn run() -> Result<()> {
    let args = Args::parse()?;

    let assets = vi_core::assets::find_assets_dir()?;
    let graphics_path = assets.join(graphics::USER_GRAPHICS_FILE);
    // Scripted captures stay reproducible and use defaults plus explicit CLI flags.
    let mut graphics = if args.opens_window() {
        GraphicsSettings::load(&graphics_path).unwrap_or_else(|error| {
            log::warn!("could not load graphics settings: {error:#}; using defaults");
            GraphicsSettings::default()
        })
    } else {
        GraphicsSettings::default()
    };
    graphics.apply_args(&args);
    let materials = Arc::new(MaterialRegistry::load(&assets.join("materials.ron"))?);
    let files = worldgen::WorldFiles::new(&assets);
    // Only interactive play reads and writes saves; captures and scenarios stay reproducible.
    let saves = (args.opens_window() && args.scenario.is_none()).then(|| assets.join(save::SAVES_DIR));
    let (mut config, source): (WorldConfig, _) = files.load()?;
    log::info!("world settings from {}", source.display());
    let radius = args.radius.or_else(|| {
        (args.scenario.as_deref() == Some("cataclysm")).then_some(cataclysm::DEFAULT_RADIUS)
    });
    if let Some(radius) = radius {
        config.radius_voxels = radius;
    }

    if args.opens_before_world() {
        return open_window_first(&args, files, materials, config, graphics, graphics_path, saves);
    }

    // Scenarios measure their own layouts; play starts from the save or at the launch site.
    let mut game = if args.scenario.is_none() {
        save::new_or_loaded(config.clone(), materials.clone(), saves.as_deref())?
    } else {
        Game::new(config.clone(), materials.clone())?
    };
    game.graphics_backend = graphics.backend;
    game.graphics = graphics;
    if args.sim_unlimited {
        game.sim_budget = None;
    }

    if let Some(name) = &args.scenario {
        scenarios::run(&mut game, name, args.ticks, args.scale)?;
    }
    if args.pitch.is_some() || args.walk > 0.0 {
        headless::pose_player(&mut game, args.pitch, args.walk)?;
    }
    if let Some(path) = &args.model {
        let asset = Arc::new(vi_render::ModelAsset::load(path)?);
        let animation = if let Some(name) = &args.model_animation {
            Some(asset.animation_index(name).with_context(|| {
                let names = asset.animations.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", ");
                format!("animation '{name}' not found; available: {names}")
            })?)
        } else {
            (!asset.animations.is_empty()).then_some(0)
        };
        log::info!("glTF {}: {} animation clips", path.display(), asset.animations.len());
        let up = game.player.up(&game.world);
        let forward = (game.player.heading - up * game.player.heading.dot(up)).normalize();
        let rotation = glam::Quat::from_mat3(&glam::Mat3::from_cols(forward.cross(up), up, -forward));
        let vpm = vi_core::units::VOXELS_PER_METRE;
        game.imported_models.push(vi_render::ModelInstance {
            asset,
            animation,
            time: args.model_time - game.time,
            looping: args.opens_window(),
            transform: glam::Mat4::from_scale_rotation_translation(
                glam::Vec3::splat(vpm * args.model_scale), rotation,
                game.player.feet + forward * (3.0 * vpm),
            ),
        });
    }
    if args.bench_render > 0 {
        return headless::benchmark_render(&mut game, args.view, args.size, args.bench_render, args.screenshot.as_deref());
    }
    if args.bench_frames > 0 {
        headless::benchmark_frames(&mut game, args.view, args.size, args.bench_frames)?;
    }
    if let Some(path) = &args.screenshot {
        return headless::capture(&mut game, args.view, args.yaw, args.height, args.tilt, args.size, args.hud, path);
    }
    if args.bench_sim || args.bench_frames > 0 {
        return Ok(());
    }
    // Scenarios may provide a fixed composition for captures. Interactive play should
    // always use the player camera so movement and mouse look remain visible.
    game.camera_override = None;
    let worldgen = worldgen::WorldGenPanel::new(files, materials, config, saves.clone());
    app::run(game, worldgen, graphics_path, false, saves)
}

/// Radius of the stand-in moon shown while the real one is generated, voxels.
#[cfg(not(target_arch = "wasm32"))]
const STAND_IN_RADIUS_VOXELS: u32 = 128;

/// Opens the window on a tiny stand-in moon and renders at once; the configured moon is
/// generated and uploaded in the background and replaces the stand-in when ready.
#[cfg(not(target_arch = "wasm32"))]
fn open_window_first(
    args: &Args,
    files: worldgen::WorldFiles,
    materials: Arc<MaterialRegistry>,
    config: WorldConfig,
    graphics: GraphicsSettings,
    graphics_path: PathBuf,
    saves: Option<PathBuf>,
) -> Result<()> {
    let mut small = config.clone();
    small.radius_voxels = STAND_IN_RADIUS_VOXELS;
    small.margin_voxels = STAND_IN_RADIUS_VOXELS;
    small.heightmap_resolution = None;
    let mut game = Game::new(small, materials.clone())?;
    game.graphics_backend = graphics.backend;
    game.graphics = graphics;
    if args.sim_unlimited {
        game.sim_budget = None;
    }
    let worldgen = worldgen::WorldGenPanel::new(files, materials, config, saves.clone());
    app::run(game, worldgen, graphics_path, true, saves)
}

#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(target_arch = "wasm32")]
fn main() {
    std::panic::set_hook(Box::new(|info| {
        console_error_panic_hook::hook(info);
        web::report_error(&format!("Ошибка игры: {info}"));
    }));
    let _ = console_log::init_with_level(log::Level::Info);
    wasm_bindgen_futures::spawn_local(async {
        if let Err(error) = web::run().await { web::report_error(&format!("{error:#}")); }
    });
}
