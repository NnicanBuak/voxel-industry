//! Voxel Industry: destructible voxel moon with granular simulation and mining machines.

mod app;
#[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
mod lobby_transfer;
mod args;
// NOTE: not used by the winit shell yet; the `bevy-spike` bin runs it.
#[allow(dead_code)]
mod bevy_render;
#[cfg(any(debug_assertions, test))]
mod cataclysm;
mod sound_events;
mod vfx;
mod blast;
mod body_rig;
mod sound_captions;
mod audio;
mod background;
#[cfg(any(debug_assertions, test))]
mod bench_report;
mod build;
mod build_pose;
#[cfg(any(debug_assertions, test))]
mod debug_console;
mod diagnostics;
#[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
mod eos;
mod drone;
mod exposure;
mod game;
mod scene_ecs;
mod graphics;
mod hardware;
#[cfg(any(debug_assertions, test))]
mod headless;
mod hud;
mod perf_rows;
mod perf_view;
mod profiling;
mod quality;
#[cfg(any(debug_assertions, test))]
mod recording;
mod meteors;
mod machine_models;
mod rail_models;
mod rail_build;
mod rail_ghost;
mod main_menu;
mod moon_step;
mod player_model;
mod save;
mod save_container;
#[cfg(any(debug_assertions, test))]
mod scenarios;
#[cfg(test)]
mod replay_tests;
mod scene;
mod sim_worker;
mod tool_model;
mod tools;
mod tutorial;
mod suction;
mod warmup;
mod worldgen;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use vi_core::config::WorldConfig;
use vi_core::MaterialRegistry;

use crate::args::Args;
use crate::game::Game;
use crate::graphics::GraphicsSettings;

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

/// Build-time export of the local Vulkan driver cache, without saves or world generation.
fn precompile_shader_cache() -> Result<()> {
    use vi_render::{wgpu, Gpu, GraphicsBackend, StartupPreview};
    let output = std::env::var_os("VI_SHADER_CACHE_DIR")
        .map(PathBuf::from).context("Set VI_SHADER_CACHE_DIR to an isolated absolute output directory")?;
    anyhow::ensure!(output.is_absolute(), "VI_SHADER_CACHE_DIR must be absolute");
    vi_render::ShaderCache::seed_export_from_player_cache();
    let gpu = pollster::block_on(Gpu::with_ray_tracing(GraphicsBackend::Vulkan.instance(), None))?;
    anyhow::ensure!(gpu.device.features().contains(wgpu::Features::PIPELINE_CACHE),
        "The Vulkan adapter does not support persistent pipeline caches");
    let cache = gpu.pipeline_cache.as_ref().context("Pipeline cache is unavailable")?;
    // Common desktop Vulkan sRGB swapchain format. Other formats can compile at first launch.
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let _preview = StartupPreview::new_cached(&gpu.device, format, Some(cache.as_ref()));
    let progress = cache.precompile_all(&gpu.device, &gpu.queue, format, gpu.ray_tracing)
        .context("Could not start shader precompilation")?;
    match progress.details().cache {
        vi_render::DriverCacheState::Loaded { path, bytes } =>
            println!("Using compatible shader cache: {path} ({bytes} bytes)"),
        vi_render::DriverCacheState::Rejected { path, error } =>
            println!("Shader cache rejected: {path}: {error}. Compiling from scratch."),
        _ => println!("No compatible existing shader cache found. Compiling from scratch."),
    }
    let mut previous = None;
    while !progress.is_finished() {
        let counts = progress.counts();
        let stage = progress.details().stage;
        let current = (counts, stage);
        if previous.as_ref() != Some(&current) {
            println!("Shaders {}/{}: {}", counts.0, counts.1, current.1);
            previous = Some(current);
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    let details = progress.details();
    anyhow::ensure!(details.error.is_none(), "Shader precompilation failed: {:?}", details.error);
    let (done, total) = progress.counts();
    anyhow::ensure!(done == total && total > 0, "Shader precompilation incomplete: {done}/{total}");
    anyhow::ensure!(!details.pipelines.iter().any(|pipeline| pipeline.failed),
        "A shader pipeline failed during preparation");
    println!("Shaders {done}/{total}: complete");
    Ok(())
}

fn run() -> Result<()> {
    if std::env::args_os().nth(1).is_some_and(|arg| arg == "--precompile-shaders") {
        anyhow::ensure!(std::env::args_os().len() == 2, "--precompile-shaders does not accept additional arguments");
        return precompile_shader_cache();
    }
    if std::env::args_os().nth(1).is_some_and(|arg| arg == "--eos-connect-check") {
        anyhow::ensure!(std::env::args_os().len() == 2, "--eos-connect-check does not accept additional arguments");
        #[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
        return eos::connect_check();
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc")))]
        anyhow::bail!("--eos-connect-check is supported on Windows x64 MSVC only");
    }
    #[cfg(any(debug_assertions, test))]
    {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        if recording::window::requested(&raw) {
            return recording::window::run(raw);
        }
        if recording::cli::requested(&raw) {
            let code = recording::cli::run(raw)?;
            log::logger().flush();
            std::process::exit(code);
        }
    }
    let args = Args::parse()?;
    // Captures and benchmarks (agents, scripts) keep their own driver cache, so builds with other
    // shader versions do not overwrite the one the player's game reads.
    if !args.opens_window() {
        vi_render::set_shader_cache_profile("headless");
    }

    let assets = vi_core::assets::find_assets_dir(env!("VI_ASSET_BUILD_ID"))?;
    // Saves and player preferences live in the per-user data directory, not beside the game.
    let user_data = vi_core::assets::user_data_dir()?;
    let graphics_path = user_data.join(graphics::USER_GRAPHICS_FILE);
    // Scripted captures stay reproducible and use defaults plus explicit CLI flags.
    let mut graphics = if args.opens_window() {
        GraphicsSettings::load(&graphics_path).unwrap_or_else(|error| {
            log::warn!("could not load graphics settings: {error:#}; using defaults");
            GraphicsSettings::default()
        })
    } else {
        GraphicsSettings::default()
    };
    warmup::set_enabled(args.warmup && args.opens_window() && !args.has_scenario());
    let materials = Arc::new(MaterialRegistry::load(&assets.join("materials.ron"))?);
    // Only interactive play reads and writes saves; captures and scenarios stay reproducible.
    let saves = (args.opens_window() && !args.has_scenario()).then(|| user_data.join(save::SAVES_DIR));
    // Interactive startup opens the catalog. Each chosen file supplies its complete World Config.
    let mut config = WorldConfig::default();
    if saves.is_some() {
        config.seed = worldgen::random_seed();
    }
    let radius = args.radius;
    #[cfg(any(debug_assertions, test))]
    let radius = radius.or_else(|| {
        (args.scenario.as_deref() == Some("cataclysm")).then_some(cataclysm::DEFAULT_RADIUS)
    });
    if let Some(radius) = radius {
        config.radius_voxels = radius;
        config.heightmap_resolution = Some(worldgen::heightmap_for_radius(radius));
    }
    // Keep atmospheric depth consistent across planet sizes.
    graphics.fog_density = 8.192 / config.radius_voxels.max(1) as f32;
    graphics.apply_args(&args);

    if args.opens_before_world() {
        return open_window_first(&args, materials, config, graphics, graphics_path, saves);
    }

    // Scenarios measure their own layouts; play starts from the save or at the launch site.
    let mut game = if !args.has_scenario() {
        save::new_or_loaded(config.clone(), materials.clone(), saves.as_deref())?
    } else {
        Game::new(config.clone(), materials.clone())?
    };
    game.graphics_backend = graphics.backend;
    game.graphics = graphics;
    #[cfg(any(debug_assertions, test))]
    if args.sim_unlimited {
        game.sim_budget = None;
    }

    #[cfg(any(debug_assertions, test))]
    let preset = args.bench_scenario.as_deref().map(headless::bench_preset).transpose()?;
    #[cfg(any(debug_assertions, test))]
    {
        if let Some(preset) = &preset {
            if preset.sim_unlimited {
                game.sim_budget = None;
            }
            if let Some(dust) = preset.dust {
                game.graphics.dust = dust;
            }
        }
        let preset_scenario = preset.as_ref().and_then(|p| p.scenario);
        if let Some(name) = args.scenario.as_deref().or(preset_scenario) {
            let ticks = if args.ticks > 0 { args.ticks } else { preset.as_ref().map_or(0, |p| p.ticks) };
            scenarios::run(&mut game, name, ticks, args.scale)?;
        }
        if args.pitch.is_some() || args.walk > 0.0 {
            headless::pose_player(&mut game, args.pitch, args.walk)?;
        }
        game.third_person = args.third_person;
    }
    if let Some(path) = &args.model {
        let asset = vi_render::ModelAsset::load(path)?;
        let asset = Arc::new(asset);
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
        game.scene.import(vi_render::ModelInstance {
            asset,
            animation,
            time: args.model_time - game.time,
            looping: args.opens_window(),
            shadow_only: false, layer: vi_render::ModelLayer::World, build: None, pose_tweak: None,
            transform: glam::Mat4::from_scale_rotation_translation(
                glam::Vec3::splat(vpm * args.model_scale), rotation,
                game.player.feet + forward * (3.0 * vpm),
            ),
        });
    }
    #[cfg(any(debug_assertions, test))]
    {
        if let Some(preset) = preset.as_ref().filter(|p| p.models_per_scale > 0) {
            headless::add_model_grid(&mut game, preset.models_per_scale * args.scale)?;
        }
        let bench = headless::BenchOptions {
            profiling: args.profiling,
            out: args.bench_out.clone(),
            scenario: args.bench_scenario.clone().or_else(|| args.scenario.clone()).unwrap_or_else(|| "none".into()),
            scale: args.scale,
            isolation: args.bench_isolate,
            fly: args.bench_fly,
        };
        let view = preset.as_ref().and_then(|p| p.view).unwrap_or(args.view);
        if args.bench_render > 0 {
            return headless::benchmark_render(&mut game, view, args.size, args.bench_render, args.screenshot.as_deref(), &bench);
        }
        if args.bench_frames > 0 {
            headless::benchmark_frames(&mut game, view, args.size, args.bench_frames, &bench)?;
        }
        if let Some(path) = &args.screenshot {
            return headless::capture(&mut game, args.view, args.yaw, args.height, args.tilt, args.size, args.hud, path,
            );
        }
        if args.bench_sim || args.bench_frames > 0 {
            return Ok(());
        }
    }
    // Scenarios may provide a fixed composition for captures. Interactive play should
    // always use the player camera so movement and mouse look remain visible.
    game.camera_override = None;
    let worldgen = worldgen::WorldGenPanel::new(materials, config, saves.clone());
    app::run(game, worldgen, graphics_path, false, saves)
}

/// Radius of the stand-in moon shown while the real one is generated, voxels.
const STAND_IN_RADIUS_VOXELS: u32 = 128;

/// Opens the window on a tiny stand-in moon and renders at once; the configured moon is
/// generated and uploaded in the background and replaces the stand-in when ready.
fn open_window_first(
    _args: &Args,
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
    #[cfg(any(debug_assertions, test))]
    if _args.sim_unlimited {
        game.sim_budget = None;
    }
    #[allow(unused_mut)]
    let mut worldgen = worldgen::WorldGenPanel::new(materials, config, saves.clone());
    #[cfg(any(debug_assertions, test))]
    if _args.has_scenario() { worldgen.set_startup_scenario(_args.clone()); }
    app::run(game, worldgen, graphics_path, true, saves)
}
