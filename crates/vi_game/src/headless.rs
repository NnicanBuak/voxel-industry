use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use vi_render::{wgpu, Camera, Gpu, VoxelRenderer};

use crate::args::View;
use crate::bench_report::{git_revision, GpuLog, Report};
use crate::game::{FrameInput, Game};
use crate::profiling::{percentiles, PerfCollector, ProfilingMode};

/// How a benchmark run is labelled and instrumented.
#[derive(Clone, Debug)]
pub struct BenchOptions {
    /// Off measures the unprofiled game; F3 adds GPU timers, readback and the hardware monitor;
    /// Benchmark adds GPU timers and readback only.
    pub profiling: ProfilingMode,
    /// JSON or CSV record of the run.
    pub out: Option<PathBuf>,
    /// Name of the scenario preset, for the record.
    pub scenario: String,
    pub scale: u32,
    /// `--bench-isolate`: which part of the frame the run measures.
    pub isolation: Option<Isolation>,
    /// Camera flight speed of the frame loop, m/s (`--bench-fly`); 0 keeps it still.
    pub fly: f32,
}

/// Renderer work of `--bench-isolate`. Every mode traces the same scene from the same camera and
/// adds one cost to its predecessor (B swaps the tracer instead), so the step from one mode to
/// the next shows where the GPU time goes. Images of A-E are diagnostic and intentionally plain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isolation {
    /// Hardware primary rays over resident voxels only; no shadows, flat shading.
    A,
    /// Software DDA primary rays into the same G-buffer; no shadows, flat shading.
    B,
    /// Hybrid: hardware rays near the camera, DDA far field; no shadows, flat shading.
    C,
    /// Hybrid with sun shadow rays; flat shading.
    D,
    /// Hybrid with shadows and the full voxel surface shading (normals, AO, colour LOD).
    E,
    /// The game frame as configured: models, particles, smoke, GI, model shadows.
    F,
}

impl Isolation {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name.to_ascii_lowercase().as_str() {
            "a" => Self::A,
            "b" => Self::B,
            "c" => Self::C,
            "d" => Self::D,
            "e" => Self::E,
            "f" => Self::F,
            other => anyhow::bail!("--bench-isolate must be a, b, c, d, e or f, not '{other}'"),
        })
    }

    /// Whether models, boxes, particles and smoke are drawn.
    fn draws_scene(self) -> bool {
        self == Self::F
    }

    fn apply(self, renderer: &mut VoxelRenderer) {
        if self == Self::F {
            return;
        }
        renderer.render_mode = if self == Self::B { vi_render::RenderMode::Dda } else { vi_render::RenderMode::Rt };
        renderer.exact_voxels = matches!(self, Self::A | Self::B);
        renderer.shadows = if matches!(self, Self::D | Self::E) { vi_render::ShadowMode::Voxel } else { vi_render::ShadowMode::Off };
        renderer.flat_shading = self != Self::E;
        renderer.gi = false;
        renderer.progressive = 1;
        renderer.dust = false;
        renderer.model_shadows = false;
        renderer.voxel_object_shadows = false;
    }
}

/// Box objects and glTF models of the frame; none while an isolation mode leaves them out.
fn scene_content(game: &Game, opts: &BenchOptions) -> (Vec<vi_render::ObjectInstance>, Vec<vi_render::ModelInstance>) {
    if opts.isolation.is_none_or(Isolation::draws_scene) {
        (game.overlay_instances(), game.model_instances())
    } else {
        (Vec::new(), Vec::new())
    }
}

/// Scenario presets of `--bench-scenario`. The names describe the load, not the scenario code.
pub struct BenchPreset {
    /// Scripted setup from `scenarios.rs`, if any.
    pub scenario: Option<&'static str>,
    /// Simulation ticks run after the setup, so flights and dust are in the air.
    pub ticks: u32,
    pub sim_unlimited: bool,
    pub dust: Option<bool>,
    /// glTF models placed around the player, per `--scale` step.
    pub models_per_scale: u32,
    /// Fixed benchmark camera; overrides `--view` so a scene name alone pins the composition.
    pub view: Option<View>,
}

pub const BENCH_SCENARIOS: &str = "static-world|factory|many-models|voxel-flow|smoke|full-simulation|moon-surface|horizon|cave|materials|underground|space|mass-destruction";

pub fn bench_preset(name: &str) -> Result<BenchPreset> {
    let none = BenchPreset { scenario: None, ticks: 0, sim_unlimited: false, dust: None, models_per_scale: 0, view: None };
    Ok(match name {
        "static-world" => none,
        "factory" => BenchPreset { scenario: Some("factory"), ..none },
        "many-models" => BenchPreset { models_per_scale: 64, ..none },
        "voxel-flow" => BenchPreset { scenario: Some("explode"), ticks: 4, dust: Some(false), ..none },
        "smoke" => BenchPreset { scenario: Some("explode"), ticks: 4, dust: Some(true), ..none },
        "full-simulation" => BenchPreset { scenario: Some("factory"), sim_unlimited: true, ..none },
        // Renderer comparison scenes: all but the last are frozen-frame scenes (`--bench-render`);
        // mass-destruction needs the frame loop (`--bench-frames`) because its geometry keeps
        // changing. Each pins its camera, so repeated runs see the same pixels.
        "moon-surface" => BenchPreset { scenario: Some("rt-surface"), ..none },
        "horizon" => BenchPreset { scenario: Some("rt-horizon"), ..none },
        "cave" => BenchPreset { scenario: Some("rt-cave"), ..none },
        "materials" => BenchPreset { scenario: Some("materials"), ..none },
        "underground" => BenchPreset { scenario: Some("rt-underground"), ..none },
        "space" => BenchPreset { view: Some(View::Space), ..none },
        "mass-destruction" => BenchPreset { scenario: Some("rt-destruction"), sim_unlimited: true, dust: Some(false), ..none },
        other => anyhow::bail!("unknown --bench-scenario '{other}': {BENCH_SCENARIOS}"),
    })
}

/// Places `count` copies of one glTF model in a grid in front of the player.
pub fn add_model_grid(game: &mut Game, count: u32) -> Result<()> {
    let path = Path::new("assets/models/drill.glb");
    let mut asset = vi_render::ModelAsset::load(path).with_context(|| format!("loading {}", path.display()))?;
    crate::svt::attach_file(&mut asset, path);
    let asset = std::sync::Arc::new(asset);
    let frame = game.spawn.frame;
    let vpm = vi_core::units::VOXELS_PER_METRE;
    let columns = (count as f32).sqrt().ceil().max(1.0) as u32;
    let rotation = glam::Quat::from_mat3(&glam::Mat3::from_cols(frame.north.cross(frame.up), frame.up, -frame.north));
    for index in 0..count {
        let (column, row) = ((index % columns) as f32, (index / columns) as f32);
        let at = game.spawn.feet
            + frame.north * ((4.0 + row * 2.0) * vpm)
            + frame.east * ((column - columns as f32 * 0.5) * 2.0 * vpm)
            + frame.up * (0.5 * vpm);
        game.imported_models.push(vi_render::ModelInstance {
            asset: asset.clone(),
            animation: (!asset.animations.is_empty()).then_some(0),
            time: 0.0,
            looping: true,
            shadow_only: false, layer: vi_render::ModelLayer::World, lod: vi_render::ModelLodPolicy::MeshOnly, build: None, pose_tweak: None,
            transform: glam::Mat4::from_scale_rotation_translation(glam::Vec3::splat(vpm), rotation, at),
        });
    }
    log::info!("many-models: {count} glTF instances of {}", path.display());
    Ok(())
}

/// Opens the GPU; the device gets ray query when the RT tracer was requested, by the settings or
/// by an isolation mode.
pub(crate) fn open_gpu(game: &Game, opts: Option<&BenchOptions>) -> Result<Gpu> {
    let instance = game.graphics_backend.instance();
    let isolated = opts.and_then(|o| o.isolation).is_some_and(|i| i != Isolation::F);
    Ok(if game.graphics.tracer != vi_render::RenderMode::Standard || isolated {
        pollster::block_on(Gpu::with_ray_tracing(instance, None))?
    } else {
        pollster::block_on(Gpu::new(instance, None))?
    })
}

pub(crate) fn configure_bench_renderer(game: &mut Game, renderer: &mut VoxelRenderer, opts: &BenchOptions, size: (u32, u32)) {
    game.graphics.scale_in_use = game.graphics.effective_scale(size.1);
    renderer.render_scale = game.graphics.scale_in_use;
    game.graphics.apply_to_renderer(renderer);
    renderer.ray_cost = game.graphics.ray_cost;
    renderer.exact_voxels = game.graphics.exact_voxels;
    renderer.render_mode = game.graphics.tracer;
    renderer.rt_split = game.graphics.rt_split;
    // Benchmarks measure the finished mirror, not the build-up of it.
    renderer.rt_build_budget = usize::MAX;
    game.configure_scenario_renderer(renderer);
    if let Some(isolation) = opts.isolation {
        isolation.apply(renderer);
    }
    renderer.set_profiling(opts.profiling.gpu_timers());
}

/// The F3 screen's background work, so its cost shows up in an F3 run.
fn start_hardware_monitor(opts: &BenchOptions) -> Option<crate::hardware::HardwareMonitor> {
    opts.profiling.hardware_monitor().then(|| crate::hardware::HardwareMonitor::start().ok()).flatten()
}

/// Waits for the RT tracer to pass its self-test and build the world; a no-op for the DDA.
pub(crate) fn wait_for_rt(gpu: &Gpu, renderer: &mut VoxelRenderer, game: &mut Game) -> Result<()> {
    if renderer.render_mode == vi_render::RenderMode::Standard {
        return Ok(());
    }
    let started = Instant::now();
    if !renderer.wait_for_rt(&gpu.device, &gpu.queue, &mut game.world, Duration::from_secs(180)) {
        anyhow::bail!("the ray tracing renderer did not become ready: {:?}", renderer.rt_status());
    }
    let status = renderer.rt_status();
    log::info!(
        "ray tracing ready after {:.2}s: self-test {:?} ms, {} regions, {} chunks, {:.2} MiB of occupancy data",
        started.elapsed().as_secs_f32(),
        status.self_test_ms,
        status.stats.regions,
        status.stats.prims,
        status.stats.data_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

/// Settings, hardware and measurement conditions common to every record.
#[allow(clippy::too_many_arguments)]
fn base_report(
    report: &mut Report,
    kind: &str,
    game: &Game,
    gpu: &Gpu,
    renderer: &VoxelRenderer,
    opts: &BenchOptions,
    size: (u32, u32),
    frames: u32,
    warmup: u32,
    camera: &Camera,
) {
    let info = gpu.adapter.get_info();
    let vec = |v: glam::Vec3| format!("{:.3} {:.3} {:.3}", v.x, v.y, v.z);
    report
        .text("benchmark", kind)
        .text("commit", git_revision())
        .text("gpu", info.name.clone())
        .text("gpu_backend", format!("{:?}", info.backend))
        .text("gpu_driver", format!("{} {}", info.driver, info.driver_info).trim().to_owned())
        .num("width", size.0)
        .num("height", size.1)
        .num("render_scale", renderer.render_scale)
        .text("render_mode", if renderer.progressive == 1 { "standard" } else { "cached" })
        .flag("gi", renderer.gi)
        .flag("exact_voxels", renderer.exact_voxels)
        .flag("svo", renderer.svo && !renderer.hashdag)
        .flag("hashdag", renderer.hashdag)
        .text("tracer", format!("{:?}", renderer.render_mode))
        .num("rt_blas_split", renderer.rt_split)
        .text("shadows", format!("{:?}", renderer.shadows))
        .flag("dust", renderer.dust)
        .num("fog_density", renderer.fog_density)
        .num("object_draw_radius_m", game.graphics.object_draw_radius_m as f64)
        .text("isolation", opts.isolation.map_or_else(|| "none".to_owned(), |i| format!("{i:?}")))
        .flag("flat_shading", renderer.flat_shading)
        .text("scenario", opts.scenario.clone())
        .num("scale", opts.scale)
        // World-space camera and sun, so a changed composition shows up in the record.
        .text("camera_position", vec(camera.position))
        .text("camera_forward", vec(camera.forward))
        .num("camera_fov_y_deg", camera.fov_y.to_degrees())
        .text("sun_dir", vec(game.sky().sun_dir))
        .num("radius_voxels", game.world.radius())
        .num("voxel_size_m", vi_core::units::WORLD_VOXEL_SIZE_M)
        .text("gpu_lighting_scope", "surface lighting included in world/models/particles; GI timed separately")
        .text("profiling", format!("{:?}", opts.profiling))
        .num("frames", frames)
        .num("warmup_frames", warmup)
        .flag("sim_unlimited", game.sim_budget.is_none())
        .num("simulation_nominal_hz", crate::game::SIM_HZ)
        .text("granular_budget", game.sim_budget.map_or_else(|| "unlimited".to_owned(),
            |budget| format!("{} bricks (work limit, no time limit)", budget.max_bricks)))
        .num("machines", game.machines.count() as f64)
        .num("resident_regions", game.world.resident_chunks().count() as f64)
        .num("resident_coarse_proxies", game.world.resident_chunks().filter(|(_, c)| matches!(c, vi_world::Chunk::Coarse(_))).count() as f64)
        .text("ui", "not drawn (offscreen, no vsync)");
    // Everything the process allocated on the device (buffers, textures, acceleration structures).
    match gpu.device.generate_allocator_report() {
        Some(memory) => report.num("gpu_allocated_bytes", memory.total_allocated_bytes as f64),
        None => report.missing("gpu_allocated_bytes"),
    };
}

fn frame_fields(report: &mut Report, times: &[f32], elapsed: f32, frames: u32) {
    let p = percentiles(times.iter().copied());
    report
        .num("fps", frames as f32 / elapsed)
        .num("frame_p50_ms", p.p50)
        .num("frame_p95_ms", p.p95)
        .num("frame_p99_ms", p.p99)
        .num("frame_max_ms", p.max);
}

fn render_counter_fields(report: &mut Report, renderer: &VoxelRenderer, uploaded_bytes: u64, frames: u32) {
    let stats = renderer.frame_stats();
    report
        .num("draw_calls", stats.draw_calls)
        .text("draw_calls_scope", "last measured frame; upload bytes are averaged")
        .num("gpu_world_cache_bytes", renderer.upload_stats().gpu_bytes as f64)
        .num("hashdag_live_nodes", renderer.upload_stats().dag_nodes)
        .num("hashdag_allocated_slots", renderer.upload_stats().dag_slots)
        .num("hashdag_revision", renderer.upload_stats().dag_revision as f64)
        .missing("gpu_process_resident_bytes")
        .num("gltf_drawn", stats.models_drawn)
        .num("gltf_culled", stats.models_culled)
        .num("gltf_draw_calls", stats.model_draw_calls)
        .num("impostors_drawn",stats.impostors_drawn)
        .num("impostor_draw_calls",stats.impostor_draw_calls)
        .num("impostor_gpu_bytes",stats.impostor_gpu_bytes as f64)
        .num("flying_voxels", stats.flying_voxels)
        .num("smoke_puffs", stats.smoke_puffs)
        .num("legacy_boxes", stats.legacy_boxes)
        .num("gpu_upload_bytes_per_frame", uploaded_bytes as f64 / frames.max(1) as f64);
    let rt = renderer.rt_status();
    report
        .flag("rt_active", rt.active)
        .text("rt_state", rt.state.clone())
        .num("rt_self_test_ms", rt.self_test_ms.unwrap_or(f32::NAN))
        .num("rt_regions", rt.stats.regions)
        .num("rt_chunks", rt.stats.prims)
        .num("rt_tlas_instances", rt.stats.tlas_instances)
        .num("rt_data_bytes", rt.stats.data_bytes as f64)
        .num("rt_gbuffer_bytes", rt.gbuffer_bytes as f64)
        .num("rt_build_regions_last_frame", rt.build.regions)
        .num("rt_build_cpu_ms_last_frame", rt.build.cpu_ms);
    // Cached Progressive steers its budget from its own timers, which run with profiling off
    // too; these must not depend on the profiling mode.
    let cache = renderer.cache_stats();
    report
        .num("cache_primary_rays", cache.primary_rays)
        .num("cache_reused", cache.reused)
        .num("cache_max_age_frames", cache.max_age)
        .flag("hvic", cache.hvic.enabled)
        .num("hvic_rays", cache.hvic.rays)
        .num("hvic_ray_budget", cache.hvic.budget)
        .num("hvic_queued_urgent", cache.hvic.urgent)
        .num("hvic_queued_refresh", cache.hvic.refresh)
        .num("hvic_deferred", cache.hvic.deferred)
        .num("hvic_invalidated", cache.hvic.invalidated)
        .num("hvic_oldest_wait_frames", cache.hvic.oldest_wait)
        .num("hvic_pixels_without_light", cache.hvic.missed)
        .num("cache_geometry_ms", cache.geometry_ms)
        .num("cache_gi_ms", cache.gi_ms);
}

/// Measure the same resident voxel snapshot every frame. Simulation and streaming remain
/// idle, so timings and the optional image can be compared across pipeline changes.
pub fn benchmark_render(
    game: &mut Game,
    view: View,
    size: (u32, u32),
    frames: u32,
    path: Option<&Path>,
    opts: &BenchOptions,
) -> Result<()> {
    let gpu = open_gpu(game, Some(opts))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
    renderer.svt = crate::svt::settings();
    configure_bench_renderer(game, &mut renderer, opts, size);
    renderer.wait_for_active_pipelines(&gpu.device);
    renderer.set_focus(camera_for(game, view).position);
    renderer.set_extra_lights(&game.light_cube_emitters());
    renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
    // The block-light field fills within a per-sync CPU budget; let it settle before the frame.
    for _ in 0..400 {
        renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
    }
    wait_for_rt(&gpu, &mut renderer, game)?;
    let (objects, models) = scene_content(game, opts);
    renderer.set_objects(&gpu.device, &gpu.queue, &objects);
    renderer.set_debris(&gpu.queue, &game.debris_bodies());
    renderer.set_models(&gpu.device, &gpu.queue, &models)?;
    renderer.set_vortices(game.suction_funnels(), crate::suction::settings());
    let upload = renderer.upload_stats();
    log::info!(
        "initial voxel upload: {} writes, {:.2} MiB transferred, {} MiB GPU buffers",
        upload.writes,
        upload.upload_bytes as f64 / (1024.0 * 1024.0),
        upload.gpu_bytes / (1024 * 1024)
    );
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("frozen render benchmark"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let camera = camera_for(game, view);
    let mut scene = game.scene_params_for_camera(false, &camera);
    scene.highlight = None;
    scene.preview = None;
    // Cached pipelines are created lazily on the first render, after
    // wait_for_active_pipelines. Confirm that the selected cache has actually
    // produced a statistics readback before starting the measured warmup.
    let world_visible = game.cataclysm.as_ref().is_none_or(|scene| scene.intact());
    let rt_required = renderer.render_mode != vi_render::RenderMode::Standard && !renderer.ray_cost && world_visible;
    let cache_required = (renderer.progressive != 1 || renderer.gi)
        && !renderer.ray_cost
        && world_visible
        && !rt_required;
    let readiness_started = Instant::now();
    let readiness_timeout = Duration::from_secs(120);
    loop {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frozen render readiness"),
        });
        renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, size, &camera, &scene);
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        // A destroyed world intentionally has no full-world pipeline, which
        // `preparing()` otherwise continues to wait for.
        if (!world_visible || !renderer.preparing())
            && (!cache_required || renderer.cache_stats().pixels > 0)
            && (!rt_required || renderer.rt_status().active)
        {
            break;
        }
        if readiness_started.elapsed() >= readiness_timeout {
            anyhow::bail!("render mode was not ready within {} seconds (cached mode requested: {}, cache readback pixels: {}); benchmark aborted",
                readiness_timeout.as_secs(), cache_required, renderer.cache_stats().pixels);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    log::info!("render mode ready after {:.2}s; cached mode required: {}",
        readiness_started.elapsed().as_secs_f32(), cache_required);
    let monitor = start_hardware_monitor(opts);
    let warmup = 30;
    let mut times = Vec::with_capacity(frames as usize);
    let mut encode_ms = 0.0f64;
    let mut gpu_log = GpuLog::default();
    let mut uploaded_bytes = 0u64;
    let mut started = Instant::now();
    for frame in 0..warmup + frames {
        let frame_started = Instant::now();
        if frame == warmup {
            started = frame_started;
        }
        if let Some(monitor) = &monitor {
            let _ = monitor.poll();
        }
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frozen render benchmark"),
            });
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &target,
            size,
            &camera,
            &scene,
        );
        let encoded = frame_started.elapsed();
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        if frame >= warmup {
            times.push(frame_started.elapsed().as_secs_f32() * 1000.0);
            encode_ms += encoded.as_secs_f64() * 1000.0;
            uploaded_bytes += renderer.frame_stats().upload_bytes;
            gpu_log.observe(&renderer);
        }
    }
    let elapsed = started.elapsed().as_secs_f32();
    let cached=renderer.cache_stats();
    log::info!("cache: primary rays {} / {}, reused {}, coverage {}, maximum age {} frames, updated clipmap texels {}, GI rays {} age {} frames",
        cached.primary_rays,cached.pixels,cached.reused,cached.coverage,cached.max_age,cached.clipmap_texels,cached.gi_rays,cached.gi_age);
    if cached.hvic.enabled {
        let h=cached.hvic;
        log::info!("HVIC: rays {} of budget {}, queued urgent {} refresh {}, deferred {}, inserted {}, evicted {}, invalidated {}, oldest served wait {} frames, pixels without light {}",
            h.rays,h.budget,h.urgent,h.refresh,h.deferred,h.inserted,h.evicted,h.invalidated,h.oldest_wait,h.missed);
    }
    let p = percentiles(times.iter().copied());
    log::info!("frozen render: {}x{} at render scale {:.2}, {frames} frames after {warmup} warmup, {:.1} FPS | frame p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms | {} machines, {} resident regions, {} voxels in flight (no simulation, no streaming, no UI/vsync) | profiling {:?}",
        size.0, size.1, renderer.render_scale, frames as f32 / elapsed, p.p50, p.p99, p.max,
        game.machines.count(), game.world.resident_chunks().count(), game.world.flights().len(), opts.profiling);
    let mut report = Report::default();
    base_report(&mut report, "render", game, &gpu, &renderer, opts, size, frames, warmup, &camera);
    frame_fields(&mut report, &times, elapsed, frames);
    report.num("cpu_render_encode_ms", encode_ms / frames as f64);
    render_counter_fields(&mut report, &renderer, uploaded_bytes, frames);
    gpu_log.write(&mut report, &renderer, opts.profiling.gpu_timers());
    log_gpu_categories(&report);
    if let Some(out) = &opts.out {
        report.write(out)?;
    }
    if let Some(path) = path {
        let pixels = vi_render::read_texture_rgba8(&gpu, &texture)?;
        image::save_buffer(path, &pixels, size.0, size.1, image::ColorType::Rgba8)?;
    }
    Ok(())
}

fn log_gpu_categories(report: &Report) {
    let json = report.to_json();
    let line: Vec<_> = json
        .lines()
        .filter(|l| l.contains("\"gpu_") && l.contains("_mean_ms") && !l.contains("null"))
        .map(|l| l.trim().trim_end_matches(',').replace("\"gpu_", "").replace("_mean_ms\"", "").replace('"', ""))
        .collect();
    if line.is_empty() {
        log::info!("GPU passes: not measured (profiling off or no timestamp support)");
    } else {
        log::info!("GPU passes, mean ms: {}", line.join(", "));
    }
}

/// Offscreen CPU + GPU frame-loop measurement; simulation runs concurrently on its worker.
pub fn benchmark_frames(game: &mut Game, view: View, size: (u32, u32), frames: u32, opts: &BenchOptions) -> Result<()> {
    let gpu = open_gpu(game, Some(opts))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
    renderer.svt = crate::svt::settings();
    configure_bench_renderer(game, &mut renderer, opts, size);
    renderer.wait_for_active_pipelines(&gpu.device);
    wait_for_rt(&gpu, &mut renderer, game)?;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("frame benchmark"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = texture.create_view(&wgpu::TextureViewDescriptor::default());
    game.profile_physics = opts.profiling.gpu_timers();
    game.start_background_simulation()?;
    let monitor = start_hardware_monitor(opts);
    // NOTE: `VI_BENCH_WARMUP` lets the streaming backlog drain before measuring (a full moon needs
    // ~1500 frames); the flight (`--bench-fly`) starts after the warmup.
    let warmup = std::env::var("VI_BENCH_WARMUP").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let mut times = Vec::with_capacity(frames as usize);
    let mut stages = [0.0f64; 4];
    let mut upload_phases = [0.0f64; 15];
    let mut upload_cpu_samples = Vec::new();
    let mut lod_page_candidates = 0u64;
    let mut physics_ms = 0.0f64;
    let mut model_prepare_ms = 0.0f64;
    let mut sim_tick_samples = Vec::new();
    let mut work = [0u64; 6];
    let mut previous = Instant::now();
    let mut initial_ticks = 0;
    let mut measured = Instant::now();
    let mut gpu_log = GpuLog::default();
    let mut sim = PerfCollector::default();
    let mut apply_ms = 0.0f64;
    let mut uploaded_bytes = 0u64;
    let mut rt_builds = Vec::new();
    let mut upload_times = Vec::new();
    let mut near = NearStream::default();
    let loop_started = Instant::now();
    let mut loads_at_warmup = 0;
    // Mirror churn over the measured frames: dirty regions, residency demotions and promotions.
    let mut churn = [0u64; 3];
    // Pyramid split over the measured frames: spawn ms, sync regions, partial sync regions.
    let mut pyr = (0f64, 0u64, 0u64);
    // Upload-prep spikes: the 5 slowest frames with their breakdown (diagnostics).
    let mut spikes: Vec<(f32, String)> = Vec::new();
    for frame in 0..warmup + frames {
        let started = Instant::now();
        let dt = started.duration_since(previous).as_secs_f32();
        previous = started;
        if frame == warmup {
            initial_ticks = game.background_ticks;
            measured = started;
            game.sim_timing_log.clear();
            game.world_apply_ms = 0.0;
            loads_at_warmup = game.world.stream_loads();
        }
        if let Some(monitor) = &monitor {
            let _ = monitor.poll();
        }
        game.update(dt, &FrameInput::default())?;
        for tick in std::mem::take(&mut game.sim_timing_log) {
            if frame >= warmup {
                // Background mode publishes at most one completed tick per update.
                // Count work on completion, never once per rendered frame.
                work[0] += game.sim.stats.moves;
                work[1] += game.sim.stats.processed_bricks as u64;
                work[2] += game.machines.stats.processed as u64;
                work[3] = work[3].max(game.sim.stats.deferred_bricks as u64);
                work[4] = work[4].max(game.machines.stats.deferred as u64);
                work[5] += 1;
                sim_tick_samples.push(tick.tick_ms);
                sim.sim_tick(tick);
            }
        }
        let updated = Instant::now();
        let camera = fly(camera_for(game, view), frame.saturating_sub(warmup), opts.fly);
        renderer.set_focus(camera.position);
        renderer.set_extra_lights(&game.light_cube_emitters());
        renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
        near.observe(&renderer, &game.world, &camera, opts.fly, frame, loop_started.elapsed().as_secs_f32() * 1000.0);
        let synced = Instant::now();
        let (objects, models) = scene_content(game, opts);
        renderer.set_objects(&gpu.device, &gpu.queue, &objects);
        renderer.set_debris(&gpu.queue, &game.debris_bodies());
        let model_started = Instant::now();
        renderer.set_models(&gpu.device, &gpu.queue, &models)?;
        let model_elapsed = model_started.elapsed().as_secs_f64() * 1000.0;
        renderer.set_vortices(game.suction_funnels(), crate::suction::settings());
        let uploaded = Instant::now();
        let scene = game.scene_params_for_camera(false, &camera);
        let scene_ready = Instant::now();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame benchmark"),
            });
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &target,
            size,
            &camera,
            &scene,
        );
        gpu.queue.submit([encoder.finish()]);
        // One frame in flight; driver queueing cannot inflate measured FPS.
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        if frame >= warmup {
            times.push(started.elapsed().as_secs_f32() * 1000.0);
            physics_ms += game.physics_ms as f64;
            model_prepare_ms += model_elapsed;
            stages[0] += updated.duration_since(started).as_secs_f64() * 1000.0;
            stages[1] += synced.duration_since(updated).as_secs_f64() * 1000.0;
            upload_times.push(synced.duration_since(updated).as_secs_f32() * 1000.0);
            let p = renderer.upload_prep;
            let u = renderer.upload_stats();
            for (sum, ms) in upload_phases.iter_mut().zip([
                p.feedback_ms, p.world_stream_ms, p.mirror_ms, u.dirty_prep_ms, u.residency_ms,
                u.pyramid_ms, u.update_ms, u.rt_occupancy_ms, u.lod_pages_ms, u.flush_ms,
                u.device_wait_ms, p.rt_queue_ms, u.chunk_lod_ms, p.rt_ms, p.bindings_ms,
            ]) {
                *sum += f64::from(ms);
            }
            upload_cpu_samples.extend(p.render_thread_cpu_ms);
            lod_page_candidates += u64::from(u.lod_page_candidates);
            churn[0] += u64::from(u.dirty_regions);
            pyr.0 += f64::from(u.pyramid_spawn_ms);
            pyr.1 += u64::from(u.pyramid_sync_regions);
            pyr.2 += u64::from(u.pyramid_sync_partial);
            let prep = synced.duration_since(updated).as_secs_f32() * 1000.0;
            spikes.push((prep, format!(
                "prep {prep:.1} | feedback {:.1} stream {:.1} mirror {:.1} [light {:.1} flights {:.1} dirty_prep {:.1} residency {:.1} pyr {:.1} (spawn {:.1}, sync {} partial {}) update {:.1} lod_pages {:.1} flush {:.1} wait {:.1}] rt {:.1} bind {:.1} | dirty {} merged {} jobs {} commits {}",
                p.feedback_ms, p.world_stream_ms, p.mirror_ms, p.light_ms, p.flights_ms, u.dirty_prep_ms, u.residency_ms, u.pyramid_ms, u.pyramid_spawn_ms,
                u.pyramid_sync_regions, u.pyramid_sync_partial, u.update_ms, u.lod_pages_ms, u.flush_ms, u.device_wait_ms,
                p.rt_ms, p.bindings_ms, u.dirty_regions, u.merged_regions, u.pyramid_jobs, u.pyramid_commits)));
            spikes.sort_by(|a, b| b.0.total_cmp(&a.0));
            spikes.truncate(5);
            churn[1] += u64::from(u.demotions);
            churn[2] += u64::from(u.promotions);
            stages[2] += scene_ready.duration_since(uploaded).as_secs_f64() * 1000.0;
            stages[3] += scene_ready.elapsed().as_secs_f64() * 1000.0;
            apply_ms += std::mem::take(&mut game.world_apply_ms) as f64;
            uploaded_bytes += renderer.frame_stats().upload_bytes;
            gpu_log.observe(&renderer);
            if renderer.render_mode != vi_render::RenderMode::Standard {
                rt_builds.push(renderer.rt_status().build);
            }
        }
    }
    let elapsed = measured.elapsed().as_secs_f32();
    let p = percentiles(times.iter().copied());
    let ticks_per_s = (game.background_ticks - initial_ticks) as f32 / elapsed;
    log::info!(
        "frame loop: {}x{} at render scale {:.2}, {frames} frames after {warmup} warmup, {:.1} FPS | frame p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms | \
         simulation {:.1} ticks/s, last tick {:.2} ms | {} machines ({} deferred), active chunks {}, deferred {} (offscreen, no UI/vsync) | profiling {:?}",
        size.0, size.1, renderer.render_scale, frames as f32 / elapsed,
        p.p50, p.p99, p.max,
        ticks_per_s, game.background_tick_ms,
        game.machines.count(), game.machines.stats.deferred, game.sim.stats.active_bricks, game.sim.stats.deferred_bricks,
        opts.profiling,
    );
    log::info!("frame stages avg: update {:.2} ms, upload {:.2} ms, scene {:.2} ms, encode/GPU wait {:.2} ms",
        stages[0] / frames as f64, stages[1] / frames as f64, stages[2] / frames as f64, stages[3] / frames as f64);
    let upload = percentiles(upload_times.iter().copied());
    let resident = game.world.resident_chunks().count();
    let explicit = game.world.resident_chunks().filter(|(_, c)| matches!(c, vi_world::Chunk::Bricked(_))).count();
    log::info!("upload prep: p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms; camera flight {:.1} m/s; resident regions {resident} ({explicit} with exact chunks), GPU detail {} MiB, regions streamed in {}, mirror dirty {} demoted {} promoted {}",
        upload.p50, upload.p99, upload.max, opts.fly, renderer.upload_stats().gpu_bytes / (1024 * 1024), game.world.stream_loads() - loads_at_warmup, churn[0], churn[1], churn[2]);
    for (_, line) in &spikes { log::info!("upload spike: {line}"); }
    sim.publish(Default::default(), Default::default());
    let tick = sim.snapshot.sim;
    let mut report = Report::default();
    base_report(&mut report, "frames", game, &gpu, &renderer, opts, size, frames, warmup, &camera_for(game, view));
    if !rt_builds.is_empty() {
        // Per frame: the mirror's rebuild of the regions the simulation changed.
        let cpu = percentiles(rt_builds.iter().map(|b| b.cpu_ms));
        let n = rt_builds.len() as f64;
        report
            .num("rt_build_frame_cpu_mean_ms", rt_builds.iter().map(|b| b.cpu_ms as f64).sum::<f64>() / n)
            .num("rt_build_frame_cpu_p99_ms", cpu.p99)
            .num("rt_geometry_pack_mean_ms", rt_builds.iter().map(|b| f64::from(b.pack_ms)).sum::<f64>() / n)
            .num("rt_build_regions_per_frame_mean", rt_builds.iter().map(|b| b.regions as f64).sum::<f64>() / n)
            .num("rt_blas_created_total", rt_builds.iter().map(|b| b.blas_created as f64).sum::<f64>())
            .num("rt_removed_regions_total", rt_builds.iter().map(|b| b.removed as f64).sum::<f64>())
            .num("rt_queued_left_max", rt_builds.iter().map(|b| b.queued_left).max().unwrap_or(0));
    }
    for (phase, sum) in [
        "feedback", "world_stream", "gpu_mirror", "dirty_prep", "residency", "lod_pyramids",
        "region_updates", "rt_occupancy", "lod_pages", "flush", "device_wait", "rt_queue",
        "chunk_lod", "rt_total", "bindings",
    ].into_iter().zip(upload_phases) {
        report.num(&format!("upload_prep_{phase}_mean_ms"), sum / frames as f64);
    }
    report.num("pyramid_spawn_mean_ms", pyr.0 / frames as f64)
        .num("pyramid_sync_regions_total", pyr.1 as f64)
        .num("pyramid_sync_partial_total", pyr.2 as f64);
    report.num("lod_page_candidates_per_frame_mean", lod_page_candidates as f64 / frames as f64);
    near.write(&mut report);
    if !upload_cpu_samples.is_empty() {
        let mean = upload_cpu_samples.iter().copied().map(f64::from).sum::<f64>() / upload_cpu_samples.len() as f64;
        report.num("upload_prep_render_thread_cpu_mean_ms", mean);
    }
    frame_fields(&mut report, &times, elapsed, frames);
    report
        .num("cpu_game_update_ms", (stages[0] - apply_ms) / frames as f64)
        .num("cpu_world_apply_ms", apply_ms / frames as f64)
        .num("cpu_gpu_upload_prep_ms", stages[1] / frames as f64)
        .num("cpu_gpu_upload_prep_p99_ms", upload.p99)
        .num("cpu_gpu_upload_prep_max_ms", upload.max)
        .num("resident_regions", resident as f64)
        .num("resident_exact_regions", explicit as f64)
        .num("world_stream_loads", (game.world.stream_loads() - loads_at_warmup) as f64)
        .num("bench_fly_mps", opts.fly)
        .num("cpu_scene_params_ms", stages[2] / frames as f64)
        .num("cpu_encode_and_gpu_wait_ms", stages[3] / frames as f64)
        .num("cpu_model_prepare_ms", model_prepare_ms / frames as f64)
        .num("sim_ticks_per_s", ticks_per_s)
        .num("sim_ticks_sampled", sim.snapshot.sim_ticks)
        .num("sim_granular_ms", tick.granular_ms)
        .num("sim_machines_ms", tick.machines_ms)
        .num("sim_debris_ms", tick.debris_ms)
        .num("sim_world_updates_ms", tick.world_updates_ms)
        .num("sim_tools_ms", tick.tools_ms)
        .num("sim_snapshot_ms", tick.snapshot_ms)
        .num("sim_tick_ms", tick.tick_ms)
        .num("sim_worker_wait_ms", tick.wait_ms)
        .num("sim_active_chunks", game.sim.stats.active_bricks as f64)
        .num("sim_deferred_chunks", game.sim.stats.deferred_bricks as f64);
    let sim_p = percentiles(sim_tick_samples.iter().copied());
    if opts.profiling.gpu_timers() {
        report.num("cpu_physics_ms", physics_ms / frames as f64);
    } else {
        report.missing("cpu_physics_ms");
    }
    if sim_tick_samples.is_empty() {
        report.missing("sim_tick_p50_ms").missing("sim_tick_p99_ms").missing("sim_tick_max_ms");
    } else {
        report.num("sim_tick_p50_ms", sim_p.p50).num("sim_tick_p99_ms", sim_p.p99).num("sim_tick_max_ms", sim_p.max);
    }
    report.num("sim_material_moves_total", work[0] as f64)
        .num("sim_material_moves_per_s", work[0] as f64 / elapsed as f64)
        .num("sim_processed_chunks_total", work[1] as f64)
        .num("sim_processed_machines_total", work[2] as f64)
        .num("sim_processed_machines_per_s", work[2] as f64 / elapsed as f64)
        .num("sim_deferred_chunks_peak", work[3] as f64)
        .num("sim_deferred_machines_peak", work[4] as f64)
        .num("sim_work_ticks_sampled", work[5] as f64);
    report.num("sim_deferred_machines", game.machines.stats.deferred as f64)
        .num("sim_processed_machines_last_tick", game.machines.stats.processed as f64);
    render_counter_fields(&mut report, &renderer, uploaded_bytes, frames);
    gpu_log.write(&mut report, &renderer, opts.profiling.gpu_timers());
    log_gpu_categories(&report);
    log::info!("worker tick avg over {} ticks: granular {:.2} ms, machines {:.2} ms, debris {:.2} ms, world updates {:.2} ms, tools {:.2} ms, snapshot {:.2} ms, total {:.2} ms, idle {:.2} ms",
        sim.snapshot.sim_ticks, tick.granular_ms, tick.machines_ms, tick.debris_ms, tick.world_updates_ms, tick.tools_ms, tick.snapshot_ms, tick.tick_ms, tick.wait_ms);
    if let Some(out) = &opts.out {
        report.write(out)?;
    }
    Ok(())
}

/// Regions (Chebyshev) around the camera that count as the near zone, and how far ahead of it
/// the corridor check looks, voxels (at least this, or one second of flight).
const NEAR_ZONE_REGIONS: i32 = 6;
const AHEAD_MIN_VOXELS: f32 = 6.0 * 32.0;
/// Frames the near zone must stay settled to count as loaded.
const SETTLED_FRAMES: u32 = 10;

/// Streaming latency of the near zone, measured per frame during `--bench-frames`: how long the
/// regions around the camera take to get exact data, and on how many frames the way ahead had
/// a region that still lacked it.
#[derive(Default)]
struct NearStream {
    frames: u32,
    unsettled_sum: u64,
    unsettled_max: u32,
    /// Sums of the per-frame counts by kind: queued for upload, far tier only, requested but not generated.
    kind_sum: [u64; 3],
    /// Streamed regions run over all syncs, by kind, and syncs cut short by the hard time stop.
    run_exact: u64,
    run_silhouette: u64,
    run_urgent: u64,
    hard_stops: u64,
    /// Asynchronous pyramids committed, and jobs cancelled by a change during their build.
    pyramid_commits: u64,
    pyramid_cancels: u64,
    blocked_ahead_frames: u32,
    settled_run: u32,
    settle_frame: Option<u32>,
    settle_ms: Option<f32>,
    /// Frames with an unsettled near zone after it first settled (re-loading while moving).
    unsettled_after_settle: u32,
}

impl NearStream {
    fn observe(&mut self, renderer: &VoxelRenderer, world: &vi_world::VoxelWorld, camera: &Camera, fly_mps: f32, frame: u32, elapsed_ms: f32) {
        let upload = renderer.upload_stats();
        self.run_exact += u64::from(upload.run_exact);
        self.run_silhouette += u64::from(upload.run_silhouette);
        self.run_urgent += u64::from(upload.run_urgent);
        self.hard_stops += u64::from(upload.hard_stopped);
        self.pyramid_commits += u64::from(upload.pyramid_commits);
        self.pyramid_cancels += u64::from(upload.pyramid_cancels);
        let kinds = renderer.unsettled_near(world, NEAR_ZONE_REGIONS);
        for (sum, k) in self.kind_sum.iter_mut().zip(kinds) { *sum += u64::from(k); }
        let unsettled = kinds.iter().sum::<u32>();
        self.frames += 1;
        self.unsettled_sum += u64::from(unsettled);
        self.unsettled_max = self.unsettled_max.max(unsettled);
        if unsettled == 0 {
            self.settled_run += 1;
            if self.settled_run >= SETTLED_FRAMES && self.settle_frame.is_none() {
                self.settle_frame = Some(frame + 1 - SETTLED_FRAMES);
                self.settle_ms = Some(elapsed_ms);
            }
        } else {
            self.settled_run = 0;
            if self.settle_frame.is_some() { self.unsettled_after_settle += 1; }
        }
        let n = world.dims();
        let ahead = (fly_mps / vi_core::units::WORLD_VOXEL_SIZE_M).max(AHEAD_MIN_VOXELS);
        let forward = camera.forward.normalize_or_zero();
        let mut blocked = false;
        let mut d = 16.0;
        while d <= ahead && !blocked {
            let c = ((camera.position + forward * d) / 32.0).floor().as_ivec3();
            if c.cmpge(glam::IVec3::ZERO).all() && c.cmplt(glam::IVec3::splat(n)).all() {
                blocked = renderer.region_unsettled(world, (c.x + c.y * n + c.z * n * n) as usize);
            }
            d += 16.0;
        }
        self.blocked_ahead_frames += blocked as u32;
    }

    fn write(&self, report: &mut Report) {
        report
            .num("stream_near_unsettled_mean", self.unsettled_sum as f64 / self.frames.max(1) as f64)
            .num("stream_near_unsettled_max", f64::from(self.unsettled_max))
            .num("stream_run_exact_per_sync", self.run_exact as f64 / self.frames.max(1) as f64)
            .num("stream_run_silhouette_per_sync", self.run_silhouette as f64 / self.frames.max(1) as f64)
            .num("stream_run_urgent_per_sync", self.run_urgent as f64 / self.frames.max(1) as f64)
            .num("stream_hard_stop_syncs", self.hard_stops as f64)
            .num("stream_pyramid_commits", self.pyramid_commits as f64)
            .num("stream_pyramid_cancels", self.pyramid_cancels as f64)
            .num("stream_near_queued_mean",self.kind_sum[0] as f64 / self.frames.max(1) as f64)
            .num("stream_near_far_tier_mean", self.kind_sum[1] as f64 / self.frames.max(1) as f64)
            .num("stream_near_ungenerated_mean", self.kind_sum[2] as f64 / self.frames.max(1) as f64)
            .num("stream_ahead_blocked_frames", f64::from(self.blocked_ahead_frames))
            .num("stream_after_settle_unsettled_frames", f64::from(self.unsettled_after_settle))
            .num("stream_frames_observed", f64::from(self.frames));
        match (self.settle_frame, self.settle_ms) {
            (Some(frame), Some(ms)) => {
                report.num("stream_near_settle_frame", f64::from(frame)).num("stream_near_settle_ms", f64::from(ms));
            }
            _ => {
                report.missing("stream_near_settle_frame").missing("stream_near_settle_ms");
            }
        }
        log::info!(
            "stream near zone: unsettled mean {:.1} max {} (queued {:.1}, far tier {:.1}, ungenerated {:.1}), settled at frame {:?} ({:?} ms), ahead blocked on {} of {} frames, unsettled after settle {}",
            self.unsettled_sum as f64 / self.frames.max(1) as f64, self.unsettled_max,
            self.kind_sum[0] as f64 / self.frames.max(1) as f64, self.kind_sum[1] as f64 / self.frames.max(1) as f64, self.kind_sum[2] as f64 / self.frames.max(1) as f64,
            self.settle_frame, self.settle_ms,
            self.blocked_ahead_frames, self.frames, self.unsettled_after_settle,
        );
    }
}

/// Camera of frame `frame` on a straight flight at `speed` m/s (60 frames per second) along the
/// local horizon, turning 0.4 degrees per frame: new regions keep entering the view.
fn fly(camera: Camera, frame: u32, speed: f32) -> Camera {
    if speed <= 0.0 { return camera; }
    let t = frame as f32 / 60.0;
    let side = camera.forward.cross(camera.up).normalize_or_zero();
    let ahead = camera.up.cross(side).normalize_or_zero();
    let distance = speed * t / vi_core::units::WORLD_VOXEL_SIZE_M;
    let turn = glam::Quat::from_axis_angle(camera.up, (frame as f32 * 0.4).to_radians());
    Camera { position: camera.position + ahead * distance, forward: turn * camera.forward, ..camera }
}

/// Lets the player settle on the ground, then walks forward for `walk_seconds` and sets the look
/// pitch, so captures show the first-person body in a known pose.
pub fn pose_player(game: &mut Game, pitch_deg: Option<f32>, walk_seconds: f32) -> Result<()> {
    let dt = 1.0 / 60.0;
    for _ in 0..90 {
        game.update(dt, &FrameInput::default())?;
    }
    let walk = FrameInput {
        movement: vi_physics::PlayerInput { forward: 1.0, ..Default::default() },
        ..Default::default()
    };
    for _ in 0..(walk_seconds * 60.0) as u32 {
        game.update(dt, &walk)?;
    }
    if let Some(pitch) = pitch_deg {
        game.player.pitch = pitch.to_radians();
    }
    Ok(())
}

/// Renders one frame offscreen and writes it as PNG.
pub fn capture(
    game: &mut Game,
    view: View,
    yaw_deg: f32,
    height_m: f32,
    tilt: f32,
    size: (u32, u32),
    hud: bool,
    path: &Path,
) -> Result<()> {
    let gpu = open_gpu(game, None)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let started = Instant::now();
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
    renderer.svt = crate::svt::settings();
    game.graphics.scale_in_use = game.graphics.effective_scale(size.1);
    renderer.render_scale = game.graphics.scale_in_use;
    game.graphics.apply_to_renderer(&mut renderer);
    renderer.ray_cost = game.graphics.ray_cost;
    renderer.exact_voxels = game.graphics.exact_voxels;
    renderer.render_mode = game.graphics.tracer;
    renderer.rt_build_budget = usize::MAX;
    game.configure_scenario_renderer(&mut renderer);
    match game.graphics.debug_view {
        1 => renderer.normals_debug = true,
        2 => renderer.ray_cost = true,
        3 => { renderer.ray_cost = true; renderer.structure_debug = 1; }
        4 => { renderer.ray_cost = true; renderer.structure_debug = 2; }
        5 => renderer.hvic_debug = true,
        6..=10 => { renderer.normals_debug = true; renderer.light_debug = game.graphics.debug_view as u32 - 5; }
        _ => {}
    }
    // Captures read the last frame's pass times after waiting, which only offscreen tools may do.
    renderer.set_profiling(true);
    renderer.blocking_timer_readback = true;
    renderer.wait_for_active_pipelines(&gpu.device);
    renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
    // The self-test of the ray tracing path runs for seconds: without waiting, the warm-up frames
    // would draw with the software tracer and the capture would depend on timing.
    if renderer.render_mode != vi_render::RenderMode::Standard
        && !renderer.wait_for_rt(&gpu.device, &gpu.queue, &mut game.world, std::time::Duration::from_secs(120))
    {
        log::warn!("ray tracing did not become ready; the capture uses the software tracer");
    }
    renderer.set_objects(&gpu.device, &gpu.queue, &game.overlay_instances());
    renderer.set_debris(&gpu.queue, &game.debris_bodies());
    renderer.set_models(&gpu.device, &gpu.queue, &game.model_instances())?;
    renderer.set_vortices(game.suction_funnels(), crate::suction::settings());
    let stats = renderer.upload_stats();
    log::info!(
        "GPU upload {:.2}s: {} chunks, {} MiB",
        started.elapsed().as_secs_f32(),
        stats.bricks_in_use,
        stats.gpu_bytes / (1024 * 1024)
    );

    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("capture"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view_tex = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let camera = camera_with(game, view, yaw_deg, height_m, tilt);
    let mut scene = game.scene_params_for_camera(false, &camera);
    scene.highlight = None;
    scene.preview = None;
    // Captures stop on a tick boundary; show moves half-way so the animation is visible.
    scene.tick_alpha = 0.5;
    log::info!("sun visibility {:.2}", scene.sun_visibility);

    // Warm-up frames exclude pipeline compilation from the timing below.
    let warmup = std::env::var("VI_CAPTURE_WARMUP")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(80);
    // Streaming follows the focus; without it the first frames would stream around the origin.
    renderer.set_focus(camera.position);
    let bench_started = Instant::now();
    for i in 0..warmup {
        if i % 4 == 0 {
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("warmup"),
            });
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &view_tex,
            size,
            &camera,
            &scene,
        );
        gpu.queue.submit([encoder.finish()]);
    }
    gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    let streamed = renderer.upload_stats();
    log::info!(
        "streamed {} resident regions, {} chunks, world {} MiB, GPU data {} MiB",
        game.world.resident_chunks().count(),
        streamed.bricks_in_use,
        game.world.heap_bytes() / (1024 * 1024),
        streamed.gpu_bytes / (1024 * 1024)
    );
    {
        let centre = camera.position.floor().as_ivec3().div_euclid(glam::IVec3::splat(32));
        let (mut caves, mut bare, mut coarse) = (0, 0, 0);
        for z in -5..=5 { for y in -5..=5 { for x in -5..=5 {
            let c = centre + glam::IVec3::new(x, y, z);
            let (Some(i), true) = (game.world.chunk_index(c), game.world.generator().region_has_caves(c)) else { continue };
            caves += 1;
            match game.world.chunk(i) {
                vi_world::Chunk::Procedural => bare += 1,
                vi_world::Chunk::Coarse(_) => coarse += 1,
                _ => {}
            }
        } } }
        log::info!("cave regions within 5 of the camera: {caves}, bare procedural {bare}, silhouette only {coarse}");
    }
    log::info!(
        "resident proxies: {}",
        game.world
            .resident_chunks()
            .filter(|(_, c)| matches!(c, vi_world::Chunk::Coarse(_)))
            .count()
    );
    log::info!(
        "render ~{:.1} ms/frame at {}x{} (wall clock, average incl. first frames)",
        bench_started.elapsed().as_secs_f32() * 1000.0 / warmup as f32,
        size.0,
        size.1
    );
    if let Some(t) = renderer.read_pass_times(&gpu.device) {
        log::info!(
            "GPU passes: clipmaps {:.2} ms, world {:.2} ms, objects {:.2} ms ({} boxes), vortex {:.2} ms, composite {:.2} ms, total {:.2} ms",
            t.clipmaps,
            t.world,
            t.objects,
            game.object_instances().len(),
            t.vortex,
            t.composite,
            t.clipmaps + t.world + t.objects + t.vortex + t.composite
        );
    }

    let started = Instant::now();
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("capture"),
        });
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &view_tex,
        size,
        &camera,
        &scene,
    );
    let extra = draw_hud(&gpu, game, &mut encoder, &view_tex, format, size, renderer.upload_stats(), hud);
    gpu.queue.submit(extra.into_iter().chain([encoder.finish()]));
    let pixels = vi_render::read_texture_rgba8(&gpu, &texture)?;
    log::info!(
        "frame rendered in {:.1} ms (includes readback)",
        started.elapsed().as_secs_f32() * 1000.0
    );

    image::save_buffer(path, &pixels, size.0, size.1, image::ColorType::Rgba8)
        .with_context(|| format!("writing {}", path.display()))?;
    log::info!("saved {}", path.display());
    Ok(())
}

/// Camera for the benchmarks, which do not take `--yaw`, `--height` or `--tilt`.
fn camera_for(game: &Game, view: View) -> Camera {
    camera_with(game, view, 0.0, 3.0, 0.1)
}

fn camera_with(game: &Game, view: View, yaw_deg: f32, height_m: f32, tilt: f32) -> Camera {
    if game.cataclysm.is_some() { return game.camera(); }
    let frame = game.spawn.frame;
    if let Ok(v) = std::env::var("VI_CAM") {
        let p: Vec<f32> = v.split(',').map(|s| s.trim().parse().unwrap()).collect();
        let m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let at = |n: f32, u: f32, e: f32| game.spawn.feet + (frame.north * n + frame.up * u + frame.east * e) / m;
        let pos = at(p[0], p[1], p[2]);
        return Camera { position: pos, forward: (at(p[3], p[4], p[5]) - pos).normalize(), up: frame.up, fov_y: p.get(6).copied().unwrap_or(60.0).to_radians() };
    }
    let center = game.world.center();
    match view {
        View::Surface => game.view_camera(),
        View::High => {
            let v = vi_core::units::WORLD_VOXEL_SIZE_M;
            let pos = game.spawn.feet + frame.up * (22.0 / v) - frame.north * (15.0 / v);
            Camera {
                position: pos,
                forward: (frame.north - frame.up * 0.42).normalize(),
                up: frame.up,
                fov_y: 70f32.to_radians(),
            }
        }
        View::Ground => {
            let v = vi_core::units::WORLD_VOXEL_SIZE_M;
            let (sin, cos) = yaw_deg.to_radians().sin_cos();
            let heading = frame.north * cos + frame.east * sin;
            let pos = game.spawn.feet + frame.up * (height_m / v);
            Camera {
                position: pos,
                forward: (heading - frame.up * tilt).normalize(),
                up: frame.up,
                fov_y: 70f32.to_radians(),
            }
        }
        View::Sun => Camera {
            forward: game.sky().sun_dir,
            ..game.camera()
        },
        View::Space => {
            let dir = (frame.up + frame.east * 0.35).normalize();
            let pos = center + dir * game.world.radius() * 2.9;
            Camera {
                position: pos,
                forward: (center - pos).normalize(),
                up: frame.north,
                fov_y: 50f32.to_radians(),
            }
        }
    }
}

/// Draws the in-game HUD over a captured frame as the window would at the same size, with the
/// mouse captured. Returns command buffers to submit first.
fn draw_hud(
    gpu: &Gpu,
    game: &Game,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    size: (u32, u32),
    upload: vi_render::UploadStats,
    hud: bool,
) -> Vec<wgpu::CommandBuffer> {
    let ctx = egui::Context::default();
    let mut renderer = egui_wgpu::Renderer::new(&gpu.device, format, egui_wgpu::RendererOptions { dithering: false, ..Default::default() });
    let mut state = crate::hud::HudState::new();
    // `VI_CAPTURE_F3=1` shows the F3 window filled with fixed demo numbers, for layout checks.
    let show_f3 = std::env::var_os("VI_CAPTURE_F3").is_some();
    if show_f3 {
        state.fps = 60.0;
        state.tps = 30.0;
        state.perf = crate::profiling::PerfSnapshot::demo();
        state.hardware.cpu_game = Some(18.0);
        state.hardware.gpu_game = Some(46.0);
        state.hardware.cpu_system = Some(31.0);
        state.hardware.process_memory_bytes = Some(1_900_000_000);
        state.hardware.gpu_memory_bytes = Some(2_300_000_000);
        state.hardware.gpu_shared_memory_bytes = Some(180_000_000);
        state.show_details = true;
        state.gpu_name = "Intel(R) Arc(TM) B580 Graphics".into();
        state.gpu_api = "Vulkan · DiscreteGpu".into();
        state.gpu_driver = "Intel Corporation 101.8864".into();
    }
    let frametimes: VecDeque<crate::profiling::FrameSample> = if show_f3 { (0..120).map(|i| crate::profiling::FrameSample {
        frame_ms: 16.0 + 4.0 * (i as f32 * 0.3).sin() + if i % 37 == 0 { 12.0 } else { 0.0 },
        cpu_ms: Some(6.7 + (i as f32 * 0.2).sin()),
        gpu_ms: Some(15.2 + 2.0 * (i as f32 * 0.15).sin()),
    }).collect() } else { VecDeque::new() };
    let screen_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size.0 as f32, size.1 as f32));
    // The first pass sizes the windows and builds the font atlas; the second is drawn.
    let mut deltas = Vec::new();
    let mut output = None;
    for pass in 0..2 {
        // Let window fade-ins settle before checking captured UI readability.
        let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(screen_rect), time: Some(pass as f64), ..Default::default() }, |ui| {
            let ctx = ui.ctx();
            if hud { crate::hud::draw(ctx, game, &mut state, upload, true, None, show_f3, &frametimes); }
        });
        deltas.push(std::mem::take(&mut out.textures_delta));
        output = Some(out);
    }
    let output = output.expect("two HUD passes ran");
    for mut delta in deltas {
        for (id, images) in &delta.set {
            for image in images {
                renderer.update_texture(&gpu.device, &gpu.queue, *id, image);
            }
        }
        delta.clear();
    }
    let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
    let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: output.pixels_per_point };
    let extra = renderer.update_buffers(&gpu.device, &gpu.queue, encoder, &primitives, &screen);
    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        multiview_mask: None,
        label: Some("hud"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
            view: target,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    renderer.render(&mut pass.forget_lifetime(), &primitives, &screen);
    extra
}
