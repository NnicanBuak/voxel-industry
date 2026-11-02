use std::collections::VecDeque;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use vi_render::{wgpu, Camera, Gpu, VoxelRenderer};

use crate::args::View;
use crate::game::{FrameInput, Game};

/// Measure the same resident voxel snapshot every frame. Simulation and streaming remain
/// idle, so timings and the optional image can be compared across pipeline changes.
pub fn benchmark_render(
    game: &mut Game,
    view: View,
    size: (u32, u32),
    frames: u32,
    path: Option<&Path>,
) -> Result<()> {
    let gpu = pollster::block_on(Gpu::new(game.graphics_backend.instance(), None))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
    renderer.render_scale = game.graphics.render_scale;
    renderer.progressive = game.graphics.progressive;
            renderer.gi = game.graphics.gi;
    renderer.shadows = game.graphics.shadows;
    renderer.ray_cost = game.graphics.ray_cost;
    renderer.raster_near = game.graphics.raster_near as f32;
    renderer.greedy_meshing = game.graphics.greedy_meshing;
    renderer.dust = game.graphics.dust;
    renderer.fog_density = game.graphics.fog_density;
    renderer.fog_color = game.graphics.fog_color;
    game.configure_scenario_renderer(&mut renderer);
    renderer.wait_for_active_pipelines(&gpu.device);
    renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
    renderer.set_objects(&gpu.device, &gpu.queue, &game.overlay_instances());
    renderer.set_models(&gpu.device, &gpu.queue, &game.model_instances())?;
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
    let cache_required = (renderer.progressive != 1 || renderer.gi)
        && !renderer.ray_cost
        && world_visible;
    let readiness_started = Instant::now();
    let readiness_timeout = Duration::from_secs(120);
    loop {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frozen render readiness"),
        });
        renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, size, &camera, &scene);
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::Wait)?;
        // A destroyed world intentionally has no full-world pipeline, which
        // `preparing()` otherwise continues to wait for.
        if (!world_visible || !renderer.preparing())
            && (!cache_required || renderer.cache_stats().pixels > 0)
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
    let warmup = 30;
    let mut times = Vec::with_capacity(frames as usize);
    let mut started = Instant::now();
    for frame in 0..warmup + frames {
        let frame_started = Instant::now();
        if frame == warmup {
            started = frame_started;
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
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::Wait)?;
        if frame >= warmup {
            times.push(frame_started.elapsed().as_secs_f32() * 1000.0);
        }
    }
    let elapsed = started.elapsed().as_secs_f32();
    let cached=renderer.cache_stats();
    log::info!("cache: primary rays {} / {}, reused {}, coverage {}, maximum age {} frames, updated clipmap texels {}, GI rays {} age {} frames",
        cached.primary_rays,cached.pixels,cached.reused,cached.coverage,cached.max_age,cached.clipmap_texels,cached.gi_rays,cached.gi_age);
    times.sort_by(f32::total_cmp);
    let percentile = |p: f32| times[((times.len() - 1) as f32 * p).round() as usize];
    log::info!("frozen render: {}x{} at render scale {:.2}, {frames} frames after {warmup} warmup, {:.1} FPS | frame p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms | {} machines, {} resident regions, {} voxels in flight (no simulation, no streaming, no UI/vsync)",
        size.0, size.1, renderer.render_scale, frames as f32 / elapsed, percentile(0.5), percentile(0.99), times[times.len() - 1],
        game.machines.count(), game.world.resident_chunks().count(), game.world.flights().len());
    if let Some(t) = renderer.read_pass_times(&gpu.device) {
        log::info!("GPU passes: clipmaps {:.2} ms, near mesh {:.2} ms (last update), near raster {:.2} ms, world {:.2} ms, objects {:.2} ms, vortex {:.2} ms, composite {:.2} ms, total {:.2} ms; cache {:.2} ms, GI {:.2} ms",
            t.clipmaps, t.mesh, t.raster, t.world, t.objects, t.vortex, t.composite, t.clipmaps + t.raster + t.world + t.objects + t.vortex + t.composite + t.cache + t.gi, t.cache, t.gi);
    }
    if renderer.raster_near > 0.0 {
        // The frozen frames reuse one face set; time a fresh build separately.
        renderer.invalidate_near_raster();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("near mesh rebuild") });
        renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, size, &camera, &scene);
        gpu.queue.submit([encoder.finish()]);
        let mesh = renderer.read_pass_times(&gpu.device).map_or(0.0, |t| t.mesh);
        if let Some(s) = renderer.near_raster_stats(&gpu.device, &gpu.queue) {
            log::info!("near raster: radius {} voxels, {} regions, {} faces in {} pages ({:.1} MiB, {} scanned pages, {} submitted quads){}, full mesh build {:.2} ms",
                renderer.raster_near, s.regions, s.faces, s.pages, s.pages as f64 * 256.0 / (1024.0 * 1024.0), s.drawn_pages, s.visible_faces,
                if s.overflow { ", POOL OVERFLOW: traced instead" } else { "" }, mesh);
        }
    }
    if let Some(path) = path {
        let pixels = vi_render::read_texture_rgba8(&gpu, &texture)?;
        image::save_buffer(path, &pixels, size.0, size.1, image::ColorType::Rgba8)?;
    }
    Ok(())
}

/// Offscreen CPU + GPU frame-loop measurement; simulation runs concurrently on its worker.
pub fn benchmark_frames(game: &mut Game, view: View, size: (u32, u32), frames: u32) -> Result<()> {
    let gpu = pollster::block_on(Gpu::new(game.graphics_backend.instance(), None))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
    renderer.render_scale = game.graphics.render_scale;
    renderer.progressive = game.graphics.progressive;
            renderer.gi = game.graphics.gi;
    renderer.shadows = game.graphics.shadows;
    renderer.ray_cost = game.graphics.ray_cost;
    renderer.raster_near = game.graphics.raster_near as f32;
    renderer.greedy_meshing = game.graphics.greedy_meshing;
    renderer.dust = game.graphics.dust;
    renderer.fog_density = game.graphics.fog_density;
    renderer.fog_color = game.graphics.fog_color;
    game.configure_scenario_renderer(&mut renderer);
    renderer.wait_for_active_pipelines(&gpu.device);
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
    game.start_background_simulation()?;
    let warmup = 60;
    let mut times = Vec::with_capacity(frames as usize);
    let mut stages = [0.0f64; 4];
    let mut meshed = 0u64;
    let mut previous = Instant::now();
    let mut initial_ticks = 0;
    let mut measured = Instant::now();
    for frame in 0..warmup + frames {
        let started = Instant::now();
        let dt = started.duration_since(previous).as_secs_f32();
        previous = started;
        if frame == warmup {
            initial_ticks = game.background_ticks;
            measured = started;
        }
        game.update(dt, &FrameInput::default())?;
        let updated = Instant::now();
        renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
        renderer.set_objects(&gpu.device, &gpu.queue, &game.overlay_instances());
        renderer.set_models(&gpu.device, &gpu.queue, &game.model_instances())?;
        renderer.set_vortices(game.suction_funnels(), crate::suction::settings());
        let uploaded = Instant::now();
        let camera = camera_for(game, view);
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
        gpu.device.poll(wgpu::PollType::Wait)?;
        if frame >= warmup {
            times.push(started.elapsed().as_secs_f32() * 1000.0);
            stages[0] += updated.duration_since(started).as_secs_f64() * 1000.0;
            stages[1] += uploaded.duration_since(updated).as_secs_f64() * 1000.0;
            stages[2] += scene_ready.duration_since(uploaded).as_secs_f64() * 1000.0;
            stages[3] += scene_ready.elapsed().as_secs_f64() * 1000.0;
            meshed += renderer.near_raster_meshed() as u64;
        }
    }
    let elapsed = measured.elapsed().as_secs_f32();
    times.sort_by(f32::total_cmp);
    let percentile = |p: f32| times[((times.len() - 1) as f32 * p).round() as usize];
    log::info!(
        "frame loop: {}x{} at render scale {:.2}, {frames} frames after {warmup} warmup, {:.1} FPS | frame p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms | \
         simulation {:.1} ticks/s, last tick {:.2} ms | {} machines ({} deferred), active chunks {}, deferred {} (offscreen, no UI/vsync)",
        size.0, size.1, renderer.render_scale, frames as f32 / elapsed,
        percentile(0.5), percentile(0.99), times[times.len() - 1],
        (game.background_ticks - initial_ticks) as f32 / elapsed, game.background_tick_ms,
        game.machines.count(), game.machines.stats.deferred, game.sim.stats.active_bricks, game.sim.stats.deferred_bricks,
    );
    log::info!("frame stages avg: update {:.2} ms, upload {:.2} ms, scene {:.2} ms, encode/GPU wait {:.2} ms",
        stages[0] / frames as f64, stages[1] / frames as f64, stages[2] / frames as f64, stages[3] / frames as f64);
    if renderer.raster_near > 0.0 {
        log::info!("near raster: {:.1} regions meshed per frame", meshed as f64 / frames as f64);
    }
    if let Some(t) = renderer.read_pass_times(&gpu.device) {
        log::info!("GPU passes: clipmaps {:.2} ms, near mesh {:.2} ms (last update), near raster {:.2} ms, world {:.2} ms, objects {:.2} ms, vortex {:.2} ms, composite {:.2} ms, total {:.2} ms; cache {:.2} ms, GI {:.2} ms",
            t.clipmaps, t.mesh, t.raster, t.world, t.objects, t.vortex, t.composite, t.clipmaps + t.raster + t.world + t.objects + t.vortex + t.composite + t.cache + t.gi, t.cache, t.gi);
    }
    Ok(())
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
    let gpu = pollster::block_on(Gpu::new(game.graphics_backend.instance(), None))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let started = Instant::now();
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
    renderer.render_scale = game.graphics.render_scale;
    renderer.progressive = game.graphics.progressive;
            renderer.gi = game.graphics.gi;
    renderer.shadows = game.graphics.shadows;
    renderer.ray_cost = game.graphics.ray_cost;
    renderer.raster_near = game.graphics.raster_near as f32;
    renderer.greedy_meshing = game.graphics.greedy_meshing;
    renderer.dust = game.graphics.dust;
    renderer.fog_density = game.graphics.fog_density;
    renderer.fog_color = game.graphics.fog_color;
    game.configure_scenario_renderer(&mut renderer);
    renderer.wait_for_active_pipelines(&gpu.device);
    renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
    renderer.set_objects(&gpu.device, &gpu.queue, &game.overlay_instances());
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
    let bench_started = Instant::now();
    for i in 0..warmup {
        if i % 4 == 0 {
            gpu.device.poll(wgpu::PollType::Wait)?;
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
    gpu.device.poll(wgpu::PollType::Wait)?;
    let streamed = renderer.upload_stats();
    log::info!(
        "streamed {} resident regions, {} chunks, world {} MiB, GPU data {} MiB",
        game.world.resident_chunks().count(),
        streamed.bricks_in_use,
        game.world.heap_bytes() / (1024 * 1024),
        streamed.gpu_bytes / (1024 * 1024)
    );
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
            "GPU passes: clipmaps {:.2} ms, near raster {:.2} ms, world {:.2} ms, objects {:.2} ms ({} boxes), vortex {:.2} ms, composite {:.2} ms, total {:.2} ms",
            t.clipmaps,
            t.raster,
            t.world,
            t.objects,
            game.object_instances().len(),
            t.vortex,
            t.composite,
            t.clipmaps + t.raster + t.world + t.objects + t.vortex + t.composite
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
        View::Surface => game.camera(),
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
    let mut renderer = egui_wgpu::Renderer::new(&gpu.device, format, None, 1, false);
    let mut state = crate::hud::HudState::new();
    let frametimes = VecDeque::new();
    let screen_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size.0 as f32, size.1 as f32));
    // The first pass sizes the windows and builds the font atlas; the second is drawn.
    let mut deltas = Vec::new();
    let mut output = None;
    for pass in 0..2 {
        // Let window fade-ins settle before checking captured UI readability.
        let out = ctx.run(egui::RawInput { screen_rect: Some(screen_rect), time: Some(pass as f64), ..Default::default() }, |ctx| {
            if hud { crate::hud::draw(ctx, game, &mut state, upload, true, None, false, &frametimes); }
        });
        deltas.push(out.textures_delta.clone());
        output = Some(out);
    }
    let output = output.expect("two HUD passes ran");
    for delta in &deltas {
        for (id, image) in &delta.set {
            renderer.update_texture(&gpu.device, &gpu.queue, *id, image);
        }
    }
    let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
    let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: output.pixels_per_point };
    let extra = renderer.update_buffers(&gpu.device, &gpu.queue, encoder, &primitives, &screen);
    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("hud"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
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
