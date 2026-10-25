use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use vi_render::{wgpu, Camera, Gpu, VoxelRenderer};

use crate::args::View;
use crate::game::Game;

/// Renders one frame offscreen and writes it as PNG.
pub fn capture(game: &mut Game, view: View, yaw_deg: f32, height_m: f32, tilt: f32, size: (u32, u32), path: &Path) -> Result<()> {
    let gpu = pollster::block_on(Gpu::new(Gpu::default_instance(), None))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let started = Instant::now();
    let mut renderer = VoxelRenderer::new(&gpu.device, format, &game.world);
    renderer.sync(&gpu.device, &gpu.queue, &mut game.world);
    let stats = renderer.upload_stats();
    log::info!(
        "GPU upload {:.2}s: {} bricks, {} MiB",
        started.elapsed().as_secs_f32(),
        stats.bricks_in_use,
        stats.gpu_bytes / (1024 * 1024)
    );

    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("capture"),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view_tex = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let camera = camera_for(game, view, yaw_deg, height_m, tilt);
    let mut scene = game.scene_params(false);
    scene.highlight = None;
    scene.preview = None;
    scene.sun_visibility = game.sun_visibility(camera.position);
    log::info!("sun visibility {:.2}", scene.sun_visibility);

    // Warm-up frames exclude pipeline compilation from the timing below.
    let warmup = 20;
    let bench_started = Instant::now();
    for i in 0..warmup {
        if i == 4 {
            gpu.device.poll(wgpu::PollType::Wait)?;
        }
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("warmup") });
        renderer.render(&gpu.queue, &mut encoder, &view_tex, size, &camera, &scene);
        gpu.queue.submit([encoder.finish()]);
    }
    gpu.device.poll(wgpu::PollType::Wait)?;
    log::info!(
        "raymarch ~{:.1} ms/frame at {}x{} (average incl. first frames)",
        bench_started.elapsed().as_secs_f32() * 1000.0 / warmup as f32,
        size.0,
        size.1
    );

    let started = Instant::now();
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("capture") });
    renderer.render(&gpu.queue, &mut encoder, &view_tex, size, &camera, &scene);
    gpu.queue.submit([encoder.finish()]);
    let pixels = vi_render::read_texture_rgba8(&gpu, &texture)?;
    log::info!("frame rendered in {:.1} ms (includes readback)", started.elapsed().as_secs_f32() * 1000.0);

    image::save_buffer(path, &pixels, size.0, size.1, image::ColorType::Rgba8)
        .with_context(|| format!("writing {}", path.display()))?;
    log::info!("saved {}", path.display());
    Ok(())
}

fn camera_for(game: &Game, view: View, yaw_deg: f32, height_m: f32, tilt: f32) -> Camera {
    let frame = game.spawn.frame;
    let center = game.world.center();
    match view {
        View::Surface => game.camera(),
        View::High => {
            let v = game.config.voxel_size_m;
            let pos = game.spawn.feet + frame.up * (22.0 / v) - frame.north * (15.0 / v);
            Camera { position: pos, forward: (frame.north - frame.up * 0.42).normalize(), up: frame.up, fov_y: 70f32.to_radians() }
        }
        View::Ground => {
            let v = game.config.voxel_size_m;
            let (sin, cos) = yaw_deg.to_radians().sin_cos();
            let heading = frame.north * cos + frame.east * sin;
            let pos = game.spawn.feet + frame.up * (height_m / v);
            Camera { position: pos, forward: (heading - frame.up * tilt).normalize(), up: frame.up, fov_y: 70f32.to_radians() }
        }
        View::Sun => Camera { forward: game.spawn.sky.sun_dir, ..game.camera() },
        View::Space => {
            let dir = (frame.up + frame.east * 0.35).normalize();
            let pos = center + dir * game.world.radius() * 2.9;
            Camera { position: pos, forward: (center - pos).normalize(), up: frame.north, fov_y: 50f32.to_radians() }
        }
    }
}
