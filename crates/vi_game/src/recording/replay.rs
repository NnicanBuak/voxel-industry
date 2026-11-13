//! Replays a recording without a window: the recorded commands drive the real simulation worker,
//! state hashes are compared, and, with `render`, every recorded camera pose is rendered
//! offscreen through the normal render path (`VoxelRenderer::sync` + `render`), so the CPU
//! "GPU Upload Prep" and the GPU passes are measured again on this machine.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::Serialize;
use vi_core::determinism::SIMULATION_RULES_VERSION;
use vi_core::MaterialRegistry;
use vi_render::{wgpu, VoxelRenderer};

use super::format::{FrameRecord, HashRecord, Mode, Recording, Start};
use super::metrics::{self, Metrics};
use super::recorder::frame_record;
use crate::game::Game;
use crate::headless::BenchOptions;
use crate::profiling::{FrameCpu, ProfilingMode, SimTimings};

#[derive(Clone, Debug, Default)]
pub struct ReplayOptions {
    /// Render recorded camera poses offscreen (needs a GPU).
    pub render: bool,
    /// Render size; the recorded window size when `None`.
    pub size: Option<(u32, u32)>,
    /// Stop after this many ticks.
    pub max_ticks: Option<u64>,
    /// Skip the upload of the first pose before measuring (`--no-warmup`): the first frames then
    /// pay for building the world up, as the game does without a loading-screen warm-up.
    pub no_warmup: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Divergence {
    /// Tick (1-based, as in the file) after which the hashes differ.
    pub n: u64,
    pub subsystems: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct HashCheck {
    pub checked: usize,
    /// Whether the state before the first command matched the recording.
    pub baseline_matches: Option<bool>,
    /// Subsystems whose state a snapshot does not restore bit for bit; their hashes are not
    /// compared. Always empty for a recording that starts from a new world.
    pub unverified: Vec<String>,
    pub first_divergence: Option<Divergence>,
}

impl HashCheck {
    /// Every compared hash matched and at least one subsystem was compared.
    pub fn verified(&self) -> bool {
        self.checked > 0 && self.unverified.len() < 7 && self.first_divergence.is_none()
    }
}

pub struct ReplayResult {
    pub hash: HashCheck,
    /// Worker timings, one per replayed tick (index 0 is tick 1).
    pub tick_timings: Vec<SimTimings>,
    /// Frames measured by this replay (render mode only), with the recorded pose and tick.
    pub frames: Vec<FrameRecord>,
    pub ticks: u64,
    pub wall_s: f64,
    /// Why rendering was skipped, if it was asked for.
    pub render_note: Option<String>,
    pub adapter: Option<String>,
    /// Upload of the first pose before the measured frames (`warmup_ms`, `warmup_regions`).
    pub warmup: Option<crate::warmup::WarmupInfo>,
}

/// Materials from the assets folder, as the game itself loads them.
pub fn load_materials() -> Result<Arc<MaterialRegistry>> {
    let assets = vi_core::assets::find_assets_dir(env!("VI_ASSET_BUILD_ID"))?;
    Ok(Arc::new(MaterialRegistry::load(&assets.join("materials.ron"))?))
}

/// The world as it was when recording began.
pub fn build_game(recording: &Recording, recording_path: &Path, materials: Arc<MaterialRegistry>) -> Result<Game> {
    let header = &recording.header;
    let mut game = Game::new(header.config.clone(), materials)?;
    match &header.start {
        Start::New => game.install_starting_capsule(),
        Start::Snapshot { file } => {
            let path = recording_path.parent().unwrap_or(Path::new(".")).join(file);
            let (save, state) = crate::save::read_state(&path).with_context(|| format!("starting snapshot {}", path.display()))?;
            game.apply_save(state)?;
            game.tick_count = save.meta.ticks;
        }
    }
    match serde_json::from_value(header.graphics.clone()) {
        Ok(graphics) => game.graphics = graphics,
        Err(error) => log::warn!("recorded graphics settings are not readable ({error}); using defaults"),
    }
    game.graphics_backend = game.graphics.backend;
    Ok(game)
}

fn compare(replayed: &HashRecord, recorded: &HashRecord, skip: &[String]) -> Vec<String> {
    replayed.diverged(recorded).into_iter().map(str::to_owned).filter(|name| !skip.contains(name)).collect()
}

/// Compares replayed state hashes with the recorded ones, tick by tick.
#[derive(Default)]
pub struct HashTracker {
    pub check: HashCheck,
}

impl HashTracker {
    /// The state before the first command (`n = 0`).
    pub fn baseline(&mut self, recording: &Recording, game: &mut Game) -> Result<()> {
        let Some((_, baseline)) = recording.hashes.iter().find(|(m, _)| *m == 0) else { return Ok(()) };
        let hashes = HashRecord::new(&game.replay_hashes()?);
        self.check.checked += 1;
        let diverged = compare(&hashes, baseline, &[]);
        self.check.baseline_matches = Some(diverged.is_empty());
        if !diverged.is_empty() {
            if matches!(recording.header.start, Start::Snapshot { .. }) {
                self.check.unverified = diverged;
            } else {
                // A new world must start identical; anything else is a nondeterministic start.
                self.check.first_divergence = Some(Divergence { n: 0, subsystems: diverged });
            }
        }
        Ok(())
    }

    /// After tick `n` (1-based) was applied; hashes exist only for some ticks.
    pub fn after_tick(&mut self, recording: &Recording, n: u64, game: &mut Game) -> Result<()> {
        let Some((_, recorded)) = recording.hashes.iter().find(|(m, _)| *m == n) else { return Ok(()) };
        let hashes = HashRecord::new(&game.replay_hashes()?);
        self.check.checked += 1;
        let diverged = compare(&hashes, recorded, &self.check.unverified);
        if !diverged.is_empty() && self.check.first_divergence.is_none() {
            self.check.first_divergence = Some(Divergence { n, subsystems: diverged });
        }
        Ok(())
    }
}

struct RenderState {
    gpu: vi_render::Gpu,
    renderer: VoxelRenderer,
    target: wgpu::TextureView,
    texture: wgpu::Texture,
    size: (u32, u32),
    extended: bool,
}

impl RenderState {
    fn open(game: &mut Game, size: (u32, u32), extended: bool) -> Result<Self> {
        let options = BenchOptions {
            profiling: ProfilingMode::Benchmark, out: None, scenario: "replay".into(), scale: 1, isolation: None, fly: 0.0,
        };
        let gpu = crate::headless::open_gpu(game, Some(&options))?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
        renderer.svt = crate::svt::settings();
        crate::headless::configure_bench_renderer(game, &mut renderer, &options, size);
        renderer.render_mode = game.graphics.resolve_tracer(gpu.ray_tracing);
        // Debug aid: VI_LIGHT_DEBUG=<channel> draws a light channel (2 = sky visibility).
        if let Some(channel) = std::env::var("VI_LIGHT_DEBUG").ok().and_then(|v| v.parse::<u32>().ok()) {
            renderer.light_debug = channel;
            renderer.normals_debug = true;
        }
        renderer.wait_for_active_pipelines(&gpu.device);
        crate::headless::wait_for_rt(&gpu, &mut renderer, game)?;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("recording replay"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self { gpu, renderer, target, texture, size, extended })
    }

    /// One frame as the game draws it: sync the voxel mirror, set objects, render, wait.
    /// Returns the CPU stages and the wall time of the whole frame.
    fn frame(&mut self, game: &mut Game, camera: &vi_render::Camera) -> (FrameCpu, f32) {
        let started = Instant::now();
        let mut cpu = FrameCpu::default();
        let ms = |t: Instant| t.elapsed().as_secs_f32() * 1000.0;
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let lap = Instant::now();
        self.renderer.set_focus(camera.position);
        self.renderer.sync(device, queue, &mut game.world);
        cpu.gpu_upload_prep_ms = ms(lap);
        self.renderer.set_objects(device, queue, &game.overlay_instances());
        self.renderer.set_debris(queue, &game.debris_bodies());
        let scene = game.scene_params_for_camera(false, camera);
        let lap = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("recording replay") });
        self.renderer.render(device, queue, &mut encoder, &self.target, self.size, camera, &scene);
        cpu.render_encode_ms = ms(lap);
        queue.submit([encoder.finish()]);
        // One frame in flight, so driver queueing cannot hide the cost.
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        (cpu, ms(started))
    }


    /// Debug aid for `VI_FRAME_LUMA`: (mean luma 0..1, share of pixels with luma > 0.85) of the
    /// last frame; `png` also saves it.
    fn luma_stats(&self, png: Option<&Path>) -> Option<(f32, f32)> {
        let (w, h) = self.size;
        let data = vi_render::read_texture_rgba8(&self.gpu, &self.texture).ok()?;
        if let Some(path) = png {
            let _ = image::save_buffer(path, &data, w, h, image::ColorType::Rgba8);
        }
        let (mut sum, mut bright) = (0.0f64, 0u64);
        for px in data.chunks_exact(4) {
            let l = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) / 255.0;
            sum += l as f64;
            bright += (l > 0.85) as u64;
        }
        let n = (w * h) as f64;
        Some(((sum / n) as f32, (bright as f64 / n) as f32))
    }

    /// Draws the first pose until the mirror stops uploading, so the cost of building the whole
    /// world up from nothing does not show up as the first frame.
    fn warm_up(&mut self, game: &mut Game, camera: &vi_render::Camera) -> crate::warmup::WarmupInfo {
        let started = Instant::now();
        let (mut quiet, mut regions) = (0, 0);
        for _ in 0..600 {
            self.frame(game, camera);
            let u = self.renderer.upload_stats();
            regions += u.merged_regions.saturating_sub(u.deferred_regions);
            quiet = if u.dirty_regions == 0 && u.deferred_regions == 0 { quiet + 1 } else { 0 };
            if quiet >= 3 { break; }
        }
        crate::warmup::WarmupInfo { ms: started.elapsed().as_secs_f32() * 1000.0, regions, reason: "drained".to_owned() }
    }
}

/// Replays `recording`. Hash mismatches are reported in the result, not as errors.
pub fn replay(recording: &Recording, recording_path: &Path, options: &ReplayOptions, materials: Arc<MaterialRegistry>) -> Result<ReplayResult> {
    let header = &recording.header;
    if header.rules_version != SIMULATION_RULES_VERSION {
        bail!(
            "recorded under simulation rules v{} (game commit {}); this build has v{SIMULATION_RULES_VERSION}. \
             Check out that commit to replay it",
            header.rules_version, header.git_commit
        );
    }
    let started = Instant::now();
    let mut game = build_game(recording, recording_path, materials)?;
    game.start_background_simulation()?;

    let total = options.max_ticks.map_or(recording.commands.len() as u64, |m| m.min(recording.commands.len() as u64));
    let mut tracker = HashTracker::default();
    tracker.baseline(recording, &mut game)?;

    let mut render = None;
    let mut render_note = None;
    let mut adapter = None;
    let mut warmup = None;
    if options.render {
        let size = options.size.unwrap_or((header.window[0].max(64), header.window[1].max(64)));
        match RenderState::open(&mut game, size, header.mode == Mode::Render) {
            Ok(mut state) => {
                adapter = Some(state.gpu.adapter.get_info().name);
                if let Some(first) = recording.frames.first().filter(|_| !options.no_warmup) {
                    let camera = vi_render::Camera { position: first.pos, forward: first.fwd, up: first.up, fov_y: first.fov_y };
                    warmup = Some(state.warm_up(&mut game, &camera));
                }
                render = Some(state);
            }
            Err(error) => render_note = Some(format!("offscreen rendering is unavailable: {error:#}")),
        }
    }

    let mut tick_timings = Vec::with_capacity(total as usize);
    let mut frames = Vec::new();
    let mut next_frame = 0;
    // Debug aid: VI_FRAME_DUMP=<path> writes one JSON line per rendered frame.
    let mut dump = std::env::var_os("VI_FRAME_DUMP").and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
    let mut luma_dump = std::env::var_os("VI_FRAME_LUMA").and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
    let mut render_frames_through = |n: u64, game: &mut Game, sim: &mut Vec<SimTimings>, render: &mut Option<RenderState>| {
        let Some(state) = render else { return };
        while let Some(recorded) = recording.frames.get(next_frame).filter(|f| f.tick <= n) {
            next_frame += 1;
            let camera = vi_render::Camera { position: recorded.pos, forward: recorded.fwd, up: recorded.up, fov_y: recorded.fov_y };
            let (cpu, frame_ms) = state.frame(game, &camera);
            if luma_dump.is_some() {
                let png = std::env::var("VI_FRAME_PNG").ok().filter(|dir| std::env::var("VI_FRAME_PNG_AT").is_ok_and(|at| at.split(',').any(|v| v.trim() == recorded.i.to_string()))).map(|dir| std::path::PathBuf::from(dir).join(format!("frame_{}.png", recorded.i)));
                if let Some((mean, bright)) = state.luma_stats(png.as_deref()) {
                    use std::io::Write;
                    if let Some(w) = luma_dump.as_mut() { let _ = writeln!(w, "{} {:.4} {:.5} {}", recorded.i, mean, bright, state.renderer.light_settled() as u8); }
                }
            }
            let mut m: Metrics = Metrics::new();
            metrics::add_cpu(&mut m, &cpu);
            metrics::add_sim(&mut m, sim);
            sim.clear();
            metrics::add_renderer(&mut m, &state.renderer, state.extended);
            let mut frame = frame_record(game, recorded.i, recorded.t_s, recorded.tick, frame_ms, &camera, recorded.lmb, recorded.rmb, m);
            // The player is not simulated here: pose, tool and buttons stay as recorded.
            (frame.feet, frame.noclip, frame.grounded, frame.tool) = (recorded.feet, recorded.noclip, recorded.grounded, recorded.tool);
            if let Some(w) = dump.as_mut() {
                use std::io::Write;
                let _ = writeln!(w, "{}", serde_json::json!({ "i": frame.i, "t": frame.t_s, "ms": frame.frame_ms, "m": frame.m }));
            }
            frames.push(frame);
        }
    };
    let mut sim_since_frame = Vec::new();
    render_frames_through(0, &mut game, &mut sim_since_frame, &mut render);
    for n in 1..=total {
        game.replay_step(recording.commands[n as usize - 1].to_request())?;
        for timing in std::mem::take(&mut game.sim_timing_log) {
            tick_timings.push(timing);
            sim_since_frame.push(timing);
        }
        tracker.after_tick(recording, n, &mut game)?;
        render_frames_through(n, &mut game, &mut sim_since_frame, &mut render);
    }
    Ok(ReplayResult {
        hash: tracker.check, tick_timings, frames, ticks: total, wall_s: started.elapsed().as_secs_f64(), render_note, adapter, warmup,
    })
}
