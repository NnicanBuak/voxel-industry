//! Spike: `VoxelRenderPlugin` with hardware ray tracing inside a bare Bevy 0.20 app.
//!
//! Shares the plugin source with the game (`src/bevy_render`) until the game itself runs on Bevy.
//!
//! `--frames N` exits after N frames drawn with the RT tracer active and prints frame times.

#[path = "../bevy_render/mod.rs"]
mod bevy_render;

use std::time::{Duration, Instant};

use bevy::app::AppExit;
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::prelude::*;
use bevy::render::renderer::RenderDevice;
use bevy::render::settings::{Backends, RenderCreation, WgpuSettings};
use bevy::render::{RenderApp, RenderPlugin};
use bevy::window::{PresentMode, WindowResolution};
use bevy_render::{VoxelFrame, VoxelRenderPlugin, VoxelRenderReport, VoxelWorldRes};

/// Seconds to wait for the RT tracer before the run counts as failed.
const RT_TIMEOUT_S: f32 = 1800.0;

#[derive(Resource)]
struct Run {
    /// Frames to measure once RT is active; `None` runs until the window closes.
    frames: Option<u32>,
    started: Instant,
    last: Instant,
    /// When the renderer came up; pipeline compilation before that is not the tracer's wait.
    ready_at: Option<Instant>,
    /// `frames_drawn` of the report when RT became active.
    rt_from: Option<u64>,
    times_ms: Vec<f32>,
}

fn main() -> AppExit {
    let mut args = std::env::args().skip(1);
    let mut frames = None;
    while let Some(arg) = args.next() {
        if arg == "--frames" {
            frames = args.next().and_then(|v| v.parse().ok());
        }
    }
    let world = vi_world::test_util::small_world(64);
    let (center, radius) = (world.center(), world.radius());
    let mut frame = VoxelFrame::default();
    // Low orbit over the fixture moon, looking at it.
    frame.camera.position = center + Vec3::new(0.0, radius * 1.6, radius * 1.6);
    frame.camera.forward = (center - frame.camera.position).normalize();
    frame.camera.up = Vec3::Y;
    frame.setup = Some(Box::new(|renderer| {
        renderer.render_mode = vi_render::RenderMode::Rt;
        // The spike measures the finished mirror, not its build-up.
        renderer.rt_build_budget = usize::MAX;
    }));

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(RenderPlugin {
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    backends: Some(Backends::VULKAN),
                    ..Default::default()
                })),
                ..Default::default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "voxel-industry: Bevy spike".into(),
                    resolution: WindowResolution::new(1280, 720),
                    present_mode: PresentMode::AutoNoVsync,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>(),
    )
    .add_plugins(VoxelRenderPlugin::default())
    .insert_resource(VoxelWorldRes(world))
    .insert_resource(frame)
    .insert_resource(Run { frames, started: Instant::now(), last: Instant::now(), ready_at: None, rt_from: None, times_ms: Vec::new() })
    .add_systems(Startup, spawn_camera)
    .add_systems(Update, (advance_scene, track_run));
    app.sub_app_mut(RenderApp).add_systems(bevy::render::RenderStartup, log_device);
    app.run()
}

fn spawn_camera(mut commands: Commands) {
    // The voxel renderer tonemaps and antialiases itself; Bevy's camera only owns the target.
    commands.spawn((Camera3d::default(), Tonemapping::None, DebandDither::Disabled, Msaa::Off));
}

fn log_device(device: Res<RenderDevice>) {
    let features = device.features();
    info!(
        "device features: EXPERIMENTAL_RAY_QUERY={} PIPELINE_CACHE={} TIMESTAMP_QUERY={}",
        features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
        features.contains(wgpu::Features::PIPELINE_CACHE),
        features.contains(wgpu::Features::TIMESTAMP_QUERY),
    );
}

fn advance_scene(time: Res<Time>, mut frame: ResMut<VoxelFrame>) {
    frame.scene.time = time.elapsed_secs();
}

fn track_run(mut run: ResMut<Run>, report: Res<VoxelRenderReport>, mut exit: MessageWriter<AppExit>) {
    let now = Instant::now();
    let dt_ms = now.duration_since(run.last).as_secs_f32() * 1000.0;
    run.last = now;
    if run.rt_from.is_none() && report.ready && report.frames_drawn % 4000 == 1 {
        let rt = report.rt.as_ref();
        info!(
            "waiting for RT: drawn {}, size {:?}, frame {dt_ms:.1} ms, state {:?}, regions {:?}, chunks {:?}, TLAS instances {:?}, draw calls {}",
            report.frames_drawn, report.size, rt.map(|r| &r.state), rt.map(|r| r.stats.regions), rt.map(|r| r.stats.prims),
            rt.map(|r| r.stats.tlas_instances), report.frame.draw_calls
        );
    }
    let rt_active = report.rt.as_ref().is_some_and(|rt| rt.active);
    if report.ready && run.ready_at.is_none() {
        run.ready_at = Some(now);
        info!("voxel renderer ready after {:.2}s", run.started.elapsed().as_secs_f32());
    }
    if run.rt_from.is_none() {
        if rt_active {
            run.rt_from = Some(report.frames_drawn);
            let rt = report.rt.as_ref().unwrap();
            info!(
                "RT active after {:.2}s at frame {}: state '{}', self-test {:?} ms, {} regions, {} chunks",
                run.started.elapsed().as_secs_f32(), report.frames_drawn, rt.state, rt.self_test_ms, rt.stats.regions, rt.stats.prims
            );
        } else if run.frames.is_some() && run.ready_at.is_some_and(|at| at.elapsed() > Duration::from_secs_f32(RT_TIMEOUT_S)) {
            error!("RT did not become active within {RT_TIMEOUT_S} s: {:?}", report.rt.as_ref().map(|rt| &rt.state));
            exit.write(AppExit::error());
        }
        return;
    }
    run.times_ms.push(dt_ms);
    let Some(frames) = run.frames else { return };
    if run.times_ms.len() < frames as usize {
        return;
    }
    let mean = run.times_ms.iter().sum::<f32>() / run.times_ms.len() as f32;
    let max = run.times_ms.iter().copied().fold(0.0, f32::max);
    let drawn = report.frames_drawn - run.rt_from.unwrap_or(0);
    let stats = report.frame;
    info!(
        "spike: {frames} frames, mean {mean:.2} ms ({:.1} FPS), max {max:.2} ms | drawn by voxel renderer {drawn}, size {}x{}, draw calls {}, RT active {rt_active}",
        1000.0 / mean, report.size.0, report.size.1, stats.draw_calls
    );
    // Numeric stand-in for looking at the picture: the RT passes drew and issued draw calls.
    let ok = rt_active && drawn + 2 >= u64::from(frames) && stats.draw_calls > 0;
    if ok {
        info!("spike: PASS");
        exit.write(AppExit::Success);
    } else {
        error!("spike: FAIL (frame empty or RT inactive)");
        exit.write(AppExit::error());
    }
}
