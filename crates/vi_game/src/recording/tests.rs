//! Numeric tests of recording, replay and the report. No windows, GPU or screenshots.

use std::collections::BTreeMap;

use glam::Vec3;
use vi_world::test_util::{load_config, load_materials};

use super::format::*;
use super::recorder::{FrameInput, Recorder, StartContext};
use super::replay::{replay, ReplayOptions};
use super::report;
use super::store;
use crate::game::{FrameInput as PlayerFrame, Game};
use crate::profiling::FrameCpu;
use crate::replay_tests::{command, scenario};
use crate::tools::Tool;

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("voxel-industry-rec-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn new_game() -> Game {
    let mut game = Game::new(load_config(64), load_materials()).unwrap();
    game.install_starting_capsule();
    game
}

/// Drives `game` like the frame loop for at least `ticks` simulation ticks and records frames.
fn play(game: &mut Game, ticks: u64, throw_at_frame: u64) {
    let target = game.recorder.as_ref().map_or(0, |r| r.ticks()) + ticks;
    let mut frame = 0;
    while game.recorder.as_ref().map_or(0, |r| r.ticks()) < target {
        let input = PlayerFrame { primary: frame == throw_at_frame || frame == throw_at_frame + 1, ..Default::default() };
        game.update(1.0 / 30.0, &input).unwrap();
        let camera = game.render_camera();
        let mut recorder = game.recorder.take().unwrap();
        recorder.on_frame(game, FrameInput {
            dt_ms: 16.0, camera, lmb: input.primary, rmb: false, cpu: FrameCpu::default(), sim_ticks: &[], renderer: None,
        });
        game.recorder = Some(recorder);
        frame += 1;
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

fn context() -> StartContext {
    StartContext { window: (640, 360), system: BTreeMap::from([("gpu".into(), "test".into())]) }
}

#[test]
fn debug_command_executes_in_game_and_survives_recording() {
    use crate::debug_console::WorldCommand;
    use crate::tools::{InventoryAction, ToolInput};
    let mut game = new_game();
    let command = InventoryAction::Debug(WorldCommand::Upgrade(Some(vi_machines::Reward::Jetpack)));
    game.queue_inventory_action(command);
    game.tick(ToolInput::default());
    assert_eq!(game.machines.campaign().jetpack, 1);
    assert_eq!(game.tools.debug_results.len(), 1);

    let (mut original, focus) = scenario();
    let (mut replayed, _) = scenario();
    let mut request = crate::replay_tests::command(1, focus, None);
    request.grant_progression = false;
    request.inventory_actions.push(command);
    let json = serde_json::to_string(&TickCommand::from_request(&request)).unwrap();
    let decoded: TickCommand = serde_json::from_str(&json).unwrap();
    let direct = original.tick(&request, 0.0);
    let replay = replayed.tick(&decoded.to_request(), 0.0);
    assert_eq!(direct.machines.campaign().jetpack, 1);
    assert_eq!(replay.machines.campaign().jetpack, 1);
    assert_eq!(original.state_hashes(), replayed.state_hashes());
    assert_eq!(direct.tools.debug_results, replay.tools.debug_results);
}

#[test]
fn tick_command_contains_exactly_one_capsule_and_reconstructs_tool_geometry() {
    let mut request = command(1, glam::Vec3::new(10.0, 20.0, 30.0), None);
    request.player_noclip = false;
    // Even an inconsistent local ToolInput cannot add another collider to the command.
    request.input.player_capsule = Some(vi_core::OrientedCapsule {
        center: glam::Vec3::ZERO, ..request.player_capsule
    });
    let command = TickCommand::from_request(&request);
    assert!(command.network_geometry_valid());
    let value = serde_json::to_value(&command).unwrap();
    assert!(value.get("player_capsule").is_some());
    assert!(value.get("collision_shapes").is_none());
    assert!(value.get("foot_shapes").is_none());
    assert!(value["input"].get("player_capsule").is_none());
    let mut decoded: TickCommand = serde_json::from_value(value).unwrap();
    let restored = decoded.to_request();
    assert_eq!(restored.input.player_capsule.unwrap().center, request.player_capsule.center);
    decoded.player_noclip = true;
    assert!(decoded.to_request().input.player_capsule.is_none());
    decoded.player_capsule.radius = f32::INFINITY;
    assert!(!decoded.network_geometry_valid());
    decoded.player_capsule.radius = 1.0;
    decoded.player_capsule.axis = glam::Vec3::ZERO;
    assert!(!decoded.network_geometry_valid());
}

#[test]
fn tick_commands_survive_json_and_replay_identically() {
    let direct: Vec<_> = {
        let (mut state, focus) = scenario();
        (1..=45u64).map(|t| { state.tick(&command(t, focus, None), 0.0); state.state_hashes() }).collect()
    };
    let (mut state, focus) = scenario();
    let through_json: Vec<_> = (1..=45u64).map(|t| {
        let line = serde_json::to_string(&Line::Tick { n: t, cmd: Box::new(TickCommand::from_request(&command(t, focus, None))) }).unwrap();
        let Line::Tick { cmd, .. } = serde_json::from_str(&line).unwrap() else { panic!("not a tick line") };
        state.tick(&cmd.to_request(), 0.0);
        state.state_hashes()
    }).collect();
    assert_eq!(direct, through_json);
}

#[test]
fn a_recorded_session_replays_with_equal_hashes_and_a_changed_command_diverges() {
    let dir = temp_dir("new");
    let mut game = new_game();
    game.tools.select(Tool::Dynamite);
    game.start_background_simulation().unwrap();
    game.recorder = Some(Recorder::start(&mut game, Mode::World, context(), &dir).unwrap());
    play(&mut game, 75, 10);
    let summary = game.stop_recording().unwrap().unwrap();
    assert!(summary.new_world && summary.complete && summary.ticks >= 75 && summary.frames > 10);

    let path = store::recording_path(&dir, &summary.name);
    let mut recording = Recording::load(&path).unwrap();
    assert!(recording.complete);
    assert_eq!(recording.commands.len() as u64, summary.ticks);
    assert!(recording.hashes.len() >= 3, "baseline, one per second and the final hash");
    assert!(recording.events.iter().any(|e| e.kind == "sim"), "a world recording writes sim events");
    assert_eq!(store::list(&dir).len(), 1);

    let result = replay(&recording, &path, &ReplayOptions::default(), load_materials()).unwrap();
    assert_eq!(result.hash.baseline_matches, Some(true));
    assert!(result.hash.verified(), "{:?}", result.hash);
    assert_eq!(result.tick_timings.len() as u64, summary.ticks);

    // The same log with one granted upgrade changes machines and tools: the report names the tick.
    recording.commands[3].grant_progression = true;
    let changed = replay(&recording, &path, &ReplayOptions::default(), load_materials()).unwrap();
    let divergence = changed.hash.first_divergence.expect("a changed command must change a hash");
    assert!(divergence.n >= 4 && divergence.n <= 30, "first checkpoint after the change: {divergence:?}");
    assert!(!divergence.subsystems.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_world_that_already_ran_starts_from_a_snapshot() {
    let dir = temp_dir("snapshot");
    let mut game = new_game();
    game.start_background_simulation().unwrap();
    // Wait for an actual worker result even under parallel test load.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while game.completed_ticks() == 0 && std::time::Instant::now() < deadline {
        game.update(1.0 / 30.0, &PlayerFrame::default()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(3));
    }
    assert!(game.completed_ticks() > 0);
    game.recorder = Some(Recorder::start(&mut game, Mode::Render, context(), &dir).unwrap());
    play(&mut game, 40, 5);
    let summary = game.stop_recording().unwrap().unwrap();
    assert!(!summary.new_world);
    let path = store::recording_path(&dir, &summary.name);
    assert!(store::snapshot_dir(&dir, &summary.name).join("world.sav").is_file());
    let recording = Recording::load(&path).unwrap();
    assert!(matches!(recording.header.start, Start::Snapshot { .. }));
    let result = replay(&recording, &path, &ReplayOptions::default(), load_materials()).unwrap();
    // A save does not restore every subsystem bit for bit; those are excluded, the rest must match.
    assert!(result.hash.checked >= 2, "{:?}", result.hash);
    assert!(!result.hash.unverified.contains(&"voxels".to_owned()), "{:?}", result.hash);
    assert!(result.hash.first_divergence.is_none() && result.hash.verified(), "{:?}", result.hash);
    store::delete(&dir, &summary.name).unwrap();
    assert!(store::list(&dir).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A flight over rough ground: for two seconds the camera moves fast and the upload prep
/// (mirror, region updates, LOD pyramids) swells; everything else stays flat.
fn flight_with_spike() -> Vec<FrameRecord> {
    let mut x = 1000.0;
    (0..1200u64).map(|i| {
        let t = i as f64 / 60.0;
        let spike = (8.0..10.0).contains(&t);
        let speed_m_s = if spike { 60.0 } else { 6.0 };
        x += speed_m_s / vi_core::units::WORLD_VOXEL_SIZE_M / 60.0;
        let wobble = ((i * 7919) % 13) as f32 * 0.02;
        let (prep, mirror, update, pyramid) = if spike { (110.0 + wobble, 11.0, 7.5, 2.8) } else { (0.8 + wobble, 0.3, 0.2, 0.05) };
        let m = BTreeMap::from([
            ("cpu.gpu_upload_prep_ms".to_owned(), prep), ("prep.mirror_ms".to_owned(), mirror),
            ("upload.update_ms".to_owned(), update), ("upload.pyramid_ms".to_owned(), pyramid),
            ("cpu.render_encode_ms".to_owned(), 0.7 + wobble), ("gpu.world_ms".to_owned(), 5.0 + wobble),
            ("upload.deferred_regions".to_owned(), if spike { 40.0 } else { 0.0 }),
        ]);
        let pos = Vec3::new(x, 0.0, 0.0);
        FrameRecord {
            i, t_s: t, tick: (t * 30.0) as u64, frame_ms: 8.0 + prep + wobble, pos, fwd: Vec3::X, up: Vec3::Y,
            fov_y: 1.0, yaw_deg: 90.0, pitch_deg: -10.0, feet: pos, alt_m: 12.0, noclip: true, grounded: false,
            tool: Tool::Empty, lmb: false, rmb: false, m,
        }
    }).collect()
}

#[test]
fn the_report_shows_an_upload_prep_spike_during_fast_flight() {
    let frames = flight_with_spike();
    let r = report::analyze("synthetic flyover", &frames);
    assert!(r.slow_frames[0].t_s >= 8.0 && r.slow_frames[0].t_s < 10.0, "the slowest frame is inside the spike");
    assert_eq!(r.slow_frames[0].top[0].key, "cpu.gpu_upload_prep_ms", "{:?}", r.slow_frames[0].top);
    let sub: Vec<&str> = r.slow_frames[0].top.iter().map(|p| p.key.as_str()).collect();
    assert!(["prep.mirror_ms", "upload.update_ms", "upload.pyramid_ms"].iter().all(|k| sub.contains(k)), "{sub:?}");
    let episode = &r.episodes[0];
    assert!(episode.t_start_s >= 7.9 && episode.t_end_s <= 10.1 && episode.mean_speed_m_s > 30.0, "{episode:?}");
    assert_eq!(r.causes[0].key, "cpu.gpu_upload_prep_ms");
    assert!(r.causes[0].share > 0.8);
    let speed = r.correlations.iter().find(|c| c.target == "frame_ms" && c.with == "speed_m_s")
        .expect("speed correlates with frame time");
    assert!(speed.r > 0.5, "{speed:?}");
    let text = r.text();
    assert!(text.contains("cpu.gpu_upload_prep_ms") && text.contains("Всплески"));
}

#[test]
fn pearson_and_growth_are_computed_on_known_series() {
    let a: Vec<f32> = (0..50).map(|v| v as f32).collect();
    let b: Vec<f32> = a.iter().map(|v| 2.0 * v + 1.0).collect();
    let c: Vec<f32> = a.iter().map(|v| -*v).collect();
    assert!((report::pearson(&a, &b).unwrap().0 - 1.0).abs() < 1e-5);
    assert!((report::pearson(&a, &c).unwrap().0 + 1.0).abs() < 1e-5);
    assert!(report::pearson(&a, &vec![3.0; 50]).is_none());
    // A timing that grows over the recording is listed, a flat one is not.
    let frames: Vec<FrameRecord> = flight_with_spike().into_iter().enumerate().map(|(i, mut f)| {
        f.m = BTreeMap::from([("upload.update_ms".to_owned(), 0.1 + i as f32 * 0.01), ("cpu.ui_ms".to_owned(), 0.5)]);
        f
    }).collect();
    let r = report::analyze("growth", &frames);
    assert!(r.growing_timings.iter().any(|g| g.key == "upload.update_ms" && g.per_minute > 0.0));
    assert!(!r.growing_timings.iter().any(|g| g.key == "cpu.ui_ms"));
}

#[test]
fn delete_confirmation_state_and_replay_command() {
    use super::menu::{replay_args, replay_report_path, RecordingMenu};
    let mut menu = RecordingMenu::default();
    assert!(menu.confirm().is_none());
    menu.request_delete("a");
    assert_eq!(menu.pending_delete(), Some("a"));
    menu.cancel_delete();
    assert!(menu.pending_delete().is_none() && menu.confirm().is_none());
    menu.request_delete("a");
    menu.request_delete("b");
    assert_eq!(menu.confirm().as_deref(), Some("b"));
    assert!(menu.pending_delete().is_none());
    assert_eq!(replay_args("2026-11-09_14-03-22_render"), ["--replay-window", "2026-11-09_14-03-22_render"]);
    let path = replay_report_path(std::path::Path::new("T"), "x");
    assert!(path.ends_with(std::path::Path::new("voxel-industry").join("replay").join("x.txt")));
    assert!(!menu.replay_running("x"));
}

#[test]
fn synthetic_patterns_have_distinct_reproducible_camera_paths() {
    use super::synthetic::{flyover_pose, Pattern};
    let game = new_game();
    let radius_m = game.world.radius() * vi_core::units::WORLD_VOXEL_SIZE_M;
    for pattern in ["flyover", "walk", "turns", "orbit"] {
        assert!(Pattern::parse(pattern).is_some(), "{pattern}");
    }
    assert!(Pattern::parse("hover").is_none());
    let pose = |p: Pattern, t: f32| flyover_pose(&game, &p.spec(), t);
    // Poses depend only on the time: replays are reproducible.
    assert_eq!(pose(Pattern::Turns, 1.7), pose(Pattern::Turns, 1.7));
    // The walk is slow and low: it stays within a few metres of where it started over a second.
    let (a, b) = (pose(Pattern::Walk, 0.0).0, pose(Pattern::Walk, 1.0).0);
    assert!((b - a).length() * vi_core::units::WORLD_VOXEL_SIZE_M < 6.0);
    // Turns: same path as the flyover at the same speed, but the gaze swings.
    let (fwd0, fwd1) = (pose(Pattern::Turns, 0.0).1, pose(Pattern::Turns, TURN_QUARTER_S).1);
    assert!(fwd0.angle_between(fwd1).to_degrees() > 30.0, "gaze swings: {}", fwd0.angle_between(fwd1).to_degrees());
    // Orbit: constant distance of three radii, looking at the planet centre.
    let center = game.world.center();
    for t in [0.0, 5.0, 11.0] {
        let (pos, fwd, _) = pose(Pattern::Orbit, t);
        assert!(((pos - center).length() - game.world.radius() * 3.0).abs() < 1.0, "t={t}");
        assert!(fwd.dot((center - pos).normalize()) > 0.999);
    }
    assert!(radius_m > 0.0);
}

/// A quarter of the gaze-swing period of the `turns` pattern, seconds.
const TURN_QUARTER_S: f32 = 0.75;
