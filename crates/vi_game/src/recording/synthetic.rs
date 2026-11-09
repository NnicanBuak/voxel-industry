//! A scripted flight as a recording: the camera follows a great circle over the surface at a
//! fixed height, the player flies with noclip and holds nothing. It needs no human and gives
//! every agent the same scenario for profiling surface streaming.

use std::collections::BTreeMap;

use glam::{Quat, Vec3};
use vi_core::{CollisionShape, FootPressure, OrientedBox};

use super::format::*;
use crate::game::{Game, SIM_HZ};
use crate::sim_worker::TickRequest;
use crate::tools::{Tool, ToolInput, Toolbelt};

pub struct FlyoverSpec {
    pub seconds: f32,
    /// Ground speed along the surface, m/s.
    pub speed_m_s: f32,
    /// Camera height above the surface, metres.
    pub altitude_m: f32,
    /// Rendered frames per second of the script.
    pub fps: f32,
    /// Downward tilt of the view, degrees.
    pub pitch_down_deg: f32,
}

impl Default for FlyoverSpec {
    fn default() -> Self {
        Self { seconds: 30.0, speed_m_s: 40.0, altitude_m: 12.0, fps: 60.0, pitch_down_deg: 15.0 }
    }
}

fn request(eye: Vec3, look: Vec3, tick: u64) -> TickRequest {
    let shape = CollisionShape::Box(OrientedBox { center: eye, axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::ONE });
    let foot = OrientedBox { center: eye, axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::ONE };
    let mut controls = Toolbelt::new();
    controls.tool = Tool::Empty;
    TickRequest {
        controls, input: ToolInput::default(), target: None, eye, look, focus: eye, collision_shapes: [shape; 5],
        player_noclip: true, player_mass_kg: 100.0, foot_shapes: [foot; 2], foot_pressure: FootPressure::default(),
        paused: false, capsule_landed: true, day_night_cycle: true, ship_fraction: None, send_rocket: false,
        grant_progression: tick == 1, reward_toggles: Vec::new(), reward_pickups: Vec::new(),
        inventory_actions: Vec::new(), budget: Some(vi_sim::SimBudget::default()),
    }
}

/// Position, forward and up of the flight at `seconds`, in world voxels.
pub fn flyover_pose(game: &Game, spec: &FlyoverSpec, seconds: f32) -> (Vec3, Vec3, Vec3) {
    let center = game.world.center();
    let start = (game.player.feet - center).normalize();
    // Fly toward the direction `start` is most perpendicular to the pole, so the path avoids it.
    let reference = if start.dot(Vec3::Y).abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let side = start.cross(reference).normalize();
    let radius_m = game.world.radius() * vi_core::units::WORLD_VOXEL_SIZE_M;
    let angle = spec.speed_m_s * seconds / radius_m;
    let dir = start * angle.cos() + side * angle.sin();
    let tangent = (-start * angle.sin() + side * angle.cos()).normalize();
    let height = game.world.generator().surface_radius(dir) + spec.altitude_m / vi_core::units::WORLD_VOXEL_SIZE_M;
    let tilt = Quat::from_axis_angle(dir.cross(tangent).normalize(), -spec.pitch_down_deg.to_radians());
    (center + dir * height, tilt * tangent, dir)
}

/// The recording of a flyover over `game`'s fresh world (new game with its launch site).
pub fn flyover(game: &Game, name: &str, spec: &FlyoverSpec) -> String {
    let header = Header {
        format: FORMAT_VERSION, mode: Mode::Render, name: name.into(), created_unix: 0,
        game_version: env!("CARGO_PKG_VERSION").into(), git_commit: env!("VI_GIT_COMMIT").into(), debug_build: true,
        rules_version: vi_core::determinism::SIMULATION_RULES_VERSION, sim_hz: SIM_HZ, config: game.config.clone(),
        graphics: serde_json::to_value(&game.graphics).unwrap_or_default(), start: Start::New, window: [1280, 720],
        system: BTreeMap::from([("source".to_owned(), "synthetic flyover".to_owned())]), warmup: None,
    };
    let mut lines = vec![Line::Header(Box::new(header))];
    let ticks = (spec.seconds * SIM_HZ).round() as u64;
    let frames = (spec.seconds * spec.fps).round() as u64;
    let mut next_frame = 0;
    let frame_at = |i: u64, tick: u64| {
        let t = i as f32 / spec.fps;
        let (pos, fwd, up) = flyover_pose(game, spec, t);
        Line::Frame(Box::new(FrameRecord {
            i, t_s: f64::from(t), tick, frame_ms: 1000.0 / spec.fps, pos, fwd, up, fov_y: 60f32.to_radians(),
            yaw_deg: 0.0, pitch_deg: -spec.pitch_down_deg, feet: pos, alt_m: spec.altitude_m, noclip: true,
            grounded: false, tool: Tool::Empty, lmb: false, rmb: false, m: BTreeMap::new(),
        }))
    };
    while next_frame < frames && (next_frame as f32 / spec.fps) < 1.0 / SIM_HZ { lines.push(frame_at(next_frame, 0)); next_frame += 1; }
    for n in 1..=ticks {
        let (pos, fwd, _) = flyover_pose(game, spec, (n - 1) as f32 / SIM_HZ);
        lines.push(Line::Tick { n, cmd: Box::new(TickCommand::from_request(&request(pos, fwd, n))) });
        while next_frame < frames && (next_frame as f32 / spec.fps) < n as f32 / SIM_HZ { lines.push(frame_at(next_frame, n)); next_frame += 1; }
    }
    while next_frame < frames { lines.push(frame_at(next_frame, ticks)); next_frame += 1; }
    lines.push(Line::End { ticks, frames, duration_s: f64::from(spec.seconds) });
    lines.iter().map(|l| serde_json::to_string(l).unwrap_or_default()).collect::<Vec<_>>().join("\n") + "\n"
}
