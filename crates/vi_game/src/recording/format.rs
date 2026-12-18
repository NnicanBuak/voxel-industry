//! On-disk format of a recording: JSON lines, one object per line, tagged by `"t"`.
//!
//! Order: `header`, `hash` (n = 0 baseline), then interleaved `tick`, `frame`, `event`, `hash`,
//! and a closing `end`. Hashes are hex strings so that parsers without 64-bit integers stay exact.

use std::collections::BTreeMap;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vi_core::config::WorldConfig;
use vi_core::{FootPressure, OrientedCapsule};
use vi_sim::SimBudget;
use vi_world::RayHit;

use crate::sim_worker::{StateHashes, TickRequest};
use crate::tools::{ControlsRecord, InventoryAction, Toolbelt, ToolInput, Tool};

/// Bump on any incompatible change of the line layout.
pub const FORMAT_VERSION: u32 = 2;

/// What the recording is for; decides which extra counters and events are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Render counters: caches, queues, residency, ray statistics.
    Render,
    /// World events: chunk updates, machines, granular matter, debris.
    World,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Render => "рендеринг",
            Self::World => "мир/постройки",
        }
    }
}

/// How the replayed world starts.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Start {
    /// Freshly generated moon with the launch site; no ticks were run.
    New,
    /// Save written at the start of the recording, a path relative to the recording file.
    Snapshot { file: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Header {
    pub format: u32,
    pub mode: Mode,
    pub name: String,
    pub created_unix: u64,
    pub game_version: String,
    pub git_commit: String,
    pub debug_build: bool,
    /// Rules the commands were recorded under; replay refuses other versions.
    pub rules_version: u32,
    pub sim_hz: f32,
    /// Seed, radius and every generation setting.
    pub config: WorldConfig,
    /// Full graphics settings of the recording session.
    pub graphics: serde_json::Value,
    pub start: Start,
    /// Window size in pixels at the start.
    pub window: [u32; 2],
    /// CPU, GPU, driver and similar facts about the recording machine.
    pub system: BTreeMap<String, String>,
    /// Loading-screen warm-up that preceded the session (`warmup_ms`, `warmup_regions`).
    #[serde(default)]
    pub warmup: Option<crate::warmup::WarmupInfo>,
}

/// Hashes of the authoritative state after one tick, per subsystem.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashRecord {
    /// Worker tick id; informational, replays may start counting elsewhere.
    pub tick: u64,
    pub voxels: String,
    pub granular: String,
    pub grains: String,
    pub body: String,
    pub machines: String,
    pub tools: String,
    pub meteors: String,
    pub total: String,
}

impl HashRecord {
    pub fn new(h: &StateHashes) -> Self {
        let hex = |v: u64| format!("{v:016x}");
        Self {
            tick: h.tick.0, voxels: hex(h.voxels), granular: hex(h.granular), grains: hex(h.grains),
            body: hex(h.body), machines: hex(h.machines), tools: hex(h.tools), meteors: hex(h.meteors),
            total: hex(h.total),
        }
    }

    /// Subsystems whose hash differs. The total is left out: it includes the worker tick id,
    /// which a replay that starts from a snapshot counts from zero.
    pub fn diverged(&self, other: &Self) -> Vec<&'static str> {
        [
            ("voxels", self.voxels == other.voxels), ("granular", self.granular == other.granular),
            ("grains", self.grains == other.grains), ("body", self.body == other.body),
            ("machines", self.machines == other.machines), ("tools", self.tools == other.tools),
            ("meteors", self.meteors == other.meteors),
        ].into_iter().filter(|(_, same)| !same).map(|(name, _)| name).collect()
    }
}

/// The player's command for one simulation tick: everything `TickRequest` carries.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TickCommand {
    pub controls: ControlsRecord,
    pub input: ToolInput,
    pub target: Option<RayHit>,
    pub eye: Vec3,
    pub look: Vec3,
    pub focus: Vec3,
    pub player_capsule: OrientedCapsule,
    pub player_noclip: bool,
    pub player_mass_kg: f32,
    pub foot_pressure: FootPressure,
    pub paused: bool,
    pub capsule_landed: bool,
    pub day_night_cycle: bool,
    pub ship_fraction: Option<f64>,
    pub send_rocket: bool,
    pub grant_progression: bool,
    pub reward_toggles: Vec<usize>,
    pub reward_pickups: Vec<u64>,
    pub inventory_actions: Vec<InventoryAction>,
    /// Granular work limit in 8³ storage units; `None` is unlimited.
    pub budget_bricks: Option<usize>,
}

impl TickCommand {
    pub fn from_request(r: &TickRequest) -> Self {
        Self {
            controls: r.controls.controls_record(), input: ToolInput { player_capsule: None, ..r.input }, target: r.target, eye: r.eye, look: r.look,
            focus: r.focus, player_capsule: r.player_capsule, player_noclip: r.player_noclip,
            player_mass_kg: r.player_mass_kg, foot_pressure: r.foot_pressure,
            paused: r.paused, capsule_landed: r.capsule_landed, day_night_cycle: r.day_night_cycle,
            ship_fraction: r.ship_fraction, send_rocket: r.send_rocket, grant_progression: r.grant_progression,
            reward_toggles: r.reward_toggles.clone(), reward_pickups: r.reward_pickups.clone(),
            inventory_actions: r.inventory_actions.clone(), budget_bricks: r.budget.map(|b| b.max_bricks),
        }
    }

    /// Reject unbounded or non-finite collision/pressure inputs before world simulation.
    #[cfg(any(test, all(target_os = "windows", target_arch = "x86_64", target_env = "msvc")))]
    pub fn network_geometry_valid(&self) -> bool {
        let c = self.player_capsule;
        let pressure = self.foot_pressure;
        c.center.is_finite() && c.axis.is_finite() && (c.axis.length_squared() - 1.0).abs() <= 0.02
            && c.radius.is_finite() && c.radius > 0.0 && c.radius <= 10.0
            && c.half_segment.is_finite() && (0.0..=20.0).contains(&c.half_segment)
            && self.focus.is_finite() && c.center.distance(self.focus) <= 35.0
            && (1.0..=1000.0).contains(&self.player_mass_kg)
            && pressure.feet & !3 == 0 && pressure.mass_kg.is_finite()
            && (0.0..=1000.0).contains(&pressure.mass_kg)
            && (pressure.feet == 0 || pressure.mass_kg >= 1.0)
            && pressure.load_factor.is_finite() && (0.0..=100.0).contains(&pressure.load_factor)
            && pressure.impact_speed_m_s.is_finite() && (0.0..=1000.0).contains(&pressure.impact_speed_m_s)
    }

    pub fn to_request(&self) -> TickRequest {
        TickRequest {
            controls: Toolbelt::from_controls_record(&self.controls),
            input: ToolInput { player_capsule: (!self.player_noclip).then_some(self.player_capsule), ..self.input }, target: self.target,
            eye: self.eye, look: self.look, focus: self.focus, player_capsule: self.player_capsule,
            player_noclip: self.player_noclip, player_mass_kg: self.player_mass_kg,
            foot_pressure: self.foot_pressure, paused: self.paused, capsule_landed: self.capsule_landed,
            day_night_cycle: self.day_night_cycle, ship_fraction: self.ship_fraction, send_rocket: self.send_rocket,
            grant_progression: self.grant_progression, reward_toggles: self.reward_toggles.clone(),
            reward_pickups: self.reward_pickups.clone(), inventory_actions: self.inventory_actions.clone(),
            network_observations: None, budget: self.budget_bricks.map(|max_bricks| SimBudget { max_bricks }),
        }
    }
}

/// One rendered frame. Timing keys end in `_ms`, everything else is a counter; see
/// `docs/recordings.md` for the key list.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameRecord {
    pub i: u64,
    /// Seconds since the recording started.
    pub t_s: f64,
    /// Ticks submitted so far (the `n` of the last `tick` line before this frame).
    pub tick: u64,
    pub frame_ms: f32,
    /// Camera in world voxels.
    pub pos: Vec3,
    pub fwd: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    /// Player feet in world voxels.
    pub feet: Vec3,
    /// Camera height above the generated surface, metres.
    pub alt_m: f32,
    pub noclip: bool,
    pub grounded: bool,
    pub tool: Tool,
    pub lmb: bool,
    pub rmb: bool,
    pub m: BTreeMap<String, f32>,
}

/// A discrete world event of a "world" recording.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventRecord {
    /// Tick count (as `tick.n`) when the worker result was applied.
    pub n: u64,
    pub kind: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub v: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Line {
    Header(Box<Header>),
    Tick { n: u64, cmd: Box<TickCommand> },
    Hash { n: u64, hashes: HashRecord },
    Frame(Box<FrameRecord>),
    Event(EventRecord),
    End { ticks: u64, frames: u64, duration_s: f64 },
}

/// A parsed recording file.
pub struct Recording {
    pub header: Header,
    pub commands: Vec<TickCommand>,
    /// `(n, hashes)` in file order; `n = 0` is the state before the first command.
    pub hashes: Vec<(u64, HashRecord)>,
    pub frames: Vec<FrameRecord>,
    pub events: Vec<EventRecord>,
    /// `false` when the file has no `end` line (the game crashed or the disk filled up).
    pub complete: bool,
    pub duration_s: f64,
}

impl Recording {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        use anyhow::{bail, Context};
        let mut header = None;
        let (mut commands, mut hashes, mut frames, mut events) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut complete, mut duration_s) = (false, 0.0);
        for (index, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let parsed: Line = serde_json::from_str(line).with_context(|| format!("line {}", index + 1))?;
            match parsed {
                Line::Header(h) => {
                    if h.format != FORMAT_VERSION {
                        bail!("recording format {} is not supported (this build reads {FORMAT_VERSION}); use its original game build", h.format);
                    }
                    header = Some(*h);
                }
                Line::Tick { n, cmd } => {
                    if n as usize != commands.len() + 1 {
                        bail!("line {}: tick {n} out of order (expected {})", index + 1, commands.len() + 1);
                    }
                    commands.push(*cmd);
                }
                Line::Hash { n, hashes: h } => hashes.push((n, h)),
                Line::Frame(f) => frames.push(*f),
                Line::Event(e) => events.push(e),
                Line::End { duration_s: d, .. } => { complete = true; duration_s = d; }
            }
        }
        let header = header.context("no header line")?;
        if header.format != FORMAT_VERSION {
            bail!("recording format {} is not supported (this build reads {FORMAT_VERSION})", header.format);
        }
        if !complete {
            duration_s = frames.last().map_or(0.0, |f| f.t_s);
        }
        Ok(Self { header, commands, hashes, frames, events, complete, duration_s })
    }

    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        use anyhow::Context;
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).with_context(|| path.display().to_string())
    }
}
