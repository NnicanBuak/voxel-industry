//! Whole-game save files: edited regions, the moon's body, machines, campaign, player and
//! backpack. Untouched terrain is not stored: the generator rebuilds it from the seed.
//!
//! A playthrough lives in saves/<Save ID>/world.sav under the user data directory.
//! The file contains the full generation configuration, material SVDAG and separated
//! machines/world/player state. Legacy v4/v5 codecs are retained only for import.
//! In-flight grains, coherent portions and meteors retain their positions and velocities.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::config::WorldConfig;
use vi_core::MaterialId;
use vi_machines::rail::RailSave;
use vi_machines::progression::ProductionProgress;
use vi_machines::{CampaignProgress, MachineKind, MachineSystem, MachinesSave, Reward, RewardParcel};
use vi_moon::BodyState;
use vi_world::VoxelWorld;

use crate::game::Game;
use crate::tools::{Tool, ToolInput, Toolbelt};

/// Worlds without a monorail keep the version-6 payload.
pub const FORMAT_VERSION: u32 = crate::save_container::VERSION;
const RAIL_FORMAT_VERSION: u32 = crate::save_container::RAIL_VERSION;
const LEGACY_FORMAT_VERSION: u32 = 5;
#[path = "save_file.rs"]
mod file;
pub use file::{delete_save, list_saves, load_game, SaveEntry, SaveHeader, SaveId};
#[cfg(any(test, vi_eos))]
pub use file::prepare_lobby_game;
pub(crate) use file::load_game_with_rules;
#[cfg(vi_eos)]
pub(crate) use file::rewrite_lobby_settings;
pub(crate) fn file_time() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
/// Time between automatic saves.
pub const AUTOSAVE_INTERVAL: Duration = Duration::from_secs(300);
/// More frequent host checkpoints limit progress lost to a process crash.
pub const NETWORK_AUTOSAVE_INTERVAL: Duration = Duration::from_secs(30);
/// Saves directory in per-user AppData.
pub const SAVES_DIR: &str = "saves";
/// Below this fraction of the intact moon's surface gravity the player is adrift: the save puts
/// them back at the rocket instead.
pub const RETURN_GRAVITY_FRACTION: f32 = 0.01;
pub const STATE_FILE: &str = "world.sav";
const LEGACY_STATE_FILE: &str = "state.bin";
const META_FILE: &str = "meta.ron";

/// v4/v5 metadata ABI, also embedded as the common fields of the new header.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaveMeta {
    pub version: u32,
    pub seed: u32,
    pub radius_voxels: u32,
    /// Voxel edge, metres; a save is useless at another resolution.
    pub voxel_m: f32,
    /// Simulation ticks run in the session that wrote it.
    pub ticks: u64,
    /// Game clock, seconds.
    pub time_s: f32,
}

impl SaveMeta {
    pub(crate) fn matches(&self, config: &WorldConfig) -> bool {
        self.seed == config.seed
            && self.radius_voxels == config.radius_voxels
            && self.voxel_m == vi_core::units::WORLD_VOXEL_SIZE_M
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlayerSave {
    /// World voxel coordinates.
    pub feet: Vec3,
    /// Voxels per second.
    pub velocity: Vec3,
    pub heading: Vec3,
    /// Radians, positive looks up.
    pub pitch: f32,
    pub noclip: bool,
    /// Jetpack overload gauge, 0..1.
    pub jet_heat: f32,
    pub jet_locked: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum ToolSave {
    Empty,
    HandDrill,
    Vacuum,
    /// Saved as `Hammer` before the pickaxe replaced the hammer; same position for bincode.
    #[serde(alias = "Hammer")]
    Pickaxe,
    Shovel,
    Dynamite,
    Build(MachineKind),
    LightCube,
    DrillVacuum,
}

impl From<Tool> for ToolSave {
    fn from(tool: Tool) -> Self {
        match tool {
            Tool::Empty => Self::Empty,
            Tool::HandDrill => Self::HandDrill,
            Tool::DrillVacuum => Self::DrillVacuum,
            Tool::Vacuum => Self::Vacuum,
            Tool::Pickaxe => Self::Pickaxe,
            Tool::Shovel => Self::Shovel,
            Tool::Dynamite => Self::Dynamite,
            Tool::LightCube => Self::LightCube,
            Tool::Build(kind) => Self::Build(kind),
            Tool::Rail(_) => Self::Empty,
        }
    }
}

impl From<ToolSave> for Tool {
    fn from(tool: ToolSave) -> Self {
        match tool {
            ToolSave::Empty => Self::Empty,
            ToolSave::HandDrill => Self::HandDrill,
            ToolSave::DrillVacuum => Self::DrillVacuum,
            ToolSave::Vacuum => Self::Vacuum,
            ToolSave::Pickaxe => Self::Pickaxe,
            ToolSave::Shovel => Self::Shovel,
            ToolSave::Dynamite => Self::Dynamite,
            ToolSave::LightCube => Self::LightCube,
            ToolSave::Build(kind) => Self::Build(kind),
        }
    }
}

/// Inventory and the player's tool choices.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolsSave {
    tool: ToolSave,
    build_menu: bool,
    /// Resource poured by the vacuum and shovel.
    selected: Option<MaterialId>,
    adjust: Quat,
    // Sectioned JSON extension only, keeping the legacy binary layout intact.
    #[serde(skip)]
    build_heading: Option<Quat>,
    backpack: Vec<(MaterialId, u32)>,
    shovel_load: Vec<(MaterialId, u32)>,
    #[serde(skip)]
    drone: crate::drone::Drone,
    #[serde(skip)]
    light_cubes: Vec<crate::tools::LightCube>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum RewardSave {
    Shovel,
    #[serde(alias = "Hammer")]
    Pickaxe,
    Vacuum,
    Drill,
    Backpack,
    Dynamite,
    Jetpack,
    Building(MachineKind),
    LightCube,
    DrillVacuum,
}

impl From<Reward> for RewardSave {
    fn from(reward: Reward) -> Self {
        match reward {
            Reward::Shovel => Self::Shovel,
            Reward::Pickaxe => Self::Pickaxe,
            Reward::Vacuum => Self::Vacuum,
            Reward::Drill => Self::Drill,
            Reward::DrillVacuum => Self::DrillVacuum,
            Reward::Backpack => Self::Backpack,
            Reward::Dynamite => Self::Dynamite,
            Reward::Jetpack => Self::Jetpack,
            Reward::Building(kind) => Self::Building(kind),
            Reward::LightCube => Self::LightCube,
        }
    }
}

impl From<RewardSave> for Reward {
    fn from(reward: RewardSave) -> Self {
        match reward {
            RewardSave::Shovel => Self::Shovel,
            RewardSave::Pickaxe => Self::Pickaxe,
            RewardSave::Vacuum => Self::Vacuum,
            RewardSave::Drill => Self::Drill,
            RewardSave::DrillVacuum => Self::DrillVacuum,
            RewardSave::Backpack => Self::Backpack,
            RewardSave::Dynamite => Self::Dynamite,
            RewardSave::Jetpack => Self::Jetpack,
            RewardSave::Building(kind) => Self::Building(kind),
            RewardSave::LightCube => Self::LightCube,
        }
    }
}

/// Mirror of [`CampaignProgress`], which lives in the progression module without serde.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CampaignSave {
    shovel: u8,
    #[serde(alias = "hammer")]
    pickaxe: u8,
    vacuum: u8,
    drill: u8,
    backpack: u8,
    dynamite: u8,
    jetpack: u8,
    buildings: Vec<MachineKind>,
    offers: Vec<RewardSave>,
    selected_offers: Vec<usize>,
    quota: u32,
    #[serde(skip)]
    parcels: Vec<RewardParcel>,
    #[serde(skip)]
    building_levels: std::collections::HashMap<MachineKind, u8>,
    #[serde(skip)]
    research: vi_machines::research::ResearchProgress,
    #[serde(skip)]
    credit_progress: vi_machines::progression::CreditProgress,
    #[serde(skip)]
    production: ProductionProgress,
    #[serde(skip, default = "initial_light_level")]
    light_cube: u8,
    // Stored in the versioned JSON player section, not the legacy binary layout.
    #[serde(skip)]
    drill_vacuum: bool,
}

fn initial_light_level() -> u8 { 1 }

/// Feeds campaign progress into a state hash, including the parts the save format skips.
pub(crate) fn hash_campaign(c: &CampaignProgress, h: &mut vi_core::determinism::StateHasher, hash_combo: bool) {
    h.write_bytes(&bincode::serialize(&CampaignSave::from(c)).unwrap_or_default());
    let mut levels: Vec<(usize, u8)> = c.building_levels.iter()
        .map(|(kind, &level)| (MachineKind::ALL.iter().position(|k| k == kind).unwrap_or(usize::MAX), level))
        .collect();
    levels.sort_unstable();
    h.write_u64(levels.len() as u64);
    for (kind, level) in levels { h.write_u64(kind as u64); h.write_u8(level); }
    h.write_u8(c.research.drone);
    h.write_u8(c.research.suction);
    h.write_u8(c.research.storage);
    h.write_u8(c.research.drill);
    h.write_bytes(&bincode::serialize(&c.research.analyzed).unwrap_or_default());
    h.write_bytes(&bincode::serialize(&c.research.spent).unwrap_or_default());
    h.write_bytes(&bincode::serialize(&c.credit_progress).unwrap_or_default());
    h.write_u8(c.light_cube);
    h.write_u64(c.parcels.len() as u64);
    if hash_combo { h.write_bool(c.drill_vacuum); }
}

impl From<&CampaignProgress> for CampaignSave {
    fn from(c: &CampaignProgress) -> Self {
        let mut buildings: Vec<MachineKind> = c.buildings.iter().copied().collect();
        buildings.sort_by_key(|kind| MachineKind::ALL.iter().position(|k| k == kind));
        Self {
            shovel: c.shovel,
            pickaxe: c.pickaxe,
            vacuum: c.vacuum,
            drill: c.drill,
            backpack: c.backpack,
            dynamite: c.dynamite,
            jetpack: c.jetpack,
            buildings,
            offers: c.offers.iter().map(|&r| r.into()).collect(),
            selected_offers: c.selected_offers.clone(),
            quota: c.quota,
            parcels: c.parcels.clone(),
            building_levels: c.building_levels.clone(),
            research: c.research.clone(),
            credit_progress: c.credit_progress.clone(),
            production: c.production.clone(),
            light_cube: c.light_cube,
            drill_vacuum: c.drill_vacuum,
        }
    }
}

impl From<CampaignSave> for CampaignProgress {
    fn from(c: CampaignSave) -> Self {
        Self {
            shovel: c.shovel,
            pickaxe: c.pickaxe,
            vacuum: c.vacuum,
            drill: c.drill,
            backpack: c.backpack,
            dynamite: c.dynamite,
            jetpack: c.jetpack,
            buildings: c.buildings.into_iter().collect(),
            offers: c.offers.into_iter().map(Reward::from).collect(),
            selected_offers: c.selected_offers,
            quota: c.quota,
            parcels: c.parcels.clone(),
            building_levels: c.building_levels.clone(),
            research: c.research,
            credit_progress: c.credit_progress,
            production: c.production,
            light_cube: c.light_cube,
            drill_vacuum: c.drill_vacuum && c.drill >= 4 && c.vacuum >= 4,
            ..CampaignProgress::default()
        }
    }
}

/// Everything a save restores.
#[derive(Clone, Serialize, Deserialize)]
pub struct SaveState {
    /// Edited 32³ regions: (region index, cells in x-fastest order).
    edits: Vec<(u32, Vec<MaterialId>)>,
    #[serde(skip)]
    svdag: Option<std::sync::Arc<vi_world::svdag::Svdag>>,
    #[serde(skip)]
    meteors: Option<crate::meteors::MeteorSystem>,
    /// Active grains: (centre, voxels/s, material), preserved without forcing a collision.
    grains: Vec<(Vec3, Vec3, MaterialId)>,
    body: BodyState,
    machines: MachinesSave,
    // The v4/v5 binary layout is fixed. The rail state lives in the v7 MACH section.
    #[serde(skip)]
    rails: RailSave,
    campaign: CampaignSave,
    pub player: PlayerSave,
    tools: ToolsSave,
    time_s: f32,
    #[serde(skip)]
    tutorial: crate::tutorial::Tutorial,
    /// Optional extension, appended after the existing version-4 payload.
    #[serde(skip)]
    sand_balls: Vec<(Vec3, Vec3, MaterialId, u32)>,
}

/// The part of a save taken where the world is simulated (the worker thread, or the game
/// itself without one).
pub struct WorldCapture {
    rules: vi_core::config::WorldRules,
    meteors: crate::meteors::MeteorSystem,
    sand_balls: Vec<(Vec3, Vec3, MaterialId, u32)>,
    edits: Vec<(u32, Vec<MaterialId>)>,
    grains: Vec<(Vec3, Vec3, MaterialId)>,
    body: BodyState,
    machines: MachinesSave,
    rails: RailSave,
    campaign: CampaignSave,
    backpack: BTreeMap<MaterialId, u32>,
    shovel_load: BTreeMap<MaterialId, u32>,
    drone: crate::drone::Drone,
    light_cubes: Vec<crate::tools::LightCube>,
}

#[cfg(test)]
impl WorldCapture {
    pub(crate) fn saved_backpack_count(&self, material: MaterialId) -> u32 {
        self.backpack.get(&material).copied().unwrap_or(0)
    }
}

/// Captures state between simulation ticks. Tool transit is released first; active physical
/// grains and coherent portions retain their positions and velocities.
pub(crate) fn capture_world(
    world: &mut VoxelWorld,
    machines: &mut MachineSystem,
    tools: &mut Toolbelt,
    eye: Vec3,
    look: Vec3,
    meteors: &crate::meteors::MeteorSystem,
) -> WorldCapture {
    // A suction tool advances once as before, but all reserved cargo must then
    // be delivered before the transient intake queue is omitted from the save.
    if matches!(tools.tool, Tool::Vacuum | Tool::Shovel | Tool::DrillVacuum) {
        tools.apply_tick(world, machines, None, eye, look, ToolInput::default(), 1.0 / crate::game::SIM_HZ, false);
    }
    tools.finish_intake_for_save();
    WorldCapture {
        rules: world.rules(),
        meteors: meteors.clone(),
        sand_balls: world.export_sand_balls(),
        edits: world.export_edits(),
        grains: world.export_individual_grains(),
        body: world.body().save_state(),
        machines: machines.save_state(),
        rails: machines.rails_save(),
        campaign: machines.campaign().into(),
        backpack: tools.backpack.clone(),
        shovel_load: tools.shovel_load.clone(),
        drone: tools.drone.clone(),
        light_cubes: tools.light_cubes.clone(),
    }
}

/// The host is the only persistence authority. Saving must never alter the
/// deterministic simulation (e.g. advancing a throwing tool's cooldown or
/// depositing suction transit). Normalize transient tool matter in a copy.
pub(crate) fn capture_host_world(
    world: &VoxelWorld,
    machines: &MachineSystem,
    tools: &Toolbelt,
    eye: Vec3,
    look: Vec3,
    meteors: &crate::meteors::MeteorSystem,
) -> WorldCapture {
    let mut world = world.simulation_snapshot();
    let mut machines = machines.clone();
    let mut tools = tools.clone();
    capture_world(&mut world, &mut machines, &mut tools, eye, look, meteors)
}

/// A save whose world part may still be on its way from the simulation thread.
pub struct PendingSave {
    dir: PathBuf,
    meta: SaveHeader,
    capture: CaptureSource,
    player: PlayerSave,
    tools: ToolsSave,
    time_s: f32,
    tutorial: crate::tutorial::Tutorial,
}

enum CaptureSource {
    Ready(Box<WorldCapture>),
    Waiting(Receiver<WorldCapture>),
}

impl PendingSave {
    pub(crate) fn new(
        dir: PathBuf,
        meta: SaveHeader,
        capture: Result<WorldCapture, Receiver<WorldCapture>>,
        player: PlayerSave,
        tools: &Toolbelt,
        time_s: f32,
        tutorial: crate::tutorial::Tutorial,
    ) -> Self {
        let capture = match capture {
            Ok(capture) => CaptureSource::Ready(Box::new(capture)),
            Err(receiver) => CaptureSource::Waiting(receiver),
        };
        let tools = ToolsSave {
            tool: tools.tool.into(),
            build_menu: tools.build_menu,
            selected: tools.selected_material(),
            adjust: tools.adjust,
            build_heading: tools.pose.heading,
            backpack: Vec::new(),
            shovel_load: Vec::new(),
            drone: Default::default(),
            light_cubes: Vec::new(),
        };
        Self { dir, meta, capture, player, tools, time_s, tutorial }
    }

    fn assemble(dir: PathBuf, mut meta: SaveHeader, player: PlayerSave, mut tools: ToolsSave, time_s: f32, tutorial: crate::tutorial::Tutorial, capture: WorldCapture) -> (PathBuf, SaveHeader, SaveState) {
        tools.backpack = capture.backpack.into_iter().collect();
        tools.shovel_load = capture.shovel_load.into_iter().collect();
        tools.drone = capture.drone;
        tools.light_cubes = capture.light_cubes;
        if let Some(config) = meta.config.as_mut() { config.rules = capture.rules; }
        if !capture.rails.is_empty() {
            meta.version = RAIL_FORMAT_VERSION;
        }
        let state = SaveState {
            sand_balls: capture.sand_balls,
            edits: capture.edits,
            svdag: None,
            meteors: Some(capture.meteors),
            grains: capture.grains,
            body: capture.body,
            machines: capture.machines,
            rails: capture.rails,
            campaign: capture.campaign,
            player,
            tools,
            time_s,
            tutorial,
        };
        (dir, meta, state)
    }

    /// The finished save once the simulation thread has answered; `self` back otherwise.
    pub fn try_finish(self) -> Result<std::result::Result<(PathBuf, SaveHeader, SaveState), Self>> {
        let capture = match self.capture {
            CaptureSource::Ready(capture) => *capture,
            CaptureSource::Waiting(receiver) => match receiver.try_recv() {
                Ok(capture) => capture,
                Err(TryRecvError::Empty) => return Ok(Err(Self { capture: CaptureSource::Waiting(receiver), ..self })),
                Err(TryRecvError::Disconnected) => bail!("simulation stopped before the save was captured"),
            },
        };
        Ok(Ok(Self::assemble(self.dir, self.meta, self.player, self.tools, self.time_s, self.tutorial, capture)))
    }
}

/// Build the same starting world as single-player and serialize it without writing a save.
#[cfg(any(test, vi_eos))]
pub(crate) fn create_lobby_world(
    config: WorldConfig,
    materials: std::sync::Arc<vi_core::MaterialRegistry>,
    tutorial_enabled: bool,
) -> Result<(Game, Vec<u8>)> {
    let mut game = Game::new(config, materials)?;
    game.save_name = "Новая Луна".into();
    game.install_multiplayer_starting_capsule(tutorial_enabled);
    let pending = game.begin_save(Path::new(""))?;
    let (_, header, state) = pending.try_finish()?
        .map_err(|_| anyhow!("New lobby world capture must be synchronous"))?;
    let bytes = file::encode(&header, &state)?;
    Ok((game, bytes))
}

pub fn write(dir: &Path, header: &SaveHeader, state: &SaveState) -> Result<()> {
    file::write(dir, header, state)
}

/// Reads one `world.sav` file (recording snapshots).
#[cfg(any(debug_assertions, test))]
pub(crate) fn read_state(path: &Path) -> Result<(SaveHeader, SaveState)> {
    file::read(path)
}
#[cfg(test)]
pub(crate) fn encode(header: &SaveHeader, state: &SaveState) -> Result<Vec<u8>> {
    file::encode(header, state)
}
#[cfg(test)]
pub(crate) fn decode(bytes: &[u8]) -> Result<(SaveHeader, SaveState)> {
    file::decode(bytes)
}

/// Legacy seed directory, used only when importing old files.
#[cfg(test)]
fn dir_for(root: &Path, config: &WorldConfig) -> PathBuf {
    root.join(config.seed.to_string())
}
#[cfg(test)]
fn load(dir: &Path, config: &WorldConfig) -> Option<(SaveHeader, SaveState)> {
    file::read(&dir.join(STATE_FILE))
        .ok()
        .filter(|(h, _)| h.matches(config))
}
#[cfg(test)]
fn encode_legacy(meta: &SaveMeta, state: &SaveState) -> Result<Vec<u8>> {
    anyhow::ensure!(
        state.svdag.is_none() || state.edits.is_empty(),
        "ambiguous saved geometry"
    );
    // Same Game State layout as v4, borrowing every field to avoid cloning dense edited regions.
    #[derive(Serialize)]
    struct GameState<'a> {
        edits: &'a [(u32, Vec<MaterialId>)],
        grains: &'a [(Vec3, Vec3, MaterialId)],
        body: &'a BodyState,
        machines: &'a MachinesSave,
        campaign: &'a CampaignSave,
        player: &'a PlayerSave,
        tools: &'a ToolsSave,
        time_s: f32,
    }
    let mut meta = meta.clone();
    meta.version = LEGACY_FORMAT_VERSION;
    let game = GameState {
        edits: &[],
        grains: &state.grains,
        body: &state.body,
        machines: &state.machines,
        campaign: &state.campaign,
        player: &state.player,
        tools: &state.tools,
        time_s: state.time_s,
    };
    let mut bytes = bincode::serialize(&(LEGACY_FORMAT_VERSION, &meta, game)).context("encoding the save")?;
    let generated;
    let dag = if let Some(dag) = &state.svdag {
        dag.as_ref()
    } else {
        generated = vi_world::svdag::Svdag::encode(&state.edits)?;
        &generated
    };
    bytes.extend(bincode::serialize(dag).context("encoding SVDAG")?);
    bytes.extend(bincode::serialize(&state.campaign.parcels).context("encoding delivered rewards")?);
    bytes.extend(bincode::serialize(&state.campaign.building_levels)?);
    bytes.extend(bincode::serialize(&state.sand_balls)?);
    use sha2::Digest;
    let checksum = sha2::Sha256::digest(&bytes);
    bytes.extend_from_slice(&checksum);
    Ok(bytes)
}

fn decode_legacy(bytes: &[u8]) -> Result<(SaveMeta, SaveState)> {
    let version: u32 = bincode::deserialize(&bytes).context("reading the version")?;
    if version != 4 && version != LEGACY_FORMAT_VERSION {
        bail!("format version {version}, expected 4 or {LEGACY_FORMAT_VERSION}");
    }
    let bytes = if version == LEGACY_FORMAT_VERSION {
        use sha2::Digest;
        anyhow::ensure!(bytes.len() >= 36, "truncated v5 save");
        let (payload, checksum) = bytes.split_at(bytes.len() - 32);
        anyhow::ensure!(
            &sha2::Sha256::digest(payload)[..] == checksum,
            "save checksum mismatch"
        );
        payload
    } else {
        bytes
    };
    let mut cursor = std::io::Cursor::new(&bytes);
    let (_, mut meta, mut state): (u32, SaveMeta, SaveState) = bincode::deserialize_from(&mut cursor).context("decoding")?;
    anyhow::ensure!(meta.version == version, "inconsistent save header");
    if version == LEGACY_FORMAT_VERSION {
        anyhow::ensure!(state.edits.is_empty(), "v5 geometry must use SVDAG");
        let dag: vi_world::svdag::Svdag =
            bincode::deserialize_from(&mut cursor).context("decoding SVDAG")?;
        dag.validate(i32::MAX as usize)?;
        state.svdag = Some(std::sync::Arc::new(dag));
    }
    state.campaign.parcels = bincode::deserialize_from(&mut cursor).context("decoding delivered rewards")?;
    if version == LEGACY_FORMAT_VERSION || (cursor.position() as usize) < bytes.len() {
        state.campaign.building_levels = bincode::deserialize_from(&mut cursor).context("decoding building levels")?;
    }
    if version == LEGACY_FORMAT_VERSION || (cursor.position() as usize) < bytes.len() {
        state.sand_balls = bincode::deserialize_from(&mut cursor).context("decoding coherent sand portions")?;
    }
    anyhow::ensure!(
        cursor.position() as usize == bytes.len(),
        "trailing save data"
    );
    meta.version = LEGACY_FORMAT_VERSION;
    Ok((meta, state))
}

/// New game for `config`: restored from its save under `root` when one fits, otherwise a fresh
/// moon with the launch site.
pub fn new_or_loaded(config: WorldConfig, materials: std::sync::Arc<vi_core::MaterialRegistry>, root: Option<&Path>) -> Result<Game> {
    if let Some(root) = root {
        // Compatibility entry point for old callers: resume only an unambiguous matching save.
        let matches: Vec<_> = list_saves(root)?
            .into_iter()
            .filter(|entry| entry.config.as_ref() == Some(&config) && entry.error.is_none() && entry.version_block().is_none())
            .collect();
        if matches.len() == 1 {
            return load_game(&matches[0], materials);
        }
    }
    let mut game = Game::new(config, materials)?;
    game.install_starting_capsule();
    Ok(game)
}

#[cfg(any(test, vi_eos))]
fn fork_multiplayer_identity(name: &str) -> Result<(SaveId, String)> {
    const SUFFIX: &str = " (сетевая игра)";
    let name = name.strip_suffix(SUFFIX).unwrap_or(name);
    let prefix: String = name.chars().take(128 - SUFFIX.chars().count()).collect();
    Ok((SaveId::new()?, format!("{prefix}{SUFFIX}")))
}

impl Game {
    /// Starts a save of the current state into `root`; the world part comes from the
    /// simulation thread, see [`PendingSave::try_finish`].
    pub fn begin_save(&mut self, root: &Path) -> Result<PendingSave> {
        anyhow::ensure!(self.can_save_world(), "Only the multiplayer host can save this world");
        anyhow::ensure!(self.save_boundary(), "Network round is not fully applied yet");
        let meta = SaveHeader::for_game(self);
        let capture = self.capture_world()?;
        let player = self.player_save();
        Ok(PendingSave::new(
            root.join(self.save_id.as_str()), meta, capture, player, &self.tools, self.time, self.tutorial.clone()))
    }

    /// Each hosted playthrough owns a new local save; selecting a world in the
    /// lobby must not overwrite the source single-player save or a guest's file.
    #[cfg(vi_eos)]
    pub(crate) fn fork_multiplayer_save(&mut self) -> Result<()> {
        (self.save_id, self.save_name) = fork_multiplayer_identity(&self.save_name)?;
        self.save_created_unix = file_time();
        self.legacy_save_source = None;
        Ok(())
    }

    /// Where the player is saved: here, or at the rocket while adrift in near-zero gravity.
    pub fn player_save(&self) -> PlayerSave {
        let mut save = PlayerSave {
            feet: self.player.feet,
            velocity: self.player.velocity,
            heading: self.player.heading,
            pitch: self.player.pitch,
            noclip: self.player.noclip,
            jet_heat: self.player.jet_heat(),
            jet_locked: self.player.jet_locked(),
        };
        if self.player_is_outside_moon() && self.moon_report().gravity_fraction < RETURN_GRAVITY_FRACTION {
            if let Some((feet, heading, pitch)) = self.rocket_stand() {
                log::info!("save: the player is adrift, saved at the launch pad instead");
                save = PlayerSave { feet, velocity: Vec3::ZERO, heading, pitch, ..save };
            }
        }
        save
    }

    /// Restores a loaded save into a freshly generated game, before its simulation starts.
    pub fn apply_save(&mut self, state: SaveState) -> Result<()> {
        if let Some(dag) = state.svdag {
            self.world.import_svdag(dag)?;
        } else {
        self.world.import_edits(state.edits);
        }
        if let Some(meteors) = state.meteors {
            self.meteors = meteors;
        }
        self.world.import_grains(&state.grains);
        self.world.import_sand_balls(&state.sand_balls);
        self.world.body_mut().restore_state(&state.body);
        self.machines.restore_state(&mut self.world, state.machines);
        self.refresh_shared_research_table();
        self.machines.restore_rails(state.rails)
            .map_err(|error| anyhow!("Не удалось восстановить монорельс: {error:?}"))?;
        self.machines.set_campaign(state.campaign.into());
        let progression = self.machines.progression().clone();
        self.tools.sync_campaign(
            self.machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
            progression.shovel_capacity_voxels, progression.dynamite_energy,
        );
        let tools = state.tools;
        self.tools.backpack = tools.backpack.into_iter().filter(|&(_, n)| n > 0).collect();
        self.tools.shovel_load = tools.shovel_load.into_iter().filter(|&(_, n)| n > 0).collect();
        self.tools.drone = tools.drone;
        self.tools.light_cubes = tools.light_cubes;
        self.tools.adjust = tools.adjust;
        self.tools.build_menu = tools.build_menu;
        let saved_tool = tools.tool.into();
        self.tools.select(saved_tool);
        if let Some(selected) = tools.selected {
            for _ in 0..self.tools.backpack.len() {
                if self.tools.selected_material() == Some(selected) {
                    break;
                }
                self.tools.cycle_resource(1);
            }
        }
        let p = state.player;
        let config = self.player.config;
        self.player = vi_physics::Player::new(p.feet, p.heading, config);
        self.player.velocity = p.velocity;
        self.player.pitch = p.pitch;
        self.tools.pose.heading = tools.build_heading.filter(|q| crate::build_pose::valid_heading(*q));
        if self.tools.pose.heading.is_none() { self.latch_build_heading(); }
        // Fly mode is a debug-only toggle; a release build could never leave it again.
        self.player.noclip = p.noclip && crate::app::debug_hotkeys();
        self.player.restore_jet(p.jet_heat, p.jet_locked);
        self.time = state.time_s;
        self.tutorial = state.tutorial;
        // A complete lesson does not imply a multiplayer arrival completed. The machine
        // phase is persisted independently. A legacy solo intro that progressed to a lesson
        // step still needs the old migration, while a complete solo lesson settles next tick.
        if self.multiplayer_tutorial_enabled.is_none() && self.tutorial.step != crate::tutorial::Step::Complete && self.tutorial.capsule_has_landed() { self.machines.finish_capsule_descent(); }
        self.highlight_voxels(None);
        // An older save may still have the player adrift.
        if self.player_is_outside_moon() && self.moon_report().gravity_fraction < RETURN_GRAVITY_FRACTION {
            self.stand_at_rocket();
        }
        Ok(())
    }
}

/// Periodic saves in the background plus a final blocking one.
pub struct AutoSaver {
    root: PathBuf,
    next: Instant,
    pending: Option<PendingSave>,
    writer: Option<JoinHandle<Result<()>>>,
}

impl AutoSaver {
    pub fn new(root: PathBuf) -> Self {
        Self { root, next: Instant::now() + AUTOSAVE_INTERVAL, pending: None, writer: None }
    }

    /// Restarts the interval (a new moon was swapped in).
    pub fn reset(&mut self) {
        self.next = Instant::now() + AUTOSAVE_INTERVAL;
    }

    /// Persist the first committed hosted round promptly, then every 30 seconds.
    pub fn checkpoint_soon(&mut self) {
        self.next = Instant::now();
    }

    pub fn checkpoint_path(&self, game: &Game) -> PathBuf {
        self.root.join(game.save_id.as_str()).join(STATE_FILE)
    }

    /// Advances the background save; cheap enough to call every frame. Errors are logged and
    /// returned for the HUD.
    pub fn update(&mut self, game: &mut Game) -> Option<anyhow::Error> {
        if self.writer.as_ref().is_some_and(JoinHandle::is_finished) {
            if let Some(Err(error)) = self.writer.take().map(join) {
                log::warn!("autosave failed: {error:#}");
                return Some(error);
            }
        }
        if let Some(pending) = self.pending.take() {
            match pending.try_finish() {
                Ok(Ok((dir, meta, state))) => {
                    let spawned = std::thread::Builder::new()
                        .name("save-writer".into())
                        .spawn(move || write(&dir, &meta, &state));
                    match spawned {
                        Ok(handle) => self.writer = Some(handle),
                        Err(error) => return Some(error.into()),
                    }
                }
                Ok(Err(pending)) => self.pending = Some(pending),
                Err(error) => return Some(error),
            }
        } else if self.writer.is_none() && Instant::now() >= self.next
            && game.can_save_world() && game.save_boundary()
        {
            self.next = Instant::now() + if game.is_multiplayer_host() {
                NETWORK_AUTOSAVE_INTERVAL
            } else {
                AUTOSAVE_INTERVAL
            };
            match game.begin_save(&self.root) {
                Ok(pending) => self.pending = Some(pending),
                Err(error) => return Some(error),
            }
        }
        None
    }

    /// Save a fully applied host round before abandoning the session. A pending
    /// checkpoint is published first, so a failed final capture cannot destroy
    /// the last safe image. The old lockstep cannot submit more requests here.
    pub fn save_multiplayer_now(&mut self, game: &mut Game) -> Result<PathBuf> {
        anyhow::ensure!(game.is_multiplayer_host(), "Only the host can save a network world");
        if let Some(writer) = self.writer.take() {
            if let Err(error) = join(writer) { log::warn!("autosave failed: {error:#}"); }
        }
        if let Some(pending) = self.pending.take() {
            if let Err(error) = Self::publish_pending(pending) {
                log::warn!("previous checkpoint could not be published: {error:#}");
            }
        }
        game.finish_multiplayer_round_for_save()?;
        Self::publish_pending(game.begin_save(&self.root)?)?;
        Ok(self.checkpoint_path(game))
    }

    /// Saves now and waits for the file: on exit. A background save in progress finishes first.
    pub fn save_now(&mut self, game: &mut Game) -> Result<()> {
        if game.is_multiplayer_host() {
            return self.save_multiplayer_now(game).map(|_| ());
        }
        anyhow::ensure!(game.can_save_world(), "Only the host can save a network world");
        if let Some(writer) = self.writer.take() {
            if let Err(error) = join(writer) {
                log::warn!("autosave failed: {error:#}");
            }
        }
        // A capture still on its way is superseded by the fresh one below.
        self.pending = None;
        Self::publish_pending(game.begin_save(&self.root)?)
    }

    fn publish_pending(mut pending: PendingSave) -> Result<()> {
        let started = Instant::now();
        let (dir, meta, state) = loop {
            match pending.try_finish()? {
                Ok(done) => break done,
                Err(waiting) => pending = waiting,
            }
            if started.elapsed() > Duration::from_secs(30) {
                return Err(anyhow!("the simulation did not answer the save request"));
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        write(&dir, &meta, &state)
    }
}

fn join(handle: JoinHandle<Result<()>>) -> Result<()> {
    handle.join().map_err(|_| anyhow!("save writer panicked"))?
}

#[cfg(test)]
mod tests {
    use glam::{IVec3, Quat};
    use vi_core::AIR;
    use vi_machines::Placement;
    use vi_world::test_util::{load_config, load_materials};

    use super::*;

    #[test]
    fn host_playthrough_forks_the_source_save() {
        let root = scratch("network-fork");
        let config = load_config(96);
        let materials = load_materials();
        let (mut world, _) = VoxelWorld::generate(&config, materials.clone()).unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let mut tools = Toolbelt::new();
        let meteors = crate::meteors::MeteorSystem::quiet();
        let eye = world.center() + Vec3::Y * 160.0;
        let player = PlayerSave {
            feet: eye, velocity: Vec3::ZERO, heading: Vec3::X, pitch: 0.0,
            noclip: false, jet_heat: 0.0, jet_locked: false,
        };
        let old_id = SaveId::new().unwrap();
        let mut meta = SaveHeader {
            meta: SaveMeta {
                version: FORMAT_VERSION, seed: config.seed, radius_voxels: config.radius_voxels,
                voxel_m: vi_core::units::WORLD_VOXEL_SIZE_M, ticks: 0, time_s: 0.0,
            },
            save_id: old_id.clone(), name: "Original world".into(), game_version: None,
            generation_version: None, simulation_rules_version: 0, created_unix: 0,
            updated_unix: 0, playtime_ms: None, multiplayer_tutorial_enabled: None, config: Some(config), legacy_source: None,
        };
        let source = root.join(old_id.as_str());
        let capture = capture_world(&mut world, &mut machines, &mut tools, eye, Vec3::X, &meteors);
        let pending = PendingSave::new(source.clone(), meta.clone(), Ok(capture), player.clone(), &tools, 0.0, Default::default());
        let (dir, header, state) = pending.try_finish().unwrap().ok().unwrap();
        write(&dir, &header, &state).unwrap();
        let original = std::fs::read(source.join(STATE_FILE)).unwrap();

        (meta.save_id, meta.name) = fork_multiplayer_identity(&meta.name).unwrap();
        let recovery = root.join(meta.save_id.as_str());
        assert_ne!(meta.save_id, old_id);
        assert!(meta.name.ends_with(" (сетевая игра)"));
        let material = materials.require("regolith").unwrap();
        let cell = eye.floor().as_ivec3();
        world.set(cell, material);
        let capture = capture_host_world(&world, &machines, &tools, eye, Vec3::X, &meteors);
        let pending = PendingSave::new(recovery.clone(), meta.clone(), Ok(capture), player, &tools, 0.0, Default::default());
        let (dir, header, state) = pending.try_finish().unwrap().ok().unwrap();
        write(&dir, &header, &state).unwrap();
        assert_eq!(std::fs::read(source.join(STATE_FILE)).unwrap(), original);
        let (restored, state) = decode(&std::fs::read(recovery.join(STATE_FILE)).unwrap()).unwrap();
        assert_eq!(restored.save_id, meta.save_id);
        assert!(state.svdag.is_some() && !state.svdag.as_ref().unwrap().roots().is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn coherent_portions_survive_capture_and_old_saves_still_decode() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        let pos = game.world.center() + Vec3::Y * (game.world.radius() + 18.0);
        let material = game.world.materials().require("regolith").unwrap();
        assert!(game.world.launch_sand_ball(pos, material, 77, Vec3::X));
        let pending = game.begin_save(Path::new("unused")).unwrap();
        let (_, meta, state) = pending.try_finish().unwrap().ok().unwrap();
        assert_eq!(game.world.sand_ball_count(), 1, "capture broke a portion before collision");
        assert_eq!(state.sand_balls.len(), 1);
        assert!(state.grains.is_empty());
        let bytes = encode(&meta, &state).unwrap();
        let (_, restored_state) = decode(&bytes).unwrap();
        let mut restored = Game::new(game.config.clone(), game.materials.clone()).unwrap();
        restored.apply_save(restored_state).unwrap();
        assert_eq!(restored.world.sand_ball_count(), 1);
        assert_eq!(restored.world.grain_count(), 77);
        assert_eq!(restored.world.export_sand_balls(), game.world.export_sand_balls());
        // Version-4 files written before the optional coherent-portion extension.
        let mut legacy_meta = meta.meta.clone();
        legacy_meta.version = 4;
        let mut legacy = bincode::serialize(&(4u32, &legacy_meta, &state)).unwrap();
        legacy.extend(bincode::serialize(&state.campaign.parcels).unwrap());
        legacy.extend(bincode::serialize(&state.campaign.building_levels).unwrap());
        assert!(decode(&legacy).unwrap().1.sand_balls.is_empty());
    }

    fn fresh() -> Game {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_launch_site();
        game
    }

    #[test]
    fn final_drill_vacuum_unlock_and_selection_survive_save_reload() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        let mut c = game.machines.campaign().clone();
        c.drill=4; c.vacuum=4;
        c.grant(Reward::DrillVacuum);
        game.machines.set_campaign(c.clone());
        let cfg=vi_machines::ProgressionConfig::load_default().unwrap();
        game.tools.sync_campaign(c, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
        game.tools.select(Tool::DrillVacuum);
        let pending=game.begin_save(Path::new("unused")).unwrap();
        let (_,meta,state)=pending.try_finish().unwrap().ok().unwrap();
        let bytes=encode(&meta,&state).unwrap();
        let (_,state)=decode(&bytes).unwrap();
        assert!(state.campaign.drill_vacuum);
        let mut restored=Game::new(game.config.clone(),game.materials.clone()).unwrap();
        restored.apply_save(state).unwrap();
        assert!(restored.machines.campaign().drill_vacuum);
        assert_eq!(restored.tools.tool,Tool::DrillVacuum);
        // A pre-combo save with the same ordinary tool tiers has no new unlock.
        let mut doc=crate::save_container::decode(&bytes).unwrap();
        let mut player:serde_json::Value=serde_json::from_slice(&doc.sections[4]).unwrap();
        player.as_object_mut().unwrap().remove("drill_vacuum");
        player["tools"]["tool"]=serde_json::json!("HandDrill");
        doc.sections[4]=serde_json::to_vec(&player).unwrap();
        let sections:[Vec<u8>;5]=doc.sections.try_into().unwrap();
        let old=crate::save_container::encode(doc.version,&doc.header,&sections).unwrap();
        let (_,state)=decode(&old).unwrap();
        assert!(!state.campaign.drill_vacuum);
        assert_eq!((state.campaign.drill,state.campaign.vacuum),(4,4));
    }

    #[test]
    fn new_lobby_world_has_a_self_contained_save_image() {
        let config = load_config(640);
        let materials = load_materials();
        let (game, bytes) = create_lobby_world(config.clone(), materials.clone(), true).unwrap();
        let (header, _) = file::decode(&bytes).unwrap();
        assert_eq!(header.config.as_ref(), Some(&config));
        assert_eq!(header.save_id, game.save_id);
        assert!(game.machines.cargo_capsule_placement().is_some());
        assert_eq!(header.ticks, 0);
        assert_eq!(game.tutorial.step, crate::tutorial::Step::FindResource);
        assert_eq!(header.multiplayer_tutorial_enabled, Some(true));
        let placement = game.machines.cargo_capsule_placement();
        drop(game);
        let restored = file::prepare_lobby_game(&bytes, materials).unwrap();
        assert_eq!(restored.config, config);
        assert_eq!(restored.save_id, header.save_id);
        assert_eq!(restored.machines.cargo_capsule_placement(), placement);
        assert!(restored.machines.capsule_slots().next().unwrap().2);
        assert_eq!(restored.tutorial.step, crate::tutorial::Step::FindResource);
        assert_eq!(restored.multiplayer_tutorial_enabled, Some(true));
    }

    #[test]
    fn lobby_tutorial_override_changes_only_transfer_and_keeps_arrival() {
        let materials = load_materials();
        let (_, source) = create_lobby_world(load_config(640), materials.clone(), true).unwrap();
        let changed = file::rewrite_lobby_settings(&source, None, Some(false)).unwrap();
        assert_eq!(file::decode(&source).unwrap().0.multiplayer_tutorial_enabled, Some(true));
        assert_eq!(file::decode(&changed).unwrap().0.multiplayer_tutorial_enabled, Some(false));
        let mut game = file::prepare_lobby_game(&changed, materials).unwrap();
        game.prepare_multiplayer_landings(0, 1).unwrap();
        assert_eq!(game.tutorial.step, crate::tutorial::Step::Complete);
        assert!(game.arriving());
        assert!(game.machines.capsule_slots().next().unwrap().2);
    }

    #[test]
    fn world_rules_round_trip_and_lobby_override_preserve_original() {
        use vi_core::config::WorldRules;
        let mut config = load_config(640);
        let initial = WorldRules { day_night_cycle: false, day_length_s: Some(600), simulation_radius_m: 35 };
        config.rules = initial;
        let materials = load_materials();
        let (mut game, bytes) = create_lobby_world(config, materials.clone(), true).unwrap();
        assert_eq!(file::decode(&bytes).unwrap().0.config.unwrap().rules, initial);
        let custom = WorldRules { day_night_cycle: true, day_length_s: Some(90), simulation_radius_m: 100 };
        let override_bytes = file::rewrite_lobby_rules(&bytes, custom).unwrap();
        assert_eq!(file::decode(&bytes).unwrap().0.config.unwrap().rules, initial);
        let restored = file::prepare_lobby_game(&override_bytes, materials.clone()).unwrap();
        assert_eq!(restored.world.rules(), custom);
        assert_eq!(restored.config.rules, custom);
        assert!(game.world_rule_command("/gamerule dayLength 90").unwrap().contains("90"));
        game.world_rule_command("/gamerule doDaylightCycle true");
        game.world_rule_command("/gamerule simulationRadius 100");
        assert_eq!(game.world.rules(), custom);
        assert!(game.world_rule_command("/gamerule dayLength 0").unwrap().contains("must be"));
        assert_eq!(game.world.rules(), custom);
        let (_, header, state) = game.begin_save(Path::new("")).unwrap().try_finish().unwrap().ok().unwrap();
        assert_eq!(header.config.as_ref().unwrap().rules, custom);
        assert_eq!(file::decode(&encode(&header, &state).unwrap()).unwrap().0.config.unwrap().rules, custom);
        // Pre-rule modern save migrates to the old default behavior, not local preferences.
        let mut doc = crate::save_container::decode(&bytes).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_slice(&doc.sections[0]).unwrap();
        cfg.as_object_mut().unwrap().remove("rules");
        doc.sections[0] = serde_json::to_vec(&cfg).unwrap();
        let sections: [Vec<u8>; 5] = doc.sections.try_into().unwrap();
        let old = crate::save_container::encode(doc.version, &doc.header, &sections).unwrap();
        assert_eq!(file::decode(&old).unwrap().0.config.unwrap().rules, WorldRules::default());
    }

    #[test]
    fn browser_save_bytes_restore_world_and_player() {
        let mut game = new_or_loaded(load_config(640), load_materials(), None).unwrap();
        let (origin, rotation) = game.machines.cargo_capsule_placement().unwrap();
        let hull = (origin + rotation * Vec3::Y * (1.5 * vi_core::units::VOXELS_PER_METRE)).floor().as_ivec3();
        let cargo = game.machines.rocket().unwrap().requirements[0].material;
        game.machines.finish_capsule_descent();
        assert_eq!(game.machines.load_rocket_at(game.world.materials(), hull, cargo, 1), 1);
        let cell = game.player.feet.floor().as_ivec3() + IVec3::Y * 5;
        let material = game.world.materials().require("regolith").unwrap();
        game.world.set(cell, material);
        game.player.pitch = 0.42;
        game.time = 123.0;
        game.tutorial.enter(crate::tutorial::Step::Deliver);
        game.tutorial.elapsed = 2.5;
        let pending = game.begin_save(Path::new("unused")).unwrap();
        let (_, meta, state) = pending.try_finish().unwrap().ok().unwrap();
        let bytes = encode(&meta, &state).unwrap();
        let (loaded_meta, loaded_state) = decode(&bytes).unwrap();
        assert!(loaded_meta.matches(&game.config));
        let mut restored = Game::new(game.config.clone(), game.materials.clone()).unwrap();
        restored.apply_save(loaded_state).unwrap();
        assert_eq!(restored.world.get(cell), material);
        assert_eq!(restored.player.pitch, 0.42);
        assert_eq!(restored.time, 123.0);
        assert_eq!(restored.tutorial.step, crate::tutorial::Step::Deliver);
        assert_eq!(restored.tutorial.elapsed, 2.5);
        assert_eq!(restored.machines.cargo_capsule_placement(), Some((origin, rotation)));
        assert_eq!(restored.machines.rocket_contents().get(&cargo), Some(&1));
        assert!(restored.machines.is_rocket_cell(hull));
        assert!(decode(&bytes[..bytes.len() / 2]).is_err());
    }

    #[test]
    fn v4_geometry_migrates_without_overwriting_and_new_saves_stay_compact() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        let cell = game.world.center().as_ivec3() + IVec3::new(11, 7, 3);
        let material = game.materials.require("regolith").unwrap();
        game.world.set(cell, material);
        let (_, mut meta, state) = game
            .begin_save(Path::new("unused"))
            .unwrap()
            .try_finish()
            .unwrap()
            .ok()
            .unwrap();
        meta.version = 4;
        let mut legacy = bincode::serialize(&(4u32, &meta.meta, &state)).unwrap();
        legacy.extend(bincode::serialize(&state.campaign.parcels).unwrap());
        let preserved = legacy.clone();
        let (mut meta, loaded) = decode(&legacy).unwrap();
        meta.config = Some(game.config.clone());
        assert_eq!(meta.version, FORMAT_VERSION);
        assert!(!loaded.edits.is_empty());
        let bytes = encode(&meta, &loaded).unwrap();
        let (meta, loaded) = decode(&bytes).unwrap();
        assert!(loaded.edits.is_empty());
        assert!(loaded.svdag.as_ref().unwrap().roots().len() > 0);
        assert_eq!(
            encode(&meta, &loaded).unwrap(),
            bytes,
            "re-saving must preserve compact geometry"
        );
        assert_eq!(legacy, preserved, "migration must not change the input");
        let mut restored = Game::new(game.config.clone(), game.materials.clone()).unwrap();
        restored.apply_save(loaded).unwrap();
        assert_eq!(restored.world.get(cell), material);
        let mut trailing = bytes.clone();
        trailing.push(123);
        assert!(decode(&trailing).is_err());
        assert!(
            decode(&bytes[..bytes.len() - 8]).is_err(),
            "v5 extensions are mandatory"
        );
        let mut corrupt = bytes.clone();
        corrupt[80] ^= 1;
        assert!(
            decode(&corrupt).is_err(),
            "corrupted payload must fail checksum validation"
        );
    }

    #[test]
    fn a_different_world_config_keeps_the_self_contained_save() {
        let root = scratch("different-config");
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        let (dir, meta, state) = game
            .begin_save(&root)
            .unwrap()
            .try_finish()
            .unwrap()
            .ok()
            .unwrap();
        write(&dir, &meta, &state).unwrap();
        let stored = file::read_header(&dir.join(STATE_FILE)).unwrap();
        assert_eq!(stored.version, FORMAT_VERSION);
        let before = std::fs::read(dir.join(STATE_FILE)).unwrap();
        let mut different = game.config.clone();
        different.radius_voxels = 64;
        assert!(load(&dir, &different).is_none());
        assert_eq!(std::fs::read(dir.join(STATE_FILE)).unwrap(), before);
        assert!(!dir.join(format!("{STATE_FILE}.bak")).exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Unique scratch root per test, removed afterwards.
    fn scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("vi-save-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    /// Saves without a worker (the capture is ready at once), writes and loads a new game.
    fn round_trip(game: &mut Game, root: &Path) -> (SaveState, Game) {
        let pending = game.begin_save(root).unwrap();
        let (dir, meta, state) = pending.try_finish().unwrap().ok().expect("inline capture is ready");
        write(&dir, &meta, &state).unwrap();
        let loaded = new_or_loaded(game.config.clone(), game.materials.clone(), Some(root)).unwrap();
        (state, loaded)
    }

    /// Voxels of `material` in every edited region, in the backpack and in the air.
    fn material_total(game: &Game, material: MaterialId) -> u64 {
        let world: u64 = game.world.export_edits().iter().map(|(_, cells)| cells.iter().filter(|&&m| m == material).count() as u64).sum();
        let air = game.world.export_grains().iter().filter(|g| g.2 == material).count() as u64;
        world + air + game.tools.backpack.get(&material).copied().unwrap_or(0) as u64
    }

    #[test]
    fn guest_research_and_shared_upgrade_survive_host_checkpoint_and_new_roster() {
        use crate::sim_worker::{tests::{finish, request}, SimWorker};
        use crate::tools::InventoryAction;
        use vi_machines::research::ResearchProject;
        let mut game = fresh();
        let focus = game.world.center() + Vec3::Y * (game.world.radius() + 16.0);
        let sand = game.materials.require("regolith").unwrap();
        game.tools.backpack.insert(sand, 9);
        let mut progress = game.machines.campaign().clone();
        progress.record_credits(450.0);
        let quota = progress.quota;
        let mut expected = progress.clone();
        assert!(expected.choose_credit_reward(0));
        game.machines.set_campaign(progress);
        let mut worker = SimWorker::new(game.world.simulation_snapshot(), vi_sim::GranularSim::new(&game.world),
            game.machines.clone(), game.tools.clone(), crate::meteors::MeteorSystem::quiet(), 0).unwrap();
        let mut guest = request(focus, false);
        guest.inventory_actions.push(InventoryAction::Research { project: ResearchProject::Drone, expected_level: 0 });
        guest.reward_toggles.push((quota, 0));
        let receipt = worker.submit_network_batch(vec![(0, request(focus, false)), (1, guest)]).unwrap();
        let result = finish(&mut worker);
        let _ = receipt.recv().unwrap();
        assert_eq!(result.machines.campaign().research.drone, 1);
        assert_eq!(result.machines.campaign().credit_progress.pending, 1);
        assert!(result.network_actors.iter().all(|actor| actor.tools.campaign().research.drone == 1));
        let capture = worker.request_host_save(focus, Vec3::Z).unwrap().recv().unwrap();
        let pending = PendingSave::new(PathBuf::from("unused"), SaveHeader::for_game(&game), Ok(capture),
            game.player_save(), &game.tools, game.time, game.tutorial.clone());
        let (_, header, saved) = pending.try_finish().unwrap().ok().unwrap();
        let bytes = file::encode(&header, &saved).unwrap();
        let restored = file::prepare_lobby_game(&bytes, game.materials.clone()).unwrap();
        assert_eq!(restored.world_campaign().research.drone, 1);
        assert_eq!(restored.world_campaign().credit_progress.pending, 1);
        assert_eq!(restored.world_campaign().offers, expected.offers);
        assert_eq!(restored.tools.backpack[&sand], 9);
        let mut restarted = SimWorker::new(restored.world.simulation_snapshot(), vi_sim::GranularSim::new(&restored.world),
            restored.machines.clone(), restored.tools.clone(), crate::meteors::MeteorSystem::quiet(), 0).unwrap();
        let receipt = restarted.submit_network_batch((0..4).map(|id| (id, request(focus, false))).collect()).unwrap();
        let result = finish(&mut restarted);
        let _ = receipt.recv().unwrap();
        assert!(result.network_actors.iter().all(|actor| actor.tools.campaign().research.drone == 1));
        assert_eq!(result.network_actors[0].tools.backpack[&sand], 9);
        assert!(result.network_actors[1..].iter().all(|actor| actor.tools.backpack.is_empty()));
        for actor in &result.network_actors {
            let c = actor.tools.campaign();
            assert_eq!([c.shovel, c.pickaxe, c.jetpack, c.light_cube],
                [expected.shovel, expected.pickaxe, expected.jetpack, expected.light_cube]);
        }
    }

    #[test]
    fn construction_heading_survives_save_reload_after_camera_turn() {
        let mut game = fresh();
        game.machines.grant_everything();
        let cfg = game.machines.progression().clone();
        game.tools.sync_campaign(game.machines.campaign().clone(), cfg.tool_strength, cfg.backpack_capacity_voxels,
            cfg.shovel_capacity_voxels, cfg.dynamite_energy);
        let tool = Tool::Build(MachineKind::Platform);
        game.select_tool(tool);
        let heading = game.tools.pose.heading.unwrap();
        game.tools.rotate(vi_machines::RotateAxis::Yaw, 1., false, false);
        let adjust = game.tools.adjust;
        game.player.heading = -game.player.heading;
        let pending = game.begin_save(Path::new("unused")).unwrap();
        let (_, header, saved) = pending.try_finish().unwrap().ok().unwrap();
        let bytes = file::encode(&header, &saved).unwrap();
        let restored = file::prepare_lobby_game(&bytes, game.materials.clone()).unwrap();
        assert_eq!(restored.tools.tool, tool);
        assert_eq!(restored.tools.pose.heading, Some(heading));
        assert_eq!(restored.tools.adjust, adjust);
        // Existing sectioned saves have no selected-frame field. Decode the
        // same real save with the field absent and use the loaded player heading.
        let doc = crate::save_container::decode(&bytes).unwrap();
        let mut sections: [Vec<u8>; 5] = doc.sections.try_into().unwrap();
        let mut player: serde_json::Value = serde_json::from_slice(&sections[4]).unwrap();
        assert!(player.as_object_mut().unwrap().remove("build_heading").is_some());
        sections[4] = serde_json::to_vec(&player).unwrap();
        let old_bytes = crate::save_container::encode(doc.version, &doc.header, &sections).unwrap();
        let old = file::prepare_lobby_game(&old_bytes, game.materials.clone()).unwrap();
        assert_eq!(old.tools.tool, tool);
        assert_eq!(old.tools.adjust, adjust);
        assert!((old.tools.pose.heading.unwrap() * Vec3::Z).dot(old.player.heading) > 0.99);
    }

    #[test]
    fn a_round_trip_restores_edits_machines_inventory_and_mass() {
        let root = scratch("round-trip");
        let mut game = fresh();
        let sand = game.materials.require("anorthosite_sand").unwrap();
        let center = game.world.center();
        let east = game.spawn.frame.north.cross((game.spawn.feet - center).normalize());
        let dir = ((game.spawn.feet - center).normalize() + east * 0.15).normalize();
        let surface = center + dir * crate::scene::top_solid_radius(&game.world, dir);
        // A pit with a sand pile on one side and a grain still falling into it.
        let base = surface.floor().as_ivec3() - IVec3::splat(3);
        let mut cells = Vec::new();
        for z in 0..6 {
            for y in 0..6 {
                for x in 0..6 {
                    let cell = base + IVec3::new(x, y, z);
                    game.world.set(cell, if x == 0 { sand } else { AIR });
                    cells.push(cell);
                }
            }
        }
        game.world.launch_grain(base + IVec3::new(3, 4, 3), sand, Vec3::ZERO);
        let block = surface + (surface - center).normalize() * 60.0 + east * 60.0;
        game.machines.place(&mut game.world, Placement::new(MachineKind::Platform, block, Quat::from_rotation_y(0.4))).unwrap();
        game.tools.backpack.insert(sand, 1234);
        game.tools.drone.inventory.insert(sand, 7);
        game.tools.drone.allowed.insert(sand);
        let mut light_cube = crate::tools::LightCube::new(game.player.feet + Vec3::Y * 10.0, Vec3::ZERO, 3);
        light_cube.stuck = true;
        game.tools.light_cubes.push(light_cube);
        game.machines.credits = 777.5;
        let mut campaign = game.machines.campaign().clone();
        campaign.research.drone = 1;
        campaign.research.storage = 3;
        campaign.research.spent.insert(sand, 9);
        campaign.light_cube = 3;
        campaign.record_credits(450.0);
        campaign.production = ProductionProgress { drilled: 125, delivered: 80, compressed: 3 };
        game.machines.set_campaign(campaign);
        game.player.feet = surface + (surface - center).normalize() * 4.0;
        game.player.pitch = 0.3;
        let before = material_total(&game, sand);

        let (state, loaded) = round_trip(&mut game, &root);
        assert!(
            !state.grains.is_empty(),
            "flying grains retain their physics state"
        );
        for &cell in &cells {
            assert_eq!(loaded.world.get(cell), game.world.get(cell), "cell {cell} differs after loading");
        }
        assert_eq!(material_total(&loaded, sand), before, "sand must be neither lost nor created");
        assert_eq!(loaded.world.body().ledger().mass(), game.world.body().ledger().mass());
        assert_eq!(loaded.machines.count(), game.machines.count());
        assert_eq!(loaded.machines.rocket_placement().map(|p| p.0), game.machines.rocket_placement().map(|p| p.0));
        assert_eq!(loaded.machines.credits, 777.5);
        assert_eq!(loaded.machines.campaign().research.drone, 1);
        assert_eq!(loaded.machines.campaign().research.storage, 3);
        assert_eq!(loaded.machines.campaign().research.spent.get(&sand), Some(&9));
        assert_eq!(loaded.machines.campaign().production, ProductionProgress { drilled: 125, delivered: 80, compressed: 3 });
        assert_eq!(loaded.machines.campaign().credit_progress.pending, 2);
        assert_eq!(loaded.machines.campaign().credit_progress.next_milestone, 800.0);
        assert_eq!(loaded.tools.backpack.get(&sand), Some(&1234));
        assert_eq!(loaded.tools.drone.inventory.get(&sand), Some(&7));
        assert!(loaded.tools.drone.allowed.contains(&sand));
        assert_eq!(loaded.tools.light_cubes.len(), 1);
        assert_eq!(loaded.tools.light_cubes[0].level, 3);
        assert_eq!(loaded.machines.campaign().light_cube, 3);
        assert_eq!(loaded.player.feet, game.player.feet);
        assert_eq!(loaded.player.pitch, 0.3);
        assert_eq!(loaded.machines.campaign().quota, game.machines.campaign().quota);
        // Built blocks still own their hull after loading: removing one clears it.
        let mut loaded = loaded;
        let hull = (block + (surface - center).normalize() * 2.0).floor().as_ivec3();
        assert!(loaded.machines.remove_at(&mut loaded.world, hull), "the loaded block must be removable");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_player_adrift_in_near_zero_gravity_returns_to_the_rocket() {
        let root = scratch("adrift");
        let mut game = fresh();
        let center = game.world.center();
        let out = (game.spawn.feet - center).normalize();
        game.player.feet = center + out * game.world.boundary_radius() * 0.9;
        game.player.velocity = out * 50.0;
        assert!(game.moon_report().gravity_fraction < RETURN_GRAVITY_FRACTION);
        let (stand, _, _) = game.rocket_stand().unwrap();

        let (state, loaded) = round_trip(&mut game, &root);
        assert_eq!(state.player.feet, stand);
        assert_eq!(state.player.velocity, Vec3::ZERO);
        assert_eq!(loaded.player.feet, stand);
        assert!(loaded.moon_report().gravity_fraction > 0.5);

        // A save written while adrift (an older format) is corrected on loading too.
        let mut adrift = state;
        adrift.player.feet = game.player.feet;
        let mut meta = SaveHeader::for_game(&game);
        meta.time_s = adrift.time_s;
        write(&root.join(game.save_id.as_str()), &meta, &adrift).unwrap();
        let loaded = new_or_loaded(game.config.clone(), game.materials.clone(), Some(&root)).unwrap();
        assert_eq!(loaded.player.feet, stand);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_simulation_thread_answers_a_save_and_keeps_ticking() {
        let root = scratch("worker");
        let mut game = fresh();
        let sand = game.materials.require("anorthosite_sand").unwrap();
        game.tools.backpack.insert(sand, 42);
        game.start_background_simulation().unwrap();
        let mut saver = AutoSaver::new(root.clone());
        saver.save_now(&mut game).unwrap();
        for _ in 0..3 {
            game.update(1.0 / crate::game::SIM_HZ, &crate::game::FrameInput::default()).unwrap();
        }
        let loaded = new_or_loaded(game.config.clone(), game.materials.clone(), Some(&root)).unwrap();
        assert_eq!(loaded.tools.backpack.get(&sand), Some(&42));
        assert_eq!(loaded.machines.count(), game.machines.count());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unreadable_save_stays_intact_for_explicit_recovery() {
        let root = scratch("broken");
        let config = load_config(96);
        let dir = dir_for(&root, &config);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(STATE_FILE), b"not a save").unwrap();
        assert!(load(&dir, &config).is_none());
        assert_eq!(std::fs::read(dir.join(STATE_FILE)).unwrap(), b"not a save");
        let _ = std::fs::remove_dir_all(&root);
    }
}
