//! Whole-game save files: edited regions, the moon's body, machines, campaign, player and
//! backpack. Untouched terrain is not stored: the generator rebuilds it from the seed.
//!
//! A save lives in `saves/<seed>/` next to the user settings: `state.bin` (zstd-compressed
//! bincode, version-prefixed) and a readable `meta.ron` copy of its header. Writes go to a
//! temporary file that replaces the old one by rename; the previous save is kept as `.bak`.
//! Matter in transit is not stored: before a capture, voxels flying into a hand tool are let
//! go and grains in flight are settled onto the ground below them, so no material is lost.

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
use vi_machines::{CampaignProgress, MachineKind, MachineSystem, MachinesSave, Reward, RewardParcel};
use vi_moon::BodyState;
use vi_world::World;

use crate::game::Game;
use crate::tools::{Tool, ToolInput, Toolbelt};

/// Version 3 drops the plain block building, which shifts building tags: older saves are refused.
pub const FORMAT_VERSION: u32 = 3;
/// Time between automatic saves.
pub const AUTOSAVE_INTERVAL: Duration = Duration::from_secs(300);
/// Saves directory inside the assets folder, beside the user settings.
pub const SAVES_DIR: &str = "saves";
/// Below this fraction of the intact moon's surface gravity the player is adrift: the save puts
/// them back at the rocket instead.
pub const RETURN_GRAVITY_FRACTION: f32 = 0.01;
const STATE_FILE: &str = "state.bin";
const META_FILE: &str = "meta.ron";
const ZSTD_LEVEL: i32 = 3;

/// Header of a save, also written as `meta.ron` for people.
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
    Hammer,
    Shovel,
    Dynamite,
    Build(MachineKind),
}

impl From<Tool> for ToolSave {
    fn from(tool: Tool) -> Self {
        match tool {
            Tool::Empty => Self::Empty,
            Tool::HandDrill => Self::HandDrill,
            Tool::Vacuum => Self::Vacuum,
            Tool::Hammer => Self::Hammer,
            Tool::Shovel => Self::Shovel,
            Tool::Dynamite => Self::Dynamite,
            Tool::Build(kind) => Self::Build(kind),
        }
    }
}

impl From<ToolSave> for Tool {
    fn from(tool: ToolSave) -> Self {
        match tool {
            ToolSave::Empty => Self::Empty,
            ToolSave::HandDrill => Self::HandDrill,
            ToolSave::Vacuum => Self::Vacuum,
            ToolSave::Hammer => Self::Hammer,
            ToolSave::Shovel => Self::Shovel,
            ToolSave::Dynamite => Self::Dynamite,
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
    elevator_height_m: f32,
    backpack: Vec<(MaterialId, u32)>,
    shovel_load: Vec<(MaterialId, u32)>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum RewardSave {
    Shovel,
    Hammer,
    Vacuum,
    Drill,
    Backpack,
    Dynamite,
    Jetpack,
    Building(MachineKind),
}

impl From<Reward> for RewardSave {
    fn from(reward: Reward) -> Self {
        match reward {
            Reward::Shovel => Self::Shovel,
            Reward::Hammer => Self::Hammer,
            Reward::Vacuum => Self::Vacuum,
            Reward::Drill => Self::Drill,
            Reward::Backpack => Self::Backpack,
            Reward::Dynamite => Self::Dynamite,
            Reward::Jetpack => Self::Jetpack,
            Reward::Building(kind) => Self::Building(kind),
        }
    }
}

impl From<RewardSave> for Reward {
    fn from(reward: RewardSave) -> Self {
        match reward {
            RewardSave::Shovel => Self::Shovel,
            RewardSave::Hammer => Self::Hammer,
            RewardSave::Vacuum => Self::Vacuum,
            RewardSave::Drill => Self::Drill,
            RewardSave::Backpack => Self::Backpack,
            RewardSave::Dynamite => Self::Dynamite,
            RewardSave::Jetpack => Self::Jetpack,
            RewardSave::Building(kind) => Self::Building(kind),
        }
    }
}

/// Mirror of [`CampaignProgress`], which lives in the progression module without serde.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CampaignSave {
    shovel: u8,
    hammer: u8,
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
}

impl From<&CampaignProgress> for CampaignSave {
    fn from(c: &CampaignProgress) -> Self {
        let mut buildings: Vec<MachineKind> = c.buildings.iter().copied().collect();
        buildings.sort_by_key(|kind| MachineKind::ALL.iter().position(|k| k == kind));
        Self {
            shovel: c.shovel,
            hammer: c.hammer,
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
        }
    }
}

impl From<CampaignSave> for CampaignProgress {
    fn from(c: CampaignSave) -> Self {
        let mut progress = Self {
            shovel: c.shovel,
            hammer: c.hammer,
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
            ..CampaignProgress::default()
        };
        // Keep surviving selections attached to their original offers when old saves contain
        // retired transport upgrades. Preserve the saved buildings and their levels.
        let old_offers = std::mem::take(&mut progress.offers);
        let mut selected = Vec::new();
        for (index, reward) in old_offers.iter().copied().enumerate() {
            if retired_reward(reward) { continue; }
            if progress.selected_offers.contains(&index) { selected.push(progress.offers.len()); }
            progress.offers.push(reward);
        }
        progress.selected_offers = selected;
        let retired_parcels: Vec<_> = progress.parcels.iter()
            .filter(|parcel| retired_reward(parcel.reward))
            .map(|parcel| parcel.id)
            .collect();
        for id in retired_parcels { progress.collect_parcel(id); }
        if !old_offers.is_empty() && progress.offers.is_empty() {
            progress.refresh_offers(progress.quota);
        }
        progress
    }
}

fn retired_reward(reward: Reward) -> bool {
    matches!(reward, Reward::Building(MachineKind::Conveyor | MachineKind::Elevator))
}

/// Everything a save restores.
#[derive(Clone, Serialize, Deserialize)]
pub struct SaveState {
    /// Edited 32³ regions: (region index, cells in x-fastest order).
    edits: Vec<(u32, Vec<MaterialId>)>,
    /// Grains that found no ground or room to settle: (centre, voxels/s, material).
    grains: Vec<(Vec3, Vec3, MaterialId)>,
    body: BodyState,
    machines: MachinesSave,
    campaign: CampaignSave,
    pub player: PlayerSave,
    tools: ToolsSave,
    time_s: f32,
}

/// The part of a save taken where the world is simulated (the worker thread, or the game
/// itself without one).
pub struct WorldCapture {
    edits: Vec<(u32, Vec<MaterialId>)>,
    grains: Vec<(Vec3, Vec3, MaterialId)>,
    body: BodyState,
    machines: MachinesSave,
    campaign: CampaignSave,
    backpack: BTreeMap<MaterialId, u32>,
    shovel_load: BTreeMap<MaterialId, u32>,
}

/// Captures the simulated state. Matter in transit is put down first, which changes the live
/// world: voxels streaming into a hand tool are let go, then every grain in the air settles.
pub(crate) fn capture_world(
    world: &mut World,
    machines: &mut MachineSystem,
    tools: &mut Toolbelt,
    eye: Vec3,
    look: Vec3,
) -> WorldCapture {
    // Only a suction tool keeps voxels in transit: switching tools already lets them go. With
    // the button up, one tool step credits what arrived and drops the rest as loose grains.
    if matches!(tools.tool, Tool::Vacuum | Tool::Shovel) {
        tools.apply(world, machines, None, eye, look, ToolInput::default(), 1.0 / crate::game::SIM_HZ);
    }
    let settled = world.settle_grains_now();
    if settled > 0 {
        log::info!("save: settled {settled} grains in flight");
    }
    WorldCapture {
        edits: world.export_edits(),
        grains: world.export_grains(),
        body: world.body().save_state(),
        machines: machines.save_state(),
        campaign: machines.campaign().into(),
        backpack: tools.backpack.clone(),
        shovel_load: tools.shovel_load.clone(),
    }
}

/// A save whose world part may still be on its way from the simulation thread.
pub struct PendingSave {
    dir: PathBuf,
    meta: SaveMeta,
    capture: CaptureSource,
    player: PlayerSave,
    tools: ToolsSave,
    time_s: f32,
}

enum CaptureSource {
    Ready(Box<WorldCapture>),
    Waiting(Receiver<WorldCapture>),
}

impl PendingSave {
    pub(crate) fn new(
        dir: PathBuf,
        meta: SaveMeta,
        capture: Result<WorldCapture, Receiver<WorldCapture>>,
        player: PlayerSave,
        tools: &Toolbelt,
        time_s: f32,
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
            elevator_height_m: tools.elevator_height_m,
            backpack: Vec::new(),
            shovel_load: Vec::new(),
        };
        Self { dir, meta, capture, player, tools, time_s }
    }

    fn assemble(dir: PathBuf, meta: SaveMeta, player: PlayerSave, mut tools: ToolsSave, time_s: f32, capture: WorldCapture) -> (PathBuf, SaveMeta, SaveState) {
        tools.backpack = capture.backpack.into_iter().collect();
        tools.shovel_load = capture.shovel_load.into_iter().collect();
        let state = SaveState {
            edits: capture.edits,
            grains: capture.grains,
            body: capture.body,
            machines: capture.machines,
            campaign: capture.campaign,
            player,
            tools,
            time_s,
        };
        (dir, meta, state)
    }

    /// The finished save once the simulation thread has answered; `self` back otherwise.
    pub fn try_finish(self) -> Result<std::result::Result<(PathBuf, SaveMeta, SaveState), Self>> {
        let capture = match self.capture {
            CaptureSource::Ready(capture) => *capture,
            CaptureSource::Waiting(receiver) => match receiver.try_recv() {
                Ok(capture) => capture,
                Err(TryRecvError::Empty) => return Ok(Err(Self { capture: CaptureSource::Waiting(receiver), ..self })),
                Err(TryRecvError::Disconnected) => bail!("simulation stopped before the save was captured"),
            },
        };
        Ok(Ok(Self::assemble(self.dir, self.meta, self.player, self.tools, self.time_s, capture)))
    }
}

/// Writes a save atomically: the new file replaces the old one only once it is complete.
pub fn write(dir: &Path, meta: &SaveMeta, state: &SaveState) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let bytes = encode(meta, state)?;
    let packed = zstd::encode_all(&bytes[..], ZSTD_LEVEL).context("compressing the save")?;
    let path = dir.join(STATE_FILE);
    let tmp = dir.join(format!("{STATE_FILE}.tmp"));
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        file.write_all(&packed)?;
        file.sync_all()?;
    }
    if path.is_file() {
        let _ = std::fs::rename(&path, dir.join(format!("{STATE_FILE}.bak")));
    }
    std::fs::rename(&tmp, &path).with_context(|| format!("replacing {}", path.display()))?;
    let pretty = ron::ser::to_string_pretty(meta, ron::ser::PrettyConfig::default())?;
    let meta_tmp = dir.join(format!("{META_FILE}.tmp"));
    std::fs::write(&meta_tmp, pretty)?;
    std::fs::rename(&meta_tmp, dir.join(META_FILE))?;
    log::info!("saved {} ({} KiB, {} edited regions)", path.display(), packed.len() / 1024, state.edits.len());
    Ok(())
}

/// Directory of the save for a moon.
pub fn dir_for(root: &Path, config: &WorldConfig) -> PathBuf {
    root.join(config.seed.to_string())
}

/// Reads the save for `config`. `None` without a save, for another moon of the same seed, or
/// when the file cannot be used; an unreadable or outdated file is renamed to `.bak` so it is
/// neither lost nor overwritten.
pub fn load(dir: &Path, config: &WorldConfig) -> Option<(SaveMeta, SaveState)> {
    let path = dir.join(STATE_FILE);
    if !path.is_file() {
        return None;
    }
    match read(&path) {
        Ok((meta, state)) if meta.matches(config) => Some((meta, state)),
        Ok((meta, _)) => {
            log::info!(
                "save {} is for a different moon (radius {} vs {}); starting a new one",
                path.display(), meta.radius_voxels, config.radius_voxels
            );
            None
        }
        Err(error) => {
            let aside = dir.join(format!("{STATE_FILE}.bak"));
            log::warn!("cannot load {}: {error:#}; moved to {} and starting a new moon", path.display(), aside.display());
            let _ = std::fs::rename(&path, aside);
            None
        }
    }
}

fn read(path: &Path) -> Result<(SaveMeta, SaveState)> {
    let packed = std::fs::read(path)?;
    let bytes = zstd::decode_all(&packed[..]).context("decompressing")?;
    decode(&bytes)
}

pub(crate) fn encode(meta: &SaveMeta, state: &SaveState) -> Result<Vec<u8>> {
    let mut bytes = bincode::serialize(&(meta.version, meta, state)).context("encoding the save")?;
    bytes.extend(bincode::serialize(&state.campaign.parcels).context("encoding delivered rewards")?);
    bytes.extend(bincode::serialize(&state.campaign.building_levels)?);
    Ok(bytes)
}

pub(crate) fn decode(bytes: &[u8]) -> Result<(SaveMeta, SaveState)> {
    let version: u32 = bincode::deserialize(&bytes).context("reading the version")?;
    if version != FORMAT_VERSION {
        bail!("format version {version}, expected {FORMAT_VERSION}");
    }
    let mut cursor = std::io::Cursor::new(&bytes);
    let (_, mut meta, mut state): (u32, SaveMeta, SaveState) = bincode::deserialize_from(&mut cursor).context("decoding")?;
    state.campaign.parcels = bincode::deserialize_from(&mut cursor).context("decoding delivered rewards")?;
    if (cursor.position() as usize) < bytes.len() {
        state.campaign.building_levels = bincode::deserialize_from(&mut cursor).context("decoding building levels")?;
    }
    meta.version = FORMAT_VERSION;
    Ok((meta, state))
}

/// New game for `config`: restored from its save under `root` when one fits, otherwise a fresh
/// moon with the launch site.
pub fn new_or_loaded(config: WorldConfig, materials: std::sync::Arc<vi_core::MaterialRegistry>, root: Option<&Path>) -> Result<Game> {
    let mut game = Game::new(config.clone(), materials)?;
    let loaded = root.and_then(|root| load(&dir_for(root, &config), &config));
    match loaded {
        Some((meta, state)) => {
            game.apply_save(state);
            log::info!("loaded the save of moon {} ({} ticks, {:.0} s of play)", meta.seed, meta.ticks, meta.time_s);
        }
        None => game.install_launch_site(),
    }
    Ok(game)
}

impl Game {
    /// Starts a save of the current state into `root`; the world part comes from the
    /// simulation thread, see [`PendingSave::try_finish`].
    pub fn begin_save(&mut self, root: &Path) -> Result<PendingSave> {
        let meta = SaveMeta {
            version: FORMAT_VERSION,
            seed: self.config.seed,
            radius_voxels: self.config.radius_voxels,
            voxel_m: vi_core::units::WORLD_VOXEL_SIZE_M,
            ticks: self.completed_ticks(),
            time_s: self.time,
        };
        let capture = self.capture_world()?;
        let player = self.player_save();
        Ok(PendingSave::new(dir_for(root, &self.config), meta, capture, player, &self.tools, self.time))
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
        if self.moon_report().gravity_fraction < RETURN_GRAVITY_FRACTION {
            if let Some((feet, heading, pitch)) = self.rocket_stand() {
                log::info!("save: the player is adrift, saved at the rocket instead");
                save = PlayerSave { feet, velocity: Vec3::ZERO, heading, pitch, ..save };
            }
        }
        save
    }

    /// Restores a loaded save into a freshly generated game, before its simulation starts.
    pub fn apply_save(&mut self, state: SaveState) {
        self.world.import_edits(state.edits);
        self.world.import_grains(&state.grains);
        self.world.body_mut().restore_state(&state.body);
        self.machines.restore_state(&mut self.world, state.machines);
        self.machines.set_campaign(state.campaign.into());
        let progression = self.machines.progression().clone();
        self.tools.sync_campaign(
            self.machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
            progression.shovel_capacity_voxels, progression.dynamite_energy,
        );
        let tools = state.tools;
        self.tools.backpack = tools.backpack.into_iter().filter(|&(_, n)| n > 0).collect();
        self.tools.shovel_load = tools.shovel_load.into_iter().filter(|&(_, n)| n > 0).collect();
        self.tools.adjust = tools.adjust;
        self.tools.elevator_height_m = tools.elevator_height_m;
        self.tools.build_menu = tools.build_menu;
        let saved_tool = tools.tool.into();
        if matches!(saved_tool, Tool::Build(MachineKind::Conveyor | MachineKind::Elevator)) {
            self.tools.select(Tool::Empty);
        } else {
            self.tools.select(saved_tool);
        }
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
        self.player.noclip = p.noclip;
        self.player.restore_jet(p.jet_heat, p.jet_locked);
        self.time = state.time_s;
        // An older save may still have the player adrift.
        if self.moon_report().gravity_fraction < RETURN_GRAVITY_FRACTION {
            self.stand_at_rocket();
        }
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
        } else if self.writer.is_none() && Instant::now() >= self.next {
            self.next = Instant::now() + AUTOSAVE_INTERVAL;
            match game.begin_save(&self.root) {
                Ok(pending) => self.pending = Some(pending),
                Err(error) => return Some(error),
            }
        }
        None
    }

    /// Saves now and waits for the file: on exit. A background save in progress finishes first.
    pub fn save_now(&mut self, game: &mut Game) -> Result<()> {
        if let Some(writer) = self.writer.take() {
            if let Err(error) = join(writer) {
                log::warn!("autosave failed: {error:#}");
            }
        }
        // A capture still on its way is superseded by the fresh one below.
        self.pending = None;
        let mut pending = game.begin_save(&self.root)?;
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

    fn fresh() -> Game {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_launch_site();
        game
    }

    #[test]
    fn retired_transport_offers_are_removed_without_changing_other_selections() {
        let mut campaign = CampaignProgress::default();
        campaign.offers = vec![Reward::Building(MachineKind::Conveyor), Reward::Jetpack, Reward::Building(MachineKind::Elevator)];
        campaign.selected_offers = vec![1];
        campaign.grant(Reward::Building(MachineKind::Elevator));
        campaign.parcels = vec![
            RewardParcel { id: 1, reward: Reward::Building(MachineKind::Elevator), level: Some(3), delivered_tick: 2 },
            RewardParcel { id: 2, reward: Reward::Jetpack, level: Some(1), delivered_tick: 2 },
        ];
        let restored: CampaignProgress = CampaignSave::from(&campaign).into();
        assert_eq!(restored.offers, vec![Reward::Jetpack]);
        assert_eq!(restored.selected_offers, vec![0]);
        assert!(restored.unlocked(MachineKind::Elevator));
        assert_eq!(restored.building_level(MachineKind::Elevator), 3);
        assert_eq!(restored.parcels.len(), 1);
        assert_eq!(restored.parcels[0].reward, Reward::Jetpack);

        campaign.offers = vec![Reward::Building(MachineKind::Conveyor)];
        campaign.selected_offers = vec![0];
        let restored: CampaignProgress = CampaignSave::from(&campaign).into();
        assert!(!restored.offers.is_empty());
        assert!(restored.selected_offers.is_empty());
        assert!(restored.offers.iter().all(|&reward| !retired_reward(reward)));
    }

    #[test]
    fn browser_save_bytes_restore_world_and_player() {
        let mut game = fresh();
        let cell = game.player.feet.floor().as_ivec3() + IVec3::Y * 5;
        let material = game.world.materials().require("regolith").unwrap();
        game.world.set(cell, material);
        game.player.pitch = 0.42;
        game.time = 123.0;
        let pending = game.begin_save(Path::new("unused")).unwrap();
        let (_, meta, state) = pending.try_finish().unwrap().ok().unwrap();
        let bytes = encode(&meta, &state).unwrap();
        let (loaded_meta, loaded_state) = decode(&bytes).unwrap();
        assert!(loaded_meta.matches(&game.config));
        let mut restored = Game::new(game.config.clone(), game.materials.clone()).unwrap();
        restored.apply_save(loaded_state);
        assert_eq!(restored.world.get(cell), material);
        assert_eq!(restored.player.pitch, 0.42);
        assert_eq!(restored.time, 123.0);
        assert!(decode(&bytes[..bytes.len() / 2]).is_err());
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
    fn uncollected_rewards_survive_saving_and_old_saves_are_refused() {
        let root = scratch("reward-parcels");
        let mut game = fresh();
        let mut campaign = game.machines.campaign().clone();
        campaign.offers = vec![Reward::Jetpack];
        campaign.selected_offers = vec![0];
        campaign.deliver_selected(0);
        campaign.grant(Reward::Building(MachineKind::Conveyor));
        campaign.grant(Reward::Building(MachineKind::Conveyor));
        game.machines.set_campaign(campaign);
        let (state, loaded) = round_trip(&mut game, &root);
        assert_eq!(loaded.machines.campaign().jetpack, 0);
        assert_eq!(loaded.machines.campaign().building_level(MachineKind::Conveyor), 2);
        assert_eq!(loaded.machines.campaign().parcels.len(), 1);
        assert_eq!(loaded.machines.campaign().parcels[0].reward, Reward::Jetpack);
        // The building tags changed in version 3, so a version 1 file is refused rather than misread.
        let meta = SaveMeta { version: 1, seed: game.config.seed, radius_voxels: game.config.radius_voxels,
            voxel_m: vi_core::units::WORLD_VOXEL_SIZE_M, ticks: 0, time_s: 0.0 };
        let bytes = bincode::serialize(&(1u32, &meta, &state)).unwrap();
        let legacy = root.join("legacy.bin");
        std::fs::write(&legacy, zstd::encode_all(&bytes[..], 3).unwrap()).unwrap();
        assert!(read(&legacy).is_err());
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
        let block = surface + (surface - center).normalize() * 120.0 + east * 60.0;
        game.machines.place(&mut game.world, Placement::new(MachineKind::Platform, block, Quat::from_rotation_y(0.4))).unwrap();
        game.tools.backpack.insert(sand, 1234);
        game.machines.credits = 777.5;
        game.player.feet = surface + (surface - center).normalize() * 4.0;
        game.player.pitch = 0.3;
        let before = material_total(&game, sand);

        let (state, loaded) = round_trip(&mut game, &root);
        assert!(state.grains.is_empty(), "the falling grain settles before the save");
        for &cell in &cells {
            assert_eq!(loaded.world.get(cell), game.world.get(cell), "cell {cell} differs after loading");
        }
        assert_eq!(material_total(&loaded, sand), before, "sand must be neither lost nor created");
        assert_eq!(loaded.world.body().ledger().mass(), game.world.body().ledger().mass());
        assert_eq!(loaded.machines.count(), game.machines.count());
        assert_eq!(loaded.machines.rocket_placement().map(|p| p.0), game.machines.rocket_placement().map(|p| p.0));
        assert_eq!(loaded.machines.credits, 777.5);
        assert_eq!(loaded.tools.backpack.get(&sand), Some(&1234));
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
        let meta = SaveMeta { version: FORMAT_VERSION, seed: game.config.seed, radius_voxels: game.config.radius_voxels,
            voxel_m: vi_core::units::WORLD_VOXEL_SIZE_M, ticks: 0, time_s: 0.0 };
        write(&dir_for(&root, &game.config), &meta, &adrift).unwrap();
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
    fn an_unreadable_save_is_set_aside_and_a_new_moon_starts() {
        let root = scratch("broken");
        let config = load_config(96);
        let dir = dir_for(&root, &config);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(STATE_FILE), b"not a save").unwrap();
        assert!(load(&dir, &config).is_none());
        assert!(dir.join(format!("{STATE_FILE}.bak")).is_file());
        assert!(!dir.join(STATE_FILE).exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
