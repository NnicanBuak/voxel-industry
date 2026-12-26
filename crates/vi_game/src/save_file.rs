//! The world.sav format and catalog. Legacy metadata/codecs stay in the parent module.
use super::*;
use std::ops::{Deref, DerefMut};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SaveId(String);
impl SaveId {
    pub fn new() -> Result<Self> {
        let mut bytes = [0; 16];
        getrandom::fill(&mut bytes).map_err(|e| anyhow!("generating Save ID: {e}"))?;
        Ok(Self(bytes.iter().map(|v| format!("{v:02x}")).collect()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
    fn valid(&self) -> bool {
        self.0.len() == 32 && self.0.bytes().all(|b| b.is_ascii_hexdigit())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaveHeader {
    #[serde(flatten)]
    pub meta: SaveMeta,
    pub save_id: SaveId,
    pub name: String,
    /// Game version that created the world; absent in saves written before versioning.
    #[serde(default)]
    pub game_version: Option<String>,
    /// Generation version (`vi_core::version::GENERATION_VERSION`) the terrain was made with;
    /// absent in older saves, which fall back to their game `major.minor` as `x.y.0`.
    #[serde(default)]
    pub generation_version: Option<String>,
    /// Rules the tick sequence was produced under (`vi_core::determinism`); 0 for saves
    /// written before rules were versioned. Kept separate from the terrain generator version.
    #[serde(default)]
    pub simulation_rules_version: u32,
    pub created_unix: u64,
    pub updated_unix: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playtime_ms: Option<u64>,
    /// A lobby-wide lesson preference. None identifies older/solo saves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiplayer_tutorial_enabled: Option<bool>,
    #[serde(skip)]
    pub config: Option<WorldConfig>,
    #[serde(skip)]
    pub legacy_source: Option<PathBuf>,
}
impl Deref for SaveHeader {
    type Target = SaveMeta;
    fn deref(&self) -> &SaveMeta {
        &self.meta
    }
}
impl DerefMut for SaveHeader {
    fn deref_mut(&mut self) -> &mut SaveMeta {
        &mut self.meta
    }
}
impl SaveHeader {
    pub fn for_game(game: &Game) -> Self {
        Self {
            meta: SaveMeta {
                version: FORMAT_VERSION,
                seed: game.config.seed,
                radius_voxels: game.config.radius_voxels,
                voxel_m: vi_core::units::WORLD_VOXEL_SIZE_M,
                ticks: game.completed_ticks(),
                time_s: game.time,
            },
            save_id: game.save_id.clone(),
            name: game.save_name.clone(),
            game_version: Some(vi_core::version::GAME_VERSION.to_string()),
            generation_version: Some(vi_core::version::GENERATION_VERSION.to_string()),
            simulation_rules_version: vi_core::determinism::SIMULATION_RULES_VERSION,
            created_unix: game.save_created_unix,
            updated_unix: file_time(),
            #[cfg(debug_assertions)]
            playtime_ms: Some(game.playtime.elapsed(std::time::Instant::now()).as_millis() as u64),
            #[cfg(not(debug_assertions))]
            playtime_ms: game.saved_playtime_ms,
            multiplayer_tutorial_enabled: game.multiplayer_tutorial_enabled,
            config: Some(game.config.clone()),
            legacy_source: game.legacy_save_source.clone(),
        }
    }
    fn from_legacy(mut meta: SaveMeta) -> Result<Self> {
        meta.version = FORMAT_VERSION;
        Ok(Self {
            meta,
            save_id: SaveId::new()?,
            name: "Прежняя Луна".into(),
            game_version: None,
            generation_version: None,
            simulation_rules_version: 0,
            created_unix: file_time(),
            updated_unix: file_time(),
            playtime_ms: None,
            multiplayer_tutorial_enabled: None,
            config: None,
            legacy_source: None,
        })
    }
    #[cfg(test)]
    pub fn matches(&self, config: &WorldConfig) -> bool {
        self.meta.matches(config) && self.config.as_ref().is_none_or(|c| c == config)
    }
    fn validate(&self) -> Result<()> {
        if !matches!(self.version, FORMAT_VERSION | RAIL_FORMAT_VERSION) {
            return Err(crate::save_container::Incompatible(format!(
                "Несовместимая версия формата: {}",
                self.version
            ))
            .into());
        }
        anyhow::ensure!(self.save_id.valid(), "Некорректный Save ID");
        anyhow::ensure!(
            !self.name.trim().is_empty() && self.name.chars().count() <= 128,
            "Некорректное имя сохранения"
        );
        anyhow::ensure!(
            self.voxel_m == vi_core::units::WORLD_VOXEL_SIZE_M,
            "Несовместимый размер вокселя"
        );
        if let Some(c) = &self.config {
            anyhow::ensure!(c.rules.valid(), "Invalid saved world rules");
            anyhow::ensure!(
                self.meta.matches(c),
                "Параметры мира не совпадают с заголовком"
            );
            let extent = 2 * (c.radius_voxels as u64 + c.margin_voxels as u64);
            anyhow::ensure!(
                c.radius_voxels > 0 && extent.div_ceil(32).saturating_pow(3) <= i32::MAX as u64,
                "Некорректный размер мира"
            );
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct SaveEntry {
    pub path: PathBuf,
    pub name: String,
    pub config: Option<WorldConfig>,
    pub header: Option<SaveHeader>,
    pub error: Option<String>,
    pub legacy: bool,
}

impl SaveEntry {
    /// Game version that created the world, if it was recorded.
    pub fn game_version(&self) -> Option<&str> {
        self.header.as_ref().and_then(|h| h.game_version.as_deref())
    }

    /// Generation the world was made with (recorded, or derived from the game version).
    pub fn generation_version(&self) -> Option<String> {
        vi_core::version::world_generation(
            self.header.as_ref().and_then(|h| h.generation_version.as_deref()),
            self.game_version(),
        )
    }

    /// Why the world cannot be started by this build (other generation), `None` when it can.
    /// Entries without a header (old imports) have no recorded version and are blocked.
    pub fn version_block(&self) -> Option<String> {
        vi_core::version::incompatibility_reason(
            self.header.as_ref().and_then(|h| h.generation_version.as_deref()),
            self.game_version(),
            vi_core::version::GENERATION_VERSION,
        )
    }
}

#[derive(Serialize, Deserialize)]
struct WorldState {
    time_s: f32,
    body: BodyState,
    grains: Vec<(Vec3, Vec3, MaterialId)>,
    sand_balls: Vec<(Vec3, Vec3, MaterialId, u32)>,
    meteors: Option<crate::meteors::MeteorSystem>,
}
#[derive(Serialize, Deserialize)]
struct PlayerState {
    player: PlayerSave,
    tools: ToolsSave,
    campaign: CampaignSave,
    parcels: Vec<RewardParcel>,
    building_levels: Vec<(MachineKind, u8)>,
    #[serde(default)]
    research: vi_machines::research::ResearchProgress,
    #[serde(default)]
    credit_progress: vi_machines::progression::CreditProgress,
    #[serde(default)]
    production: ProductionProgress,
    #[serde(default)]
    drone: crate::drone::Drone,
    #[serde(default = "initial_light_level")]
    light_cube: u8,
    #[serde(default)]
    light_cubes: Vec<crate::tools::LightCube>,
    #[serde(default)]
    tutorial: crate::tutorial::Tutorial,
    #[serde(default)]
    build_heading: Option<glam::Quat>,
    #[serde(default)]
    drill_vacuum: bool,
}

fn initial_light_level() -> u8 { 1 }

#[derive(Serialize, Deserialize)]
struct RailMachineSection<M, R> {
    machines: M,
    rails: R,
}

pub fn encode(header: &SaveHeader, state: &SaveState) -> Result<Vec<u8>> {
    header.validate()?;
    let version = if state.rails.is_empty() { FORMAT_VERSION } else { RAIL_FORMAT_VERSION };
    let mut header = header.clone();
    header.version = version;
    let config = header
        .config
        .as_ref()
        .context("Нет параметров генерации мира")?;
    anyhow::ensure!(
        state.edits.is_empty() || state.svdag.is_none(),
        "ambiguous voxel data"
    );
    let generated;
    let dag = if let Some(dag) = &state.svdag {
        dag.as_ref()
    } else {
        generated = vi_world::svdag::Svdag::encode(&state.edits)?;
        &generated
    };
    dag.validate((config.world_chunks(32) as usize).pow(3))?;
    // Borrow the large machine/world state; the container owns compressed sections after encoding.
    #[derive(Serialize)]
    struct WorldRef<'a> {
        time_s: f32,
        body: &'a BodyState,
        grains: &'a [(Vec3, Vec3, MaterialId)],
        sand_balls: &'a [(Vec3, Vec3, MaterialId, u32)],
        meteors: &'a Option<crate::meteors::MeteorSystem>,
    }
    #[derive(Serialize)]
    struct PlayerRef<'a> {
        player: &'a PlayerSave,
        tools: &'a ToolsSave,
        campaign: &'a CampaignSave,
        parcels: &'a [RewardParcel],
        building_levels: Vec<(MachineKind, u8)>,
        research: &'a vi_machines::research::ResearchProgress,
        credit_progress: &'a vi_machines::progression::CreditProgress,
        production: &'a ProductionProgress,
        drone: &'a crate::drone::Drone,
        light_cube: u8,
        light_cubes: &'a [crate::tools::LightCube],
        tutorial: &'a crate::tutorial::Tutorial,
        build_heading: Option<glam::Quat>,
        drill_vacuum: bool,
    }
    let mut levels: Vec<_> = state
        .campaign
        .building_levels
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();
    levels.sort_by_key(|(kind, _)| MachineKind::ALL.iter().position(|k| k == kind));
    let machine_section = if version == RAIL_FORMAT_VERSION {
        serde_json::to_vec(&RailMachineSection { machines: &state.machines, rails: &state.rails })?
    } else {
        serde_json::to_vec(&state.machines)?
    };
    crate::save_container::encode(
        version,
        &serde_json::to_vec(&header)?,
        &[
            serde_json::to_vec(config)?,
            dag.to_bytes(),
            machine_section,
            serde_json::to_vec(&WorldRef {
                time_s: state.time_s,
                body: &state.body,
                grains: &state.grains,
                sand_balls: &state.sand_balls,
                meteors: &state.meteors,
            })?,
            serde_json::to_vec(&PlayerRef {
                player: &state.player,
                tools: &state.tools,
                campaign: &state.campaign,
                parcels: &state.campaign.parcels,
                building_levels: levels,
                research: &state.campaign.research,
                credit_progress: &state.campaign.credit_progress,
                production: &state.campaign.production,
                drone: &state.tools.drone,
                light_cube: state.campaign.light_cube,
                light_cubes: &state.tools.light_cubes,
                tutorial: &state.tutorial,
                build_heading: state.tools.build_heading,
                drill_vacuum: state.campaign.drill_vacuum,
            })?,
        ],
    )
}

pub fn decode(bytes: &[u8]) -> Result<(SaveHeader, SaveState)> {
    if !bytes.starts_with(crate::save_container::MAGIC) {
        let (meta, state) = decode_legacy(bytes)?;
        return Ok((SaveHeader::from_legacy(meta)?, state));
    }
    decode_document(crate::save_container::decode(bytes)?)
}

#[cfg(any(test, vi_eos))]
pub fn prepare_lobby_game(
    bytes: &[u8],
    materials: std::sync::Arc<vi_core::MaterialRegistry>,
) -> Result<Game> {
    // Lobby peers only exchange the sectioned format. Apply a total expansion
    // budget across all sections before decoding their payloads.
    let (header, state) =
        decode_document(crate::save_container::decode_bounded(bytes, 256 * 1024 * 1024)?)?;
    check_generation(&header)?;
    restore_game(header, state, None, materials)
}

fn decode_document(doc: crate::save_container::Document) -> Result<(SaveHeader, SaveState)> {
    let mut header: SaveHeader = serde_json::from_slice(&doc.header)?;
    anyhow::ensure!(header.version == doc.version, "inconsistent save version");
    let config: WorldConfig = serde_json::from_slice(&doc.sections[0])?;
    header.config = Some(config.clone());
    header.validate()?;
    let dag = vi_world::svdag::Svdag::from_bytes(
        &doc.sections[1],
        (config.world_chunks(32) as usize).pow(3),
    )?;
    let (machines, rails) = if doc.version == RAIL_FORMAT_VERSION {
        let section: RailMachineSection<MachinesSave, RailSave> =
            serde_json::from_slice(&doc.sections[2])?;
        (section.machines, section.rails)
    } else {
        (serde_json::from_slice(&doc.sections[2])?, RailSave::default())
    };
    let world: WorldState = serde_json::from_slice(&doc.sections[3])?;
    let mut player: PlayerState = serde_json::from_slice(&doc.sections[4])?;
    anyhow::ensure!(
        world.time_s == header.time_s,
        "Время мира не совпадает с заголовком"
    );
    player.campaign.parcels = player.parcels;
    player.campaign.building_levels = player.building_levels.into_iter().collect();
    player.campaign.research = player.research;
    player.campaign.credit_progress = player.credit_progress;
    player.campaign.production = player.production;
    player.tools.drone = player.drone;
    player.campaign.light_cube = player.light_cube;
    player.tools.light_cubes = player.light_cubes;
    player.tools.build_heading = player.build_heading;
    player.campaign.drill_vacuum = player.drill_vacuum;
    Ok((
        header,
        SaveState {
            edits: Vec::new(),
            svdag: Some(std::sync::Arc::new(dag)),
            machines,
            rails,
            body: world.body,
            grains: world.grains,
            sand_balls: world.sand_balls,
            meteors: world.meteors,
            campaign: player.campaign,
            player: player.player,
            tools: player.tools,
            time_s: world.time_s,
            tutorial: player.tutorial,
        },
    ))
}

pub fn read(path: &Path) -> Result<(SaveHeader, SaveState)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.starts_with(crate::save_container::MAGIC) {
        decode(&bytes)
    } else {
        decode(&zstd::decode_all(&bytes[..])?)
    }
}

pub fn read_header(path: &Path) -> Result<SaveHeader> {
    let (version, bytes) = crate::save_container::read_header(path)?;
    let mut header: SaveHeader = serde_json::from_slice(&bytes)?;
    anyhow::ensure!(header.version == version, "inconsistent save version");
    header.config = Some(serde_json::from_slice(
        &crate::save_container::read_configuration(path)?,
    )?);
    header.validate()?;
    Ok(header)
}

pub fn write(dir: &Path, header: &SaveHeader, state: &SaveState) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let bytes = encode(header, state)?;
    let path = dir.join(STATE_FILE);
    let tmp = dir.join("world.sav.tmp");
    let backup = dir.join("world.sav.bak");
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    if path.exists() {
        if read(&path).is_ok() {
            std::fs::rename(&path, &backup).context("retaining previous save")?;
        } else {
            std::fs::rename(
                &path,
                dir.join(format!("world-corrupt-{}.sav", SaveId::new()?.0)),
            )?;
        }
    }
    if let Err(error) = std::fs::rename(&tmp, &path) {
        if !path.exists() && backup.exists() {
            let _ = std::fs::rename(&backup, &path);
        }
        return Err(error).context("publishing world.sav");
    }
    if let Some(source) = header.legacy_source.as_ref().filter(|p| p.is_file()) {
        // Retain the old bytes, but stop presenting the already imported seed directory as a new game.
        if let Err(error) = std::fs::rename(source, source.with_extension("bin.imported")) {
            log::warn!("save imported, but preserving its source name failed: {error}");
        }
    }
    log::info!("saved {} ({} KiB)", path.display(), bytes.len() / 1024);
    Ok(())
}

pub fn list_saves(root: &Path) -> Result<Vec<SaveEntry>> {
    if !root.exists() {
        return Ok(Vec::new());
    }
    let remembered = root
        .parent()
        .and_then(|p| vi_core::assets::load_ron::<WorldConfig>(&p.join("moon.ron")).ok());
    let mut entries = Vec::new();
    for dir in std::fs::read_dir(root)? {
        let dir = dir?;
        if !dir.file_type()?.is_dir() {
            continue;
        }
        let path = dir.path().join(STATE_FILE);
        let backup = dir.path().join("world.sav.bak");
        if path.exists() || backup.exists() {
            let header = read_header(&path).or_else(|error| {
                if error.is::<crate::save_container::Incompatible>() {
                    Err(error)
                } else {
                    read_header(&backup)
                }
            });
            let (name, config, header, error) = match header {
                Ok(h) => (h.name.clone(), h.config.clone(), Some(h), None),
                Err(e) => (
                    dir.file_name().to_string_lossy().into_owned(),
                    None,
                    None,
                    Some(format!("{e:#}")),
                ),
            };
            entries.push(SaveEntry {
                path,
                name,
                config,
                header,
                error,
                legacy: false,
            });
        } else {
            let path = dir.path().join(LEGACY_STATE_FILE);
            if !path.is_file() {
                continue;
            }
            let meta = vi_core::assets::load_ron::<SaveMeta>(&dir.path().join(META_FILE));
            let config = meta
                .as_ref()
                .ok()
                .and_then(|m| remembered.as_ref().filter(|c| m.matches(c)))
                .cloned();
            let error=config.is_none().then(||"В старом сохранении нет полных параметров генерации; moon.ron для этого мира не найден".into());
            entries.push(SaveEntry {
                path,
                name: format!("Прежняя Луна {}", meta.as_ref().map_or(0, |m| m.seed)),
                config,
                header: None,
                error,
                legacy: true,
            });
        }
    }
    entries.sort_by(|a, b| {
        b.header
            .as_ref()
            .map_or(0, |h| h.updated_unix)
            .cmp(&a.header.as_ref().map_or(0, |h| h.updated_unix))
            .then(a.name.cmp(&b.name))
    });
    let mut ids = std::collections::HashMap::<String, usize>::new();
    for entry in &entries {
        if let Some(h) = &entry.header {
            *ids.entry(h.save_id.0.clone()).or_default() += 1;
        }
    }
    for entry in &mut entries {
        if entry.header.as_ref().is_some_and(|h| ids[&h.save_id.0] > 1) {
            entry.error=Some("Найдены разные файлы с одним Save ID; загрузка заблокирована, чтобы не перезаписать другое прохождение".into());
        }
    }
    Ok(entries)
}

/// Removes one catalog entry without allowing its path to escape the save root.
pub fn delete_save(root: &Path, entry: &SaveEntry) -> Result<()> {
    let file_name = entry.path.file_name().and_then(|name| name.to_str());
    anyhow::ensure!(
        matches!(file_name, Some(STATE_FILE | LEGACY_STATE_FILE)),
        "Некорректный путь сохранения"
    );
    let expected_root = std::fs::canonicalize(root).context("opening the save directory")?;
    let save_dir = entry
        .path
        .parent()
        .context("save file has no parent directory")?;
    let save_dir = std::fs::canonicalize(save_dir).context("opening the save folder")?;
    anyhow::ensure!(
        save_dir.parent() == Some(expected_root.as_path()) && save_dir.is_dir(),
        "Сохранение находится вне каталога сохранений"
    );
    std::fs::remove_dir_all(&save_dir).context("removing the save folder")
}

pub fn load_game(
    entry: &SaveEntry,
    materials: std::sync::Arc<vi_core::MaterialRegistry>,
) -> Result<Game> {
    load_game_with_rules(entry, materials, None)
}

pub(crate) fn load_game_with_rules(entry: &SaveEntry, materials: std::sync::Arc<vi_core::MaterialRegistry>,
    rules: Option<vi_core::config::WorldRules>) -> Result<Game> {
    anyhow::ensure!(
        entry.error.is_none(),
        "{}",
        entry.error.as_deref().unwrap_or("")
    );
    if let Some(reason) = entry.version_block() {
        anyhow::bail!("Мир недоступен: {reason}");
    }
    let (mut header, state) = read(&entry.path).or_else(|primary| {
        if entry.legacy || primary.is::<crate::save_container::Incompatible>() {
            return Err(primary);
        }
        read(&entry.path.with_extension("sav.bak")).context(format!("{primary:#}"))
    })?;
    if entry.legacy {
        header.config = entry.config.clone();
    }
    if let Some(rules) = rules {
        header.config.as_mut().context("No world configuration")?.rules = rules;
    }
    header.validate()?;
    // Re-check against the freshly read header: the catalog entry may be stale.
    check_generation(&header)?;
    let source = entry.legacy.then(|| entry.path.clone());
    restore_game(header, state, source, materials)
}

/// Change only the transferred copy of a selected modern save. The host and guests restore
/// identical bytes; the original save on disk is untouched until normal saving/autosave.
#[cfg(test)]
pub(crate) fn rewrite_lobby_rules(bytes: &[u8], rules: vi_core::config::WorldRules) -> Result<Vec<u8>> {
    rewrite_lobby_settings(bytes, Some(rules), None)
}

/// The selected file is not changed. Its optional tutorial preference belongs
/// to the verified transferred world image, not a local client setting.
#[cfg(any(test, vi_eos))]
pub(crate) fn rewrite_lobby_settings(bytes: &[u8], rules: Option<vi_core::config::WorldRules>, tutorial: Option<bool>) -> Result<Vec<u8>> {
    let (mut header, state) = decode(bytes)?;
    if let Some(rules) = rules { header.config.as_mut().context("No world configuration")?.rules = rules; }
    if let Some(enabled) = tutorial { header.multiplayer_tutorial_enabled = Some(enabled); }
    encode(&header, &state)
}

fn check_generation(header: &SaveHeader) -> Result<()> {
    if let Some(reason) = vi_core::version::incompatibility_reason(
        header.generation_version.as_deref(),
        header.game_version.as_deref(),
        vi_core::version::GENERATION_VERSION,
    ) {
        anyhow::bail!("Мир недоступен: {reason}");
    }
    Ok(())
}

fn restore_game(
    header: SaveHeader,
    state: SaveState,
    legacy_source: Option<PathBuf>,
    materials: std::sync::Arc<vi_core::MaterialRegistry>,
) -> Result<Game> {
    let config = header
        .config
        .clone()
        .context("Нет параметров генерации мира")?;
    let mut game = Game::new(config, materials)?;
    game.save_id = header.save_id;
    game.save_name = header.name;
    game.save_created_unix = header.created_unix;
    #[cfg(debug_assertions)]
    { game.playtime = crate::game::Playtime::from_elapsed(std::time::Duration::from_millis(
        header.playtime_ms.unwrap_or_default(),
    )); }
    #[cfg(not(debug_assertions))]
    { game.saved_playtime_ms = header.playtime_ms; }
    game.legacy_save_source = legacy_source;
    game.multiplayer_tutorial_enabled = header.multiplayer_tutorial_enabled;
    game.apply_save(state)?;
    game.tick_count = header.meta.ticks;
    Ok(game)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::IVec3;
    use vi_world::test_util::{load_config, load_materials};

    fn save(game: &mut Game, root: &Path) -> PathBuf {
        let (dir, header, state) = game
            .begin_save(root)
            .unwrap()
            .try_finish()
            .unwrap()
            .ok()
            .unwrap();
        write(&dir, &header, &state).unwrap();
        dir.join(STATE_FILE)
    }

    #[test]
    fn monorail_save_restores_a_loaded_travelling_cart() {
        use vi_machines::rail::{RailBuild, RailCartPhase, RailLane};

        let config = load_config(256);
        let materials = load_materials();
        let mut game = Game::new(config.clone(), materials.clone()).unwrap();
        let (source, sink, section) = crate::scenarios::build_monorail(&mut game).unwrap();
        assert!(game.machines.rails().carts().is_empty());
        let material = materials.require("regolith").unwrap();
        assert_eq!(game.machines.inventory_add(source, material, 64, &materials), 64);
        let cargo_mass = |game: &Game| {
            game.machines.cargo(game.world.materials()).iter().map(|cargo| cargo.mass_kg).sum::<f64>()
        };
        let original_mass = cargo_mass(&game);
        assert!(original_mass > 0.0);
        let distance_m = game.machines.rails().sections()[0].path.len_m() * 0.5;
        crate::scenarios::place_monorail(&mut game, RailBuild::Cart {
            section, distance_m, lane: RailLane::Lower,
        }).unwrap();
        let mut reached_midpoint = false;
        for _ in 0..300 {
            game.machines.tick(&mut game.world);
            let cart = &game.machines.rails().carts()[0];
            if matches!(cart.phase, RailCartPhase::Travelling) && cart.lane == RailLane::Upper && cart.distance_m >= distance_m && !cart.cargo.is_empty() {
                reached_midpoint = true;
                break;
            }
        }
        assert!(reached_midpoint, "the loaded cart must travel to the midpoint");
        assert_eq!(game.machines.rails().carts()[0].cargo.get(&material), Some(&64));
        assert!((cargo_mass(&game) - original_mass).abs() < 1e-9);

        let (_, header, state) = game.begin_save(Path::new("")).unwrap()
            .try_finish().unwrap().ok().unwrap();
        let bytes = encode(&header, &state).unwrap();
        assert_eq!(crate::save_container::decode(&bytes).unwrap().version, RAIL_FORMAT_VERSION);
        let (header, state) = decode(&bytes).unwrap();
        assert_eq!(header.version, RAIL_FORMAT_VERSION);
        let rail_state = serde_json::to_value(&state.rails).unwrap();
        let mut restored = Game::new(config, materials).unwrap();
        restored.apply_save(state).unwrap();
        assert_eq!(serde_json::to_value(restored.machines.rails_save()).unwrap(), rail_state);
        for _ in 0..420 {
            restored.machines.tick(&mut restored.world);
        }
        assert!((cargo_mass(&restored) - original_mass).abs() < 1e-9);
        assert_eq!(restored.machines.inventory_take(sink, material, 65), 64);
        assert_eq!(restored.machines.inventory_take(source, material, 65), 0);
    }

    #[test]
    fn same_seed_games_are_independent_and_files_restore_full_config_and_air() {
        let root =
            std::env::temp_dir().join(format!("vi-catalog-{}", SaveId::new().unwrap().as_str()));
        let materials = load_materials();
        let mut config = load_config(64);
        config.seed = 4242;
        config.terrain.hills_amplitude = 0.0097;
        config.terrain.craters.pop();
        let mut first = Game::new(config.clone(), materials.clone()).unwrap();
        first.save_name = "Первая".into();
        let mut second = Game::new(config.clone(), materials.clone()).unwrap();
        second.save_name = "Вторая".into();
        assert_ne!(first.save_id, second.save_id);
        let p = (0..64)
            .map(|y| first.world.center().as_ivec3() + IVec3::Y * y)
            .find(|&p| first.world.get(p) != vi_core::AIR)
            .unwrap();
        let before = second.world.get(p);
        assert_ne!(before, vi_core::AIR);
        first.world.set(p, vi_core::AIR);
        first.time = 123.0;
        #[cfg(debug_assertions)]
        { first.playtime = crate::game::Playtime::from_elapsed(std::time::Duration::from_millis(3_661_250)); }
        first.player.pitch = 0.42;
        let material = materials.require("regolith").unwrap();
        first.tools.backpack.insert(material, 42);
        first.world.launch_grain(
            (first.world.center() + glam::Vec3::Y * 100.0)
                .floor()
                .as_ivec3(),
            material,
            glam::Vec3::X * 3.0,
        );
        first.meteors.spawn_random(&first.world, 0);
        first.world.body_mut().tick(37.0);
        let meteors = serde_json::to_vec(&first.meteors).unwrap();
        let sky = serde_json::to_vec(&first.world.body().save_state()).unwrap();
        let grains = first.world.export_individual_grains();
        let first_path = save(&mut first, &root);
        save(&mut second, &root);
        let entries = list_saves(&root).unwrap();
        assert_eq!(entries.len(), 2);
        let a = entries.iter().find(|e| e.name == "Первая").unwrap();
        let b = entries.iter().find(|e| e.name == "Вторая").unwrap();
        let restored = load_game(a, materials.clone()).unwrap();
        let untouched = load_game(b, materials).unwrap();
        assert_eq!(restored.save_id, first.save_id);
        assert_eq!(restored.config, config);
        assert_eq!(restored.world.get(p), vi_core::AIR);
        assert_eq!(untouched.world.get(p), before);
        assert_eq!(restored.tools.backpack.get(&material), Some(&42));
        assert_eq!(restored.player.pitch, 0.42);
        assert_eq!(restored.time, 123.0);
        #[cfg(debug_assertions)]
        {
            assert_eq!(a.header.as_ref().unwrap().playtime_ms, Some(3_661_250));
            assert_eq!(restored.playtime.elapsed(std::time::Instant::now()).as_millis(), 3_661_250);
            assert!(untouched.playtime.elapsed(std::time::Instant::now()).is_zero());
        }
        assert_eq!(restored.world.export_individual_grains(), grains);
        assert_eq!(serde_json::to_vec(&restored.meteors).unwrap(), meteors);
        assert_eq!(
            serde_json::to_vec(&restored.world.body().save_state()).unwrap(),
            sky
        );
        let header = read_header(&first_path).unwrap();
        assert_eq!(header.config.as_ref(), Some(&config));
        assert!(!root.join("moon.ron").exists());
        assert!(!first_path.parent().unwrap().join("meta.ron").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn corrupt_primary_recovers_previous_generation_without_destroying_it() {
        let root =
            std::env::temp_dir().join(format!("vi-backup-{}", SaveId::new().unwrap().as_str()));
        let materials = load_materials();
        let mut game = Game::new(load_config(64), materials.clone()).unwrap();
        game.time = 12.0;
        let path = save(&mut game, &root);
        game.time = 42.0;
        save(&mut game, &root);
        let backup = path.with_extension("sav.bak");
        let preserved = std::fs::read(&backup).unwrap();
        let mut broken = std::fs::read(&path).unwrap();
        let i = broken.len() - 1;
        broken[i] ^= 255;
        std::fs::write(&path, &broken).unwrap();
        let entry = list_saves(&root).unwrap().remove(0);
        let mut recovered = load_game(&entry, materials).unwrap();
        assert_eq!(recovered.time, 12.0);
        assert_eq!(std::fs::read(&path).unwrap(), broken);
        assert_eq!(std::fs::read(&backup).unwrap(), preserved);
        save(&mut recovered, &root);
        assert_eq!(std::fs::read(&backup).unwrap(), preserved);
        assert_eq!(read(&path).unwrap().0.time_s, 12.0);
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Rewrites the header of the world file at `path` with `game_version`.
    fn stamp_version(path: &Path, game_version: Option<&str>, generation: Option<&str>) -> Vec<u8> {
        let doc = crate::save_container::decode(&std::fs::read(path).unwrap()).unwrap();
        let mut header: SaveHeader = serde_json::from_slice(&doc.header).unwrap();
        header.game_version = game_version.map(str::to_string);
        header.generation_version = generation.map(str::to_string);
        let sections: [Vec<u8>; 5] = doc.sections.try_into().unwrap();
        let bytes = crate::save_container::encode(doc.version, &serde_json::to_vec(&header).unwrap(), &sections).unwrap();
        std::fs::write(path, &bytes).unwrap();
        bytes
    }

    #[test]
    fn saved_header_records_the_game_version() {
        let root = std::env::temp_dir().join(format!("vi-version-{}", SaveId::new().unwrap().as_str()));
        let mut game = Game::new(load_config(64), load_materials()).unwrap();
        let path = save(&mut game, &root);
        assert_eq!(read(&path).unwrap().0.game_version.as_deref(), Some(vi_core::version::GAME_VERSION));
        let entry = list_saves(&root).unwrap().remove(0);
        assert_eq!(entry.game_version(), Some(vi_core::version::GAME_VERSION));
        assert!(entry.version_block().is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn same_generation_world_stays_available_and_other_generations_are_blocked() {
        use vi_core::version::GENERATION_VERSION as GEN;
        let root = std::env::temp_dir().join(format!("vi-blocked-{}", SaveId::new().unwrap().as_str()));
        let materials = load_materials();
        let mut game = Game::new(load_config(64), materials.clone()).unwrap();
        let path = save(&mut game, &root);
        save(&mut game, &root);
        let (major, minor, patch) = vi_core::version::parse_version(GEN).unwrap();

        // A later game patch with the same generation is compatible.
        stamp_version(&path, Some(&format!("{major}.{minor}.{}", patch + 99)), Some(GEN));
        let entry = list_saves(&root).unwrap().remove(0);
        assert!(entry.version_block().is_none());
        assert!(load_game(&entry, materials.clone()).is_ok());

        // Another generation (even a patch one) and a save without a version are blocked and
        // left untouched.
        let other = [Some(format!("{major}.{minor}.{}", patch + 1)), Some(format!("{major}.{}.0", minor + 1)), None];
        for stamped in other {
            let bytes = stamp_version(&path, stamped.as_deref(), stamped.as_deref());
            let entry = list_saves(&root).unwrap().remove(0);
            assert!(entry.error.is_none(), "the header stays readable");
            assert!(entry.version_block().is_some());
            assert!(load_game(&entry, materials.clone()).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn blocked_world_is_not_resumed_by_the_compatibility_entry_point() {
        let root = std::env::temp_dir().join(format!("vi-resume-{}", SaveId::new().unwrap().as_str()));
        let materials = load_materials();
        let config = load_config(64);
        let mut game = Game::new(config.clone(), materials.clone()).unwrap();
        let path = save(&mut game, &root);
        stamp_version(&path, Some("0.0.1"), Some("0.0.1"));
        let fresh = crate::save::new_or_loaded(config, materials, Some(&root)).unwrap();
        assert_ne!(fresh.save_id, game.save_id, "a new world is started instead of resuming the blocked one");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn header_without_game_version_field_reads_as_unknown() {
        let json = r#"{"version":6,"seed":1,"radius_voxels":64,"voxel_m":0.1,"ticks":0,"time_s":0.0,
            "save_id":"00000000000000000000000000000000","name":"x","generator_version":4,
            "created_unix":0,"updated_unix":0}"#;
        let header: SaveHeader = serde_json::from_str(json).unwrap();
        assert_eq!(header.playtime_ms, None);
        assert_eq!(header.game_version, None);
        assert_eq!(header.generation_version, None);
    }

    #[test]
    fn save_without_production_progress_loads_with_zero_counters() {
        let root = std::env::temp_dir().join(format!("vi-old-production-{}", SaveId::new().unwrap().as_str()));
        let mut game = Game::new(load_config(64), load_materials()).unwrap();
        let path = save(&mut game, &root);
        let doc = crate::save_container::decode(&std::fs::read(path).unwrap()).unwrap();
        let mut sections: [Vec<u8>; 5] = doc.sections.try_into().unwrap();
        let mut player: serde_json::Value = serde_json::from_slice(&sections[4]).unwrap();
        assert!(player.as_object_mut().unwrap().remove("production").is_some());
        sections[4] = serde_json::to_vec(&player).unwrap();
        let bytes = crate::save_container::encode(doc.version, &doc.header, &sections).unwrap();

        let (_, state) = decode(&bytes).unwrap();
        assert_eq!(state.campaign.production, ProductionProgress::default());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn save_without_generation_field_uses_game_major_minor() {
        let root = std::env::temp_dir().join(format!("vi-oldgen-{}", SaveId::new().unwrap().as_str()));
        let mut game = Game::new(load_config(64), load_materials()).unwrap();
        let path = save(&mut game, &root);
        let (major, minor, patch) = vi_core::version::parse_version(vi_core::version::GENERATION_VERSION).unwrap();
        let doc = crate::save_container::decode(&std::fs::read(&path).unwrap()).unwrap();
        let mut header: SaveHeader = serde_json::from_slice(&doc.header).unwrap();
        header.game_version = Some(format!("{major}.{minor}.4"));
        header.generation_version = None;
        let sections: [Vec<u8>; 5] = doc.sections.try_into().unwrap();
        let bytes = crate::save_container::encode(doc.version, &serde_json::to_vec(&header).unwrap(), &sections).unwrap();
        std::fs::write(&path, bytes).unwrap();
        let entry = list_saves(&root).unwrap().remove(0);
        assert_eq!(entry.generation_version().unwrap(), format!("{major}.{minor}.0"));
        // Compatible exactly when the current generation is x.y.0.
        assert_eq!(entry.version_block().is_none(), patch == 0);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_import_is_listed_but_blocked_without_a_version() {
        let base =
            std::env::temp_dir().join(format!("vi-legacy-{}", SaveId::new().unwrap().as_str()));
        let root = base.join("saves");
        let materials = load_materials();
        let config = load_config(64);
        let mut game = Game::new(config.clone(), materials.clone()).unwrap();
        game.time = 17.0;
        let (_, header, state) = game
            .begin_save(&root)
            .unwrap()
            .try_finish()
            .unwrap()
            .ok()
            .unwrap();
        let legacy = encode_legacy(&header.meta, &state).unwrap();
        let old = root.join(config.seed.to_string());
        std::fs::create_dir_all(&old).unwrap();
        let bytes = zstd::encode_all(&legacy[..], 3).unwrap();
        std::fs::write(old.join(LEGACY_STATE_FILE), &bytes).unwrap();
        let meta = SaveMeta {
            version: 5,
            ..header.meta
        };
        std::fs::write(old.join(META_FILE), ron::to_string(&meta).unwrap()).unwrap();
        std::fs::write(base.join("moon.ron"), ron::to_string(&config).unwrap()).unwrap();
        let entry = list_saves(&root).unwrap().remove(0);
        // Pre-versioning imports carry no game version, so they are listed but cannot be started.
        assert!(entry.legacy && entry.error.is_none());
        assert!(entry.version_block().is_some());
        assert!(load_game(&entry, materials).is_err());
        assert_eq!(std::fs::read(&old.join(LEGACY_STATE_FILE)).unwrap(), bytes);
        std::fs::remove_dir_all(base).unwrap();
    }
}
