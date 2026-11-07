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
    pub generator_version: u32,
    pub created_unix: u64,
    pub updated_unix: u64,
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
            generator_version: game.world.generator().version(),
            created_unix: game.save_created_unix,
            updated_unix: file_time(),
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
            generator_version: vi_world::generator::LEGACY_GENERATOR_VERSION,
            created_unix: file_time(),
            updated_unix: file_time(),
            config: None,
            legacy_source: None,
        })
    }
    #[cfg(test)]
    pub fn matches(&self, config: &WorldConfig) -> bool {
        self.meta.matches(config) && self.config.as_ref().is_none_or(|c| c == config)
    }
    fn validate(&self) -> Result<()> {
        if self.version != FORMAT_VERSION
            || ![
                vi_world::generator::LEGACY_GENERATOR_VERSION,
                vi_world::generator::PREVIOUS_GENERATOR_VERSION,
                vi_world::generator::CAVES_GENERATOR_VERSION,
                vi_world::generator::GENERATOR_VERSION,
            ]
                .contains(&self.generator_version)
        {
            return Err(crate::save_container::Incompatible(format!(
                "Несовместимые версии: формат {}, генератор {}",
                self.version, self.generator_version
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
    tutorial: crate::tutorial::Tutorial,
}

pub fn encode(header: &SaveHeader, state: &SaveState) -> Result<Vec<u8>> {
    header.validate()?;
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
        tutorial: &'a crate::tutorial::Tutorial,
    }
    let mut levels: Vec<_> = state
        .campaign
        .building_levels
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();
    levels.sort_by_key(|(kind, _)| MachineKind::ALL.iter().position(|k| k == kind));
    crate::save_container::encode(
        &serde_json::to_vec(header)?,
        &[
            serde_json::to_vec(config)?,
            dag.to_bytes(),
            serde_json::to_vec(&state.machines)?,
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
                tutorial: &state.tutorial,
            })?,
        ],
    )
}

pub fn decode(bytes: &[u8]) -> Result<(SaveHeader, SaveState)> {
    if !bytes.starts_with(crate::save_container::MAGIC) {
        let (meta, state) = decode_legacy(bytes)?;
        return Ok((SaveHeader::from_legacy(meta)?, state));
    }
    let doc = crate::save_container::decode(bytes)?;
    let mut header: SaveHeader = serde_json::from_slice(&doc.header)?;
    let config: WorldConfig = serde_json::from_slice(&doc.sections[0])?;
    header.config = Some(config.clone());
    header.validate()?;
    let dag = vi_world::svdag::Svdag::from_bytes(
        &doc.sections[1],
        (config.world_chunks(32) as usize).pow(3),
    )?;
    let machines: MachinesSave = serde_json::from_slice(&doc.sections[2])?;
    let world: WorldState = serde_json::from_slice(&doc.sections[3])?;
    let mut player: PlayerState = serde_json::from_slice(&doc.sections[4])?;
    anyhow::ensure!(
        world.time_s == header.time_s,
        "Время мира не совпадает с заголовком"
    );
    player.campaign.parcels = player.parcels;
    player.campaign.building_levels = player.building_levels.into_iter().collect();
    Ok((
        header,
        SaveState {
            edits: Vec::new(),
            svdag: Some(std::sync::Arc::new(dag)),
            machines,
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
    let mut header: SaveHeader =
        serde_json::from_slice(&crate::save_container::read_header(path)?)?;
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
    anyhow::ensure!(
        entry.error.is_none(),
        "{}",
        entry.error.as_deref().unwrap_or("")
    );
    let (mut header, state) = read(&entry.path).or_else(|primary| {
        if entry.legacy || primary.is::<crate::save_container::Incompatible>() {
            return Err(primary);
        }
        read(&entry.path.with_extension("sav.bak")).context(format!("{primary:#}"))
    })?;
    if entry.legacy {
        header.config = entry.config.clone();
    }
    header.validate()?;
    let config = header
        .config
        .clone()
        .context("Нет параметров генерации мира")?;
    let mut game = Game::new_with_generator(config, materials, header.generator_version)?;
    game.save_id = header.save_id;
    game.save_name = header.name;
    game.save_created_unix = header.created_unix;
    game.legacy_save_source = entry.legacy.then(|| entry.path.clone());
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

    #[test]
    fn old_crater_edits_keep_their_original_generator_on_resave() {
        use vi_world::generator::LEGACY_GENERATOR_VERSION;

        let root = std::env::temp_dir().join(format!("vi-old-crater-{}", SaveId::new().unwrap().as_str()));
        let materials = load_materials();
        let mut cfg = load_config(128);
        cfg.terrain.spawn_crater_radius_m = 5.0;
        cfg.terrain.spawn_crater_depth_m = 2.0;
        let mut game = Game::new_with_generator(cfg.clone(), materials.clone(), LEGACY_GENERATOR_VERSION).unwrap();
        let up = glam::Vec3::from_array(cfg.spawn_direction).normalize();
        let ground = game.world.generator().surface_radius(up);
        let carved = (game.world.center() + up * (ground - 4.0)).floor().as_ivec3();
        assert_ne!(game.world.get(carved), vi_core::AIR);
        game.world.set(carved, vi_core::AIR);
        let path = save(&mut game, &root);

        let entry = list_saves(&root).unwrap().remove(0);
        let mut restored = load_game(&entry, materials.clone()).unwrap();
        assert_eq!(restored.world.get(carved), vi_core::AIR);
        assert_eq!(restored.world.generator().surface_radius(up), ground);
        let modern = Game::new(cfg, materials).unwrap();
        assert_ne!(modern.world.generator().surface_radius(up), ground);
        assert_eq!(save(&mut restored, &root), path);
        assert_eq!(read(&path).unwrap().0.generator_version, LEGACY_GENERATOR_VERSION);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn future_generator_is_not_loaded_or_rewritten() {
        let root =
            std::env::temp_dir().join(format!("vi-future-{}", SaveId::new().unwrap().as_str()));
        let materials = load_materials();
        let mut game = Game::new(load_config(64), materials.clone()).unwrap();
        let path = save(&mut game, &root);
        save(&mut game, &root);
        let doc = crate::save_container::decode(&std::fs::read(&path).unwrap()).unwrap();
        let mut header: SaveHeader = serde_json::from_slice(&doc.header).unwrap();
        header.generator_version += 1;
        let sections: [Vec<u8>; 5] = doc.sections.try_into().unwrap();
        let bytes = crate::save_container::encode(&serde_json::to_vec(&header).unwrap(), &sections)
            .unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let entry = list_saves(&root).unwrap().remove(0);
        assert!(entry.error.is_some());
        assert!(load_game(&entry, materials).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_import_keeps_source_and_becomes_one_catalog_entry() {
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
        assert!(entry.legacy && entry.error.is_none());
        let mut restored = load_game(&entry, materials).unwrap();
        assert_eq!(restored.config, config);
        assert_eq!(restored.time, 17.0);
        save(&mut restored, &root);
        assert_eq!(
            std::fs::read(old.join("state.bin.imported")).unwrap(),
            bytes
        );
        let entries = list_saves(&root).unwrap();
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].legacy);
        std::fs::remove_dir_all(base).unwrap();
    }
}
