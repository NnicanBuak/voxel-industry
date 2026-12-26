use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Index into the material table. `0` is always air.
pub type MaterialId = u8;

/// Reserved id for empty space.
pub const AIR: MaterialId = 0;

/// Physical behaviour class of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum MaterialState {
    /// Empty space.
    Empty,
    /// Static rock; turns into its `fracture_product` when mined.
    Solid,
    /// Loose matter simulated by the granular automaton.
    Granular,
    /// Player-built structure: static, not mineable by tools.
    Machine,
}

/// Material entry as written in `materials.ron`.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct MaterialDesc {
    name: String,
    display_name: String,
    state: MaterialState,
    /// g/cm³.
    density: f32,
    /// Work units needed to break one voxel. Grows with depth.
    #[serde(default)]
    hardness: f32,
    /// Granular only: per-tick probability (0..1) of sliding diagonally when blocked below.
    #[serde(default)]
    repose: f32,
    /// Granular only: 0..1 resistance to sliding when laterally supported.
    #[serde(default)]
    cohesion: f32,
    /// Linear RGB albedo.
    color: [f32; 3],
    /// Solid only: granular material produced when this voxel is mined.
    #[serde(default)]
    fracture_product: Option<String>,
    /// Loose resource represented by one compressed voxel (three loose voxels).
    #[serde(default)]
    compressed_from: Option<String>,
    /// Sale price per voxel, credits.
    #[serde(default)]
    price: f32,
    /// Solid for physics and shadows but not drawn by the voxel renderer (building hulls,
    /// whose visible shape is drawn separately).
    #[serde(default)]
    invisible: bool,
    /// Solid only: work units that break one face bond between two voxels, defaults to
    /// [`DEFAULT_BOND_SHARE`] of `hardness`. Weaker bonds give larger chunks per strike.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bond_strength: Option<f32>,
    /// Solid only: 0..1 irregularity of crack surfaces; shapes chips, never the chunk/sand balance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    crack_roughness: Option<f32>,
}

/// Share of a voxel's hardness needed to break one of its face bonds when the material
/// sets no explicit `bond_strength`.
pub const DEFAULT_BOND_SHARE: f32 = 0.15;
/// Crack irregularity when the material sets no `crack_roughness`.
pub const DEFAULT_CRACK_ROUGHNESS: f32 = 0.35;

/// Add missing built-in recipes and tool materials, retaining every existing ID and user entry.
fn add_compression_materials(descs: &mut Vec<MaterialDesc>) -> Result<Vec<MaterialDesc>> {
    if descs.len() > 255 { bail!("too many materials: {} (max 255)", descs.len()); }
    let defaults: Vec<MaterialDesc> = ron::from_str(include_str!("../../../assets/materials.ron"))?;
    let mut added = Vec::new();
    for mut dense in defaults.iter().filter(|d| d.compressed_from.is_some()).cloned() {
        let source_name = dense.compressed_from.as_deref().unwrap();
        if descs.iter().any(|d| d.compressed_from.as_deref() == Some(source_name)) { continue; }
        let Some(source) = descs.iter().find(|d| d.name == source_name) else { continue };
        if source.state != MaterialState::Granular { continue; }
        if descs.iter().any(|d| d.name == dense.name) {
            log::warn!("custom material '{}' prevents adding the built-in compression recipe for '{}'", dense.name, source_name);
            continue;
        }
        if descs.len() == 255 {
            log::warn!("no free material IDs for the remaining compression recipes");
            break;
        }
        // Respect custom source densities and prices so compression conserves mass and value.
        dense.density = source.density * 3.0;
        dense.price = source.price * 3.0;
        descs.push(dense.clone());
        added.push(dense);
    }
    // Old editable material tables need the new tool colour too. Append after migrated
    // compression entries so IDs previously assigned by those migrations remain stable.
    for name in ["light_cube_green", "drone_orange"] {
        if descs.len() < 255 && descs.iter().any(|d| d.name == "glow") && !descs.iter().any(|d| d.name == name) {
            if let Some(tool) = defaults.iter().find(|d| d.name == name) {
                descs.push(tool.clone());
                added.push(tool.clone());
            }
        }
    }
    Ok(added)
}

/// Insert migrated entries without rewriting user entries or their comments.
fn append_migrated_entries(text: &str, added: &[MaterialDesc]) -> Result<String> {
    let close = text.rfind(']').context("materials list has no closing bracket")?;
    let entries = added.iter().map(ron::ser::to_string).collect::<std::result::Result<Vec<_>, _>>()?.join(",\n");
    for prefix in ["\n", ",\n"] {
        let candidate = format!("{}{prefix}{entries},\n{}", &text[..close], &text[close..]);
        if let Ok(parsed) = ron::from_str::<Vec<MaterialDesc>>(&candidate) {
            if parsed.len() >= added.len() && parsed[parsed.len() - added.len()..].iter().zip(added).all(|(a, b)| a.name == b.name) {
                return Ok(candidate);
            }
        }
    }
    bail!("cannot safely append built-in materials to the existing materials list")
}

/// Persist appended IDs atomically when possible; a failure leaves the existing file intact.
fn write_migrated_materials(path: &Path, text: &str, original: &str) -> Result<()> {
    use std::io::Write;
    let name = path.file_name().context("materials path has no filename")?.to_string_lossy();
    let parent = path.parent().context("materials path has no parent")?;
    let mut attempt = 0u32;
    loop {
        let temp = parent.join(format!(".{name}.migration-{}-{attempt}.tmp", std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(mut file) => {
                let result = (|| -> std::io::Result<()> {
                    file.write_all(text.as_bytes())?;
                    file.sync_all()?;
                    drop(file);
                    if std::fs::read(path)? != original.as_bytes() {
                        return Err(std::io::Error::other("materials file changed during migration"));
                    }
                    std::fs::rename(&temp, path)
                })();
                if let Err(error) = result { let _ = std::fs::remove_file(&temp); return Err(error).context("persisting migrated materials IDs"); }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && attempt < 100 => attempt += 1,
            Err(error) => return Err(error).context("creating temporary materials migration file"),
        }
    }
}

/// Shared procedural surface pattern of a material. One pattern per material, never per voxel:
/// the renderer evaluates it from world position, so it is identical across chunks and LODs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceLook {
    /// Flat albedo (plus the generic natural-ground mottling for loose and solid rock).
    Plain,
    /// Detailed rock: grain, mineral veins, cracks, micro colour and normal variation.
    Stone,
    /// Translucent ice with procedural bubbles, cracks and cloudy veins in its volume.
    Ice,
    /// Rock with veins and crystals that emit light.
    GlowOre,
}

impl SurfaceLook {
    /// Pattern id written to the GPU material table (0 = plain), see `material_detail.wgsl`.
    pub fn gpu_id(self) -> u32 {
        match self { Self::Plain => 0, Self::Stone => 1, Self::Ice => 2, Self::GlowOre => 3 }
    }

    /// Built-in assignment by material name, so older `materials.ron` files pick it up too.
    fn of(name: &str, state: MaterialState) -> Self {
        if state != MaterialState::Solid { return Self::Plain; }
        match name {
            "breccia" | "anorthosite" | "basalt" | "ilmenite" | "peridotite" => Self::Stone,
            "ice" => Self::Ice,
            "kreep_ore" => Self::GlowOre,
            _ => Self::Plain,
        }
    }
}

/// Resolved material definition.
#[derive(Clone, Debug)]
pub struct Material {
    pub id: MaterialId,
    pub name: String,
    pub display_name: String,
    pub state: MaterialState,
    pub density: f32,
    pub hardness: f32,
    pub repose: f32,
    pub cohesion: f32,
    pub color: [f32; 3],
    /// Material left after mining; `AIR` means the voxel is destroyed.
    pub fracture_product: MaterialId,
    pub price: f32,
    pub invisible: bool,
    /// Work units that break one face bond of this solid; 0 for non-solids.
    pub bond_strength: f32,
    /// 0..1 irregularity of crack surfaces.
    pub crack_roughness: f32,
    /// Procedural surface pattern the renderer applies.
    pub look: SurfaceLook,
}

/// Immutable table of all materials, indexed by [`MaterialId`].
#[derive(Debug)]
pub struct MaterialRegistry {
    materials: Vec<Material>,
    by_name: HashMap<String, MaterialId>,
    granular: [bool; 256],
    compressed: [MaterialId; 256],
    compressed_from: [MaterialId; 256],
}

impl MaterialRegistry {
    /// Loads `materials.ron`. Appends missing built-in compression entries when possible,
    /// preserving the original entries and IDs. Air is inserted implicitly as id 0.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_writer(path, write_migrated_materials)
    }

    fn load_with_writer(path: &Path, write: impl FnOnce(&Path, &str, &str) -> Result<()>) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut descs: Vec<MaterialDesc> = ron::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let added = add_compression_materials(&mut descs)?;
        if !added.is_empty() {
            let registry = Self::from_ron_str(&text)?;
            let result = append_migrated_entries(&text, &added).and_then(|migrated| {
                // Verify the complete registry before replacing the user's file.
                Self::from_ron_str(&migrated)?;
                write(path, &migrated, &text)
            });
            if let Err(error) = result {
                log::warn!("could not persist built-in materials in {}: {error:#}; using in-memory IDs. Changing the original material list may invalidate these IDs in saves", path.display());
            }
            return Ok(registry);
        }
        Self::from_ron_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Parses a RON list, supplementing any missing built-in compression entries in memory.
    pub fn from_ron_str(text: &str) -> Result<Self> {
        let mut descs: Vec<MaterialDesc> = ron::from_str(text)?;
        add_compression_materials(&mut descs)?;
        if descs.len() > 255 {
            bail!("too many materials: {} (max 255)", descs.len());
        }

        let mut by_name = HashMap::new();
        by_name.insert("air".to_string(), AIR);
        for (i, desc) in descs.iter().enumerate() {
            if by_name
                .insert(desc.name.clone(), (i + 1) as MaterialId)
                .is_some()
            {
                bail!("duplicate material name '{}'", desc.name);
            }
        }

        let mut materials = vec![Material {
            id: AIR,
            name: "air".into(),
            display_name: "Air".into(),
            state: MaterialState::Empty,
            density: 0.0,
            hardness: 0.0,
            repose: 0.0,
            cohesion: 0.0,
            color: [0.0; 3],
            fracture_product: AIR,
            price: 0.0,
            invisible: true,
            bond_strength: 0.0,
            crack_roughness: 0.0,
            look: SurfaceLook::Plain,
        }];
        let mut granular = [false; 256];
        let mut compressed = [AIR; 256];
        let mut compressed_from = [AIR; 256];

        for (i, desc) in descs.into_iter().enumerate() {
            let id = (i + 1) as MaterialId;
            let fracture_product = match (&desc.fracture_product, desc.state) {
                (Some(name), _) => *by_name.get(name).with_context(|| {
                    format!(
                        "material '{}': unknown fracture_product '{}'",
                        desc.name, name
                    )
                })?,
                (None, MaterialState::Granular) => id,
                (None, _) => AIR,
            };
            if let Some(ref source) = desc.compressed_from {
                let source_id = *by_name.get(source).with_context(|| format!("unknown compressed source {source}"))?;
                if source_id == AIR || compressed[source_id as usize] != AIR { bail!("invalid or duplicate compressed source {source}"); }
                compressed[source_id as usize] = id;
                compressed_from[id as usize] = source_id;
            }
            granular[id as usize] = desc.state == MaterialState::Granular;
            let solid = desc.state == MaterialState::Solid;
            let bond_strength = if solid { desc.bond_strength.unwrap_or(desc.hardness * DEFAULT_BOND_SHARE).max(0.01) } else { 0.0 };
            let crack_roughness = desc.crack_roughness.unwrap_or(DEFAULT_CRACK_ROUGHNESS).clamp(0.0, 1.0);
            let (desc_name, desc_state) = (desc.name.clone(), desc.state);
            materials.push(Material {
                id,
                name: desc.name,
                display_name: desc.display_name,
                state: desc.state,
                density: desc.density,
                hardness: desc.hardness,
                repose: desc.repose.clamp(0.0, 1.0),
                cohesion: desc.cohesion.clamp(0.0, 1.0),
                color: desc.color,
                fracture_product,
                price: desc.price,
                invisible: desc.invisible,
                bond_strength,
                crack_roughness,
                look: SurfaceLook::of(&desc_name, desc_state),
            });
        }

        Ok(Self {
            materials,
            by_name,
            granular,
            compressed,
            compressed_from,
        })
    }

    /// Material by id; unknown ids resolve to air.
    #[inline]
    pub fn get(&self, id: MaterialId) -> &Material {
        self.materials
            .get(id as usize)
            .unwrap_or(&self.materials[0])
    }

    /// Looks up a material id by its `name`.
    pub fn id(&self, name: &str) -> Option<MaterialId> {
        self.by_name.get(name).copied()
    }

    /// Canonical user-facing label for a material key, with the original key
    /// as a fallback for missing/custom configuration entries.
    pub fn display_name_for_key<'a>(&'a self, name: &'a str) -> &'a str {
        self.id(name).map_or(name, |id| self.get(id).display_name.as_str())
    }

    /// Like [`Self::id`] but fails with a readable error.
    pub fn require(&self, name: &str) -> Result<MaterialId> {
        self.id(name)
            .with_context(|| format!("material '{name}' is not defined in materials.ron"))
    }

    #[inline]
    pub fn is_granular(&self, id: MaterialId) -> bool {
        self.granular[id as usize]
    }

    #[inline]
    pub fn is_machine(&self, id: MaterialId) -> bool {
        self.get(id).state == MaterialState::Machine
    }

    /// Compressed form of loose material, if defined.
    pub fn compressed(&self, id: MaterialId) -> Option<MaterialId> {
        (self.compressed[id as usize] != AIR).then_some(self.compressed[id as usize])
    }

    /// Loose material contained in a compressed voxel, if defined.
    pub fn compressed_from(&self, id: MaterialId) -> Option<MaterialId> {
        (self.compressed_from[id as usize] != AIR).then_some(self.compressed_from[id as usize])
    }

    /// Number of materials including air.
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Material> {
        self.materials.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_keys_resolve_to_the_registry_display_names() {
        let registry = MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        for material in registry.iter() {
            assert_eq!(registry.display_name_for_key(&material.name), material.display_name);
        }
        assert_eq!(registry.display_name_for_key("regolith"), "Regolith sand");
        assert_eq!(registry.display_name_for_key("breccia_rubble"), "Breccia rubble");
        assert_eq!(registry.display_name_for_key("unknown_resource"), "unknown_resource");
        let custom = MaterialRegistry::from_ron_str(&SAMPLE.replace("display_name: \"Sand\"", "display_name: \"Custom dust\"")).unwrap();
        assert_eq!(custom.display_name_for_key("sand"), "Custom dust");
    }

    #[test]
    fn built_in_materials_get_their_surface_patterns() {
        let registry = MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let look = |name: &str| registry.get(registry.id(name).unwrap()).look;
        assert_eq!(look("basalt"), SurfaceLook::Stone);
        assert_eq!(look("ice"), SurfaceLook::Ice);
        assert_eq!(look("kreep_ore"), SurfaceLook::GlowOre);
        // Loose and compressed forms keep the flat look.
        assert_eq!(look("ice_chips"), SurfaceLook::Plain);
        assert_eq!(look("regolith"), SurfaceLook::Plain);
    }

    const SAMPLE: &str = r#"[
        (name: "sand", display_name: "Sand", state: Granular, density: 1.5, repose: 0.5, color: (1.0, 1.0, 0.0), price: 1.0),
        (name: "rock", display_name: "Rock", state: Solid, density: 2.5, hardness: 2.0, color: (0.5, 0.5, 0.5), fracture_product: Some("sand")),
        (name: "hull", display_name: "Hull", state: Machine, density: 1.0, color: (0.0, 0.0, 0.0), invisible: true),
    ]"#;

    fn legacy_materials() -> String {
        let before_compression = include_str!("../../../assets/materials.ron").split("    // Appended to preserve IDs").next().unwrap();
        format!("{before_compression}    // custom material remains exactly as written\n    (name: \"custom_dust\", display_name: \"Custom dust\", state: Granular, density: 2.0, color: (0.1, 0.2, 0.3)),\n]\n")
    }

    fn temp_materials_path(tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        // Sandbox temp directories can forbid atomic replacement. Keep test files inside the
        // writable workspace so this exercises successful on-disk migration independently of TEMP.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-temp/vi-core-materials");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("vi-materials-{tag}-{}-{stamp}.ron", std::process::id()))
    }

    #[test]
    fn legacy_file_migrates_without_changing_old_ids_and_keeps_new_ids_after_edits() {
        let path = temp_materials_path("legacy");
        let original = legacy_materials().replacen("density: 1.5, hardness: 0.5", "density: 2.0, hardness: 0.5", 1)
            .replacen("color: (0.33, 0.28, 0.21), price: 1.0", "color: (0.33, 0.28, 0.21), price: 2.0", 1);
        let old: Vec<MaterialDesc> = ron::from_str(&original).unwrap();
        std::fs::write(&path, &original).unwrap();
        let first = MaterialRegistry::load(&path).unwrap();
        for (i, entry) in old.iter().enumerate() { assert_eq!(first.require(&entry.name).unwrap() as usize, i + 1, "{}", entry.name); }
        let source = first.require("regolith").unwrap();
        let dense = first.compressed(source).unwrap();
        let green = first.require("light_cube_green").unwrap();
        first.require("drone_orange").unwrap();
        assert_eq!(first.compressed_from(dense), Some(source));
        assert_eq!(first.get(dense).density, first.get(source).density * 3.0);
        assert_eq!(first.get(dense).price, first.get(source).price * 3.0);
        let migrated = std::fs::read_to_string(&path).unwrap();
        assert_ne!(migrated, original, "migration did not persist the new IDs");
        assert!(migrated.contains("// custom material remains exactly as written"));
        assert!(migrated.contains("name: \"custom_dust\""));
        assert_eq!(MaterialRegistry::load(&path).unwrap().compressed(source), Some(dense));
        let close = migrated.rfind(']').unwrap();
        let extended = format!("{}\n(name: \"later_dust\", display_name: \"Later dust\", state: Granular, density: 1.0, color: (0.0, 0.0, 0.0)),\n{}", &migrated[..close], &migrated[close..]);
        std::fs::write(&path, extended).unwrap();
        let later = MaterialRegistry::load(&path).unwrap();
        assert_eq!(later.compressed(source), Some(dense));
        assert_eq!(later.require("light_cube_green").unwrap(), green);
        assert!(later.require("later_dust").unwrap() > dense);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn migration_does_not_overwrite_a_concurrent_edit() {
        let path = temp_materials_path("concurrent");
        let original = legacy_materials();
        let changed = format!("{original}\n// externally edited\n");
        std::fs::write(&path, &changed).unwrap();
        assert!(write_migrated_materials(&path, "replacement", &original).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), changed);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn unwritable_legacy_file_loads_in_memory_without_changing_user_content() {
        let path = temp_materials_path("readonly");
        let original = legacy_materials();
        std::fs::write(&path, &original).unwrap();
        let registry = MaterialRegistry::load_with_writer(&path, |_, _, _| Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied).into())).unwrap();
        let source = registry.require("regolith").unwrap();
        assert_eq!(registry.compressed_from(registry.compressed(source).unwrap()), Some(source));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn resolves_ids_and_fracture_products() {
        let reg = MaterialRegistry::from_ron_str(SAMPLE).unwrap();
        let sand = reg.require("sand").unwrap();
        let rock = reg.require("rock").unwrap();
        assert_eq!(sand, 1);
        assert_eq!(rock, 2);
        assert!(reg.is_granular(sand));
        assert!(!reg.is_granular(rock));
        assert_eq!(reg.get(rock).fracture_product, sand);
        assert_eq!(reg.get(sand).fracture_product, sand);
        assert_eq!(reg.get(200).id, AIR);
        let hull = reg.require("hull").unwrap();
        assert!(reg.get(hull).invisible && reg.is_machine(hull));
        assert!(!reg.get(rock).invisible);
    }
}
