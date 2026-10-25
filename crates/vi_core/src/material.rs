use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

/// Index into the material table. `0` is always air.
pub type MaterialId = u8;

/// Reserved id for empty space.
pub const AIR: MaterialId = 0;

/// Physical behaviour class of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum MaterialState {
    /// Empty space.
    Empty,
    /// Static rock; turns into its `fracture_product` when mined.
    Solid,
    /// Loose matter simulated by the granular automaton.
    Granular,
    /// Player-built structure: static, not mineable by tools.
    Machine,
    /// Loose matter riding a conveyor: drawn like its base material, ignored by the granular
    /// automaton and tools. Generated automatically for every granular material.
    Carried,
}

/// Material entry as written in `materials.ron`.
#[derive(Clone, Debug, Deserialize)]
struct MaterialDesc {
    name: String,
    display_name: String,
    state: MaterialState,
    /// g/cmВі. Heavier granular matter sinks through lighter granular matter.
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
    /// Sale price per voxel, credits.
    #[serde(default)]
    price: f32,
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
    /// For `Carried` variants, the loose material they stand for; otherwise `id`.
    pub base: MaterialId,
}

/// Immutable table of all materials, indexed by [`MaterialId`].
#[derive(Debug)]
pub struct MaterialRegistry {
    materials: Vec<Material>,
    by_name: HashMap<String, MaterialId>,
    granular: [bool; 256],
    /// Carried variant per granular material (`AIR` for others).
    carried: [MaterialId; 256],
}

impl MaterialRegistry {
    /// Loads `materials.ron`. Air is inserted implicitly as id 0.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_ron_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Parses a RON list of materials.
    pub fn from_ron_str(text: &str) -> Result<Self> {
        let descs: Vec<MaterialDesc> = ron::from_str(text)?;
        if descs.len() > 255 {
            bail!("too many materials: {} (max 255)", descs.len());
        }

        let mut by_name = HashMap::new();
        by_name.insert("air".to_string(), AIR);
        for (i, desc) in descs.iter().enumerate() {
            if by_name.insert(desc.name.clone(), (i + 1) as MaterialId).is_some() {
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
            base: AIR,
        }];
        let mut granular = [false; 256];
        let mut carried = [AIR; 256];

        for (i, desc) in descs.into_iter().enumerate() {
            let id = (i + 1) as MaterialId;
            let fracture_product = match (&desc.fracture_product, desc.state) {
                (Some(name), _) => *by_name
                    .get(name)
                    .with_context(|| format!("material '{}': unknown fracture_product '{}'", desc.name, name))?,
                (None, MaterialState::Granular) => id,
                (None, _) => AIR,
            };
            granular[id as usize] = desc.state == MaterialState::Granular;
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
                base: id,
            });
        }

        let loose: Vec<Material> = materials.iter().filter(|m| m.state == MaterialState::Granular).cloned().collect();
        if materials.len() + loose.len() > 255 {
            bail!("too many materials including carried variants (max 255)");
        }
        for m in loose {
            let id = materials.len() as MaterialId;
            carried[m.id as usize] = id;
            let name = format!("{}@carried", m.name);
            by_name.insert(name.clone(), id);
            materials.push(Material { id, name, state: MaterialState::Carried, base: m.id, fracture_product: AIR, ..m });
        }

        Ok(Self { materials, by_name, granular, carried })
    }

    /// Material by id; unknown ids resolve to air.
    #[inline]
    pub fn get(&self, id: MaterialId) -> &Material {
        self.materials.get(id as usize).unwrap_or(&self.materials[0])
    }

    /// Looks up a material id by its `name`.
    pub fn id(&self, name: &str) -> Option<MaterialId> {
        self.by_name.get(name).copied()
    }

    /// Like [`Self::id`] but fails with a readable error.
    pub fn require(&self, name: &str) -> Result<MaterialId> {
        self.id(name).with_context(|| format!("material '{name}' is not defined in materials.ron"))
    }

    #[inline]
    pub fn is_granular(&self, id: MaterialId) -> bool {
        self.granular[id as usize]
    }

    /// Conveyor display variant of a granular material.
    #[inline]
    pub fn carried(&self, id: MaterialId) -> MaterialId {
        self.carried[id as usize]
    }

    #[inline]
    pub fn is_machine(&self, id: MaterialId) -> bool {
        self.get(id).state == MaterialState::Machine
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

    const SAMPLE: &str = r#"[
        (name: "sand", display_name: "Sand", state: Granular, density: 1.5, repose: 0.5, color: (1.0, 1.0, 0.0), price: 1.0),
        (name: "rock", display_name: "Rock", state: Solid, density: 2.5, hardness: 2.0, color: (0.5, 0.5, 0.5), fracture_product: Some("sand")),
    ]"#;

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
    }
}
