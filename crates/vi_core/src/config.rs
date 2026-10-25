use serde::Deserialize;

/// Moon generation parameters loaded from `world.ron`.
///
/// Sizes marked "fraction" are relative to `radius_voxels`, so presets with a different
/// radius keep the same overall look. Fields ending in `_m` are metres and are converted with
/// `voxel_size_m`, so they keep their physical size if the voxel size changes.
#[derive(Clone, Debug, Deserialize)]
pub struct WorldConfig {
    pub seed: u32,
    /// Mean surface radius, voxels.
    pub radius_voxels: u32,
    /// Edge length of one voxel, metres. Drives gravity and walking speed conversion.
    pub voxel_size_m: f32,
    /// Distance from the mean surface to each face of the cubic world box, voxels. The box is
    /// the build limit, so this is the airspace available for structures above the surface.
    pub margin_voxels: u32,
    /// Cube-map face resolution for the height field; defaults to `radius_voxels`.
    #[serde(default)]
    pub heightmap_resolution: Option<u32>,
    pub terrain: TerrainConfig,
    pub regolith: RegolithConfig,
    /// Rock layers, outermost first.
    pub layers: Vec<LayerConfig>,
    pub core: CoreConfig,
    /// Surface direction where the player spawns; also orients the sun and Earth.
    pub spawn_direction: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct TerrainConfig {
    /// Rolling hills amplitude, fraction.
    pub hills_amplitude: f32,
    /// Rolling hills feature size, fraction.
    pub hills_scale: f32,
    /// Height of flat-topped rock plateaus, fraction.
    pub mesa_height: f32,
    /// Plateau feature size, fraction.
    pub mesa_scale: f32,
    pub craters: Vec<CraterOctave>,
    /// Chance (0..1) that a boulder scatter cell holds a boulder.
    pub boulder_density: f32,
    /// Boulder scatter cell edge along the surface.
    pub boulder_cell_m: f32,
    /// Smallest and largest boulder radius.
    pub boulder_radius_m: (f32, f32),
    /// Material boulders are made of.
    pub boulder_material: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CraterOctave {
    /// Grid cell size used to scatter craters, fraction. Crater radius is 25–50% of it.
    pub cell: f32,
    /// Bowl depth divided by crater radius.
    pub depth_ratio: f32,
    /// Chance (0..1) that a cell holds a crater.
    pub probability: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RegolithConfig {
    pub material: String,
    /// Mean loose-layer thickness.
    pub thickness_m: f32,
    /// Thickness variation amplitude.
    pub thickness_variation_m: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LayerConfig {
    pub material: String,
    /// Normalized radius (r / R) where this layer begins, going inward.
    pub top: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CoreConfig {
    pub material: String,
    /// Core radius, fraction.
    pub radius: f32,
    /// Cheese hole grid cell size.
    pub hole_cell_m: f32,
    /// Chance (0..1) that a hole cell contains a bubble.
    pub hole_probability: f32,
}

/// Amplitude of the noise that bends layer boundaries, fraction of radius.
pub const LAYER_WARP: f32 = 0.02;

impl WorldConfig {
    /// Converts metres to voxels.
    pub fn voxels(&self, metres: f32) -> f32 {
        metres / self.voxel_size_m
    }

    /// World box edge length in chunks of `chunk_size` voxels.
    pub fn world_chunks(&self, chunk_size: u32) -> u32 {
        let extent = 2 * (self.radius_voxels + self.margin_voxels);
        extent.div_ceil(chunk_size)
    }
}
