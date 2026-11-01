use serde::{Deserialize, Serialize};

/// Moon generation parameters loaded from `world.ron`.
///
/// Sizes marked "fraction" are relative to `radius_voxels`, so presets with a different
/// radius keep the same overall look. Fields ending in `_m` are metres and are converted with
/// the engine-wide voxel size, so all worlds share the same physical grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldConfig {
    pub seed: u32,
    /// Mean surface radius, voxels.
    pub radius_voxels: u32,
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
    /// Gravity, spin and orbit of the moon.
    #[serde(default)]
    pub physics: PhysicsConfig,
}

/// Physical model of the moon as it is taken apart. Defaults describe the intact Moon scaled
/// to the game: lunar surface gravity and a tidally locked 27.3-day orbit around Earth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsConfig {
    /// Gravitational acceleration at the mean surface of the intact moon, m/s². Calibrates the
    /// gravitational constant; later gravity follows from the mass that is left.
    pub surface_gravity: f32,
    /// Orbital period around Earth, s. The intact moon is tidally locked: it spins once per
    /// orbit, so Earth hangs still in the sky.
    pub orbit_period_s: f32,
    /// Multiplier on the celestial clock (spin and orbit). 1 = real time; larger values make
    /// sky drift and centrifugal effects visible within a play session.
    pub time_scale: f32,
    /// Local gravity, as a fraction of `surface_gravity`, at or above which loose matter flows
    /// at full speed. Below it grains settle proportionally slower; near zero they float.
    pub flow_gravity_fraction: f32,
    /// Lowest gravity fraction at which loose matter still moves; below it grains hang in place.
    pub float_gravity_fraction: f32,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            surface_gravity: 1.62,
            orbit_period_s: 2_360_591.0,
            time_scale: 1967.1592,
            flow_gravity_fraction: 0.3,
            float_gravity_fraction: 0.01,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    /// Peak height of mountain ranges, fraction of the radius. 0 disables mountains.
    #[serde(default)]
    pub mountain_height: f32,
    /// Size of one mountain massif, fraction of the radius.
    #[serde(default)]
    pub mountain_scale: f32,
    /// Share of the surface covered by mountain ranges, 0..1.
    #[serde(default)]
    pub mountain_coverage: f32,
    /// Steps of slope-driven weathering applied to the mountain relief. 0 keeps the raw noise.
    #[serde(default)]
    pub mountain_erosion: u32,
    /// How much of a mountain's height the rock layers beneath it rise, 0..1.
    #[serde(default)]
    pub mountain_uplift: f32,
    /// Radius of the crater generated exactly at the spawn point, fraction of the moon radius.
    /// 0 disables it.
    #[serde(default)]
    pub spawn_crater_radius: f32,
    /// Depth of the spawn crater floor below the surrounding ground, metres.
    #[serde(default)]
    pub spawn_crater_depth_m: f32,
    /// Steepest slope (rise over run) loose regolith can cover; it thins out from half of this
    /// value and leaves bare rock above it. 0 covers every slope.
    #[serde(default)]
    pub max_slope: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CraterOctave {
    /// Grid cell size used to scatter craters, fraction. Crater radius is 25–50% of it.
    pub cell: f32,
    /// Bowl depth divided by crater radius.
    pub depth_ratio: f32,
    /// Chance (0..1) that a cell holds a crater.
    pub probability: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegolithConfig {
    pub material: String,
    /// Mean loose-layer thickness.
    pub thickness_m: f32,
    /// Thickness variation amplitude.
    pub thickness_variation_m: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerConfig {
    pub material: String,
    /// Normalized radius (r / R) where this layer begins, going inward.
    pub top: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
        metres * crate::units::VOXELS_PER_METRE
    }

    /// World box edge length in chunks of `chunk_size` voxels.
    pub fn world_chunks(&self, chunk_size: u32) -> u32 {
        let extent = 2 * (self.radius_voxels + self.margin_voxels);
        extent.div_ceil(chunk_size)
    }
}
