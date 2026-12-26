use serde::{Deserialize, Serialize};

/// Moon generation parameters. New worlds use these defaults; the in-game generator (F2) lets
/// the player choose a seed, while each saved moon keeps its full configuration.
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
    /// Authoritative gameplay rules, not client graphics preferences.
    #[serde(default)]
    pub rules: WorldRules,
    /// Frozen subsurface basins ("ice oceans") under the regolith.
    #[serde(default)]
    pub ice: IceOceanConfig,
    /// Underground chambers and tunnels.
    #[serde(default)]
    pub caves: CaveConfig,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            seed: 1969,
            // 2048 voxels * 0.1 m: a moon of about 410 m across.
            radius_voxels: 2048,
            // 512 voxels = 51.2 m of airspace above the surface for structures.
            margin_voxels: 512,
            heightmap_resolution: Some(682),
            terrain: TerrainConfig::default(),
            regolith: RegolithConfig::default(),
            // Shell volume (not depth) shrinks with depth: breccia 38%, anorthosite 25%,
            // basalt 16%, ilmenite 10%, peridotite 7%, iron 4%.
            layers: [
                ("breccia", 2.0),
                ("anorthosite", 0.854),
                ("basalt", 0.723),
                ("ilmenite", 0.602),
                ("peridotite", 0.486),
                ("iron_nickel", 0.363),
            ]
            .into_iter()
            .map(|(material, top)| LayerConfig { material: material.to_string(), top })
            .collect(),
            core: CoreConfig::default(),
            // The north pole of the cube grid: near it the surface lies flat in the voxel
            // grid, far from poles every voxel becomes a step. The tiny offsets keep the
            // longitude (-120 degrees).
            spawn_direction: [-5.3e-17, 1.0, -3.06e-17],
            physics: PhysicsConfig::default(),
            rules: WorldRules::default(),
            ice: IceOceanConfig::default(),
            caves: CaveConfig::default(),
        }
    }
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            hills_amplitude: 0.004,
            hills_scale: 0.075,
            mesa_height: 0.0025,
            mesa_scale: 0.10,
            craters: [(0.36, 0.10, 0.35), (0.12, 0.17, 0.45), (0.045, 0.30, 0.55), (0.016, 0.35, 0.50)]
                .into_iter()
                .map(|(cell, depth_ratio, probability)| CraterOctave { cell, depth_ratio, probability })
                .collect(),
            mountain_height: 0.04,
            mountain_scale: 0.2,
            mountain_coverage: 0.45,
            mountain_erosion: 120,
            mountain_uplift: 0.85,
            // A crater with a floor wide enough to fit the launch deck.
            // Regolith is 5 to 6 m thick (5.5 m +- 0.5 m), so 6.5 m reaches bedrock.
            spawn_crater_radius_m: 34.0,
            spawn_crater_depth_m: 6.5,
            // Regolith thins out on slopes from 0.85 * max_slope and leaves bare rock above it.
            // Weathered mountains rest at about 0.45, so only crags and peak tips go bare.
            max_slope: 0.6,
            chunky: ChunkyConfig::default(),
        }
    }
}

impl Default for ChunkyConfig {
    fn default() -> Self {
        Self { enabled: true, cell_voxels: 4, slab_voxels: 16, detail_share: 0.2, detail_scale: 96.0, flat_slope: 0.05, flat_curvature: 1.0, sand_voxels: true }
    }
}

impl Default for RegolithConfig {
    fn default() -> Self {
        Self { material: "regolith".to_string(), thickness_m: 5.5, thickness_variation_m: 0.5 }
    }
}

impl Default for CoreConfig {
    fn default() -> Self {
        Self { material: "cheese".to_string(), radius: 0.16, hole_cell_m: 4.5, hole_probability: 0.55 }
    }
}

/// Underground cave network: chambers inside rock layers, tunnels, rare surface entrances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaveConfig {
    pub enabled: bool,
    /// Multiplier on the number of chambers; 1 is the designed density (default 3).
    pub density: f32,
    /// Multiplier on chamber and tunnel sizes (0.25..3). Sizes are shares of the moon radius,
    /// so a larger moon has proportionally larger caves.
    pub size: f32,
    /// Share of outer-layer chambers that open to the surface (at least two when any exist).
    pub entrance_chance: f32,
}

impl Default for CaveConfig {
    fn default() -> Self {
        Self { enabled: true, density: 3.0, size: 2.0, entrance_chance: 0.75 }
    }
}

/// Solid ice basins buried in the upper crust. Each basin is a wide, shallow lens whose shore
/// tapers to zero; the ice is a mineable solid, never liquid water.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IceOceanConfig {
    /// Master switch. Worlds generated by older versions never contain ice.
    pub enabled: bool,
    /// Number of basins attempted over the sphere; some may be dropped near the spawn point.
    pub basin_count: u32,
    /// Smallest and largest basin angular radius, radians. Arc length is this times the moon radius.
    pub radius_min: f32,
    pub radius_max: f32,
    /// Largest rock roof between the regolith and the ice, metres. The roof is often zero.
    pub roof_gap_max_m: f32,
    /// Ice thickness range in the basin interior, metres.
    pub thickness_min_m: f32,
    pub thickness_max_m: f32,
    /// 0 = basins anywhere, 1 = strongly clustered near the poles.
    pub polar_bias: f32,
    /// Share of the basin radius over which the ice thins out towards the shore, 0..1.
    pub shore_taper: f32,
    /// Angular distance kept free of ice around the spawn point, radians.
    pub spawn_clearance: f32,
}

impl Default for IceOceanConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            basin_count: 7,
            radius_min: 0.16,
            radius_max: 0.34,
            roof_gap_max_m: 3.0,
            thickness_min_m: 1.5,
            thickness_max_m: 4.5,
            polar_bias: 0.65,
            shore_taper: 0.35,
            spawn_clearance: 0.7,
        }
    }
}

/// Mutable world rules. None for day length preserves the original physical clock of legacy
/// worlds, including custom orbit/time-scale values. Explicit values use real seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldRules {
    pub day_night_cycle: bool,
    pub day_length_s: Option<u32>,
    pub simulation_radius_m: u32,
}
impl Default for WorldRules {
    fn default() -> Self { Self { day_night_cycle: true, day_length_s: None, simulation_radius_m: 50 } }
}
impl WorldRules {
    pub const DAY_LENGTH_RANGE: std::ops::RangeInclusive<u32> = 10..=86_400;
    pub const SIMULATION_RADIUS_RANGE: std::ops::RangeInclusive<u32> = 1..=250;
    pub fn valid(self) -> bool {
        self.day_length_s.is_none_or(|v| Self::DAY_LENGTH_RANGE.contains(&v))
            && Self::SIMULATION_RADIUS_RANGE.contains(&self.simulation_radius_m)
    }
    pub fn day_length(self, physics: &PhysicsConfig) -> f32 {
        self.day_length_s.map_or_else(|| physics.orbit_period_s / physics.time_scale, |v| v as f32)
    }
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
    /// Radius of the crater generated near the configured spawn point, metres. 0 disables it.
    #[serde(default)]
    pub spawn_crater_radius_m: f32,
    /// Depth of the spawn crater floor below the surrounding ground, metres. Deeper than the
    /// regolith blanket, so the whole floor is bare bedrock.
    #[serde(default)]
    pub spawn_crater_depth_m: f32,
    /// Steepest slope (rise over run) loose regolith can cover; it thins out from half of this
    /// value and leaves bare rock above it. 0 covers every slope.
    #[serde(default)]
    pub max_slope: f32,
    /// Blocky base generation (cells and slabs) with detail only in selected zones.
    #[serde(default)]
    pub chunky: ChunkyConfig,
}

/// Chunky primary generation: below the sand layer the field is evaluated once per cell (or per
/// slab where the ground is flat), so rock, layers, ore, ice and caves form blocks. Zones of
/// detail use cells of half the edge (2³); there are no single-voxel details outside the spawn crater.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChunkyConfig {
    pub enabled: bool,
    /// Cell edge, voxels (even; detail zones use half of it). Must divide `slab_voxels`; tunnels also wander on this grid.
    pub cell_voxels: u32,
    /// Slab edge used where the surface is flat, voxels. Must divide the region edge (32).
    pub slab_voxels: u32,
    /// Share of space (0..1) covered by low-frequency detail zones, before forced zones.
    pub detail_share: f32,
    /// Feature size of the detail-zone noise, voxels.
    pub detail_scale: f32,
    /// Largest surface slope (rise over run) of a flat slab.
    pub flat_slope: f32,
    /// Largest surface curvature of a flat slab: height change against the mean of the
    /// neighbours one slab away, voxels.
    pub flat_curvature: f32,
    /// Generate loose sand (and the surface skin it lies under) voxel by voxel: sand blocks would
    /// fall apart at the first simulation update anyway.
    pub sand_voxels: bool,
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
