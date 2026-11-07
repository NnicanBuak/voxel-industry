use anyhow::{ensure, Result};
use glam::{IVec3, Vec3};
use vi_core::config::{CraterOctave, WorldConfig, LAYER_WARP};
use vi_core::noise::{fbm, hash3, rand3, ridged, smoothstep, unit_f32};
use vi_core::{MaterialId, MaterialRegistry, AIR};

use crate::chunk::{Brick, Chunk, BRICKS_PER_AXIS, BRICKS_PER_CHUNK, BRICK_SIZE, BRICK_VOLUME, CHUNK_SIZE};
use crate::cubemap::CubeMap;

/// Increment whenever WorldConfig/position produce different terrain materials.
pub const LEGACY_GENERATOR_VERSION: u32 = 1;
pub const PREVIOUS_GENERATOR_VERSION: u32 = 2;
pub const GENERATOR_VERSION: u32 = 3;
pub const SURFACE_CAVE_MAP_MIP: u32 = 2;

const SURFACE_CAVE_LATTICE_RADIUS: i32 = 16;
const SURFACE_CAVE_CHANCE: f32 = 0.006;
const SURFACE_CAVE_MIN_RADIUS: f32 = 0.055;
const SURFACE_CAVE_RADIUS_RANGE: f32 = 0.035;
const SURFACE_CAVE_EXPANSION: f32 = 0.035;
const SURFACE_CAVE_WIDEN_DEPTH: f32 = 0.04;
const SURFACE_CAVE_CLOSE_START: f32 = 0.18;
const SURFACE_CAVE_CLOSE_END: f32 = 0.32;
const SURFACE_CAVE_CLOSE_AMOUNT: f32 = 0.125;
const SURFACE_CAVE_MAX_DEPTH_VOXELS: f32 = 512.0;
const SURFACE_CAVE_DISTANCE_EMPTY: f32 = 1.0e6;

/// Safety margin for height-range estimates from sparse samples, voxels.
const CHUNK_HEIGHT_PAD: f32 = 12.0;
const BRICK_HEIGHT_PAD: f32 = 6.0;

fn surface_cave_max_depth(radius: f32) -> f32 {
    (radius * SURFACE_CAVE_CLOSE_END).min(SURFACE_CAVE_MAX_DEPTH_VOXELS)
}

fn surface_cave_expansion(radius: f32, depth: f32) -> f32 {
    let max_depth = surface_cave_max_depth(radius);
    let widen_depth = max_depth * (SURFACE_CAVE_WIDEN_DEPTH / SURFACE_CAVE_CLOSE_END);
    let close_start = max_depth * (SURFACE_CAVE_CLOSE_START / SURFACE_CAVE_CLOSE_END);
    let widening = radius * SURFACE_CAVE_EXPANSION * smoothstep(0.0, widen_depth, depth);
    let closing = radius * SURFACE_CAVE_CLOSE_AMOUNT * smoothstep(close_start, max_depth, depth);
    widening - closing
}

fn build_surface_caves(res: u32, radius: f32, seed: u32, height: &CubeMap) -> CubeMap {
    let lattice_radius = SURFACE_CAVE_LATTICE_RADIUS;
    let extent = lattice_radius + 1;
    let mut mouths = Vec::new();
    for z in -extent..=extent {
        for y in -extent..=extent {
            for x in -extent..=extent {
                let cell = IVec3::new(x, y, z);
                let length = cell.as_vec3().length();
                if (length - lattice_radius as f32).abs() > 0.9 {
                    continue;
                }
                let hash = hash3(cell, seed ^ 0x5ca7_cafe);
                if unit_f32(hash) > SURFACE_CAVE_CHANCE {
                    continue;
                }
                let random = rand3(cell, seed ^ 0x5ca7_10c1);
                let jitter = (random - Vec3::splat(0.5)) * 0.4;
                let direction = (cell.as_vec3() + jitter).normalize();
                let centre = direction * height.sample(direction);
                let mouth_radius = radius * (SURFACE_CAVE_MIN_RADIUS + SURFACE_CAVE_RADIUS_RANGE * random.x);
                mouths.push((centre, mouth_radius));
            }
        }
    }
    CubeMap::build(res, |direction| {
        if mouths.is_empty() {
            return SURFACE_CAVE_DISTANCE_EMPTY;
        }
        let surface_point = direction * height.sample(direction);
        mouths.iter().fold(SURFACE_CAVE_DISTANCE_EMPTY, |best, (centre, mouth_radius)| {
            best.min((surface_point - *centre).length() - mouth_radius)
        })
    })
}

/// How a chunk should be created at world generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkClass {
    Uniform(MaterialId),
    /// Buried and heterogeneous: left unmaterialized until touched.
    Procedural,
    /// Crosses the surface: generated voxel by voxel.
    Surface,
}

/// Pure function from voxel position to material, plus chunk-level helpers.
///
/// Everything depends on the seed only, so procedural chunks can be re-evaluated on demand
/// and must give the same answer as a materialized chunk would.
pub struct Generator {
    version: u32,
    seed: u32,
    spawn_direction: Vec3,
    crater_octaves: Vec<CraterOctave>,
    radius: f32,
    center: Vec3,
    dims_chunks: u32,
    height: CubeMap,
    /// Signed distance to the nearest generated surface-cave mouth, in world voxels.
    surface_caves: CubeMap,
    /// Mountain relief that pushes the rock layers up beneath it, voxels.
    mountain: CubeMap,
    /// Fraction of the mountain height by which the rock layers rise under it.
    uplift: f32,
    /// Largest rise of the rock layers, as a fraction of the radius.
    lift_max_n: f32,
    /// Highest mountain relief, voxels; the top of it is bare rock.
    mountain_peak: f32,
    /// Regolith thickness multiplier by slope; `None` covers every slope.
    regolith_cover: Option<CubeMap>,
    /// Signed impact relief, voxels. Bowls remove loose cover and raised rims add solid ejecta.
    crater_relief: CubeMap,
    consolidated_max: f32,
    warp: CubeMap,
    regolith_noise: CubeMap,
    height_min: f32,
    height_max: f32,
    regolith: MaterialId,
    dense_regolith: Option<MaterialId>,
    regolith_thickness: f32,
    regolith_variation: f32,
    /// (normalized top radius, material), outermost first.
    layers: Vec<(f32, MaterialId)>,
    core: MaterialId,
    core_radius: f32,
    hole_cell: f32,
    hole_probability: f32,
}

impl Generator {
    pub fn new(cfg: &WorldConfig, materials: &MaterialRegistry) -> Result<Self> {
        Self::with_version(cfg, materials, GENERATOR_VERSION)
    }

    pub(crate) fn with_version(cfg: &WorldConfig, materials: &MaterialRegistry, version: u32) -> Result<Self> {
        ensure!((LEGACY_GENERATOR_VERSION..=GENERATOR_VERSION).contains(&version), "unknown generator version {version}");
        ensure!(cfg.radius_voxels >= 32, "radius_voxels must be at least 32");
        ensure!(!cfg.layers.is_empty(), "at least one rock layer is required");

        let radius = cfg.radius_voxels as f32;
        let dims_chunks = cfg.world_chunks(CHUNK_SIZE as u32);
        let center = Vec3::splat((dims_chunks * CHUNK_SIZE as u32) as f32 * 0.5);
        let seed = cfg.seed;

        let res = cfg.heightmap_resolution.unwrap_or(cfg.radius_voxels).clamp(64, 4096);
        let terrain = cfg.terrain.clone();
        let legacy = version == LEGACY_GENERATOR_VERSION;
        let configured_spawn = Vec3::from_array(cfg.spawn_direction);
        let spawn_direction = if legacy { configured_spawn } else { select_spawn_direction(cfg) };
        let spawn_crater = SpawnCrater::new(cfg, radius, spawn_direction);
        let legacy_crater = spawn_crater.as_ref().filter(|_| legacy);
        let mountain = build_mountains(res, radius, seed, &terrain, legacy_crater);
        let craters = |dir: Vec3| {
            let scattered = crater_height(dir, radius, seed, &terrain);
            match (&spawn_crater, legacy) {
                (Some(c), true) => scattered * c.calm(dir) + c.legacy_profile(dir),
                (Some(c), false) => scattered + c.profile(dir),
                (None, _) => scattered,
            }
        };
        let mut height = CubeMap::build(res, |dir| {
            let plain = plain_height(dir, radius, seed, &terrain);
            legacy_crater.map_or(plain, |c| radius + (plain - radius) * c.calm(dir))
        });
        if terrain.max_slope > 0.0 {
            height.limit_slope(radius, terrain.max_slope * PLAIN_SLOPE_SHARE);
        }
        height.add_with(|dir| mountain.sample(dir) + craters(dir));
        let surface_caves = if version >= GENERATOR_VERSION {
            build_surface_caves((res / 4).max(16), radius, seed, &height)
        } else {
            CubeMap::build((res / 4).max(16), |_| SURFACE_CAVE_DISTANCE_EMPTY)
        };
        let crater_relief = CubeMap::build((res / 2).clamp(32, 768), |dir| {
            let relief = craters(dir);
            if legacy { relief.min(0.0) } else { relief }
        });
        let mountain_peak = mountain.min_max().1.max(0.0);
        let consolidated_max = mountain_peak + crater_relief.min_max().1.max(0.0);
        let regolith_cover = (terrain.max_slope > 0.0).then(|| {
            CubeMap::build((res / 2).clamp(32, 512), |dir| regolith_cover(&height, dir, terrain.max_slope, radius, radius * 2.0 / (res / 2).clamp(32, 512) as f32))
        });
        let aux_res = (res / 4).max(32);
        let warp = CubeMap::build(aux_res, |dir| fbm(dir * 3.0, 3, seed ^ 0x5eed_0001));
        let regolith_noise = CubeMap::build(aux_res, |dir| fbm(dir * 9.0, 3, seed ^ 0x5eed_0002));
        let (height_min, height_max) = height.min_max();

        let mut layers = Vec::with_capacity(cfg.layers.len());
        for layer in &cfg.layers {
            layers.push((layer.top, materials.require(&layer.material)?));
        }
        layers.sort_by(|a, b| b.0.total_cmp(&a.0));

        Ok(Self {
            version,
            seed,
            spawn_direction,
            crater_octaves: cfg.terrain.craters.clone(),
            radius,
            center,
            dims_chunks,
            uplift: terrain.mountain_uplift.clamp(0.0, 1.0),
            lift_max_n: terrain.mountain_uplift.clamp(0.0, 1.0) * mountain_peak / radius,
            mountain_peak,
            mountain,
            regolith_cover,
            crater_relief,
            consolidated_max,
            height,
            surface_caves,
            warp,
            regolith_noise,
            height_min,
            height_max,
            regolith: materials.require(&cfg.regolith.material)?,
            dense_regolith: materials.compressed(materials.require(&cfg.regolith.material)?),
            regolith_thickness: cfg.voxels(cfg.regolith.thickness_m),
            regolith_variation: cfg.voxels(cfg.regolith.thickness_variation_m),
            layers,
            core: materials.require(&cfg.core.material)?,
            core_radius: cfg.core.radius,
            hole_cell: cfg.voxels(cfg.core.hole_cell_m).max(2.0),
            hole_probability: cfg.core.hole_probability,
        })
    }

    /// Moon centre in world voxel coordinates.
    pub fn center(&self) -> Vec3 {
        self.center
    }

    /// Crater populations used to generate this world.
    pub fn crater_octaves(&self) -> &[CraterOctave] {
        &self.crater_octaves
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn spawn_direction(&self) -> Vec3 {
        self.spawn_direction
    }

    /// Mean surface radius, voxels.
    pub fn radius(&self) -> f32 {
        self.radius
    }

    /// World box edge, chunks.
    pub fn dims_chunks(&self) -> u32 {
        self.dims_chunks
    }

    /// Lowest and highest surface radius, voxels.
    pub fn height_range_global(&self) -> (f32, f32) {
        (self.height_min, self.height_max)
    }

    /// Shared coarse silhouette for unresident terrain, identical to CPU height sampling.
    pub fn height_data(&self) -> (u32, &[f32]) {
        self.height.data()
    }

    /// Largest slope of the height map, measured on its lowest radius so it never underestimates.
    pub fn terrain_slope_bound(&self) -> f32 {
        let (min, _) = self.height_range_global();
        self.height.max_slope(min.max(1.0))
    }

    /// Material of the top voxel under every height-map texel, as float ids. Distant terrain
    /// reads it, so the bedrock the generator exposes where the regolith blanket is thin shows at
    /// every range, not only where voxels are resident.
    pub fn surface_material_map(&self) -> CubeMap {
        let (res, _) = self.height.data();
        CubeMap::build(res, |dir| {
            let surface = self.height.sample(dir);
            for depth in [0.5, 1.5, 3.0] {
                let voxel = (self.center + dir * (surface - depth)).floor().as_ivec3();
                let material = self.voxel(voxel);
                if material != AIR {
                    return material as f32;
                }
            }
            self.regolith as f32
        })
    }

    pub fn surface_material(&self) -> MaterialId {
        self.regolith
    }

    /// Parameters for evaluating the deterministic core cavities in render-only terrain.
    pub fn core_cave_parameters(&self) -> (f32, f32, f32, u32) {
        (self.core_radius, self.hole_cell, self.hole_probability, self.seed)
    }

    pub fn outer_bound(&self) -> f32 {
        self.height_max
    }

    pub fn heap_bytes(&self) -> usize {
        self.height.heap_bytes()
            + self.surface_caves.heap_bytes()
            + self.warp.heap_bytes()
            + self.regolith_noise.heap_bytes()
    }

    /// Surface radius along `dir` (any length), voxels.
    #[inline]
    pub fn surface_radius(&self, dir: Vec3) -> f32 {
        self.height.sample(dir)
    }

    /// Surface-cave distance field for upload to render-only LOD.
    pub fn surface_cave_data(&self) -> (u32, &[f32]) {
        self.surface_caves.data()
    }

    /// Whether a point relative to the moon centre lies inside a generated surface cavity.
    pub fn surface_cave_air(&self, radial: Vec3) -> bool {
        if self.version < GENERATOR_VERSION || radial.length_squared() < 1e-6 {
            return false;
        }
        let radius = radial.length();
        let surface = self.height.sample(radial);
        self.surface_cave_air_at(radial, radius, surface)
    }

    #[inline]
    fn surface_cave_air_at(&self, radial: Vec3, radius: f32, surface: f32) -> bool {
        if self.version < GENERATOR_VERSION || radius < 1e-3 {
            return false;
        }
        let depth = surface - radius;
        if depth < 0.0 || depth > surface_cave_max_depth(self.radius) {
            return false;
        }
        let distance = self.surface_caves.sample(radial) * (radius / surface);
        distance < surface_cave_expansion(self.radius, depth)
    }

    /// Material of the voxel whose minimum corner is `p`.
    pub fn voxel(&self, p: IVec3) -> MaterialId {
        let v = p.as_vec3() + Vec3::splat(0.5) - self.center;
        let r = v.length();
        if r < 1e-3 {
            return self.core;
        }
        let dir = v / r;
        let surface = self.height.sample(dir);
        let depth = surface - r;

        if depth < 0.0 {
            return AIR;
        }
        if self.surface_cave_air_at(v, r, surface) {
            return AIR;
        }

        let mut regolith_depth =
            (self.regolith_thickness + self.regolith_variation * self.regolith_noise.sample(dir)).max(1.0);
        if let Some(cover) = &self.regolith_cover {
            regolith_depth *= cover.sample(dir);
            // Less than one voxel of cover would only be a speckle of loose grains.
            if regolith_depth < 1.0 {
                regolith_depth = 0.0;
            }
        }
        // Sand does not settle on the sharp tips of the mountains.
        if self.mountain_peak > 1.0 {
            let tip = self.mountain.sample(dir) / self.mountain_peak;
            regolith_depth *= 1.0 - smoothstep(MOUNTAIN_BARE_FROM, 1.0, tip);
            if regolith_depth < 1.0 {
                regolith_depth = 0.0;
            }
        }
        let crater_relief = self.crater_relief.sample(dir);
        regolith_depth += crater_relief.min(0.0);
        if regolith_depth < 1.0 {
            regolith_depth = 0.0;
        }
        if depth < regolith_depth {
            // NOTE: the loose layer is always sand. A voxel step with an open downhill cell
            // settles when the simulation first touches it; solid stand-ins on top of the sand
            // read as fake terrain (aimable, vacuumed with the sand, never falling).
            return self.regolith;
        }

        // Mountain uplift and raised crater rims carry a layer of consolidated material.
        if let Some(dense) = self.dense_regolith {
            if depth < self.mountain.sample(dir) + crater_relief.max(0.0) {
                return dense;
            }
        }

        let rn = r / self.radius;
        if rn < self.core_radius {
            return if self.cheese_hole(v) { AIR } else { self.core };
        }
        // Mountains push the strata up with them instead of sitting on flat layers.
        let lift = self.mountain.sample(dir) * self.uplift / self.radius;
        self.layer_material(rn - lift + self.warp.sample(dir) * LAYER_WARP)
    }

    /// Rock layer for a warped normalized radius.
    #[inline]
    fn layer_material(&self, rn: f32) -> MaterialId {
        let mut material = self.layers[0].1;
        for &(top, id) in &self.layers {
            if rn <= top {
                material = id;
            } else {
                break;
            }
        }
        material
    }

    /// Spherical bubbles inside the core; one candidate per grid cell so no neighbour search.
    fn cheese_hole(&self, v: Vec3) -> bool {
        let q = v / self.hole_cell;
        let cell = q.floor();
        let h = hash3(cell.as_ivec3(), self.seed ^ 0xc4ee_5e00);
        if unit_f32(h) > self.hole_probability {
            return false;
        }
        let r = rand3(cell.as_ivec3(), self.seed ^ 0xc4ee_5e01);
        let radius = 0.22 + 0.22 * r.x;
        let span = 1.0 - 2.0 * radius;
        let centre = cell + Vec3::splat(radius) + Vec3::new(r.y, r.z, unit_f32(h.rotate_left(13))) * span;
        (q - centre).length_squared() < radius * radius
    }

    /// Distance range from the moon centre to an axis-aligned box `[min, max)`.
    fn distance_range(&self, min: Vec3, max: Vec3) -> (f32, f32) {
        let c = self.center;
        let closest = c.clamp(min, max);
        let far = Vec3::new(
            if (c.x - min.x).abs() > (c.x - max.x).abs() { min.x } else { max.x },
            if (c.y - min.y).abs() > (c.y - max.y).abs() { min.y } else { max.y },
            if (c.z - min.z).abs() > (c.z - max.z).abs() { min.z } else { max.z },
        );
        ((closest - c).length(), (far - c).length())
    }

    /// Surface radius range over the directions a box covers, from an `n³` sample grid.
    fn surface_range(&self, min: Vec3, max: Vec3, n: u32) -> (f32, f32) {
        let c = self.center;
        if c.cmpge(min).all() && c.cmplt(max).all() {
            return (self.height_min, self.height_max);
        }
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        let step = (max - min) / (n - 1) as f32;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let p = min + step * Vec3::new(x as f32, y as f32, z as f32);
                    let h = self.height.sample(p - c);
                    lo = lo.min(h);
                    hi = hi.max(h);
                }
            }
        }
        (lo, hi)
    }

    /// Material if a buried distance band lies within one rock layer, else `None`.
    fn uniform_layer(&self, dmin: f32, dmax: f32) -> Option<MaterialId> {
        // Keep uniform storage from replacing consolidated mountain and rim material
        // with the underlying rock layer.
        if self.dense_regolith.is_some() && dmax >= self.height_min - self.consolidated_max {
            return None;
        }
        let lo = dmin / self.radius;
        let hi = dmax / self.radius;
        if lo < self.core_radius {
            return None;
        }
        let a = self.layer_material(lo - LAYER_WARP - self.lift_max_n);
        let b = self.layer_material(hi + LAYER_WARP);
        (a == b).then_some(a)
    }

    fn regolith_max(&self) -> f32 {
        self.regolith_thickness + self.regolith_variation.abs()
    }

    /// Cheap classification used to decide what to materialize at startup.
    pub fn classify_chunk(&self, coord: IVec3) -> ChunkClass {
        let min = (coord * CHUNK_SIZE).as_vec3();
        let max = min + Vec3::splat(CHUNK_SIZE as f32);
        let (dmin, dmax) = self.distance_range(min, max);
        let (hmin, hmax) = self.surface_range(min, max, 3);

        if dmin > hmax + CHUNK_HEIGHT_PAD {
            return ChunkClass::Uniform(AIR);
        }
        let cave_depth = if self.version >= GENERATOR_VERSION { surface_cave_max_depth(self.radius) } else { 0.0 };
        if dmax < hmin - CHUNK_HEIGHT_PAD - self.regolith_max() - cave_depth {
            return match self.uniform_layer(dmin, dmax) {
                Some(m) => ChunkClass::Uniform(m),
                None => ChunkClass::Procedural,
            };
        }
        ChunkClass::Surface
    }

    /// Conservative homogeneous 8³ classification, shared with full generation.
    pub fn uniform_brick(&self, p: IVec3) -> Option<MaterialId> {
        let bmin = p & IVec3::splat(-BRICK_SIZE);
        let min = bmin.as_vec3();
        let max = min + Vec3::splat(BRICK_SIZE as f32);
        let (dmin, dmax) = self.distance_range(min, max);
        let (hmin, hmax) = self.surface_range(min, max, 2);

        if dmin > hmax + BRICK_HEIGHT_PAD {
            return Some(AIR);
        }
        let cave_depth = if self.version >= GENERATOR_VERSION { surface_cave_max_depth(self.radius) } else { 0.0 };
        if dmax < hmin - BRICK_HEIGHT_PAD - self.regolith_max() - cave_depth {
            if let Some(m) = self.uniform_layer(dmin, dmax) {
                return Some(m);
            }
        }
        None
    }

    /// Fully materializes a chunk. Bricks that are provably homogeneous skip per-voxel work.
    pub fn generate_chunk(&self, coord: IVec3) -> Chunk {
        let origin = coord * CHUNK_SIZE;
        let bricks: Box<[Brick; BRICKS_PER_CHUNK]> = Box::new(std::array::from_fn(|i| {
            let i = i as i32;
            let b = IVec3::new(i % BRICKS_PER_AXIS, (i / BRICKS_PER_AXIS) % BRICKS_PER_AXIS, i / (BRICKS_PER_AXIS * BRICKS_PER_AXIS));
            let bmin = origin + b * BRICK_SIZE;
            if let Some(m) = self.uniform_brick(bmin) { return Brick::Uniform(m); }
            let mut data = Box::new([AIR; BRICK_VOLUME]);
            let mut n = 0;
            for z in 0..BRICK_SIZE {
                for y in 0..BRICK_SIZE {
                    for x in 0..BRICK_SIZE {
                        data[n] = self.voxel(bmin + IVec3::new(x, y, z));
                        n += 1;
                    }
                }
            }
            let mut brick = Brick::Dense(data);
            brick.compact();
            brick
        }));
        let mut chunk = Chunk::Bricked(bricks);
        chunk.compact();
        chunk
    }

    /// Representative material for an unmaterialized chunk (used for GPU proxies).
    pub fn approx_material(&self, coord: IVec3) -> MaterialId {
        let m = self.voxel(coord * CHUNK_SIZE + IVec3::splat(CHUNK_SIZE / 2));
        if m == AIR {
            self.core
        } else {
            m
        }
    }
}

/// Surface radius along unit `dir` before cube-map sampling, voxels. Pure in its inputs, so
/// previews can evaluate it without building a whole [`Generator`].
pub fn surface_height(dir: Vec3, cfg: &WorldConfig, spawn: Vec3) -> f32 {
    let radius = cfg.radius_voxels as f32;
    let seed = cfg.seed;
    let t = &cfg.terrain;
    terrain_height(dir, radius, seed, t, mountain_noise(dir * radius, radius, seed, t))
        + SpawnCrater::new(cfg, radius, spawn).map_or(0.0, |c| c.profile(dir))
}

/// Choose a nearby impact site with little pre-existing relief across the launch deck.
pub fn select_spawn_direction(cfg: &WorldConfig) -> Vec3 {
    let configured = Vec3::from_array(cfg.spawn_direction);
    let Some(up) = configured.try_normalize() else { return configured };
    let radius = cfg.radius_voxels as f32;
    let Some(crater) = SpawnCrater::new(cfg, radius, up) else { return configured };
    let tangent = up.cross(if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
    let across = up.cross(tangent);
    let ground = |dir| terrain_height(dir, radius, cfg.seed, &cfg.terrain,
        mountain_noise(dir * radius, radius, cfg.seed, &cfg.terrain));
    let reach = cfg.voxels(11.0).min(crater.radius * 0.4) / radius;
    let search = (crater.radius / radius).min(0.15);
    let mut best = (f32::INFINITY, up);
    for z in -4..=4 {
        for x in -4..=4 {
            let offset = Vec3::new(x as f32, 0.0, z as f32) / 4.0;
            if offset.length_squared() > 1.0 { continue; }
            let candidate = (up + (tangent * offset.x + across * offset.z) * search).normalize();
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for j in -2..=2 {
                for i in -2..=2 {
                    let dir = (candidate + (tangent * i as f32 + across * j as f32) * (reach * 0.5)).normalize();
                    let height = ground(dir);
                    lo = lo.min(height);
                    hi = hi.max(height);
                }
            }
            let score = hi - lo + offset.length() * cfg.voxels(0.5);
            if score < best.0 {
                best = (score, candidate);
            }
        }
    }
    best.1
}

/// Mountain relief map: raw noise weathered by slope-driven mass wasting. Heights, voxels.
fn build_mountains(res: u32, radius: f32, seed: u32, t: &vi_core::config::TerrainConfig, crater: Option<&SpawnCrater>) -> CubeMap {
    if t.mountain_height <= 0.0 || t.mountain_scale <= 0.0 {
        return CubeMap::build(2, |_| 0.0);
    }
    let mut map = CubeMap::build((res / 2).clamp(64, 384), |dir| {
        mountain_noise(dir * radius, radius, seed, t) * crater.map_or(1.0, |c| c.mountain_weight(dir))
    });
    if t.mountain_erosion > 0 {
        map.erode(radius, MOUNTAIN_TALUS, t.mountain_erosion);
    }
    map
}

/// Slope (rise over run) that weathered mountain rubble holds, about 24°.
const MOUNTAIN_TALUS: f32 = 0.45;

/// Share of the highest mountain relief above which peaks are bare rock.
const MOUNTAIN_BARE_FROM: f32 = 0.8;

/// Share of `max_slope` that plains are limited to; regolith thins out between it and the limit.
const PLAIN_SLOPE_SHARE: f32 = 0.85;

/// Share of the regolith blanket kept at `dir`: full on gentle ground, none on steep faces
/// where loose grains could not rest. Slope is the steepest central difference over a span of
/// one height-map texel, taken over the cover texel's neighbourhood so that thin cliffs and
/// small crater walls are not averaged away.
fn regolith_cover(height: &CubeMap, dir: Vec3, max_slope: f32, radius: f32, reach: f32) -> f32 {
    let span = (radius * 1.6 / height.data().0 as f32).max(2.0);
    let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = dir.cross(axis).normalize();
    let v = dir.cross(u);
    let slope_at = |d: Vec3| {
        let delta = span / radius;
        let mut steepest = 0.0f32;
        for t in [u, v, (u + v).normalize(), (u - v).normalize()] {
            let rise = height.sample(d + t * delta) - height.sample(d - t * delta);
            steepest = steepest.max((rise / (2.0 * span)).abs());
        }
        steepest
    };
    let step = reach / radius;
    let slope = [Vec3::ZERO, u * step, -u * step, v * step, -v * step]
        .into_iter()
        .map(|offset| slope_at((dir + offset).normalize()))
        .fold(0.0, f32::max);
    1.0 - smoothstep(PLAIN_SLOPE_SHARE * max_slope, max_slope, slope)
}

/// Terrain height with the mountain relief supplied by the caller.
fn terrain_height(dir: Vec3, radius: f32, seed: u32, t: &vi_core::config::TerrainConfig, mountain: f32) -> f32 {
    plain_height(dir, radius, seed, t) + mountain + crater_height(dir, radius, seed, t)
}

/// Mean radius plus gentle hills and plateaus: the part of the surface regolith can rest on.
fn plain_height(dir: Vec3, radius: f32, seed: u32, t: &vi_core::config::TerrainConfig) -> f32 {
    let p = dir * radius;
    let hills = fbm(p / (t.hills_scale * radius), 5, seed ^ 0x0011_1111) * t.hills_amplitude * radius;
    let ridge = ridged(p / (t.mesa_scale * radius), 3, seed ^ 0x0022_2222);
    let mesa = smoothstep(0.86, 0.90, ridge) * t.mesa_height * radius;
    radius + hills + mesa
}

/// Scattered craters, voxels relative to the plains.
fn crater_height(dir: Vec3, radius: f32, seed: u32, t: &vi_core::config::TerrainConfig) -> f32 {
    let p = dir * radius;
    t.craters
        .iter()
        .enumerate()
        .map(|(i, octave)| crater_octave(p, radius, octave, seed ^ (0x0c4a_7e00 + i as u32)))
        .sum()
}

/// Mountain ranges: ridged peaks inside broad noise-selected belts, flat plains between.
fn mountain_noise(p: Vec3, radius: f32, seed: u32, t: &vi_core::config::TerrainConfig) -> f32 {
    if t.mountain_height <= 0.0 || t.mountain_scale <= 0.0 {
        return 0.0;
    }
    let belt = fbm(p / (t.mountain_scale * 3.0 * radius), 3, seed ^ 0x0033_3333) * 0.5 + 0.5;
    let shift = 0.35 * t.mountain_coverage.clamp(0.0, 1.0);
    let mask = smoothstep(0.65 - shift, 0.80 - shift, belt);
    if mask <= 0.0 {
        return 0.0;
    }
    let crest = ridged(p / (t.mountain_scale * radius), 4, seed ^ 0x0044_4444);
    let peak = smoothstep(0.30, 0.95, crest);
    mask * peak * peak.sqrt() * t.mountain_height * radius
}

/// Sum of crater profiles from a jittered 3D grid; the sphere slices each crater ball at a
/// random height, which gives natural size variety without a separate distribution.
fn crater_octave(p: Vec3, radius: f32, octave: &CraterOctave, seed: u32) -> f32 {
    let cell = octave.cell * radius;
    let q = p / cell;
    let base = q.floor().as_ivec3();
    let mut sum = 0.0;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = base + IVec3::new(dx, dy, dz);
                let h = hash3(c, seed);
                if unit_f32(h) > octave.probability {
                    continue;
                }
                let r = rand3(c, seed ^ 0x9e37_79b9);
                let feature = c.as_vec3() + Vec3::splat(0.15) + r * 0.7;
                let crater_radius = 0.25 + 0.25 * unit_f32(h.rotate_left(11));
                let d = (q - feature).length() / crater_radius;
                if d < 2.0 {
                    sum += crater_profile(d) * crater_radius * cell * octave.depth_ratio;
                }
            }
        }
    }
    sum
}

/// Crater cross-section in units of depth; `d` is distance over crater radius.
#[inline]
fn crater_profile(d: f32) -> f32 {
    if d >= 2.0 {
        return 0.0;
    }
    let bowl = if d < 1.0 { (d * d - 1.0).max(-0.85) } else { 0.0 };
    let x = (d - 1.0) / 0.3;
    let rim = 0.3 * (-x * x).exp();
    bowl + rim
}

/// An ordinary impact crater centred on the spawn direction: a round bowl with a raised rim.
/// Its centre and dimensions are fixed by the world configuration.
struct SpawnCrater {
    dir: Vec3,
    /// Crater radius, voxels.
    radius: f32,
    /// Moon radius, voxels.
    moon: f32,
    /// Depth of the bowl centre below the surrounding ground, voxels.
    depth: f32,
    seed: u32,
}

/// Peak-to-peak unevenness of the spawn crater floor, voxels.
const SPAWN_FLOOR_ROUGHNESS: f32 = 4.0;

impl SpawnCrater {
    fn new(cfg: &WorldConfig, moon: f32, dir: Vec3) -> Option<Self> {
        let t = &cfg.terrain;
        if t.spawn_crater_radius_m <= 0.0 || t.spawn_crater_depth_m <= 0.0 {
            return None;
        }
        Some(Self {
            dir: dir.try_normalize()?,
            radius: cfg.voxels(t.spawn_crater_radius_m),
            moon,
            depth: cfg.voxels(t.spawn_crater_depth_m),
            seed: cfg.seed ^ 0x5ba1_c0de,
        })
    }

    /// Distance from the spawn point over the crater radius.
    fn distance(&self, dir: Vec3) -> f32 {
        dir.dot(self.dir).clamp(-1.0, 1.0).acos() * self.moon / self.radius
    }

    /// 0 in the crater, 1 beyond three radii: how much of the natural relief is kept.
    fn calm(&self, dir: Vec3) -> f32 {
        smoothstep(0.8, 3.0, self.distance(dir))
    }

    /// 1 on the crater and its rim, 0 once mountains may start again.
    fn mountain_weight(&self, dir: Vec3) -> f32 {
        smoothstep(1.5, 3.5, self.distance(dir))
    }

    /// Height added by the bowl and its rim, voxels.
    fn profile(&self, dir: Vec3) -> f32 {
        let d = (dir - self.dir).length() * self.moon / self.radius;
        crater_profile(d) * (self.depth / -crater_profile(0.0))
    }

    // Version 1 is retained so saved voxel overrides keep their original base terrain.
    fn legacy_profile(&self, dir: Vec3) -> f32 {
        let d = self.distance(dir);
        if d >= 2.0 {
            return 0.0;
        }
        // A cosine bowl meets the ground tangentially, like the scatter craters' rim does.
        let bowl = if d < 1.0 { -(0.5 + 0.5 * (std::f32::consts::PI * d).cos()) } else { 0.0 };
        let x = (d - 1.0) / 0.3;
        let rim = 0.3 * (-x * x).exp();
        // Unevenness fades out on the walls so the rim keeps its shape.
        let floor = fbm(dir * self.moon / 60.0, 3, self.seed)
            * 0.5
            * SPAWN_FLOOR_ROUGHNESS
            * (1.0 - smoothstep(0.5, 1.0, d));
        (bowl + rim) * self.depth + floor
    }
}

#[cfg(test)]
mod spawn_crater_tests {
    use super::*;
    use crate::test_util::{load_config, load_materials};

    #[test]
    fn mountains_are_dense_regolith_under_sand_and_storage_matches_sampling() {
        let materials = load_materials();
        let mut cfg = load_config(128);
        cfg.regolith.thickness_m = 0.2;
        cfg.regolith.thickness_variation_m = 0.0;
        let mut g = Generator::new(&cfg, &materials).unwrap();
        // A controlled 64-voxel mountain above the original 128-voxel surface.
        g.height = CubeMap::build(64, |_| 192.0);
        g.mountain = CubeMap::build(64, |_| 64.0);
        g.height_min = 192.0;
        g.height_max = 192.0;
        g.mountain_peak = 64.0;
        g.regolith_cover = None;
        g.crater_relief = CubeMap::build(32, |_| 0.0);
        g.consolidated_max = 64.0;
        let center = g.center();
        let at = |radius: f32| (center + Vec3::Y * radius).floor().as_ivec3();
        let sand = materials.require("regolith").unwrap();
        let dense = materials.require("compressed_regolith").unwrap();
        assert_eq!(g.voxel(at(191.0)), dense, "the summit is exposed solid regolith");
        // A lower mountain away from the highest summit keeps its loose surface cover.
        g.mountain_peak = 128.0;
        assert_eq!(g.voxel(at(191.0)), sand);
        assert_eq!(g.voxel(at(180.0)), dense);
        assert_ne!(g.voxel(at(120.0)), dense);
        assert_eq!(materials.get(dense).fracture_product, sand);
        // Test a buried chunk too: its uniform fast path must not return bedrock.
        let coord = at(144.0) / CHUNK_SIZE;
        let chunk = g.generate_chunk(coord);
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let local = IVec3::new(x, y, z);
                    assert_eq!(chunk.get(x, y, z), Some(g.voxel(coord * CHUNK_SIZE + local)));
                }
            }
        }
    }

    #[test]
    fn spawn_crater_uses_the_shared_profile_and_geology() {
        let mut cfg = load_config(1024);
        cfg.heightmap_resolution = Some(256);
        cfg.spawn_direction = [0.3, 0.8, 0.5];
        cfg.terrain.spawn_crater_radius_m = 12.0;
        cfg.terrain.spawn_crater_depth_m = 6.0;
        cfg.regolith.thickness_m = 0.2;
        cfg.regolith.thickness_variation_m = 0.0;
        let materials = load_materials();
        let g = Generator::new(&cfg, &materials).unwrap();
        let rebuilt = Generator::new(&cfg, &materials).unwrap();
        assert_eq!(g.height_data(), rebuilt.height_data());
        let crater = SpawnCrater::new(&cfg, g.radius, g.spawn_direction()).unwrap();
        cfg.terrain.spawn_crater_depth_m = 0.0;
        let base = Generator::new(&cfg, &materials).unwrap();
        let tangent = crater.dir.cross(Vec3::Y).normalize();
        for d in [0.0, 0.5, 1.05, 1.3, 2.5] {
            let dir = (crater.dir + tangent * (d * crater.radius / g.radius)).normalize();
            let actual = g.surface_radius(dir) - base.surface_radius(dir);
            assert!((actual - crater.profile(dir)).abs() < 2.0, "relief at {d}: {actual}");
            let surface = g.center + dir * (g.surface_radius(dir) - 1.0);
            let p = surface.floor().as_ivec3();
            if d == 0.0 {
                let material = g.voxel(p);
                assert_ne!(material, AIR);
                assert!(!materials.is_granular(material));
            }
            if d == 1.05 {
                let rock = g.center + dir * (g.surface_radius(dir) - 8.0);
                assert_eq!(g.voxel(rock.floor().as_ivec3()), g.dense_regolith.unwrap());
            }
        }
        // Include the wall and rim. Test the discretized terrain, where a smooth slope
        // can still leave a downhill step open.
        let mut loose = 0;
        for y in -140..=140 {
            let across = crater.dir.cross(tangent);
            for x in -140..=140 {
                let dir = (crater.dir + (tangent * x as f32 + across * y as f32) / g.radius).normalize();
                let surface = g.center + dir * g.surface_radius(dir);
                for depth in [0.5, 1.5, 2.5] {
                    let p = (surface - dir * depth).floor().as_ivec3();
                    let material = g.voxel(p);
                    assert_eq!(material, rebuilt.voxel(p));
                    if !materials.is_granular(material) { continue; }
                    loose += 1;
                    assert_eq!(material, g.regolith, "the loose layer is sand, never a solid stand-in");
                }
            }
        }
        assert!(loose > 0, "the crater neighbourhood still has loose cover");
    }
}
