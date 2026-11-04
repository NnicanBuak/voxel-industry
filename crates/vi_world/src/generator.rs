use anyhow::{ensure, Result};
use glam::{IVec3, Vec3};
use vi_core::config::{CraterOctave, WorldConfig, LAYER_WARP};
use vi_core::noise::{fbm, hash3, rand3, ridged, smoothstep, unit_f32};
use vi_core::{MaterialId, MaterialRegistry, AIR};

use crate::chunk::{Brick, Chunk, BRICKS_PER_AXIS, BRICKS_PER_CHUNK, BRICK_SIZE, BRICK_VOLUME, CHUNK_SIZE};
use crate::cubemap::CubeMap;

/// Increment whenever WorldConfig/position produce different terrain materials.
pub const GENERATOR_VERSION: u32 = 1;

/// Safety margin for height-range estimates from sparse samples, voxels.
const CHUNK_HEIGHT_PAD: f32 = 12.0;
const BRICK_HEIGHT_PAD: f32 = 6.0;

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
    seed: u32,
    crater_octaves: Vec<CraterOctave>,
    radius: f32,
    center: Vec3,
    dims_chunks: u32,
    height: CubeMap,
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
    /// Depth to which impacts dug through the loose layer, voxels: bedrock shows where a crater
    /// is deeper than the regolith blanket.
    excavation: CubeMap,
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
        ensure!(cfg.radius_voxels >= 32, "radius_voxels must be at least 32");
        ensure!(!cfg.layers.is_empty(), "at least one rock layer is required");

        let radius = cfg.radius_voxels as f32;
        let dims_chunks = cfg.world_chunks(CHUNK_SIZE as u32);
        let center = Vec3::splat((dims_chunks * CHUNK_SIZE as u32) as f32 * 0.5);
        let seed = cfg.seed;

        let res = cfg.heightmap_resolution.unwrap_or(cfg.radius_voxels).clamp(64, 4096);
        let terrain = cfg.terrain.clone();
        let spawn_crater = SpawnCrater::new(cfg, radius);
        let mountain = build_mountains(res, radius, seed, &terrain, spawn_crater.as_ref());
        // Plains are flattened to what regolith can hold; mountain relief is added afterwards and
        // may be as steep as rock.
        // Around the spawn point the hills and scatter craters fade out smoothly, so the spawn
        // crater sits in calm ground the way an impact into a plain would.
        let calm = |dir: Vec3| spawn_crater.as_ref().map_or(1.0, |c| c.calm(dir));
        let craters = |dir: Vec3| {
            crater_height(dir, radius, seed, &terrain) * calm(dir)
                + spawn_crater.as_ref().map_or(0.0, |c| c.profile(dir))
        };
        let mut height = CubeMap::build(res, |dir| radius + (plain_height(dir, radius, seed, &terrain) - radius) * calm(dir));
        if terrain.max_slope > 0.0 {
            height.limit_slope(radius, terrain.max_slope * PLAIN_SLOPE_SHARE);
        }
        // Craters and mountains keep their own steepness.
        height.add_with(|dir| mountain.sample(dir) + craters(dir));
        let excavation = CubeMap::build((res / 2).clamp(32, 768), |dir| (-craters(dir)).max(0.0));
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
            seed,
            crater_octaves: cfg.terrain.craters.clone(),
            radius,
            center,
            dims_chunks,
            uplift: terrain.mountain_uplift.clamp(0.0, 1.0),
            lift_max_n: terrain.mountain_uplift.clamp(0.0, 1.0) * mountain.min_max().1.max(0.0) / radius,
            mountain_peak: mountain.min_max().1.max(0.0),
            mountain,
            regolith_cover,
            excavation,
            height,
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

    pub fn outer_bound(&self) -> f32 {
        self.height_max
    }

    pub fn heap_bytes(&self) -> usize {
        self.height.heap_bytes() + self.warp.heap_bytes() + self.regolith_noise.heap_bytes()
    }

    /// Surface radius along `dir` (any length), voxels.
    #[inline]
    pub fn surface_radius(&self, dir: Vec3) -> f32 {
        self.height.sample(dir)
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
        regolith_depth -= self.excavation.sample(dir);
        if regolith_depth < 1.0 {
            regolith_depth = 0.0;
        }
        if depth < regolith_depth {
            return self.regolith;
        }

        // The added mountain volume is consolidated surface material. Digging through it
        // reaches the original strata; exposed peaks stay solid instead of shedding sand.
        if let Some(dense) = self.dense_regolith {
            if depth < self.mountain.sample(dir) {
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
        // Mountain bases vary with direction; this global lower bound keeps uniform storage
        // from replacing consolidated mountain material with the underlying rock layer.
        if self.dense_regolith.is_some() && dmax >= self.height_min - self.mountain_peak {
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
        if dmax < hmin - CHUNK_HEIGHT_PAD - self.regolith_max() {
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
        if dmax < hmin - BRICK_HEIGHT_PAD - self.regolith_max() {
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

/// Surface radius for a unit direction: hills, plateaus and craters on top of the mean radius.
/// Surface radius along unit `dir` before cube-map sampling, voxels. Pure in its inputs, so
/// previews can evaluate it without building a whole [`Generator`].
pub fn surface_height(dir: Vec3, radius: f32, seed: u32, t: &vi_core::config::TerrainConfig) -> f32 {
    terrain_height(dir, radius, seed, t, mountain_noise(dir * radius, radius, seed, t))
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
    let bowl = if d < 1.0 { (d * d - 1.0).max(-0.85) } else { 0.0 };
    let x = (d - 1.0) / 0.3;
    let rim = 0.3 * (-x * x).exp();
    bowl + rim
}

/// An ordinary impact crater centred on the spawn direction: a round bowl with a raised rim.
/// Hills and scatter craters fade out around it and mountains keep away; the loose layer is
/// dug through wherever the bowl is deeper than the regolith, so a deep floor is bare bedrock.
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
    fn new(cfg: &WorldConfig, moon: f32) -> Option<Self> {
        let t = &cfg.terrain;
        if t.spawn_crater_radius_m <= 0.0 || t.spawn_crater_depth_m <= 0.0 {
            return None;
        }
        Some(Self {
            dir: Vec3::from_array(cfg.spawn_direction).try_normalize()?,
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
        g.excavation = CubeMap::build(32, |_| 0.0);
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
    fn spawn_sits_in_a_natural_crater_with_bare_rock_floor_and_mountains_kept_away() {
        let mut cfg = load_config(1024);
        cfg.spawn_direction = [0.3, 0.8, 0.5];
        cfg.terrain.mountain_height = 0.08;
        cfg.terrain.mountain_scale = 0.2;
        cfg.terrain.mountain_coverage = 1.0;
        cfg.terrain.max_slope = 0.35;
        cfg.terrain.spawn_crater_radius_m = 12.0;
        cfg.terrain.spawn_crater_depth_m = 6.0;
        let g = Generator::new(&cfg, &load_materials()).unwrap();
        let spawn = Vec3::from_array(cfg.spawn_direction).normalize();
        let floor = g.surface_radius(spawn);
        let crater = 120.0;
        // The floor is bedrock all over, not regolith.
        let down = |dir: Vec3, voxels: f32| {
            let p = g.center() + dir.normalize() * (g.surface_radius(dir) - voxels);
            g.voxel(p.floor().as_ivec3())
        };
        assert_ne!(down(spawn, 1.0), g.surface_material(), "regolith on the crater floor");
        assert_ne!(down(spawn, 4.0), g.surface_material());
        assert!((1024.0 - floor - 60.0).abs() < 4.0, "floor must sit 6 m (60 voxels) down, at {floor}");

        // The floor stays roughly level around the spawn and no mountain rises within the crater.
        let side = spawn.cross(Vec3::Y).normalize();
        for k in 0..8 {
            let angle = k as f32 / 8.0 * std::f32::consts::TAU;
            let tangent = side * angle.cos() + side.cross(spawn) * angle.sin();
            let near = (spawn + tangent * (0.2 * crater / 1024.0)).normalize();
            assert!((g.surface_radius(near) - floor).abs() < 10.0, "uneven floor toward {k}");
            let wall = (spawn + tangent * (1.2 * crater / 1024.0)).normalize();
            assert!(g.surface_radius(wall) < 1024.0 + 25.0, "mountain on the rim toward {k}");
        }
    }
}
