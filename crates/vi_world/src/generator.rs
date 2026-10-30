use anyhow::{ensure, Result};
use glam::{IVec3, Vec3};
use vi_core::config::{CraterOctave, WorldConfig, LAYER_WARP};
use vi_core::noise::{fbm, hash3, rand3, ridged, smoothstep, unit_f32};
use vi_core::{MaterialId, MaterialRegistry, AIR};

use crate::chunk::{Brick, Chunk, BRICKS_PER_AXIS, BRICKS_PER_CHUNK, BRICK_SIZE, BRICK_VOLUME, CHUNK_SIZE};
use crate::cubemap::{dir_to_face_uv, face_uv_to_dir, CubeMap};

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
    warp: CubeMap,
    regolith_noise: CubeMap,
    height_min: f32,
    height_max: f32,
    regolith: MaterialId,
    regolith_thickness: f32,
    regolith_variation: f32,
    /// (normalized top radius, material), outermost first.
    layers: Vec<(f32, MaterialId)>,
    core: MaterialId,
    core_radius: f32,
    hole_cell: f32,
    hole_probability: f32,
    boulder: MaterialId,
    boulder_density: f32,
    /// Boulder scatter cell edge and radius range, voxels.
    boulder_cell: f32,
    boulder_min_radius: f32,
    boulder_max_radius: f32,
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
        let height = CubeMap::build(res, |dir| surface_height(dir, radius, seed, &terrain));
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
            height,
            warp,
            regolith_noise,
            height_min,
            height_max,
            regolith: materials.require(&cfg.regolith.material)?,
            regolith_thickness: cfg.voxels(cfg.regolith.thickness_m),
            regolith_variation: cfg.voxels(cfg.regolith.thickness_variation_m),
            layers,
            core: materials.require(&cfg.core.material)?,
            core_radius: cfg.core.radius,
            hole_cell: cfg.voxels(cfg.core.hole_cell_m).max(2.0),
            hole_probability: cfg.core.hole_probability,
            boulder: materials.require(&cfg.terrain.boulder_material)?,
            boulder_density: cfg.terrain.boulder_density,
            boulder_cell: cfg.voxels(cfg.terrain.boulder_cell_m).max(2.0),
            boulder_min_radius: cfg.voxels(cfg.terrain.boulder_radius_m.0),
            boulder_max_radius: cfg.voxels(cfg.terrain.boulder_radius_m.1),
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

    pub fn surface_material(&self) -> MaterialId {
        self.regolith
    }

    pub fn outer_bound(&self) -> f32 {
        self.height_max + self.boulder_reach()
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
            if depth > -self.boulder_reach() && self.boulder_at(v, dir) {
                return self.boulder;
            }
            return AIR;
        }

        let regolith_depth =
            (self.regolith_thickness + self.regolith_variation * self.regolith_noise.sample(dir)).max(1.0);
        if depth < regolith_depth {
            return self.regolith;
        }

        let rn = r / self.radius;
        if rn < self.core_radius {
            return if self.cheese_hole(v) { AIR } else { self.core };
        }
        self.layer_material(rn + self.warp.sample(dir) * LAYER_WARP)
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

    /// Highest a boulder can stick out above the surface, voxels.
    fn boulder_reach(&self) -> f32 {
        self.boulder_max_radius * 1.5
    }

    /// Boulders scattered on a per-face 2D grid so every column sees the same candidate.
    fn boulder_at(&self, v: Vec3, dir: Vec3) -> bool {
        let (face, u, w) = dir_to_face_uv(dir);
        let scale = self.radius / self.boulder_cell;
        let cu = (u * scale).floor();
        let cw = (w * scale).floor();
        let key = IVec3::new(cu as i32, cw as i32, face as i32);
        let h = hash3(key, self.seed ^ 0xb01d_e500);
        if unit_f32(h) > self.boulder_density {
            return false;
        }
        let r = rand3(key, self.seed ^ 0xb01d_e501);
        let radius = self.boulder_min_radius + (self.boulder_max_radius - self.boulder_min_radius) * r.x;
        let margin = (radius / self.boulder_cell).min(0.45);
        let span = 1.0 - 2.0 * margin;
        let bu = (cu + margin + r.y * span) / scale;
        let bw = (cw + margin + r.z * span) / scale;
        let bdir = face_uv_to_dir(face, bu, bw).normalize();
        let centre = bdir * (self.height.sample(bdir) + radius * 0.3);
        // Slightly flattened spheres read more like rocks.
        let d = v - centre;
        let radial = d.dot(bdir);
        let flat = d - bdir * radial;
        flat.length_squared() + radial * radial * 1.6 < radius * radius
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
        let lo = dmin / self.radius;
        let hi = dmax / self.radius;
        if lo < self.core_radius {
            return None;
        }
        let a = self.layer_material(lo - LAYER_WARP);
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

        if dmin > hmax + CHUNK_HEIGHT_PAD + self.boulder_reach() {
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

    /// Fully materializes a chunk. Bricks that are provably homogeneous skip per-voxel work.
    pub fn generate_chunk(&self, coord: IVec3) -> Chunk {
        let origin = coord * CHUNK_SIZE;
        let regolith_max = self.regolith_max();
        let bricks: Box<[Brick; BRICKS_PER_CHUNK]> = Box::new(std::array::from_fn(|i| {
            let i = i as i32;
            let b = IVec3::new(i % BRICKS_PER_AXIS, (i / BRICKS_PER_AXIS) % BRICKS_PER_AXIS, i / (BRICKS_PER_AXIS * BRICKS_PER_AXIS));
            let bmin = origin + b * BRICK_SIZE;
            let min = bmin.as_vec3();
            let max = min + Vec3::splat(BRICK_SIZE as f32);
            let (dmin, dmax) = self.distance_range(min, max);
            let (hmin, hmax) = self.surface_range(min, max, 2);

            if dmin > hmax + BRICK_HEIGHT_PAD + self.boulder_reach() {
                return Brick::Uniform(AIR);
            }
            if dmax < hmin - BRICK_HEIGHT_PAD - regolith_max {
                if let Some(m) = self.uniform_layer(dmin, dmax) {
                    return Brick::Uniform(m);
                }
            }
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
    let p = dir * radius;
    let hills = fbm(p / (t.hills_scale * radius), 5, seed ^ 0x0011_1111) * t.hills_amplitude * radius;
    let ridge = ridged(p / (t.mesa_scale * radius), 3, seed ^ 0x0022_2222);
    let mesa = smoothstep(0.86, 0.90, ridge) * t.mesa_height * radius;
    let mut craters = 0.0;
    for (i, octave) in t.craters.iter().enumerate() {
        craters += crater_octave(p, radius, octave, seed ^ (0x0c4a_7e00 + i as u32));
    }
    radius + hills + mesa + craters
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
