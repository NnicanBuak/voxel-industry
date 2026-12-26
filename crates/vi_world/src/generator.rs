use anyhow::{ensure, Result};
use glam::{IVec3, Vec3};
use vi_core::config::{CraterOctave, WorldConfig, LAYER_WARP};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use vi_core::noise::{fbm, hash3, perlin3, rand3, ridged, smoothstep, unit_f32};
use vi_core::{MaterialId, MaterialRegistry, AIR};

use crate::chunk::{Brick, Chunk, BRICKS_PER_AXIS, BRICKS_PER_CHUNK, BRICK_SIZE, BRICK_VOLUME, CHUNK_SIZE};
use crate::caves::{CaveLayer, CaveNetwork, CaveTerrain};
use crate::cubemap::CubeMap;
use crate::ores::{ChamberHint, OreField, OreKind, OreTerrain};
use crate::ice_oceans::IceOceanGenerator;

pub const SURFACE_CAVE_MAP_MIP: u32 = 2;

const SURFACE_CAVE_DISTANCE_EMPTY: f32 = 1.0e6;

/// Safety margin for height-range estimates from sparse samples, voxels.
const CHUNK_HEIGHT_PAD: f32 = 12.0;
const BRICK_HEIGHT_PAD: f32 = 6.0;

/// Chunky generation state: blocks (cells, flat slabs) below the sand are evaluated at their
/// centre; detail zones keep voxel resolution.
struct Chunky {
    cell: i32,
    slab: i32,
    scale: f32,
    /// Noise value above which space belongs to a detail zone.
    threshold: f32,
    /// Surface flatness: below 1 the ground is flat enough for a slab.
    flat: CubeMap,
    /// 1 at crater rims and mountain feet, where detail is forced.
    feature: CubeMap,
    /// Largest distance from a voxel to the centre of its block, voxels.
    pad: f32,
    /// Loose sand is generated per voxel (see `ChunkyConfig::sand_voxels`).
    sand_voxels: bool,
}

/// Position a block's deep field is read at, relative to the moon centre.
#[derive(Clone, Copy)]
struct BlockPoint {
    v: Vec3,
    dir: Vec3,
    r: f32,
    /// Depth below the surface along `dir`, voxels.
    depth: f32,
}

/// Smallest moon radius that uses chunky generation, voxels.
const MIN_CHUNKY_RADIUS: u32 = 256;

/// Depth below the surface down to which crater rims and mountain feet force detail, voxels.
const FEATURE_DEPTH: f32 = 48.0;

/// Block decisions of the last queried cells; consecutive voxels share them.
#[derive(Clone, Copy)]
struct BlockMemo {
    uid: u64,
    slab_key: IVec3,
    slab_flat: bool,
    cell_key: IVec3,
    cell_blocky: bool,
}

/// Minimum corner and edge of a block, voxels.
type Block = (IVec3, i32);

thread_local! {
    static BLOCK_MEMO: Cell<BlockMemo> = const { Cell::new(BlockMemo { uid: 0, slab_key: IVec3::MIN, slab_flat: false, cell_key: IVec3::MIN, cell_blocky: false }) };
}

static NEXT_UID: AtomicU64 = AtomicU64::new(1);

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
    uid: u64,
    chunky: Option<Chunky>,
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
    /// Rare large bare-rock patches, 0..1; `None` before generator version 4.
    outcrop: Option<CubeMap>,
    /// Buried ice basins; `None` before generator version 4 or when disabled.
    ice: Option<IceOceanGenerator>,
    ice_material: Option<MaterialId>,
    /// Underground chambers and tunnels (version 4+).
    caves: Option<CaveNetwork>,
    /// Mineral deposit bodies (version 4+) and the material each kind turns into.
    ores: Option<OreField>,
    ore_materials: [Option<MaterialId>; 5],
    /// Spawn crater direction and radius (voxels): its original bare-floor sand rules are kept.
    spawn_zone: Option<(Vec3, f32)>,
    /// Original slope cover, used inside the spawn zone only.
    spawn_cover: Option<CubeMap>,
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
        let spawn_direction = select_spawn_direction(cfg);
        let spawn_crater = SpawnCrater::new(cfg, radius, spawn_direction);
        let mountain = build_mountains(res, radius, seed, &terrain, None);
        let craters = |dir: Vec3| {
            let scattered = crater_height(dir, radius, seed, &terrain);
            match &spawn_crater {
                Some(c) => scattered + c.profile(dir),
                None => scattered,
            }
        };
        let mut height = CubeMap::build(res, |dir| plain_height(dir, radius, seed, &terrain));
        if terrain.max_slope > 0.0 {
            height.limit_slope(radius, terrain.max_slope * PLAIN_SLOPE_SHARE);
        }
        height.add_with(|dir| mountain.sample(dir) + craters(dir));
        let surface_caves = CubeMap::build((res / 4).max(16), |_| SURFACE_CAVE_DISTANCE_EMPTY);
        let crater_relief = CubeMap::build((res / 2).clamp(32, 768), craters);
        let mountain_peak = mountain.min_max().1.max(0.0);
        let consolidated_max = mountain_peak + crater_relief.min_max().1.max(0.0);
        let regolith_cover = (terrain.max_slope > 0.0).then(|| {
            let cover_res = (res / 2).clamp(32, 512);
            let raw = CubeMap::build(cover_res, |dir| {
                regolith_cover(&height, dir, terrain.max_slope, radius, radius * 2.0 / cover_res as f32, MODERN_COVER_FROM, MODERN_COVER_TO)
            });
            smooth_cover(&raw, cover_res)
        });
        let outcrop = Some(build_outcrops((res / 2).clamp(64, 384), seed, spawn_direction));
        let ice = IceOceanGenerator::new(cfg, spawn_direction, res);
        let ice_material = if ice.is_some() { materials.id(ICE_MATERIAL) } else { None };
        let ice = ice.filter(|_| ice_material.is_some());
        let aux_res = (res / 4).max(32);
        let warp = CubeMap::build(aux_res, |dir| fbm(dir * 3.0, 3, seed ^ 0x5eed_0001));
        let regolith_noise = CubeMap::build(aux_res, |dir| fbm(dir * 9.0, 3, seed ^ 0x5eed_0002));
        let (height_min, height_max) = height.min_max();

        let mut layers = Vec::with_capacity(cfg.layers.len());
        for layer in &cfg.layers {
            layers.push((layer.top, materials.require(&layer.material)?));
        }
        layers.sort_by(|a, b| b.0.total_cmp(&a.0));

        let caves = {
            let iron = materials.id("iron_nickel");
            let cave_layers: Vec<CaveLayer> = layers.iter().enumerate().map(|(i, &(top, id))| {
                let bottom = layers.get(i + 1).map_or(0.0, |l| l.0).max(cfg.core.radius);
                CaveLayer { top: top.min(1.0), bottom, allowed: Some(id) != iron && top.min(1.0) > bottom }
            }).collect();
            let regolith_max = cfg.voxels(cfg.regolith.thickness_m) + cfg.voxels(cfg.regolith.thickness_variation_m).abs();
            let lift = terrain.mountain_uplift.clamp(0.0, 1.0);
            let surface = |d: Vec3| height.sample(d);
            let offset = |d: Vec3| mountain.sample(d) * lift / radius - warp.sample(d) * LAYER_WARP;
            let roof = |d: Vec3| regolith_max + CAVE_ROOF_MARGIN + mountain.sample(d).max(0.0) + crater_relief.sample(d).max(0.0);
            // Relief grows with the moon, so the flatness limits do too.
            let relief = radius / 1024.0;
            let gentle = |d: Vec3| {
                regolith_cover.as_ref().is_none_or(|c| c.sample(d) > 0.95)
                    && outcrop.as_ref().is_none_or(|o| o.sample(d) < 0.02)
                    && mountain.sample(d) < 2.0 * relief
                    && crater_relief.sample(d).abs() < 3.0 * relief
            };
            let half = (cfg.radius_voxels + cfg.margin_voxels) as f32;
            CaveNetwork::build(&cfg.caves, seed, radius, vi_core::units::VOXELS_PER_METRE, half, &cave_layers,
                &CaveTerrain { surface: &surface, offset: &offset, roof: &roof, gentle: &gentle }, spawn_direction,
                if terrain.chunky.enabled { terrain.chunky.cell_voxels as f32 } else { 0.0 })
        };

        let spawn_zone = spawn_crater.as_ref().map(|c| (c.dir, c.radius));
        let ore_materials: [Option<MaterialId>; 5] = OreKind::ALL.map(|k| materials.id(k.material_name()));
        let ores = {
            let cave_layers: Vec<CaveLayer> = layers.iter().enumerate().map(|(i, &(top, _))| {
                let bottom = layers.get(i + 1).map_or(0.0, |l| l.0).max(cfg.core.radius);
                CaveLayer { top: top.min(1.0), bottom, allowed: true }
            }).collect();
            let lift = terrain.mountain_uplift.clamp(0.0, 1.0);
            let surface = |d: Vec3| height.sample(d);
            let offset = |d: Vec3| mountain.sample(d) * lift / radius - warp.sample(d) * LAYER_WARP;
            // Debris is not buried under the start crater.
            let impact = |d: Vec3| match &spawn_crater {
                Some(c) if c.distance(d) < SPAWN_ZONE_RADII => 0.0,
                _ => crater_relief.sample(d),
            };
            let hints: Vec<ChamberHint> = caves.as_ref().map_or_else(Vec::new, |c| {
                c.chambers_detailed().map(|(centre, layer, r)| ChamberHint { centre, layer, radius: r }).collect()
            });
            let half = (cfg.radius_voxels + cfg.margin_voxels) as f32;
            OreField::build(seed, radius, half, &cave_layers,
                &OreTerrain { surface: &surface, offset: &offset, impact: &impact },
                &hints, ore_materials.map(|m| m.is_some()))
        };
        let spawn_cover = (spawn_zone.is_some() && terrain.max_slope > 0.0).then(|| {
            let cover_res = (res / 2).clamp(32, 512);
            CubeMap::build(cover_res, |dir| {
                self::regolith_cover(&height, dir, terrain.max_slope, radius, radius * 2.0 / cover_res as f32, PLAIN_SLOPE_SHARE, 1.0)
            })
        });
        let chunky = build_chunky(cfg, &height, &crater_relief, &mountain, seed, radius);
        Ok(Self {
            uid: NEXT_UID.fetch_add(1, Ordering::Relaxed),
            chunky,
            caves,
            ores,
            ore_materials,
            spawn_zone,
            spawn_cover,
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
            outcrop,
            ice,
            ice_material,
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

    /// Underground cave network (version 4+).
    pub fn caves(&self) -> Option<&CaveNetwork> {
        self.caves.as_ref()
    }

    /// Mineral deposit bodies (version 4+).
    pub fn ores(&self) -> Option<&OreField> {
        self.ores.as_ref()
    }

    /// Buried ice basins (version 4+).
    pub fn ice(&self) -> Option<&IceOceanGenerator> {
        self.ice.as_ref()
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
            + self.outcrop.as_ref().map_or(0, CubeMap::heap_bytes)
            + self.caves.as_ref().map_or(0, CaveNetwork::heap_bytes)
            + self.ores.as_ref().map_or(0, OreField::heap_bytes)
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

    /// Material of the voxel whose minimum corner is `p`.
    ///
    /// Outside the detail zones and the spawn crater the air boundary and the sand layer are
    /// read at the centre of the voxel's 4³ cell, and the deep field (caves, consolidated rock,
    /// layers, ore, ice) at the centre of its cell or, on flat ground, 16³ slab. A block is
    /// therefore one material, and the surface climbs in steps of a cell.
    pub fn voxel(&self, p: IVec3) -> MaterialId {
        let (surface, deep) = self.block_points(p);
        self.voxel_in(p, surface, deep)
    }

    /// Read positions of the surface and the deep field for voxel `p`; `None` where the voxel
    /// is generated on its own.
    fn block_points(&self, p: IVec3) -> (Option<BlockPoint>, Option<BlockPoint>) {
        let (cell, deep) = self.blocks(p);
        let point = |min: IVec3, size: i32| {
            let c = min.as_vec3() + Vec3::splat(size as f32 * 0.5) - self.center;
            let r = c.length();
            (r >= 1e-3).then(|| {
                let dir = c / r;
                BlockPoint { v: c, dir, r, depth: self.height.sample(dir) - r }
            })
        };
        (cell.and_then(|(m, s)| point(m, s)), deep.and_then(|(m, s)| point(m, s)))
    }

    fn voxel_in(&self, p: IVec3, surface_block: Option<BlockPoint>, deep_block: Option<BlockPoint>) -> MaterialId {
        let v = p.as_vec3() + Vec3::splat(0.5) - self.center;
        let r = v.length();
        if r < 1e-3 {
            return self.core;
        }
        let dir = v / r;
        let fine = BlockPoint { v, dir, r, depth: self.height.sample(dir) - r };
        // The spawn crater keeps its exact voxel rules.
        let (surface_block, deep_block) = if self.in_spawn_zone(dir) { (None, None) } else { (surface_block, deep_block) };
        // Loose sand is exact: a cell that may hold sand reads the surface per voxel, with the
        // sand thickness fixed at the cell centre so rock never forms slivers beside it.
        let mut sand_depth = None;
        let mut surface_block = surface_block;
        if let (Some(sb), Some(c)) = (surface_block, &self.chunky) {
            let pad = self.cell_pad();
            if c.sand_voxels && sb.depth > -pad && sb.depth < self.regolith_max() + pad {
                let thickness = self.regolith_depth(sb.dir);
                if thickness > 0.0 && sb.depth < thickness + pad {
                    sand_depth = Some(thickness);
                    surface_block = None;
                }
            }
        }
        let BlockPoint { dir: sdir, depth, .. } = surface_block.unwrap_or(fine);

        if depth < 0.0 {
            return AIR;
        }
        let BlockPoint { v: bv, dir: bdir, r: br, depth: bdepth } = deep_block.unwrap_or(fine);
        if let Some(caves) = &self.caves {
            if caves.may_reach(bv) && self.cave_air(caves, bv, bdir, br, bdepth) {
                return AIR;
            }
        }

        let regolith_depth = sand_depth.unwrap_or_else(|| self.regolith_depth(sdir));
        if depth < regolith_depth {
            // Only the loose generated layer is consolidated. The actual entrance tube (sampled
            // at the same deep-field point as the cavity) supplies the irregular support shape;
            // naturally exposed rock, ore and ice are never replaced with a foreign material.
            if let Some(dense) = self.dense_regolith {
                if self.caves.as_ref().is_some_and(|c| c.entrance_support(bv)) {
                    return dense;
                }
            }
            // NOTE: the loose layer is always sand. A voxel step with an open downhill cell
            // settles when the simulation first touches it; solid stand-ins on top of the sand
            // read as fake terrain (aimable, vacuumed with the sand, never falling).
            return self.regolith;
        }

        let crater_relief = self.crater_relief.sample(bdir);
        // Mountain uplift and raised crater rims carry a layer of consolidated material.
        if let Some(dense) = self.dense_regolith {
            if bdepth < self.mountain.sample(bdir) + crater_relief.max(0.0) {
                return dense;
            }
        }

        let rn = br / self.radius;
        if rn < self.core_radius {
            return if self.cheese_hole(bv) { AIR } else { self.core };
        }
        // Mountains push the strata up with them instead of sitting on flat layers.
        let lift = self.mountain.sample(bdir) * self.uplift / self.radius;
        let adjusted = rn - lift + self.warp.sample(bdir) * LAYER_WARP;
        let layer = self.layer_material(adjusted);
        if let Some(ores) = &self.ores {
            if let Some(kind) = ores.at(bv, self.layer_index(adjusted)) {
                if let Some(id) = self.ore_materials[kind.index()] {
                    return id;
                }
            }
        }
        if let (Some(ice), Some(id)) = (&self.ice, self.ice_material) {
            // Ice only fills the outermost rock layer, so it never opens onto deeper strata.
            if layer == self.layers[0].1 && ice.contains(bdir, bdepth, self.ice_cover(bdir, crater_relief)) {
                return id;
            }
        }
        layer
    }

    /// Cell holding `p` for the surface (4³, or 2³ in detail zones) and the deep-field block
    /// (slab or cell), each with its edge; `None` only inside the spawn crater.
    ///
    /// Depends only on the seed and the position: the choice between slab and cell and the
    /// detail mask are read at block centres, never at the order of generation.
    fn blocks(&self, p: IVec3) -> (Option<Block>, Option<Block>) {
        let Some(c) = self.chunky.as_ref() else { return (None, None) };
        BLOCK_MEMO.with(|memo| {
            let mut m = memo.get();
            if m.uid != self.uid {
                m = BlockMemo { uid: self.uid, slab_key: IVec3::MIN, slab_flat: false, cell_key: IVec3::MIN, cell_blocky: false };
            }
            let slab_key = p.div_euclid(IVec3::splat(c.slab));
            if m.slab_key != slab_key {
                m.slab_key = slab_key;
                m.slab_flat = self.is_flat_slab(c, slab_key);
            }
            let cell_key = p.div_euclid(IVec3::splat(c.cell));
            if m.cell_key != cell_key {
                m.cell_key = cell_key;
                let centre = (cell_key * c.cell).as_vec3() + Vec3::splat(c.cell as f32 * 0.5) - self.center;
                m.cell_blocky = !self.is_detail(c, centre, c.cell as f32);
            }
            memo.set(m);
            // Detail zones are generated in cells of half the edge (2³), never voxel by voxel;
            // only the spawn crater keeps single voxels.
            let cell = if m.cell_blocky {
                Some((cell_key * c.cell, c.cell))
            } else {
                let fine = c.cell / 2;
                let key = p.div_euclid(IVec3::splat(fine));
                let centre = (key * fine).as_vec3() + Vec3::splat(fine as f32 * 0.5) - self.center;
                let in_spawn = centre.try_normalize().is_none_or(|d| self.in_spawn_zone(d));
                (!in_spawn).then(|| (key * fine, fine))
            };
            let deep = if m.slab_flat { Some((slab_key * c.slab, c.slab)) } else { cell };
            (cell, deep)
        })
    }

    /// Minimum corner and edge of the deep-field block holding `p`; `None` in the spawn crater.
    pub fn block_of(&self, p: IVec3) -> Option<Block> {
        self.blocks(p).1
    }

    fn is_flat_slab(&self, c: &Chunky, key: IVec3) -> bool {
        let centre = (key * c.slab).as_vec3() + Vec3::splat(c.slab as f32 * 0.5) - self.center;
        let Some(dir) = centre.try_normalize() else { return false };
        c.flat.sample(dir) < 1.0 && !self.is_detail(c, centre, c.slab as f32)
    }

    /// Whether a block of edge `size` centred at `v` (relative to the moon centre) keeps voxel
    /// resolution: detail noise, the spawn crater, cave entrances, crater rims, mountain feet
    /// and ore bodies.
    fn is_detail(&self, c: &Chunky, v: Vec3, size: f32) -> bool {
        let Some(dir) = v.try_normalize() else { return true };
        if self.in_spawn_zone(dir) || perlin3(v / c.scale, self.seed ^ 0xc4a0_0001) > c.threshold {
            return true;
        }
        let half = size * 0.5;
        if c.feature.sample(dir) > 0.5 && self.height.sample(dir) - v.length() < FEATURE_DEPTH + half {
            return true;
        }
        self.caves.as_ref().is_some_and(|k| k.near_entrance(v, half + 8.0))
            || self.ores.as_ref().is_some_and(|o| o.intersects_aabb(v - Vec3::splat(half), v + Vec3::splat(half)))
    }

    /// Offset between the radius and the layer coordinate along `dir` (mountain uplift, warp).
    #[inline]
    fn layer_offset(&self, dir: Vec3) -> f32 {
        self.mountain.sample(dir) * self.uplift / self.radius - self.warp.sample(dir) * LAYER_WARP
    }

    /// Smallest depth at which an ordinary cavity may begin along `dir`, voxels.
    #[inline]
    fn cave_roof(&self, dir: Vec3) -> f32 {
        self.regolith_max() + CAVE_ROOF_MARGIN + self.mountain.sample(dir).max(0.0) + self.crater_relief.sample(dir).max(0.0)
    }

    fn layer_index(&self, rn: f32) -> usize {
        let mut index = 0;
        for (i, &(top, _)) in self.layers.iter().enumerate() {
            if rn <= top { index = i } else { break }
        }
        index
    }

    #[inline]
    fn cave_air(&self, caves: &CaveNetwork, v: Vec3, dir: Vec3, r: f32, depth: f32) -> bool {
        let layer = self.layer_index(r / self.radius - self.layer_offset(dir));
        caves.carves(v, layer, depth >= self.cave_roof(dir))
    }

    /// Within the spawn crater's bowl and rim, where the original generation stays untouched.
    #[inline]
    fn in_spawn_zone(&self, dir: Vec3) -> bool {
        self.spawn_zone.is_some_and(|(centre, radius)| {
            dir.dot(centre).clamp(-1.0, 1.0).acos() * self.radius / radius < SPAWN_ZONE_RADII
        })
    }

    /// Depth of the loose sand layer below the surface along `dir`, voxels; 0 for bare rock.
    fn regolith_depth(&self, dir: Vec3) -> f32 {
        let mut regolith_depth =
            (self.regolith_thickness + self.regolith_variation * self.regolith_noise.sample(dir)).max(1.0);
        if let Some(cover) = &self.regolith_cover {
            regolith_depth *= cover.sample(dir);
        }
        if self.in_spawn_zone(dir) {
            // The start crater keeps its original sand rules: the bowl is stripped of loose
            // cover, exactly as in earlier versions.
            regolith_depth = (self.regolith_thickness + self.regolith_variation * self.regolith_noise.sample(dir)).max(1.0);
            if let Some(cover) = &self.spawn_cover {
                regolith_depth *= cover.sample(dir);
            }
            if regolith_depth < 1.0 {
                regolith_depth = 0.0;
            }
            regolith_depth += self.crater_relief.sample(dir).min(0.0);
            return if regolith_depth < 1.0 { 0.0 } else { regolith_depth };
        }
        if let Some(outcrop) = &self.outcrop {
            // Version 4: the cover is measured from the finished surface (crater floors keep
            // their sand) and only rare, large outcrops are bare.
            regolith_depth *= 1.0 - smoothstep(OUTCROP_BARE_FROM, OUTCROP_BARE_TO, outcrop.sample(dir));
            return if regolith_depth < 1.0 { 0.0 } else { regolith_depth };
        }
        // Less than one voxel of cover would only be a speckle of loose grains.
        if regolith_depth < 1.0 {
            regolith_depth = 0.0;
        }
        // Sand does not settle on the sharp tips of the mountains.
        if self.mountain_peak > 1.0 {
            let tip = self.mountain.sample(dir) / self.mountain_peak;
            regolith_depth *= 1.0 - smoothstep(MOUNTAIN_BARE_FROM, 1.0, tip);
            if regolith_depth < 1.0 {
                regolith_depth = 0.0;
            }
        }
        regolith_depth += self.crater_relief.sample(dir).min(0.0);
        if regolith_depth < 1.0 {
            regolith_depth = 0.0;
        }
        regolith_depth
    }

    /// Depth the ice roof is measured from: the mean sand layer, or the consolidated mountain
    /// and rim material where that is deeper. Smooth, so the roof ignores single-grain relief.
    #[inline]
    fn ice_cover(&self, dir: Vec3, crater_relief: f32) -> f32 {
        self.regolith_thickness.max(self.mountain.sample(dir) + crater_relief.max(0.0))
    }

    /// Whether any cave primitive may overlap the world-space box `[min, max]`.
    fn caves_reach(&self, min: Vec3, max: Vec3) -> bool {
        let (lo, hi) = (min - self.center, max - self.center);
        self.caves.as_ref().is_some_and(|c| c.intersects_aabb(lo, hi))
            || self.ores.as_ref().is_some_and(|o| o.intersects_aabb(lo, hi))
    }

    /// Extra buried margin a box needs because ice may lie in it, voxels.
    fn ice_margin(&self, min: Vec3, max: Vec3, dmin: f32, dmax: f32, hmin: f32) -> f32 {
        let Some(ice) = &self.ice else { return 0.0 };
        let cover = self.regolith_thickness.max(self.consolidated_max);
        let depth_min = hmin - dmax;
        // A box this close to the centre spans a wide angle: do not trust corner samples.
        let wide = (max - min).length() * 0.5 > dmin * 0.04;
        let c = self.center;
        let mid = (min + max) * 0.5;
        let corners = (0..8).map(|i| Vec3::new(
            if i & 1 == 0 { min.x } else { max.x },
            if i & 2 == 0 { min.y } else { max.y },
            if i & 4 == 0 { min.z } else { max.z },
        ));
        let dirs = corners.chain([mid]).filter_map(|p| (p - c).try_normalize());
        if wide || ice.intersects(dirs, depth_min, cover) { ice.max_depth(cover) } else { 0.0 }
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

    /// Largest distance from a voxel to the point its deep field is read at, voxels.
    fn block_pad(&self) -> f32 {
        self.chunky.as_ref().map_or(0.0, |c| c.pad)
    }

    /// Largest distance from a voxel to the centre of its cell, where the surface is read, voxels.
    fn cell_pad(&self) -> f32 {
        self.chunky.as_ref().map_or(0.0, |c| c.cell as f32 * 0.5 * 3f32.sqrt() * 1.6 + 1.0)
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

        if dmin > hmax + CHUNK_HEIGHT_PAD + self.cell_pad() {
            return ChunkClass::Uniform(AIR);
        }
        // The deep field is read at block centres, up to `pad` away from the voxels.
        let pad = self.block_pad();
        let (qmin, qmax) = (min - Vec3::splat(pad), max + Vec3::splat(pad));
        let (qdmin, qdmax) = (dmin - pad, dmax + pad);
        let margin = self.regolith_max().max(self.ice_margin(qmin, qmax, qdmin, qdmax, hmin)) + pad;
        if dmax < hmin - CHUNK_HEIGHT_PAD - margin {
            if self.caves_reach(qmin, qmax) {
                return ChunkClass::Procedural;
            }
            return match self.uniform_layer(qdmin, qdmax) {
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

        if dmin > hmax + BRICK_HEIGHT_PAD + self.cell_pad() {
            return Some(AIR);
        }
        let pad = self.block_pad();
        let (qmin, qmax) = (min - Vec3::splat(pad), max + Vec3::splat(pad));
        let (qdmin, qdmax) = (dmin - pad, dmax + pad);
        let margin = self.regolith_max().max(self.ice_margin(qmin, qmax, qdmin, qdmax, hmin)) + pad;
        if dmax < hmin - BRICK_HEIGHT_PAD - margin && !self.caves_reach(qmin, qmax) {
            if let Some(m) = self.uniform_layer(qdmin, qdmax) {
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
            // Cell by cell, so a block's centre is worked out once for all its voxels.
            let step = self.chunky.as_ref().map_or(BRICK_SIZE, |c| (c.cell / 2).min(BRICK_SIZE));
            for cz in (0..BRICK_SIZE).step_by(step as usize) {
                for cy in (0..BRICK_SIZE).step_by(step as usize) {
                    for cx in (0..BRICK_SIZE).step_by(step as usize) {
                        let (sb, db) = self.block_points(bmin + IVec3::new(cx, cy, cz));
                        for z in cz..cz + step {
                            for y in cy..cy + step {
                                for x in cx..cx + step {
                                    data[(x + y * BRICK_SIZE + z * BRICK_SIZE * BRICK_SIZE) as usize] = self.voxel_in(bmin + IVec3::new(x, y, z), sb, db);
                                }
                            }
                        }
                    }
                }
            }
            let mut brick = Brick::Dense(data);
            brick.compact();
            brick
        }));
        let mut chunk = Chunk::Bricked(bricks.into());
        chunk.compact();
        chunk
    }

    /// Whether a cave primitive may carve air inside region `coord`. The GPU's procedural
    /// terrain models only surface and core cavities, so such a region must never stay a
    /// bare `Procedural` entry: the far field would draw it as solid rock.
    pub fn region_has_caves(&self, coord: IVec3) -> bool {
        let min = (coord * CHUNK_SIZE).as_vec3();
        let max = min + Vec3::splat(CHUNK_SIZE as f32);
        self.caves.as_ref().is_some_and(|c| c.intersects_aabb(min - self.center, max - self.center))
    }

    /// Render-only 4³ silhouette of region `coord`, without generating its voxels. Chunks the
    /// generator proves homogeneous are exact; the others take 4×4×4 voxel samples and follow
    /// the rule of `Chunk::coarse_proxy`: the most common solid material when at least half of
    /// the samples are solid, otherwise air.
    pub fn silhouette(&self, coord: IVec3) -> Box<[MaterialId; 64]> {
        const N: i32 = 4;
        let origin = coord * CHUNK_SIZE;
        Box::new(std::array::from_fn(|b| {
            let b = b as i32;
            let base = origin + IVec3::new(b % 4, b / 4 % 4, b / 16) * BRICK_SIZE;
            if let Some(m) = self.uniform_brick(base) {
                return m;
            }
            // Coarse pass: 2×2×2 samples. A unanimous chunk is taken as is; mixed ones (cave
            // walls, surface) refine to 4×4×4. Most chunks of a cave region are unanimous.
            let probe = |n: i32, counts: &mut [u8; 256]| {
                let step = BRICK_SIZE / n;
                let mut solid = 0;
                for i in 0..n * n * n {
                    let m = self.voxel(base + IVec3::new(i % n, i / n % n, i / (n * n)) * step + IVec3::splat(step / 2));
                    if m != AIR {
                        counts[m as usize] += 1;
                        solid += 1;
                    }
                }
                solid
            };
            let mut counts = [0u8; 256];
            let solid = probe(2, &mut counts);
            if solid == 0 {
                return AIR;
            }
            let mut n = 2;
            let mut solid = solid;
            if solid < 8 || counts.iter().filter(|&&c| c > 0).count() > 1 {
                counts = [0u8; 256];
                solid = probe(N, &mut counts);
                n = N;
            }
            if solid * 2 <= n * n * n {
                return AIR;
            }
            (0..256).max_by_key(|&m| counts[m]).unwrap_or(0) as MaterialId
        }))
    }

    /// Every region a cave primitive may reach, ascending by index (`x + y·n + z·n²`), for the
    /// world's air-proxy queue. One cheap box test per region (about 10 ms for 68³ regions).
    pub fn cave_regions(&self, dims: i32) -> Vec<u32> {
        let mut out = Vec::new();
        if self.caves.is_none() {
            return out;
        }
        for z in 0..dims {
            for y in 0..dims {
                for x in 0..dims {
                    if self.region_has_caves(IVec3::new(x, y, z)) {
                        out.push((x + y * dims + z * dims * dims) as u32);
                    }
                }
            }
        }
        out
    }

    /// Representative material for an unmaterialized chunk (used for GPU proxies).
    pub fn approx_material(&self, coord: IVec3) -> MaterialId {
        let p = coord * CHUNK_SIZE + IVec3::splat(CHUNK_SIZE / 2);
        let m = self.voxel(p);
        let local = m == AIR || self.ore_materials.contains(&Some(m)) || Some(m) == self.ice_material;
        if !local {
            return m;
        }
        // A cavity, ore body or ice lens at the sample point: the proxy of the whole chunk
        // still stands for the surrounding rock.
        let v = p.as_vec3() + Vec3::splat(0.5) - self.center;
        let dir = v.normalize_or_zero();
        if (self.caves.is_some() || self.ores.is_some() || self.ice.is_some()) && dir != Vec3::ZERO && v.length() < self.height.sample(dir) {
            return self.layer_material(v.length() / self.radius - self.layer_offset(dir));
        }
        self.core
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
/// Flatness and feature maps plus the detail-noise threshold for chunky generation.
fn build_chunky(cfg: &WorldConfig, height: &CubeMap, crater_relief: &CubeMap, mountain: &CubeMap, seed: u32, radius: f32) -> Option<Chunky> {
    let k = &cfg.terrain.chunky;
    // Tiny moons (tests, previews) are smaller than the blocks' reach: the core and sand layer would be quantized away.
    if !k.enabled || cfg.radius_voxels < MIN_CHUNKY_RADIUS || k.cell_voxels == 0 || k.cell_voxels % 2 != 0 || BRICK_SIZE as u32 % k.cell_voxels != 0 || k.slab_voxels % k.cell_voxels != 0 || CHUNK_SIZE as u32 % k.slab_voxels != 0 {
        return None;
    }
    let res = (cfg.heightmap_resolution.unwrap_or(cfg.radius_voxels).clamp(64, 4096) / 2).clamp(32, 512);
    let reach = k.slab_voxels as f32;
    let frame = |dir: Vec3| {
        let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let e1 = dir.cross(axis).normalize();
        (e1, dir.cross(e1))
    };
    let flat = CubeMap::build(res, |dir| {
        let (e1, e2) = frame(dir);
        let at = |e: Vec3, s: f32| height.sample(dir + e * (s * reach / radius));
        let h0 = height.sample(dir);
        let (a, b, c, d) = (at(e1, 1.0), at(e1, -1.0), at(e2, 1.0), at(e2, -1.0));
        let slope = (a - b).abs().max((c - d).abs()) / (2.0 * reach);
        let curvature = (a + b + c + d - 4.0 * h0).abs() * 0.25;
        (slope / k.flat_slope.max(1e-4)).max(curvature / k.flat_curvature.max(1e-4))
    });
    let peak = mountain.min_max().1.max(1.0);
    let feature = CubeMap::build(res, |dir| {
        let (e1, e2) = frame(dir);
        let relief = |s: f32, e: Vec3| crater_relief.sample(dir + e * (s * reach / radius));
        let grad = (relief(1.0, e1) - relief(-1.0, e1)).abs().max((relief(1.0, e2) - relief(-1.0, e2)).abs()) / (2.0 * reach);
        let m = mountain.sample(dir);
        let foot = m > 1.0 && m < 0.25 * peak;
        f32::from(grad > 0.12 || foot)
    });
    // Threshold giving the wanted share of space above it, from a fixed sample of the noise.
    let mut samples: Vec<f32> = (0..4096)
        .map(|i| perlin3(rand3(IVec3::new(i, 7, 3), 0x5a17) * 64.0, seed ^ 0xc4a0_0001))
        .collect();
    samples.sort_by(f32::total_cmp);
    let share = k.detail_share.clamp(0.0, 1.0);
    let index = (((1.0 - share) * samples.len() as f32) as usize).min(samples.len() - 1);
    let threshold = if share >= 1.0 { f32::MIN } else { samples[index] };
    Some(Chunky {
        cell: k.cell_voxels as i32,
        slab: k.slab_voxels as i32,
        scale: k.detail_scale.max(8.0),
        threshold,
        flat,
        feature,
        pad: k.slab_voxels as f32 * 0.5 * 3f32.sqrt() + 1.0,
        sand_voxels: k.sand_voxels,
    })
}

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

/// Spawn crater radii around the spawn point that keep the original sand rules.
const SPAWN_ZONE_RADII: f32 = 2.2;

/// Clearance between the sand blanket and the top of an ordinary cavity, voxels.
const CAVE_ROOF_MARGIN: f32 = 12.0;

/// Material name of buried ice; worlds whose material table lacks it simply have no ice.
const ICE_MATERIAL: &str = "ice";

/// Version 4 cover thins over a wider slope band, as shares of `max_slope`, then is blurred.
const MODERN_COVER_FROM: f32 = 0.8;
const MODERN_COVER_TO: f32 = 1.15;

/// Outcrop mask range over which the sand cover disappears.
const OUTCROP_BARE_FROM: f32 = 0.15;
const OUTCROP_BARE_TO: f32 = 0.85;

/// Noise level where large outcrops start, and the transition width above it.
const OUTCROP_LEVEL: f32 = 0.70;
const OUTCROP_EDGE: f32 = 0.10;
/// Angular distance from the spawn point kept free of outcrops, radians.
const OUTCROP_SPAWN_CLEAR: (f32, f32) = (0.70, 0.90);

/// Soft version of the slope cover: averaged over a few texels so that map cells and cube
/// faces leave no square patches, then squared so thin slivers do not creep onto cliffs.
fn smooth_cover(raw: &CubeMap, res: u32) -> CubeMap {
    let step = 1.6 / res as f32;
    CubeMap::build(res, |dir| {
        let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = dir.cross(axis).normalize();
        let v = dir.cross(u);
        let mut sum = raw.sample(dir);
        for t in [u, -u, v, -v, (u + v).normalize(), (u - v).normalize(), (-u + v).normalize(), (-u - v).normalize()] {
            sum += raw.sample((dir + t * step * 2.0).normalize());
        }
        let mean = sum / 9.0;
        mean * mean
    })
}

/// Rare, large, ragged patches of bare rock. Thresholded low-frequency noise, so patches span
/// tens of metres with irregular rims; they stay clear of the spawn crater.
fn build_outcrops(res: u32, seed: u32, spawn: Vec3) -> CubeMap {
    CubeMap::build(res, |dir| {
        let broad = fbm(dir * 3.4, 3, seed ^ 0x0c20_0001) * 0.5 + 0.5;
        let ragged = fbm(dir * 22.0, 3, seed ^ 0x0c20_0002) * 0.05;
        let patch = smoothstep(OUTCROP_LEVEL, OUTCROP_LEVEL + OUTCROP_EDGE, broad + ragged);
        let away = dir.dot(spawn.normalize_or_zero()).clamp(-1.0, 1.0).acos();
        patch * smoothstep(OUTCROP_SPAWN_CLEAR.0, OUTCROP_SPAWN_CLEAR.1, away)
    })
}

/// Share of `max_slope` that plains are limited to; regolith thins out between it and the limit.
const PLAIN_SLOPE_SHARE: f32 = 0.85;

/// Share of the regolith blanket kept at `dir`: full on gentle ground, none on steep faces
/// where loose grains could not rest. Slope is the steepest central difference over a span of
/// one height-map texel, taken over the cover texel's neighbourhood so that thin cliffs and
/// small crater walls are not averaged away.
fn regolith_cover(height: &CubeMap, dir: Vec3, max_slope: f32, radius: f32, reach: f32, from: f32, to: f32) -> f32 {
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
    1.0 - smoothstep(from * max_slope, to * max_slope, slope)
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
}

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
        })
    }

    /// Distance from the spawn point over the crater radius.
    fn distance(&self, dir: Vec3) -> f32 {
        dir.dot(self.dir).clamp(-1.0, 1.0).acos() * self.moon / self.radius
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
        g.outcrop = None;
        g.caves = None;
        g.ice = None;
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

#[cfg(test)]
mod modern_surface_tests {
    use super::*;
    use crate::test_util::{load_config, load_materials};
    use rayon::prelude::*;

    fn fibonacci(n: usize) -> impl Iterator<Item = Vec3> {
        (0..n).map(move |i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let ring = (1.0 - y * y).sqrt();
            let phi = i as f32 * 2.399_963;
            Vec3::new(ring * phi.cos(), y, ring * phi.sin())
        })
    }

    fn world_config() -> WorldConfig {
        let mut cfg = load_config(1024);
        cfg.heightmap_resolution = Some(192);
        // Production-like cover: 5.5 m of sand.
        cfg.regolith.thickness_m = 5.5;
        cfg.regolith.thickness_variation_m = 0.5;
        cfg.ice.enabled = true;
        cfg.caves.enabled = true;
        // Production strata; the shared fixture has a much thinner outer layer.
        let defaults = WorldConfig::default();
        cfg.layers = defaults.layers;
        cfg.core = defaults.core;
        cfg
    }

    fn top_material(g: &Generator, dir: Vec3, depth: f32) -> MaterialId {
        let p = g.center + dir * (g.surface_radius(dir) - depth);
        g.voxel(p.floor().as_ivec3())
    }

    #[test]
    fn sand_covers_most_of_the_surface_and_bare_rock_is_rare() {
        let materials = load_materials();
        let mut cfg = world_config();
        // Sand share was set for the former cave defaults; the new ones put many wide collars on a 1024-voxel moon.
        (cfg.caves.density, cfg.caves.size, cfg.caves.entrance_chance) = (1.0, 1.0, 0.25);
        let g = Generator::new(&cfg, &materials).unwrap();
        let sand = materials.require("regolith").unwrap();
        let (mut sandy, mut total) = (0, 0);
        for dir in fibonacci(40_000) {
            total += 1;
            if top_material(&g, dir, 1.5) == sand {
                sandy += 1;
            }
        }
        let share = sandy as f32 / total as f32;
        assert!(share > 0.90, "sand covers only {share} of the surface");
    }

    #[test]
    fn ice_is_solid_below_the_sand_and_never_exposed() {
        let materials = load_materials();
        let ice = materials.require("ice").unwrap();
        let sand = materials.require("regolith").unwrap();
        assert!(!materials.is_granular(ice));
        assert_eq!(materials.get(ice).fracture_product, materials.require("ice_chips").unwrap());
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let mut basin_columns = 0;
        let mut ice_columns = 0;
        for dir in fibonacci(60_000) {
            // Surface layer is never ice.
            assert_ne!(top_material(&g, dir, 0.5), ice);
            let mut found = false;
            let mut depth = 0.0;
            while depth < 170.0 {
                let m = top_material(&g, dir, depth);
                if m == ice {
                    found = true;
                    assert!(depth > 20.0, "ice only {depth} voxels under the surface");
                }
                depth += 1.0;
            }
            if found {
                ice_columns += 1;
            }
            if g.ice.as_ref().unwrap().thickness_at(dir) > 10.0 {
                basin_columns += 1;
            }
        }
        assert!(basin_columns > 200, "thick basins found: {basin_columns}");
        assert!(ice_columns > 200, "ice columns found: {ice_columns}");
        let _ = sand;
    }

    #[test]
    fn classification_matches_per_voxel_generation_around_ice() {
        let materials = load_materials();
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let ice_id = materials.require("ice").unwrap();
        let dir = fibonacci(60_000)
            .filter(|d| g.ice.as_ref().unwrap().thickness_at(*d) > 25.0)
            .nth(7)
            .expect("a thick basin");
        let base = (g.center + dir * (g.surface_radius(dir) - 90.0)).floor().as_ivec3() / CHUNK_SIZE;
        let mut seen_ice = false;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let coord = base + IVec3::new(dx, dy, dz);
                    let chunk = g.generate_chunk(coord);
                    for z in (0..CHUNK_SIZE).step_by(3) {
                        for y in (0..CHUNK_SIZE).step_by(3) {
                            for x in (0..CHUNK_SIZE).step_by(3) {
                                let want = g.voxel(coord * CHUNK_SIZE + IVec3::new(x, y, z));
                                assert_eq!(chunk.get(x, y, z), Some(want));
                                seen_ice |= want == ice_id;
                            }
                        }
                    }
                    if let ChunkClass::Uniform(m) = g.classify_chunk(coord) {
                        assert_ne!(m, ice_id);
                    }
                }
            }
        }
        assert!(seen_ice, "the test volume should contain ice");
    }

    fn random_points(n: usize, lo: f32, hi: f32, seed: u32) -> impl Iterator<Item = Vec3> {
        (0..n).map(move |i| {
            let r = rand3(IVec3::new(i as i32, 7, 3), seed);
            let dir = fibonacci_dir(i, n);
            dir * (lo + (hi - lo) * r.x)
        })
    }

    fn fibonacci_dir(i: usize, n: usize) -> Vec3 {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let ring = (1.0 - y * y).sqrt();
        let phi = i as f32 * 2.399_963;
        Vec3::new(ring * phi.cos(), y, ring * phi.sin())
    }

    #[test]
    fn caves_stay_inside_their_layers_below_the_roof_and_never_enter_iron() {
        let materials = load_materials();
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let caves = g.caves.as_ref().unwrap();
        assert!(caves.chamber_count() > 50, "chambers: {}", caves.chamber_count());
        assert!((2..=150).contains(&caves.entrances().len()), "entrances: {}", caves.entrances().len());
        let iron = materials.require("iron_nickel").unwrap();
        let mut open = [0usize; 8];
        for v in random_points(400_000, g.radius * 0.30, g.radius * 1.0, 11) {
            let p = (g.center + v).floor().as_ivec3();
            if g.voxel(p) != AIR {
                continue;
            }
            // Evaluate at the voxel centre, as the generator does.
            let v = p.as_vec3() + Vec3::splat(0.5) - g.center;
            let dir = v.normalize();
            let depth = g.surface_radius(dir) - v.length();
            if depth < 0.0 {
                continue;
            }
            let near_entrance = caves.entrances().iter().any(|e| dir.dot(e.dir) > 0.97)
                || caves.ramps().iter().any(|r| r.points.iter().any(|p| (*p - v).length() < r.radius * 3.5));
            let layer = g.layer_index(v.length() / g.radius - g.layer_offset(dir));
            open[layer] += 1;
            if !near_entrance {
                assert!(depth >= g.cave_roof(dir) - 1.5, "cavity only {depth} below the surface");
            }
            let rn = v.length() / g.radius;
            if rn >= g.core_radius {
                assert_ne!(g.layer_material(rn - g.layer_offset(dir)), iron, "cavity in iron-nickel");
            }
        }
        assert!(open[0] > 0 && open[1] > 0 && open[2] > 0, "caves per layer {open:?}");
        assert_eq!(open[5], 0, "iron-nickel layer has no caves");
    }

    const CAVE_PROXY_RADIUS_TEST: i32 = 24;

    fn chamber_region(g: &Generator) -> IVec3 {
        let caves = g.caves.as_ref().unwrap();
        let (centre, _) = caves.chamber_centres().nth(30).unwrap();
        (g.center + centre).floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE))
    }

    #[test]
    fn cave_region_silhouette_keeps_air_and_rock_apart() {
        let materials = load_materials();
        let g = Generator::new(&world_config(), &materials).unwrap();
        let coord = chamber_region(&g);
        assert!(g.region_has_caves(coord));
        let silhouette = g.silhouette(coord);
        let air = silhouette.iter().filter(|&&m| m == AIR).count();
        assert!(air > 0, "a chamber region has air chunks in its silhouette");
        // Agreement with the exact data: a silhouette chunk is air exactly when the exact
        // proxy is air, up to boundary chunks near the half-filled threshold.
        let exact = g.generate_chunk(coord).coarse_proxy();
        let agree = silhouette.iter().zip(exact.iter()).filter(|(a, b)| (**a == AIR) == (**b == AIR)).count();
        assert!(agree >= 56, "silhouette matches the exact proxy in {agree}/64 chunks");
        // Far above the surface everything is air; deep inside rock without caves nothing is.
        let sky = IVec3::new(0, (g.radius as i32 + 400) / CHUNK_SIZE, 0) + (g.center.as_ivec3() / CHUNK_SIZE);
        assert!(g.silhouette(sky).iter().all(|&m| m == AIR));
    }

    #[test]
    fn unloading_a_cave_region_keeps_its_air() {
        let materials = load_materials();
        let cfg = world_config();
        let (mut world, _) = crate::VoxelWorld::generate(&cfg, materials).unwrap();
        let coord = chamber_region(world.generator());
        let i = world.chunk_index(coord).unwrap();
        world.materialize(i);
        let exact = world.chunk(i).coarse_proxy();
        assert!(exact.iter().any(|&m| m == AIR), "the chamber region has air chunks");
        world.drain_dirty();
        world.set_idle_eviction(Some(240));
        for _ in 0..300 {
            world.stream_visible(&[], Vec3::ZERO);
        }
        let Chunk::Coarse(proxy) = world.chunk(i) else { panic!("a cave region must not become bare procedural rock") };
        let wrong = proxy.iter().zip(exact.iter()).filter(|(a, b)| (**a == AIR) != (**b == AIR)).count();
        assert!(wrong == 0, "{wrong} chunks changed between air and rock");
        assert!(world.drain_dirty().iter().any(|&(c, mask)| c as usize == i && mask == u64::MAX), "proxy is uploaded");
    }

    #[test]
    fn cave_proxy_arrives_before_the_region_is_ever_requested() {
        let materials = load_materials();
        let (mut world, _) = crate::VoxelWorld::generate(&world_config(), materials).unwrap();
        let coord = chamber_region(world.generator());
        let i = world.chunk_index(coord).unwrap();
        assert!(matches!(world.chunk(i), Chunk::Procedural));
        let focus = ((coord + IVec3::new(5, 0, 0)) * CHUNK_SIZE).as_vec3();
        // Nothing visible, nothing near: only the cave queue can fill the region.
        let t = std::time::Instant::now();
        while matches!(world.chunk(i), Chunk::Procedural) {
            assert!(t.elapsed().as_secs() < 120, "no silhouette for a cave region in range");
            world.stream_visible(&[], focus);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let Chunk::Coarse(proxy) = world.chunk(i) else { panic!("expected a silhouette") };
        assert!(proxy.iter().any(|&m| m == AIR));
        // Far from the focus the proxy is dropped again, so the live count stays bounded.
        let far = ((coord + IVec3::new(CAVE_PROXY_RADIUS_TEST + 6, 0, 0)) * CHUNK_SIZE).as_vec3();
        world.stream_visible(&[], far);
        assert!(matches!(world.chunk(i), Chunk::Procedural), "silhouette outside the radius is dropped");
    }

    #[test]
    fn every_cave_region_near_the_focus_gets_a_silhouette_quickly() {
        let (mut world, _) = crate::VoxelWorld::generate(&world_config(), load_materials()).unwrap();
        let focus_region = chamber_region(world.generator());
        let focus = ((focus_region) * CHUNK_SIZE).as_vec3() + Vec3::splat(16.0);
        let mut wanted = Vec::new();
        for z in -5..=5 { for y in -5..=5 { for x in -5..=5 {
            let c = focus_region + IVec3::new(x, y, z);
            if world.generator().region_has_caves(c) { wanted.push(world.chunk_index(c).unwrap()); }
        } } }
        assert!(wanted.len() > 50, "{} cave regions around the chamber", wanted.len());
        let t = std::time::Instant::now();
        loop {
            world.stream_visible(&[], focus);
            let missing = wanted.iter().filter(|&&i| matches!(world.chunk(i), Chunk::Procedural)).count();
            if missing == 0 { break; }
            assert!(t.elapsed().as_secs() < 60, "{missing}/{} cave regions still bare rock", wanted.len());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        println!("{} cave regions covered in {:?}", wanted.len(), t.elapsed());
    }

    #[test]
    fn regions_with_air_the_gpu_terrain_cannot_model_are_all_flagged() {
        let g = Generator::new(&world_config(), &load_materials()).unwrap();
        let base = chamber_region(&g);
        let (mut unflagged, mut checked) = (Vec::new(), 0);
        for dz in -6..=6 { for dy in -6..=6 { for dx in -6..=6 {
            let c = base + IVec3::new(dx, dy, dz);
            checked += 1;
            if g.region_has_caves(c) { continue; }
            let mut unmodelled = 0;
            for z in (0..CHUNK_SIZE).step_by(2) { for y in (0..CHUNK_SIZE).step_by(2) { for x in (0..CHUNK_SIZE).step_by(2) {
                let p = c * CHUNK_SIZE + IVec3::new(x, y, z);
                if g.voxel(p) != AIR { continue; }
                let v = p.as_vec3() + Vec3::splat(0.5) - g.center;
                let r = v.length();
                if r < 1e-3 { continue; }
                let surface = g.height.sample(v / r);
                if r > surface || (r / g.radius < g.core_radius && g.cheese_hole(v)) { continue; }
                unmodelled += 1;
            } } }
            if unmodelled > 0 { unflagged.push((c - base, unmodelled)); }
        } } }
        assert!(unflagged.is_empty(), "{} of {checked} regions hold air the GPU does not model but are not flagged: {:?}", unflagged.len(), &unflagged[..unflagged.len().min(8)]);
    }

    #[test]
    fn eviction_has_hysteresis_around_the_focus() {
        let materials = load_materials();
        let (mut world, _) = crate::VoxelWorld::generate(&world_config(), materials).unwrap();
        let top = (world.center().as_ivec3() + IVec3::Y * 1000).div_euclid(IVec3::splat(CHUNK_SIZE));
        let (near, far) = (top, top + IVec3::new(4, 0, 0));
        let (a, b) = (world.chunk_index(near).unwrap(), world.chunk_index(far).unwrap());
        assert!(!world.generator().region_has_caves(near) && !world.generator().region_has_caves(far));
        world.materialize(a);
        world.materialize(b);
        // Focus two regions from `near` (outside the request ring of 1) and four from `far`.
        let focus = ((top + IVec3::new(-2, 0, 0)) * CHUNK_SIZE).as_vec3() + Vec3::splat(16.0);
        world.set_idle_eviction(Some(240));
        for _ in 0..300 {
            world.stream_visible(&[], focus);
        }
        assert!(matches!(world.chunk(a), Chunk::Bricked(_) | Chunk::Uniform(_)), "two regions away stays loaded");
        assert!(matches!(world.chunk(b), Chunk::Procedural), "six regions away is evicted");
    }

    /// Cave regions spread over the whole network, `n` of them.
    fn sample_cave_regions(g: &Generator, n: usize) -> Vec<IVec3> {
        let dims = (g.radius as i32 * 2 + 64) / CHUNK_SIZE + 2;
        let all = g.cave_regions(dims);
        assert!(all.len() > 1000, "{} cave regions", all.len());
        let step = all.len() / n;
        all.iter().step_by(step).map(|&i| {
            let i = i as i32;
            IVec3::new(i % dims, i / dims % dims, i / (dims * dims))
        }).collect()
    }

    #[test]
    fn cave_silhouette_matches_generation_across_the_network() {
        let g = Generator::new(&world_config(), &load_materials()).unwrap();
        let (mut total, mut agree, mut false_stone, mut false_air, mut away_from_boundary) = (0, 0, 0, 0, 0);
        for coord in sample_cave_regions(&g, 24) {
            let silhouette = g.silhouette(coord);
            let exact = g.generate_chunk(coord).coarse_proxy();
            let class = |a: &[MaterialId; 64], c: IVec3| a[(c.x + c.y * 4 + c.z * 16) as usize] == AIR;
            for b in 0..64 {
                let c = IVec3::new(b % 4, b / 4 % 4, b / 16);
                total += 1;
                let (s, e) = (class(&silhouette, c), class(&exact, c));
                if s == e {
                    agree += 1;
                    continue;
                }
                if !s { false_stone += 1 } else { false_air += 1 }
                // A disagreement must touch a chunk of the other class: a boundary of one chunk.
                let touches = [IVec3::X, IVec3::Y, IVec3::Z].iter().flat_map(|d| [c + *d, c - *d]).any(|n| {
                    n.min_element() >= 0 && n.max_element() < 4 && class(&exact, n) != e
                });
                let on_region_edge = c.min_element() == 0 || c.max_element() == 3;
                if !touches && !on_region_edge {
                    away_from_boundary += 1;
                }
            }
        }
        let volume = agree as f32 / total as f32;
        assert!(volume > 0.99, "silhouette matches generation in {agree}/{total} chunks");
        assert!(false_stone as f32 / (total as f32) < 0.003, "{false_stone} rock chunks over cave air");
        assert!(false_air as f32 / (total as f32) < 0.005, "{false_air} air chunks inside rock");
        assert_eq!(away_from_boundary, 0, "errors only on boundaries (stone {false_stone}, air {false_air})");
    }

    #[test]
    fn cave_mask_costs_stay_in_budget() {
        let g = Generator::new(&world_config(), &load_materials()).unwrap();
        let scale: u32 = if cfg!(debug_assertions) { 40 } else { 1 };
        let dims = (g.radius as i32 * 2 + 64) / CHUNK_SIZE + 2;
        let t = std::time::Instant::now();
        let regions = g.cave_regions(dims);
        assert!(t.elapsed() < std::time::Duration::from_millis(100) * scale, "scan took {:?}", t.elapsed());
        let sample = sample_cave_regions(&g, 8);
        let t = std::time::Instant::now();
        for c in &sample {
            std::hint::black_box(g.silhouette(*c));
        }
        let each = t.elapsed() / sample.len() as u32;
        assert!(each < std::time::Duration::from_millis(8) * scale, "silhouette took {each:?} per region");
        // Caves are larger now (defaults: density 3, size 2), so more regions carry a mask.
        assert!(regions.len() * 64 < 24 << 20, "mask memory {} B", regions.len() * 64);
    }

    #[test]
    fn tunnels_are_open_along_their_axis() {
        let materials = load_materials();
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let caves = g.caves.as_ref().unwrap();
        let (mut total, mut open) = (0, 0);
        for (mid, _, entrance) in caves.tube_midpoints() {
            if entrance {
                continue;
            }
            total += 1;
            if g.voxel((g.center + mid).floor().as_ivec3()) == AIR {
                open += 1;
            }
        }
        assert!(total > 100);
        assert!(open as f32 / total as f32 > 0.9, "{open} of {total} tunnel midpoints are open");
    }

    #[test]
    fn entrances_are_modest_open_shafts() {
        let materials = load_materials();
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let caves = g.caves.as_ref().unwrap();
        for e in caves.entrances() {
            // Ramps are walk-in slopes, not shafts.
            if e.ramp {
                continue;
            }
            assert!((e.radius - crate::caves::SHAFT_RADIUS_M * vi_core::units::VOXELS_PER_METRE).abs() < 1e-3,
                "shaft radius {}", e.radius);
            let surface = g.surface_radius(e.dir);
            // The shaft is open from the surface down through the sand, with room for a person.
            for depth in [1.0, 10.0, 30.0, 50.0] {
                let p = (g.center + e.dir * (surface - depth)).floor().as_ivec3();
                assert_eq!(g.voxel(p), AIR, "entrance closed at depth {depth}");
            }
        }
    }

    /// Entrance dimensions are in metres, not scaled by the world radius. Shafts are fixed
    /// at 3 m, slopes retain their 3--6 m chamber-size-based range and deterministic geometry.
    #[test]
    fn entrance_radii_stay_metres_across_world_sizes() {
        use crate::caves::{entrance_radius_for, ENTRANCE_RADIUS_M, SHAFT_RADIUS_M};
        let sizes = [0.0, 0.01, 0.02, 0.05, 0.08, 0.11, 0.14, 0.3];
        let radii: Vec<f32> = sizes.iter().map(|&s| entrance_radius_for(s)).collect();
        assert_eq!((radii[0], *radii.last().unwrap()), ENTRANCE_RADIUS_M);
        assert!(radii.windows(2).all(|w| w[0] <= w[1]));
        let materials = load_materials();
        let vpm = vi_core::units::VOXELS_PER_METRE;
        for world_radius in [1024, 2048, 4096] {
            let mut cfg = world_config();
            cfg.radius_voxels = world_radius;
            let a = Generator::new(&cfg, &materials).unwrap();
            let caves = a.caves.as_ref().unwrap();
            let mut types = [0; 2];
            for e in caves.entrances() {
                types[usize::from(e.ramp)] += 1;
                let expected = if e.ramp { entrance_radius_for(e.cave_size) } else { SHAFT_RADIUS_M };
                assert!((e.radius / vpm - expected).abs() < 1e-3,
                    "world {world_radius}, ramp {}, radius {}", e.ramp, e.radius / vpm);
            }
            assert!(types[0] > 0 && types[1] > 0, "world {world_radius}, entrance types {types:?}");
            if world_radius == 1024 {
                let b = Generator::new(&cfg, &materials).unwrap();
                assert_eq!(caves.digest(), b.caves.as_ref().unwrap().digest());
            }
        }
    }

    /// Sample actual surface crossings of ramp segments as well as shaft directions. Compare
    /// to the same geology without caves: every retained non-sand material must stay intact.
    #[test]
    fn entrance_support_follows_ramps_and_shafts_without_replacing_bedrock() {
        let materials = load_materials();
        let cfg = world_config();
        let mut g = Generator::new(&cfg, &materials).unwrap();
        let mut baseline_cfg = cfg.clone();
        baseline_cfg.caves.enabled = false;
        let mut baseline = Generator::new(&baseline_cfg, &materials).unwrap();
        // Compare exact voxel geology separately from the chunky streaming test below.
        g.chunky = None;
        baseline.chunky = None;
        let caves = g.caves.as_ref().unwrap();
        let sand = materials.require("regolith").unwrap();
        let dense = materials.require("compressed_regolith").unwrap();
        assert_eq!(materials.get(dense).fracture_product, sand);
        let mut dirs: Vec<(Vec3, bool)> = caves.entrances().iter().filter(|e| !e.ramp)
            .map(|e| (e.dir, false)).collect();
        for ramp in caves.ramps() {
            for point in &ramp.points {
                let dir = point.normalize();
                // The actual mouth spans the whole intersection of the shallow tunnel and
                // the surface, including sections before its nominal end.
                if (g.surface_radius(dir) - point.length()).abs() < 90.0 {
                    dirs.push((dir, true));
                }
            }
        }
        let mut supported = [0; 2];
        let mut loose = 0;
        let mut intact = 0;
        let mut air = 0;
        for (dir, ramp) in dirs {
            let side = dir.cross(if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
            let tangent = dir.cross(side).normalize();
            for k in 0..8 {
                let angle = k as f32 * std::f32::consts::TAU / 8.0;
                let around = side * angle.cos() + tangent * angle.sin();
                for distance in (0..100).step_by(4) {
                    let d = (dir * g.radius + around * distance as f32).normalize();
                    for depth in [1.5, 6.0, 20.0, 45.0, 65.0] {
                        let p = (g.center + d * (g.surface_radius(d) - depth)).floor().as_ivec3();
                        let v = p.as_vec3() + Vec3::splat(0.5) - g.center;
                        let before = baseline.voxel(p);
                        let after = g.voxel(p);
                        if after == AIR { air += usize::from(before != AIR); continue; }
                        if before == sand && caves.entrance_support(v) {
                            assert_eq!(after, dense, "unprotected loose voxel {p:?}, ramp {ramp}");
                            supported[usize::from(ramp)] += 1;
                        } else {
                            assert_eq!(after, before, "unrelated geology changed at {p:?}");
                            loose += usize::from(after == sand);
                            intact += usize::from(after != sand);
                        }
                    }
                }
            }
        }
        assert!(supported[0] > 0 && supported[1] > 0, "no real shaft/ramp support found: {supported:?}");
        assert!(loose > 0 && intact > 0 && air > 0, "loose {loose}, intact {intact}, air {air}");
    }

    #[test]
    fn entrance_support_streaming_matches_exact_voxels() {
        let materials = load_materials();
        let mut cfg = world_config();
        cfg.terrain.chunky.enabled = true;
        let g = Generator::new(&cfg, &materials).unwrap();
        let caves = g.caves.as_ref().unwrap();
        let dense = materials.require("compressed_regolith").unwrap();
        let mut dirs: Vec<(Vec3, bool)> = caves.entrances().iter().filter(|e| !e.ramp)
            .map(|e| (e.dir, false)).collect();
        for ramp in caves.ramps() {
            for point in &ramp.points {
                let dir = point.normalize();
                if (g.surface_radius(dir) - point.length()).abs() < 90.0 {
                    dirs.push((dir, true));
                }
            }
        }
        let mut checked = [false; 2];
        for (dir, ramp) in dirs {
            let kind = usize::from(ramp);
            if checked[kind] { continue; }
            let side = dir.cross(if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
            let tangent = dir.cross(side).normalize();
            'search: for axis in [side, -side, tangent, -tangent] {
                for offset in (0..100).step_by(4) {
                    let d = (dir * g.radius + axis * offset as f32).normalize();
                    for depth in [1.5, 6.0, 20.0] {
                        let p = (g.center + d * (g.surface_radius(d) - depth)).floor().as_ivec3();
                        let (_, deep) = g.block_points(p);
                        let bv = deep.map_or(p.as_vec3() + Vec3::splat(0.5) - g.center, |b| b.v);
                        if g.voxel(p) != dense || !caves.entrance_support(bv) { continue; }
                        let coord = p.div_euclid(IVec3::splat(CHUNK_SIZE));
                        let chunk = g.generate_chunk(coord);
                        assert_eq!(chunk.get(p.x.rem_euclid(CHUNK_SIZE), p.y.rem_euclid(CHUNK_SIZE), p.z.rem_euclid(CHUNK_SIZE)), Some(dense));
                        for z in (0..CHUNK_SIZE).step_by(2) {
                            for y in (0..CHUNK_SIZE).step_by(2) {
                                for x in (0..CHUNK_SIZE).step_by(2) {
                                    let v = coord * CHUNK_SIZE + IVec3::new(x, y, z);
                                    assert_eq!(chunk.get(x, y, z), Some(g.voxel(v)));
                                }
                            }
                        }
                        checked[kind] = true;
                        break 'search;
                    }
                }
            }
        }
        assert_eq!(checked, [true; 2], "missing streamed shaft or ramp support");
    }

    #[test]
    fn chunks_around_caves_are_not_uniform_and_match_voxel_generation() {
        let materials = load_materials();
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let caves = g.caves.as_ref().unwrap();
        let (centre, _) = caves.chamber_centres().nth(30).unwrap();
        let base = (g.center + centre).floor().as_ivec3() / CHUNK_SIZE;
        let mut saw_air = false;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let coord = base + IVec3::new(dx, dy, dz);
                    let class = g.classify_chunk(coord);
                    let chunk = g.generate_chunk(coord);
                    let mut any_air = false;
                    for z in (0..CHUNK_SIZE).step_by(2) {
                        for y in (0..CHUNK_SIZE).step_by(2) {
                            for x in (0..CHUNK_SIZE).step_by(2) {
                                let want = g.voxel(coord * CHUNK_SIZE + IVec3::new(x, y, z));
                                assert_eq!(chunk.get(x, y, z), Some(want));
                                any_air |= want == AIR;
                            }
                        }
                    }
                    if any_air {
                        assert_ne!(class, ChunkClass::Uniform(g.approx_material(coord)), "cavity chunk stored as uniform");
                        saw_air = true;
                    }
                    let proxy = g.approx_material(coord);
                    assert_ne!(proxy, AIR);
                    assert_ne!(proxy, g.core, "a cave proxy never turns into core cheese");
                }
            }
        }
        assert!(saw_air, "the chamber chunks contain air");
    }

    #[test]
    fn ore_bodies_are_mineable_confined_to_hosts_and_open_on_cave_walls() {
        let materials = load_materials();
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let ores = g.ores.as_ref().expect("ore field");
        let ore_ids: Vec<MaterialId> = OreKind::ALL.iter().map(|k| materials.require(k.material_name()).unwrap()).collect();
        for &id in &ore_ids {
            let m = materials.get(id);
            assert!(!materials.is_granular(id) && m.fracture_product != AIR && materials.is_granular(m.fracture_product));
            assert!(materials.compressed(m.fracture_product).is_some(), "{} grit compresses", m.name);
        }
        let mut per_kind = [0usize; 5];
        for b in ores.bodies() {
            per_kind[b.kind.index()] += 1;
        }
        assert!(per_kind.iter().all(|&n| n >= 5), "bodies per kind {per_kind:?}");

        // Sample the crust: ore is rare, sits only in layers that host it, never in iron or the core.
        let iron = materials.require("iron_nickel").unwrap();
        let (mut ore_voxels, mut total) = (0usize, 0usize);
        let mut by_kind = [0usize; 5];
        for v in random_points(400_000, g.radius * 0.40, g.radius * 0.93, 5) {
            let p = (g.center + v).floor().as_ivec3();
            let m = g.voxel(p);
            total += 1;
            if let Some(k) = ore_ids.iter().position(|&id| id == m) {
                ore_voxels += 1;
                by_kind[k] += 1;
                let vc = p.as_vec3() + Vec3::splat(0.5) - g.center;
                let layer = g.layer_index(vc.length() / g.radius - g.layer_offset(vc.normalize()));
                assert!(layer < 5 && g.layers[layer].1 != iron, "ore in layer {layer}");
            }
        }
        let share = ore_voxels as f32 / total as f32;
        assert!(share > 0.0005 && share < 0.08, "ore share {share}, by kind {by_kind:?}");

        // Bodies attached to chambers open on cave walls: some of their voxels touch air.
        let mut exposed = 0;
        for b in ores.bodies().iter().filter(|b| b.wall) {
            let mut found = false;
            'scan: for dz in -3..=3 {
                for dy in -3..=3 {
                    for dx in -3..=3 {
                        let q = b.centre + Vec3::new(dx as f32, dy as f32, dz as f32) * (b.radii.min_element().max(4.0) / 3.0);
                        let p = (g.center + q).floor().as_ivec3();
                        let m = g.voxel(p);
                        if ore_ids.contains(&m) && [IVec3::X, IVec3::Y, IVec3::Z, -IVec3::X, -IVec3::Y, -IVec3::Z].iter().any(|d| g.voxel(p + *d) == AIR) {
                            found = true;
                            break 'scan;
                        }
                    }
                }
            }
            exposed += found as usize;
        }
        assert!(exposed >= 3, "wall deposits exposed on a cave wall: {exposed}");
    }

    #[test]
    fn chunks_with_ore_are_not_uniform_and_match_voxels() {
        let materials = load_materials();
        let cfg = world_config();
        let g = Generator::new(&cfg, &materials).unwrap();
        let ores = g.ores.as_ref().unwrap();
        let body = ores.bodies().iter().find(|b| b.kind == OreKind::Kreep).unwrap();
        let base = (g.center + body.centre).floor().as_ivec3() / CHUNK_SIZE;
        let kreep = materials.require("kreep_ore").unwrap();
        let mut seen = false;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let coord = base + IVec3::new(dx, dy, dz);
                    let chunk = g.generate_chunk(coord);
                    let mut any = false;
                    for z in (0..CHUNK_SIZE).step_by(3) {
                        for y in (0..CHUNK_SIZE).step_by(3) {
                            for x in (0..CHUNK_SIZE).step_by(3) {
                                let want = g.voxel(coord * CHUNK_SIZE + IVec3::new(x, y, z));
                                assert_eq!(chunk.get(x, y, z), Some(want));
                                any |= want == kreep;
                            }
                        }
                    }
                    if any {
                        assert!(!matches!(g.classify_chunk(coord), ChunkClass::Uniform(_)));
                        seen = true;
                    }
                    assert!(![kreep].contains(&g.approx_material(coord)), "proxy must stay host rock");
                }
            }
        }
        assert!(seen);
    }

    /// Writes colour cross-sections as binary PPM files to `$VI_SLICE_DIR` (run explicitly):
    /// `cargo test -p vi_world dump_slices -- --ignored`.
    #[test]
    #[ignore]
    fn dump_slices() {
        let Ok(dir) = std::env::var("VI_SLICE_DIR") else { return };
        // VI_SLICE_RADIUS picks the moon radius (production defaults); unset = test fixture.
        let radius: Option<u32> = std::env::var("VI_SLICE_RADIUS").ok().and_then(|r| r.parse().ok());
        let materials = load_materials();
        let cfg = match radius {
            Some(r) => WorldConfig {
                radius_voxels: r,
                heightmap_resolution: Some((r / 3).clamp(64, 1365)),
                ..WorldConfig::default()
            },
            None => world_config(),
        };
        let started = std::time::Instant::now();
        let g = Generator::new(&cfg, &materials).unwrap();
        let build = started.elapsed().as_secs_f32();
        let caves = g.caves().unwrap();
        let mut kinds = std::collections::BTreeMap::new();
        for (_, layer, kind, _) in caves.rooms() {
            *kinds.entry(format!("{kind:?}/{layer}")).or_insert(0) += 1;
        }
        eprintln!(
            "radius {}: generator {build:.2} s, {} rooms {kinds:?}, {} primitives, {} lava segments, {} entrances ({} skylights), {} ore bodies, heap {:.1} MB",
            cfg.radius_voxels,
            caves.chamber_count(),
            caves.primitive_count(),
            caves.lava_tube_points().count(),
            caves.entrances().len(),
            caves.entrances().iter().filter(|e| e.skylight).count(),
            g.ores().map_or(0, |o| o.bodies().len()),
            g.heap_bytes() as f32 / 1e6,
        );
        let srgb = |c: f32| (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
        let paint = |plane: &(dyn Fn(f32, f32) -> Vec3 + Sync), w: usize, h: usize, name: &str| {
            let rows: Vec<Vec<u8>> = (0..h)
                .into_par_iter()
                .map(|y| {
                    let mut row = Vec::with_capacity(w * 3);
                    for x in 0..w {
                        let v = plane(x as f32, (h - 1 - y) as f32);
                        let m = g.voxel((g.center + v).floor().as_ivec3());
                        let c = if m == AIR { [0.0; 3] } else { materials.get(m).color };
                        row.extend([srgb(c[0]), srgb(c[1]), srgb(c[2])]);
                    }
                    row
                })
                .collect();
            let mut data = format!("P6
{w} {h}
255
").into_bytes();
            data.extend(rows.concat());
            std::fs::write(std::path::Path::new(&dir).join(name), data).unwrap();
        };
        let r = g.radius;
        // Voxels per pixel of the close-ups: as many pixels as on the 1024 moon.
        let k = r / 1024.0;
        // Whole moon through the poles.
        paint(&|x, y| Vec3::new((x - 512.0) * 2.0 * k * 1.05, (y - 512.0) * 2.0 * k * 1.05, 0.0), 1024, 1024, "moon.ppm");
        // Crust close-up through the first entrance: shaft, collar, strata, caves, ice, ores.
        let e = caves.entrances()[0].dir;
        let t = e.cross(Vec3::Y).normalize();
        paint(&|x, y| e * (r - (420.0 - y) * k) + t * (x - 450.0) * k, 900, 460, "entrance.ppm");
        // A deeper window under the same spot, where the caves and ore bodies are.
        paint(&|x, y| e * (r - (760.0 - y) * k) + t * (x - 450.0) * k, 900, 460, "deep.ppm");
        // Plan view (a horizontal cut) and an upright cut through the largest hall with columns.
        let hall = caves
            .rooms()
            .filter(|room| room.2 == crate::caves::ChamberKind::Hall)
            .filter(|room| caves.pillars().any(|(bottom, _, _)| (bottom - room.0).length() < room.3 * 1.2))
            .max_by(|a, b| a.3.total_cmp(&b.3));
        if let Some((centre, _, _, reach)) = hall {
            let w = centre.normalize();
            let u = w.cross(Vec3::Y).normalize();
            let v = w.cross(u);
            let span = reach * 2.6 / 600.0;
            paint(&|x, y| centre + (u * (x - 300.0) + v * (y - 300.0)) * span, 600, 600, "hall-plan.ppm");
            paint(&|x, y| centre + (u * (x - 300.0) + w * (y - 150.0)) * span, 600, 300, "hall-side.ppm");
        }
        // Plan view along a lava tube.
        if let Some((point, _)) = caves.lava_tube_points().nth(4) {
            let w = point.normalize();
            let u = w.cross(Vec3::Y).normalize();
            let v = w.cross(u);
            let span = 0.25 * r / 600.0;
            paint(&|x, y| point + (u * (x - 300.0) + v * (y - 300.0)) * span, 600, 600, "lava-plan.ppm");
        };
    }
}

#[cfg(test)]
mod cave_version_tests {
    use super::*;
    use crate::test_util::{load_config, load_materials};

    fn config(radius: u32, seed: u32) -> WorldConfig {
        let mut cfg = load_config(radius);
        cfg.heightmap_resolution = Some((radius / 3).clamp(64, 700));
        cfg.regolith.thickness_m = 5.5;
        cfg.regolith.thickness_variation_m = 0.5;
        cfg.caves.enabled = true;
        cfg.terrain.chunky.enabled = true;
        let defaults = WorldConfig::default();
        cfg.layers = defaults.layers;
        cfg.core = defaults.core;
        cfg.seed = seed;
        cfg
    }

    /// Digest of the cave network plus a sample of voxels through the cave-bearing crust.
    fn fingerprint(g: &Generator) -> (u64, u64) {
        let net = g.caves.as_ref().map_or(0, |c| c.digest());
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for i in 0..40_000usize {
            let r = rand3(IVec3::new(i as i32, 3, 9), 77);
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 40_000.0;
            let ring = (1.0 - y * y).sqrt();
            let phi = i as f32 * 2.399_963;
            let dir = Vec3::new(ring * phi.cos(), y, ring * phi.sin());
            let p = (g.center + dir * (g.radius * (0.55 + 0.45 * r.x))).floor().as_ivec3();
            h ^= g.voxel(p) as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (net, h)
    }

    #[test]
    fn cave_generation_is_deterministic() {
        let materials = load_materials();
        for (radius, seed) in [(1024, 1969), (2048, 7)] {
            let cfg = config(radius, seed);
            let a = Generator::new(&cfg, &materials).unwrap();
            let b = Generator::new(&cfg, &materials).unwrap();
            assert_eq!(fingerprint(&a), fingerprint(&b), "radius {radius}");
        }
    }

    const NEED: f32 = vi_core::units::VOXELS_PER_METRE * crate::caves::PLAYER_HEIGHT_M;

    #[test]
    fn every_chamber_gives_the_player_room_and_tunnels_are_walkable() {
        let materials = load_materials();
        for (radius, seed) in [(512, 5), (512, 41), (1024, 1969), (1024, 3), (2048, 7), (2048, 1969)] {
            let g = Generator::new(&config(radius, seed), &materials).unwrap();
            let caves = g.caves.as_ref().unwrap();
            let air = |q: Vec3| g.voxel((g.center + q).floor().as_ivec3()) == AIR;
            let shares = caves.floor_clearance(&air, NEED);
            assert!(shares.len() > 20, "radius {radius}: {} chambers", shares.len());
            for (layer, share) in &shares {
                assert!(*share >= 0.5, "radius {radius} seed {seed}: a layer {layer} chamber has headroom on only {share:.2} of its floor");
            }
            let tunnels = caves.tunnel_clearance(&air);
            let low = tunnels.iter().filter(|t| t.1 > 0.0 && t.1 < NEED).count();
            assert!(low * 50 <= tunnels.len(), "radius {radius} seed {seed}: {low} of {} tunnel segments are lower than the player", tunnels.len());
        }
    }

    #[test]
    fn caves_do_not_multiply_with_the_radius() {
        let materials = load_materials();
        let count = |radius| {
            let g = Generator::new(&config(radius, 1969), &materials).unwrap();
            g.caves.as_ref().map_or(0, |c| c.chamber_count())
        };
        let (small, large) = (count(1024), count(2048));
        assert!(small > 40 && large <= small * 2, "{small} nodes at 1024, {large} at 2048");
    }

    /// Floor offset along the radial from `p` where the player can stand, if any: solid below,
    /// air over the capsule's height at its centre and at four points of its radius.
    fn floor_at(g: &Generator, p: Vec3, expected: f32) -> Option<f32> {
        let n = p.normalize();
        let solid = |q: Vec3| g.voxel((g.center + q).floor().as_ivec3()) != AIR;
        let side = n.cross(if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
        let other = n.cross(side);
        let radius = 3.5;
        let centre_ok = |feet: Vec3| (0..NEED as i32).all(|j| !solid(feet + n * (j as f32 + 0.5)));
        // Highest standing spot: the ramp floor, or the ground once the floor has left it.
        (-40..=8).rev().map(|d| expected + d as f32).find(|&k| {
            let feet = p + n * k;
            solid(feet - n)
                && centre_ok(feet)
                // The lowest 0.55 m is the step the player climbs over.
                && (6..NEED as i32).all(|j| {
                    let up = feet + n * (j as f32 + 0.5);
                    !solid(up) && [side, -side, other, -other].iter().all(|s| !solid(up + *s * radius))
                })
        })
    }

    #[test]
    fn a_ramp_leads_from_the_surface_to_a_chamber_on_foot() {
        let materials = load_materials();
        let (mut walked, mut cut) = (0, 0);
        for (radius, seed) in [(1024, 1969), (1024, 3), (2048, 7), (2048, 1969)] {
            let g = Generator::new(&config(radius, seed), &materials).unwrap();
            let caves = g.caves.as_ref().unwrap();
            let shafts = caves.entrances().iter().filter(|e| !e.ramp).count();
            assert!(caves.ramps().len() >= 2, "radius {radius}: {} ramps, {shafts} shafts", caves.ramps().len());
            for ramp in caves.ramps() {
                // Axis samples one voxel apart.
                let mut axis = Vec::new();
                for pair in ramp.points.windows(2) {
                    let steps = (pair[1] - pair[0]).length().ceil() as usize;
                    for k in 0..steps {
                        axis.push(pair[0].lerp(pair[1], k as f32 / steps as f32));
                    }
                }
                axis.push(*ramp.points.last().unwrap());
                let reach = (ramp.radius * 0.4).floor() as i32;
                let width = (2 * reach + 1) as usize;
                let heading = |i: usize| (axis[(i + 1).min(axis.len() - 1)] - axis[i.saturating_sub(1)]).normalize();
                // Cells (index along the ramp, lateral offset) with their floor offsets.
                let mut cells = vec![vec![None; width]; axis.len()];
                for (i, row) in cells.iter_mut().enumerate() {
                    let n = axis[i].normalize();
                    let lateral = heading(i).cross(n).normalize();
                    for l in -reach..=reach {
                        let p = axis[i] + lateral * l as f32;
                        row[(l + reach) as usize] = floor_at(&g, p, -ramp.axis_above_floor);
                    }
                }
                // Flood fill from the mouth over steps up to the player's ledge height.
                let step = 0.55 * vi_core::units::VOXELS_PER_METRE;
                let mid = reach as usize;
                // The tunnel floor proper: where the standing spot sits on the ramp plane. Beyond
                // its end the walker is on natural ground, which is the terrain's own business.
                let on_floor = |k: usize| cells[k][mid].is_some_and(|off| (off + ramp.axis_above_floor).abs() < 3.0);
                let begin = (0..axis.len()).find(|&i| on_floor(i)).expect("the ramp has a floor");
                // Stray unstandable cells (floor quantisation) do not end it; a long run does.
                let (mut last, mut gap) = (begin, 0);
                for i in begin..axis.len() {
                    if on_floor(i) {
                        (last, gap) = (i, 0);
                    } else {
                        gap += 1;
                        if gap > 25 {
                            break;
                        }
                    }
                }
                // With dense caves another cave can later cut a ramp's floor; a few such ramps are tolerated.
                let ground = g.surface_radius(axis[last].normalize()) - (axis[last].length() + cells[last][mid].unwrap());
                if last - begin < 50 || !(ground > -4.0 - ramp.radius * 0.2 && ground < 10.0 + ramp.slope * ramp.radius * 4.0) {
                    cut += 1;
                    continue;
                }
                let mut seen = vec![vec![false; width]; axis.len()];
                seen[last][mid] = true;
                let mut queue = vec![(last, mid)];
                let height = |i: usize, off: f32| axis[i].length() + off;
                while let Some((i, l)) = queue.pop() {
                    let here = height(i, cells[i][l].unwrap());
                    for (ni, nl) in [(i.wrapping_sub(1), l), (i + 1, l), (i, l.wrapping_sub(1)), (i, l + 1)] {
                        if ni >= axis.len() || nl >= width || seen[ni][nl] {
                            continue;
                        }
                        if cells[ni][nl].is_some_and(|off| (height(ni, off) - here).abs() <= step) {
                            seen[ni][nl] = true;
                            queue.push((ni, nl));
                        }
                    }
                }
                assert!(seen[0].iter().any(|&s| s), "radius {radius} seed {seed}: no walkable path from the ramp floor end ({last} of {}) to the chamber", axis.len());
                // Slope of the centre line over 30-voxel windows, away from the chamber wall and
                // the mouth where the ramp meets other ground.
                let mut checked = 0;
                let rho = |i: usize| height(i, cells[i][mid].unwrap_or(-ramp.axis_above_floor));
                for i in (30..last.saturating_sub(60)).step_by(10) {
                    if !on_floor(i) || !on_floor(i + 30) {
                        continue;
                    }
                    checked += 1;
                    let run = axis[i].normalize().dot(axis[i + 30].normalize()).clamp(-1.0, 1.0).acos() * axis[i].length();
                    let slope = (rho(i + 30) - rho(i)) / run;
                    assert!(slope.abs() <= crate::caves::MAX_RAMP_SLOPE + 0.05, "radius {radius}: ramp slope {slope} at {i} of {last}");
                }
                assert!(checked >= 5, "radius {radius}: only {checked} floor windows checked");
                walked += 1;
            }
        }
        assert!(walked >= 4 && cut * 8 <= walked + cut, "{walked} ramps walked, {cut} cut by other caves");
    }

    /// Mean length (voxels) of straight tunnel runs: consecutive segments joined end to end whose
    /// heading changes by less than 20 degrees.
    fn mean_straight_run(g: &Generator) -> (f32, usize) {
        let segs: Vec<(Vec3, Vec3)> = g.caves.as_ref().unwrap().tunnel_segments().collect();
        let (mut runs, mut total, mut cur) = (0usize, 0.0f32, 0.0f32);
        let mut prev: Option<(Vec3, Vec3)> = None;
        for &(a, b) in &segs {
            let len = (b - a).length();
            let continues = prev.is_some_and(|(pa, pb)| {
                (pb - a).length() < 1e-2 && (pb - pa).normalize_or_zero().dot((b - a).normalize_or_zero()) > 20f32.to_radians().cos()
            });
            if continues {
                cur += len;
            } else {
                if cur > 0.0 {
                    runs += 1;
                    total += cur;
                }
                cur = len;
            }
            prev = Some((a, b));
        }
        if cur > 0.0 {
            runs += 1;
            total += cur;
        }
        (total / runs.max(1) as f32, runs)
    }

    /// Before/after numbers for the report: `cargo test -p vi_world --release chunky_stats -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn chunky_stats() {
        let materials = load_materials();
        let (radius, seed) = (2048, 7);
        let g = Generator::new(&config(radius, seed), &materials).unwrap();
        let (run, runs) = mean_straight_run(&g);
        let (mut bricks, mut ubricks, mut regions, mut uregions, mut bytes, mut micros) = (0usize, 0usize, 0usize, 0usize, 0usize, 0u128);
        for i in 0..160usize {
            let r = rand3(IVec3::new(i as i32, 5, 11), 4242);
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 160.0;
            let ring = (1.0 - y * y).sqrt();
            let phi = i as f32 * 2.399_963;
            let dir = Vec3::new(ring * phi.cos(), y, ring * phi.sin());
            // Crust under the surface where regions mix sand, rock, caves and ore.
            let p = g.center + dir * (g.surface_radius(dir) - 4.0 - 90.0 * r.x);
            let coord = p.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE));
            let t = std::time::Instant::now();
            let chunk = g.generate_chunk(coord);
            micros += t.elapsed().as_micros();
            regions += 1;
            bytes += chunk.heap_bytes();
            match &chunk {
                Chunk::Uniform(_) => {
                    uregions += 1;
                    bricks += BRICKS_PER_CHUNK;
                    ubricks += BRICKS_PER_CHUNK;
                }
                Chunk::Bricked(b) => {
                    bricks += BRICKS_PER_CHUNK;
                    ubricks += b.iter().filter(|b| matches!(b, Brick::Uniform(_))).count();
                }
                _ => {}
            }
        }
        println!(
            "CHUNKY r={radius} seed={seed} digest={:#x} prims={} straight_run={run:.1}vox runs={runs} uniform_chunks8={:.3} uniform_regions32={:.3} ms_per_region={:.2} bytes_per_region={}",
            g.caves.as_ref().unwrap().digest(), g.caves.as_ref().unwrap().primitive_count(),
            ubricks as f32 / bricks as f32, uregions as f32 / regions as f32, micros as f32 / regions as f32 / 1000.0, bytes / regions
        );
    }

    #[test]
    #[ignore]
    fn print_stats() {
        let materials = load_materials();
        for (radius, seed) in [(512, 5), (1024, 1969), (2048, 7)] {
            {
                let t = std::time::Instant::now();
                let g = Generator::new(&config(radius, seed), &materials).unwrap();
                let ms = t.elapsed().as_millis();
                let caves = g.caves.as_ref().unwrap();
                let need = 20.0;
                let air = |q: Vec3| g.voxel((g.center + q).floor().as_ivec3()) == AIR;
                let shares: Vec<f32> = caves.floor_clearance(&air, need).into_iter().map(|(_, s)| s).collect();
                let low = shares.iter().filter(|&&s| s < 0.5).count();
                let mean = shares.iter().sum::<f32>() / shares.len().max(1) as f32;
                let tun = caves.tunnel_clearance(&air);
                let low_t = tun.iter().filter(|t| t.1 < need).count();
                println!("      tunnels={} low<{need}={low_t}", tun.len());
                for (entrance, h, mid) in tun.iter().filter(|t| t.1 < need).take(12) {
                    let dir = mid.normalize();
                    let depth = g.surface_radius(dir) - mid.length();
                    let layer = g.layer_index(mid.length() / g.radius - g.layer_offset(dir));
                    println!("        low h={h} entrance={entrance} depth-roof={:.1} layer={layer} rn={:.3} off={:.3}", depth - g.cave_roof(dir), mid.length() / g.radius, g.layer_offset(dir));
                }
                println!(
                    "STAT r={radius} seed={seed} build={ms}ms nodes={} prims={} chambers={} low={low} mean={mean:.2} entr={} ramps={} {:?}",
                    caves.chamber_count(), caves.primitive_count(), shares.len(), caves.entrances().len(), caves.ramps().len(), fingerprint(&g)
                );
            }
        }
    }
}

#[cfg(test)]
mod chunky_tests {
    use super::*;
    use crate::test_util::{load_config, load_materials};

    fn config(radius: u32, seed: u32) -> WorldConfig {
        let mut cfg = load_config(radius);
        cfg.heightmap_resolution = Some((radius / 3).clamp(64, 700));
        cfg.regolith.thickness_m = 5.5;
        cfg.regolith.thickness_variation_m = 0.5;
        cfg.caves.enabled = true;
        // Terrain statistics below were set for the former cave defaults.
        (cfg.caves.density, cfg.caves.size, cfg.caves.entrance_chance) = (1.0, 1.0, 0.25);
        cfg.terrain.chunky.enabled = true;
        let defaults = WorldConfig::default();
        cfg.layers = defaults.layers;
        cfg.core = defaults.core;
        cfg.seed = seed;
        cfg
    }

    /// Pseudo-random point between `lo` and `hi` voxels under the surface.
    fn point(g: &Generator, i: usize, lo: f32, hi: f32) -> IVec3 {
        let r = rand3(IVec3::new(i as i32, 21, 5), 99);
        let dir = (r * 2.0 - Vec3::ONE).try_normalize().unwrap_or(Vec3::Y);
        let t = rand3(IVec3::new(i as i32, 22, 5), 98).x;
        (g.center + dir * (g.surface_radius(dir) - lo - (hi - lo) * t)).floor().as_ivec3()
    }

    #[test]
    fn blocks_below_the_sand_are_one_material_outside_detail_zones() {
        let materials = load_materials();
        let (mut blocky, mut slabs, mut total) = (0, 0, 0);
        for (radius, seed) in [(1024, 1969), (1024, 3), (2048, 7)] {
            let g = Generator::new(&config(radius, seed), &materials).unwrap();
            let below_sand = g.regolith_max() + 8.0 + g.consolidated_max;
            for i in 0..3000 {
                let p = point(&g, i, below_sand, below_sand + 260.0);
                total += 1;
                let Some((min, size)) = g.block_of(p) else { continue };
                // Detail zones use 2³ cells; the share below counts only the coarse blocks.
                blocky += usize::from(size >= 4);
                slabs += usize::from(size == 16);
                // The block stays below the sand layer, so only the deep field decides.
                let deep = |q: IVec3| {
                    let v = q.as_vec3() + Vec3::splat(0.5) - g.center;
                    g.surface_radius(v) - v.length() > g.regolith_max() + 6.0 + g.consolidated_max
                };
                assert!(size >= 2, "block {min:?} is smaller than 2");
                if !(0..8).all(|k| deep(min + IVec3::new(k & 1, k >> 1 & 1, k >> 2 & 1) * (size - 1))) {
                    continue;
                }
                let m = g.voxel(p);
                for z in 0..size {
                    for y in 0..size {
                        for x in 0..size {
                            assert_eq!(g.voxel(min + IVec3::new(x, y, z)), m, "block {min:?}/{size} of seed {seed} is not uniform");
                        }
                    }
                }
            }
        }
        let share = 1.0 - blocky as f32 / total as f32;
        assert!(blocky > total / 3, "{blocky} of {total} positions are blocky");
        assert!(slabs > 0, "no flat slab found");
        assert!((0.05..0.5).contains(&share), "detail share {share}");
    }

    #[test]
    fn classification_agrees_with_voxels_around_blocks() {
        let materials = load_materials();
        for (radius, seed) in [(1024, 1969), (2048, 7)] {
            let g = Generator::new(&config(radius, seed), &materials).unwrap();
            let tunnels: Vec<Vec3> = g.caves.as_ref().unwrap().tube_midpoints().map(|t| t.0).step_by(37).take(150).collect();
            let mut checked = 0;
            for i in 0..2400 {
                let p = if i % 3 == 0 {
                    (g.center + tunnels[i / 3 % tunnels.len()]).floor().as_ivec3()
                } else {
                    point(&g, i, -14.0, 400.0)
                };
                let origin = p & IVec3::splat(-BRICK_SIZE);
                if let Some(m) = g.uniform_brick(origin) {
                    checked += 1;
                    for k in 0..BRICK_VOLUME as i32 {
                        let q = origin + IVec3::new(k % 8, k / 8 % 8, k / 64);
                        assert_eq!(g.voxel(q), m, "seed {seed}: uniform brick {origin:?} disagrees at {q:?}");
                    }
                }
                let coord = p.div_euclid(IVec3::splat(CHUNK_SIZE));
                if let ChunkClass::Uniform(m) = g.classify_chunk(coord) {
                    for k in 0..1500 {
                        let r = rand3(IVec3::new(k, i as i32, 4), 55);
                        let q = coord * CHUNK_SIZE + (r * CHUNK_SIZE as f32).as_ivec3().min(IVec3::splat(CHUNK_SIZE - 1));
                        assert_eq!(g.voxel(q), m, "seed {seed}: uniform chunk {coord:?} disagrees at {q:?}");
                    }
                }
            }
            assert!(checked > 10, "only {checked} uniform bricks were compared");
        }
    }

    #[test]
    fn generation_is_deterministic_and_independent_of_query_order() {
        let materials = load_materials();
        let cfg = config(1024, 1969);
        let a = Generator::new(&cfg, &materials).unwrap();
        let b = Generator::new(&cfg, &materials).unwrap();
        assert_eq!(a.caves.as_ref().unwrap().digest(), b.caves.as_ref().unwrap().digest());
        assert_eq!(a.caves.as_ref().unwrap().primitive_count(), b.caves.as_ref().unwrap().primitive_count());
        let points: Vec<IVec3> = (0..4000).map(|i| point(&a, i, -5.0, 250.0)).collect();
        // Two generators queried alternately and in reverse order give the same voxels.
        let forward: Vec<_> = points.iter().map(|&p| (a.voxel(p), b.voxel(p))).collect();
        let backward: Vec<_> = points.iter().rev().map(|&p| (b.voxel(p), a.voxel(p))).collect();
        for (i, (x, y)) in forward.iter().enumerate() {
            assert_eq!(x, y);
            assert_eq!(*x, backward[points.len() - 1 - i].1);
        }
        let region = points[0].div_euclid(IVec3::splat(CHUNK_SIZE));
        let (ca, cb) = (a.generate_chunk(region), b.generate_chunk(region));
        for k in 0..2000 {
            let q = region * CHUNK_SIZE + IVec3::new(k % 32, k / 32 % 32, (k * 7) % 32);
            let local = (q.x & 31, q.y & 31, q.z & 31);
            assert_eq!(ca.get(local.0, local.1, local.2).unwrap_or(AIR), cb.get(local.0, local.1, local.2).unwrap_or(AIR));
            assert_eq!(ca.get(local.0, local.1, local.2).unwrap_or(AIR), a.voxel(q));
        }
    }

    /// No detail below 2³: every aligned 2³ cell of generated regions is one material, on the
    /// surface and in caves. The spawn crater keeps single voxels and is skipped.
    #[test]
    fn generated_regions_have_no_detail_below_2_cubed() {
        let materials = load_materials();
        let (mut surface_regions, mut cave_regions, mut mixed_cells_4) = (0, 0, 0usize);
        for (radius, seed) in [(1024, 1969), (1024, 3), (2048, 7)] {
            let g = Generator::new(&config(radius, seed), &materials).unwrap();
            let tunnels: Vec<Vec3> = g.caves.as_ref().unwrap().tube_midpoints().map(|t| t.0).step_by(53).take(12).collect();
            let mut regions: Vec<(IVec3, bool)> = (0..40).map(|i| (point(&g, i, -3.0, 3.0).div_euclid(IVec3::splat(CHUNK_SIZE)), false)).collect();
            regions.extend(tunnels.iter().map(|t| ((g.center + *t).floor().as_ivec3().div_euclid(IVec3::splat(CHUNK_SIZE)), true)));
            for (coord, cave) in regions {
                let chunk = g.generate_chunk(coord);
                let origin = coord * CHUNK_SIZE;
                let get = |q: IVec3| chunk.get(q.x, q.y, q.z).unwrap_or(AIR);
                let (mut checked, mut air, mut solid) = (0, 0, 0);
                for z in (0..CHUNK_SIZE).step_by(2) {
                    for y in (0..CHUNK_SIZE).step_by(2) {
                        for x in (0..CHUNK_SIZE).step_by(2) {
                            let q = IVec3::new(x, y, z);
                            let dir = ((origin + q).as_vec3() + Vec3::ONE - g.center).normalize_or_zero();
                            if g.in_spawn_zone(dir) {
                                continue;
                            }
                            checked += 1;
                            let m = get(q);
                            if m == AIR { air += 1 } else { solid += 1 }
                            let sand = materials.require("regolith").unwrap();
                            let solid_regolith = g.dense_regolith.unwrap();
                            for k in 1..8 {
                                if get(q + IVec3::new(k & 1, k >> 1 & 1, k >> 2 & 1)) != m {
                                    // Loose sand is the one exception: it is generated per voxel,
                                    // together with the collar and rock cut by its boundary.
                                    let near_sand = (-2..4).any(|dz| (-2..4).any(|dy| (-2..4).any(|dx| {
                                        let v = g.voxel(origin + q + IVec3::new(dx, dy, dz));
                                        v == sand || v == solid_regolith
                                    })));
                                    assert!(near_sand, "seed {seed}: 2³ cell at {:?} is not uniform and has no sand near it", origin + q);
                                    break;
                                }
                            }
                            if (x | y | z) & 3 == 0 {
                                mixed_cells_4 += usize::from((1..8).any(|k| get(q + IVec3::new(k & 1, k >> 1 & 1, k >> 2 & 1) * 2) != m));
                            }
                        }
                    }
                }
                if checked > 0 && air > 0 && solid > 0 {
                    if cave { cave_regions += 1 } else { surface_regions += 1 }
                }
            }
        }
        assert!(surface_regions >= 20, "only {surface_regions} surface regions had both air and solid");
        assert!(cave_regions >= 3, "only {cave_regions} cave regions had both air and solid");
        // 2³ cells inside detail zones must really be finer than 4³ ones somewhere.
        assert!(mixed_cells_4 > 0, "no 2³ detail found: detail zones fell back to 4³");
    }

    #[test]
    fn tunnels_turn_often_and_stay_on_short_legs() {
        let materials = load_materials();
        for (radius, seed) in [(1024, 1969), (2048, 7)] {
            let g = Generator::new(&config(radius, seed), &materials).unwrap();
            let segs: Vec<(Vec3, Vec3)> = g.caves.as_ref().unwrap().tunnel_segments().collect();
            // Straight runs: joined segments whose heading changes by less than 20 degrees.
            let (mut runs, mut total, mut cur) = (0usize, 0.0f32, 0.0f32);
            let mut prev: Option<(Vec3, Vec3)> = None;
            let mut longest = 0.0f32;
            for &(a, b) in &segs {
                let len = (b - a).length();
                longest = longest.max(len);
                let joined = prev.is_some_and(|(pa, pb)| {
                    (pb - a).length() < 1e-2 && (pb - pa).normalize_or_zero().dot((b - a).normalize_or_zero()) > 20f32.to_radians().cos()
                });
                if joined {
                    cur += len;
                } else {
                    if cur > 0.0 {
                        runs += 1;
                        total += cur;
                    }
                    cur = len;
                }
                prev = Some((a, b));
            }
            runs += 1;
            total += cur;
            let mean = total / runs as f32;
            // The curved tunnels averaged 390 voxels per run on these worlds.
            assert!(mean < 70.0, "radius {radius}: mean straight run {mean:.1} voxels");
            // 3 to 8 cells of 4 voxels, plus snapping slack on both ends.
            assert!(longest < 8.0 * 4.0 + 12.0 + 40.0, "radius {radius}: a leg is {longest:.1} voxels long");
        }
    }
}

#[cfg(test)]
mod chunky_surface_tests {
    use super::*;
    use crate::test_util::{load_config, load_materials};

    fn config(radius: u32, seed: u32, chunky: bool) -> WorldConfig {
        let mut cfg = load_config(radius);
        cfg.heightmap_resolution = Some((radius / 3).clamp(64, 700));
        cfg.regolith.thickness_m = 5.5;
        cfg.regolith.thickness_variation_m = 0.5;
        cfg.caves.enabled = true;
        // Terrain statistics below were set for the former cave defaults.
        (cfg.caves.density, cfg.caves.size, cfg.caves.entrance_chance) = (1.0, 1.0, 0.25);
        cfg.terrain.chunky.enabled = true;
        let defaults = WorldConfig::default();
        cfg.layers = defaults.layers;
        cfg.core = defaults.core;
        cfg.seed = seed;
        cfg.terrain.chunky.enabled = chunky;
        cfg.terrain.spawn_crater_radius_m = 34.0;
        cfg.terrain.spawn_crater_depth_m = 6.5;
        cfg
    }

    /// Directions near the +Z pole (away from the spawn crater), where the radial is the Z axis.
    fn polar_columns(g: &Generator, n: usize, seed: i32) -> Vec<IVec3> {
        let mut out = Vec::new();
        for i in 0..n {
            let r = rand3(IVec3::new(i as i32, seed, 77), 31);
            let dir = Vec3::new((r.x - 0.5) * 0.3, (r.y - 0.5) * 0.3, 1.0).normalize();
            if g.in_spawn_zone(dir) {
                continue;
            }
            let p = g.center + dir * g.surface_radius(dir);
            out.push(p.floor().as_ivec3());
        }
        out
    }

    /// Highest non-air voxel of column (x, y) near `z0`, scanning down from 12 above.
    fn top(g: &Generator, x: i32, y: i32, z0: i32) -> i32 {
        (z0 - 40..=z0 + 12).rev().find(|&z| g.voxel(IVec3::new(x, y, z)) != AIR).unwrap_or(z0 - 40)
    }

    #[test]
    fn the_spawn_crater_is_voxel_for_voxel_the_old_one() {
        let materials = load_materials();
        let new = Generator::new(&config(1024, 1969, true), &materials).unwrap();
        let old = Generator::new(&config(1024, 1969, false), &materials).unwrap();
        let spawn = new.spawn_direction();
        let mut checked = 0;
        for i in 0..6000 {
            let r = rand3(IVec3::new(i, 3, 8), 17);
            let dir = (spawn + (r - Vec3::splat(0.5)) * 0.35).normalize();
            if !new.in_spawn_zone(dir) {
                continue;
            }
            let depth = 60.0 * rand3(IVec3::new(i, 4, 8), 18).x - 20.0;
            let p = (new.center + dir * (new.surface_radius(dir) - depth)).floor().as_ivec3();
            assert_eq!(new.voxel(p), old.voxel(p), "spawn zone voxel {p:?}");
            checked += 1;
        }
        assert!(checked > 1000, "{checked} spawn voxels compared");
    }

    /// Loose sand is never glued into blocks: with `sand_voxels` its surface follows single
    /// voxels, with it off the surface climbs in whole cells; rock below stays in blocks.
    #[test]
    fn sand_is_generated_voxel_by_voxel_while_rock_stays_blocky() {
        let materials = load_materials();
        let sand = materials.require("regolith").unwrap();
        let mut cfg = config(1024, 1969, true);
        let exact = Generator::new(&cfg, &materials).unwrap();
        cfg.terrain.chunky.sand_voxels = false;
        let blocky = Generator::new(&cfg, &materials).unwrap();
        let share = |g: &Generator| {
            let (mut on_grid, mut n) = (0, 0);
            for base in polar_columns(g, 400, 2) {
                let t = top(g, base.x, base.y, base.z);
                if g.voxel(IVec3::new(base.x, base.y, t)) == sand {
                    n += 1;
                    on_grid += usize::from((t + 1) % 4 == 0);
                }
            }
            (on_grid, n)
        };
        let ((exact_grid, exact_n), (block_grid, block_n)) = (share(&exact), share(&blocky));
        assert!(exact_n > 150 && block_n > 150, "sand tops found: {exact_n}, {block_n}");
        // Detail zones (about a fifth of the ground) have 2³ cells, so not every top is on a 4-grid.
        assert!(block_grid * 10 > block_n * 7, "without sand_voxels only {block_grid} of {block_n} sand tops sit on a cell boundary");
        assert!(exact_grid * 2 < exact_n, "{exact_grid} of {exact_n} exact sand tops sit on a cell boundary");
        // Sand voxels of one column are not equal to the block value: individual voxels differ in height.
        let steps = polar_columns(&exact, 200, 3).iter().filter(|b| {
            let t = top(&exact, b.x, b.y, b.z);
            top(&exact, b.x + 1, b.y, b.z) != t
        }).count();
        assert!(steps > 0);
        // Deep rock keeps its blocks: the deep field still reads at block centres.
        let deep = exact.blocks(IVec3::new(0, 0, 0));
        assert!(deep.1.is_some());
    }

    /// Cost of exact sand: `cargo test -p vi_world --release sand_voxel_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn sand_voxel_cost() {
        let materials = load_materials();
        for radius in [1024u32, 2048] {
            let mut cfg = config(radius, 1969, true);
            for exact in [false, true] {
                cfg.terrain.chunky.sand_voxels = exact;
                let g = Generator::new(&cfg, &materials).unwrap();
                let start = std::time::Instant::now();
                let (mut dense, mut bricks) = (0usize, 0usize);
                let regions: Vec<IVec3> = polar_columns(&g, 60, 9).iter().map(|p| p.div_euclid(IVec3::splat(CHUNK_SIZE))).collect();
                for &c in &regions {
                    if let crate::chunk::Chunk::Bricked(b) = g.generate_chunk(c) {
                        bricks += b.len();
                        dense += b.iter().filter(|x| matches!(x, crate::chunk::Brick::Dense(_))).count();
                    }
                }
                println!("SANDCOST r={radius} exact_sand={exact} regions={} dense_bricks={dense}/{bricks} ms_per_region={:.2}",
                    regions.len(), start.elapsed().as_secs_f32() * 1000.0 / regions.len() as f32);
            }
        }
    }

    #[test]
    fn the_stepped_surface_is_walkable_and_has_no_pits_or_floating_sand() {
        let materials = load_materials();
        let g = Generator::new(&config(1024, 1969, true), &materials).unwrap();
        let (mut worst, mut columns, mut stepped) = (0, 0, 0);
        let (mut pits, mut floating) = (0, 0);
        let (mut blocky_tops, mut aligned) = (0usize, 0usize);
        for base in polar_columns(&g, 400, 1) {
            let t0 = top(&g, base.x, base.y, base.z);
            if g.blocks(IVec3::new(base.x, base.y, t0)).0.is_some() {
                blocky_tops += 1;
                let size = g.blocks(IVec3::new(base.x, base.y, t0)).0.unwrap().1;
                aligned += usize::from((t0 + 1) % size == 0);
            }
            for (dx, dy) in [(1, 0), (0, 1)] {
                let t1 = top(&g, base.x + dx, base.y + dy, base.z);
                worst = worst.max((t1 - t0).abs());
                stepped += i32::from(t1 != t0);
                columns += 1;
            }
            // Sand must rest on something; a lone air voxel must not sit inside solid ground.
            for dy in -8..=4 {
                let q = IVec3::new(base.x, base.y, t0 + dy);
                if g.caves_reach(q.as_vec3(), q.as_vec3() + Vec3::ONE) {
                    continue;
                }
                let m = g.voxel(q);
                if m == g.regolith && g.voxel(q - IVec3::Z) == AIR {
                    floating += 1;
                }
                if m == AIR && dy < 0 && [IVec3::X, -IVec3::X, IVec3::Y, -IVec3::Y, IVec3::Z, -IVec3::Z].iter().all(|&d| g.voxel(q + d) != AIR) {
                    pits += 1;
                }
            }
        }
        assert!(worst <= 8, "steps up to {worst} voxels between neighbouring columns");
        assert!(blocky_tops > 100, "only {blocky_tops} blocky columns");
        // Sand is exact: the surface is not quantized to cells (a quarter would sit on a boundary by chance).
        assert!(aligned * 2 < blocky_tops, "{aligned} of {blocky_tops} sand surface tops sit on cell boundaries");
        assert!(stepped > 0, "no step between {columns} neighbouring column pairs");
        assert_eq!((floating, pits), (0, 0), "{floating} floating sand voxels, {pits} single-voxel pits");
    }
}

/// Guards `vi_core::version::GENERATION_VERSION`: generator output on a reference seed must match
/// the stored fingerprint, so a generation change cannot ship under an old generation version.
#[cfg(test)]
mod generation_guard {
    use super::*;
    use crate::test_util::{load_config, load_materials};
    use vi_core::version::{GAME_VERSION, GENERATION_FINGERPRINT, GENERATION_VERSION};

    fn fnv(hash: &mut u64, byte: u8) {
        *hash = (*hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }

    /// Hash of voxels of regions around the surface, below it and near the core on a fixed moon.
    fn fingerprint() -> u64 {
        let radius = 512;
        let mut cfg = load_config(radius);
        cfg.seed = 20_240_501;
        cfg.heightmap_resolution = Some(170);
        cfg.regolith.thickness_m = 5.5;
        cfg.regolith.thickness_variation_m = 0.5;
        cfg.caves.enabled = true;
        cfg.ice.enabled = true;
        cfg.terrain.chunky.enabled = true;
        let defaults = WorldConfig::default();
        cfg.layers = defaults.layers;
        cfg.core = defaults.core;
        let g = Generator::new(&cfg, &load_materials()).unwrap();
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in g.spawn_direction().to_array().iter().flat_map(|c| c.to_bits().to_le_bytes()) {
            fnv(&mut hash, byte);
        }
        let cs = CHUNK_SIZE;
        for i in 0..48 {
            let r = rand3(IVec3::new(i, 4242, 7), 11);
            let dir = (r * 2.0 - Vec3::ONE).try_normalize().unwrap_or(Vec3::Y);
            // Surface, a little under it, and deep inside (caves, ore, core).
            let depth = [0.0, 20.0, 120.0 + 3.0 * i as f32][(i % 3) as usize];
            let p = (g.center + dir * (g.surface_radius(dir) - depth)).floor().as_ivec3();
            let chunk = g.generate_chunk(p.div_euclid(IVec3::splat(cs)));
            for z in 0..cs {
                for y in 0..cs {
                    for x in 0..cs {
                        fnv(&mut hash, chunk.get(x, y, z).unwrap_or(AIR));
                    }
                }
            }
        }
        // A random crust chunk can miss the relatively small entrance transitions entirely.
        // Fingerprint exact surface samples at actual entrance tubes, including points before
        // the end of each ramp, so material changes here cannot reuse an old generation id.
        let mut entrance_cfg = cfg;
        entrance_cfg.radius_voxels = 1024;
        entrance_cfg.seed = load_config(1024).seed;
        entrance_cfg.heightmap_resolution = Some(192);
        let g = Generator::new(&entrance_cfg, &load_materials()).unwrap();
        let mut entrance_samples = 0;
        if let Some(caves) = g.caves() {
            for (mid, _, entrance) in caves.tube_midpoints() {
                if !entrance { continue; }
                let dir = mid.normalize();
                let surface = g.surface_radius(dir);
                if (surface - mid.length()).abs() > 80.0 { continue; }
                let side = dir.cross(if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
                let across = dir.cross(side).normalize();
                for axis in [side, -side, across, -across] {
                    for offset in (0..100).step_by(5) {
                        let d = (dir * g.radius + axis * offset as f32).normalize();
                        for depth in [1.5, 6.0, 20.0, 45.0] {
                            let v = (g.center + d * (g.surface_radius(d) - depth)).floor().as_ivec3();
                            fnv(&mut hash, g.voxel(v));
                            entrance_samples += 1;
                        }
                    }
                }
            }
        }
        assert!(entrance_samples > 0, "fingerprint fixture needs real entrance samples");
        hash
    }

    #[test]
    fn generator_output_matches_the_generation_version() {
        let actual = fingerprint();
        assert_eq!(
            actual, GENERATION_FINGERPRINT,
            "\nGenerator output changed (fingerprint {actual:#018x}, stored {GENERATION_FINGERPRINT:#018x}).\n\
             If this is intended, in the SAME commit: set GENERATION_VERSION in crates/vi_core/src/version.rs \
             to the next generation version (currently {GENERATION_VERSION}; game {GAME_VERSION}) and set \
             GENERATION_FINGERPRINT = {actual:#018x}. Old worlds will then stop opening.\n\
             If it was NOT intended, fix the generator.\n"
        );
    }
}
