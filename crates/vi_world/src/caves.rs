//! Underground cave network: chambers joined by tunnels, with a few modest surface entrances.
//!
//! The graph is built once from the seed. Chambers are deformed ellipsoids that lie entirely
//! inside one rock layer; tunnels follow curved paths between neighbouring chambers. Tunnels
//! between two chambers of one layer stay in that layer; only narrow shafts join different
//! layers. A coarse grid indexes the primitives, so a voxel (or chunk box) only looks at the
//! few that can reach it and nothing is stored per voxel.

use glam::{IVec3, Vec3};
use vi_core::config::CaveConfig;
use vi_core::noise::{fbm, hash3, rand3, unit_f32};

/// Layer description the cave builder needs, outermost first.
#[derive(Clone, Copy, Debug)]
pub struct CaveLayer {
    /// Normalized radius of the top and bottom of the layer.
    pub top: f32,
    pub bottom: f32,
    /// Whether caves may exist here (false for the iron-nickel layer).
    pub allowed: bool,
}

/// Terrain queries supplied by the generator. Positions are relative to the moon centre.
pub struct CaveTerrain<'a> {
    /// Surface radius along a direction, voxels.
    pub surface: &'a (dyn Fn(Vec3) -> f32 + Sync),
    /// Layer coordinate offset along a direction: the adjusted radius of a point is
    /// `|p| / radius - offset(dir)`. Combines mountain uplift and boundary warp.
    pub offset: &'a (dyn Fn(Vec3) -> f32 + Sync),
    /// Smallest depth below the surface at which a cavity may begin along a direction, voxels.
    pub roof: &'a (dyn Fn(Vec3) -> f32 + Sync),
    /// Whether the ground at a direction is gentle enough for an entrance.
    pub gentle: &'a (dyn Fn(Vec3) -> bool + Sync),
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    /// Deformed ellipsoid: horizontal radii `a`, `b`, ceiling `up`, floor `down`; `w` is radial.
    Chamber { centre: Vec3, u: Vec3, v: Vec3, w: Vec3, a: f32, b: f32, up: f32, down: f32, seed: u32 },
    /// Round tunnel segment with a wobbling wall.
    Tube { from: Vec3, to: Vec3, radius: f32, seed: u32 },
}

#[derive(Clone, Copy, Debug)]
struct Prim {
    shape: Shape,
    /// Layers the primitive may carve, inclusive.
    layers: (usize, usize),
    /// Surface entrance shaft: ignores the roof rule.
    entrance: bool,
    min: Vec3,
    max: Vec3,
}

/// A surface entrance: its rock collar keeps loose sand out of the shaft.
#[derive(Clone, Copy, Debug)]
pub struct Entrance {
    pub dir: Vec3,
    /// Shaft radius, voxels.
    pub radius: f32,
}

/// Wall wobble amplitude as a share of the primitive's radius.
const WOBBLE: f32 = 0.28;
/// Stone collar width around an entrance shaft, voxels.
const COLLAR_WIDTH: f32 = 14.0;

pub struct CaveNetwork {
    prims: Vec<Prim>,
    entrances: Vec<Entrance>,
    /// Uniform grid over the world box: cell edge, cells per axis, half extent.
    cell: f32,
    dims: i32,
    half: f32,
    /// CSR lists of primitive indices per cell.
    starts: Vec<u32>,
    items: Vec<u32>,
    chambers: usize,
}

struct Chamber {
    centre: Vec3,
    layer: usize,
    cell: IVec3,
}

/// Per-layer cave character, indexed by layer position (outermost first, clamped).
struct Kind {
    chance: f32,
    /// Horizontal radius range, share of the moon radius.
    wide: (f32, f32),
    /// Vertical half-height as a share of the layer thickness.
    tall: (f32, f32),
    /// Tunnel radius range, metres.
    tunnel_m: (f32, f32),
    links: usize,
}

fn kind(layer: usize) -> Kind {
    match layer {
        // Breccia and anorthosite: a few small rooms joined by narrow passages.
        0 => Kind { chance: 0.30, wide: (0.030, 0.060), tall: (0.12, 0.20), tunnel_m: (1.3, 1.8), links: 2 },
        1 => Kind { chance: 0.32, wide: (0.035, 0.070), tall: (0.12, 0.22), tunnel_m: (1.3, 1.8), links: 2 },
        // Basalt: connected lava tubes and large halls.
        2 => Kind { chance: 0.62, wide: (0.050, 0.100), tall: (0.16, 0.30), tunnel_m: (1.6, 2.4), links: 3 },
        // Deeper: rare, wide spaces.
        _ => Kind { chance: 0.18, wide: (0.060, 0.115), tall: (0.12, 0.22), tunnel_m: (1.4, 2.0), links: 2 },
    }
}

impl CaveNetwork {
    /// Builds the network. `None` when disabled or empty. `voxels_per_metre` converts metres.
    pub fn build(
        cfg: &CaveConfig,
        seed: u32,
        radius: f32,
        voxels_per_metre: f32,
        half_extent: f32,
        layers: &[CaveLayer],
        terrain: &CaveTerrain,
        spawn: Vec3,
    ) -> Option<Self> {
        if !cfg.enabled || cfg.density <= 0.0 || layers.is_empty() {
            return None;
        }
        let site = (0.19 * radius).clamp(40.0, 230.0);
        let lattice = (radius / site).ceil() as i32 + 1;
        let spawn = spawn.try_normalize();
        let mut chambers: Vec<Chamber> = Vec::new();
        let mut prims: Vec<Prim> = Vec::new();

        for z in -lattice..=lattice {
            for y in -lattice..=lattice {
                for x in -lattice..=lattice {
                    let cell = IVec3::new(x, y, z);
                    let rolls = rand3(cell, seed ^ 0xca7e_0001);
                    let p = (cell.as_vec3() + rolls) * site;
                    let r = p.length();
                    let Some(dir) = p.try_normalize() else { continue };
                    let Some(layer) = layer_of(layers, r / radius - (terrain.offset)(dir)) else { continue };
                    if !layers[layer].allowed || r > radius * 1.05 {
                        continue;
                    }
                    if spawn.is_some_and(|s| s.dot(dir).clamp(-1.0, 1.0).acos() < SPAWN_CLEAR) {
                        continue;
                    }
                    let k = kind(layer);
                    if unit_f32(hash3(cell, seed ^ 0xca7e_0002)) > k.chance * cfg.density {
                        continue;
                    }
                    let l = layers[layer];
                    let thickness = (l.top - l.bottom) * radius;
                    let pick = |range: (f32, f32), t: f32| range.0 + (range.1 - range.0) * t;
                    let up = pick(k.tall, rolls.x) * thickness;
                    let down = up * 0.65;
                    let offset = (terrain.offset)(dir);
                    // Centre range along the radius keeping ceiling and floor inside the layer
                    // and the ceiling below the roof rule.
                    let lo = l.bottom + (down + EDGE) / radius;
                    let mut hi = l.top - (up + EDGE) / radius;
                    let surface = (terrain.surface)(dir);
                    hi = hi.min((surface - (terrain.roof)(dir) - up - EDGE) / radius - offset);
                    if hi <= lo {
                        continue;
                    }
                    let adj = lo + (hi - lo) * unit_f32(hash3(cell, seed ^ 0xca7e_0003));
                    let centre = dir * ((adj + offset) * radius);
                    let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                    let u = dir.cross(axis).normalize();
                    let v = dir.cross(u);
                    let turn = unit_f32(hash3(cell, seed ^ 0xca7e_0004)) * std::f32::consts::TAU;
                    let (su, sv) = (u * turn.cos() + v * turn.sin(), v * turn.cos() - u * turn.sin());
                    let a = pick(k.wide, rolls.y) * radius;
                    let b = a * (0.55 + 0.45 * rolls.z);
                    let reach = a.max(b) * (1.0 + WOBBLE) + 2.0;
                    let extent = Vec3::new(reach, reach, reach).max(Vec3::splat(up.max(down) * (1.0 + WOBBLE)));
                    prims.push(Prim {
                        shape: Shape::Chamber { centre, u: su, v: sv, w: dir, a, b, up, down, seed: hash3(cell, seed ^ 0xca7e_0005) },
                        layers: (layer, layer),
                        entrance: false,
                        min: centre - extent,
                        max: centre + extent,
                    });
                    chambers.push(Chamber { centre, layer, cell });
                }
            }
        }
        let chamber_count = chambers.len();
        if chamber_count == 0 {
            return None;
        }

        // Tunnels: nearest neighbours of the same layer, plus a shaft for any isolated chamber.
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let linked = |edges: &[(usize, usize)], i: usize, j: usize| edges.iter().any(|&(a, b)| (a == i && b == j) || (a == j && b == i));
        let reach = site * 2.7;
        for i in 0..chambers.len() {
            let mut near: Vec<(f32, usize)> = (0..chambers.len())
                .filter(|&j| j != i && chambers[j].layer == chambers[i].layer)
                .filter(|&j| (chambers[j].cell - chambers[i].cell).abs().max_element() <= 3)
                .map(|j| ((chambers[j].centre - chambers[i].centre).length(), j))
                .filter(|(d, _)| *d < reach)
                .collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            let links = kind(chambers[i].layer).links;
            for &(_, j) in near.iter().take(links) {
                if !linked(&edges, i, j) {
                    edges.push((i, j));
                }
            }
            if near.is_empty() && !edges.iter().any(|&(a, b)| a == i || b == i) {
                let other = (0..chambers.len())
                    .filter(|&j| j != i && chambers[j].layer != chambers[i].layer)
                    .map(|j| ((chambers[j].centre - chambers[i].centre).length(), j))
                    .filter(|(d, _)| *d < reach)
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                if let Some((_, j)) = other {
                    edges.push((i, j));
                }
            }
        }
        for (n, &(i, j)) in edges.iter().enumerate() {
            let (ci, cj) = (&chambers[i], &chambers[j]);
            let h = hash3(IVec3::new(i as i32, j as i32, n as i32), seed ^ 0xca7e_0006);
            let same = ci.layer == cj.layer;
            let k = kind(ci.layer.min(cj.layer));
            let radius_m = if same { k.tunnel_m.0 + (k.tunnel_m.1 - k.tunnel_m.0) * unit_f32(h) } else { 0.6 + 0.2 * unit_f32(h) };
            let tube_radius = (radius_m * voxels_per_metre).max(2.5);
            let layers_range = (ci.layer.min(cj.layer), ci.layer.max(cj.layer));
            push_path(&mut prims, ci.centre, cj.centre, tube_radius, layers_range, false, h, if same { 0.18 } else { 0.05 });
        }

        // Entrances: a few outer-layer chambers get a vertical shaft to gentle ground.
        let mut entrances: Vec<Entrance> = Vec::new();
        let entrance_radius = (cfg.entrance_radius_m * voxels_per_metre).max(3.0);
        let mut candidates: Vec<usize> = (0..chambers.len())
            .filter(|&i| chambers[i].layer == 0)
            .filter(|&i| {
                let dir = chambers[i].centre.normalize();
                (terrain.gentle)(dir) && spawn.is_none_or(|s| s.dot(dir).clamp(-1.0, 1.0).acos() > ENTRANCE_SPAWN_CLEAR)
            })
            .collect();
        candidates.sort_by_key(|&i| hash3(chambers[i].cell, seed ^ 0xca7e_0007));
        let wanted = ((candidates.len() as f32 * cfg.entrance_chance).round() as usize).max(candidates.len().min(2));
        for &i in candidates.iter().take(wanted) {
            let c = chambers[i].centre;
            let dir = c.normalize();
            let top = dir * ((terrain.surface)(dir) + 6.0);
            let h = hash3(chambers[i].cell, seed ^ 0xca7e_0008);
            push_path(&mut prims, c, top, entrance_radius, (0, 0), true, h, 0.0);
            entrances.push(Entrance { dir, radius: entrance_radius });
        }

        // Spatial grid over the world box.
        let cell = site;
        let dims = ((2.0 * half_extent) / cell).ceil() as i32 + 1;
        let cells = (dims as usize).pow(3);
        let mut counts = vec![0u32; cells + 1];
        let index = |p: Vec3| ((p + Vec3::splat(half_extent)) / cell).floor().as_ivec3().clamp(IVec3::ZERO, IVec3::splat(dims - 1));
        let for_cells = |prim: &Prim, mut f: Box<dyn FnMut(usize) + '_>| {
            let (lo, hi) = (index(prim.min), index(prim.max));
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        f((x + y * dims + z * dims * dims) as usize);
                    }
                }
            }
        };
        for prim in &prims {
            for_cells(prim, Box::new(|c| counts[c + 1] += 1));
        }
        for i in 0..cells {
            counts[i + 1] += counts[i];
        }
        let starts = counts.clone();
        let mut fill = counts;
        let mut items = vec![0u32; *starts.last().unwrap() as usize];
        for (n, prim) in prims.iter().enumerate() {
            for_cells(prim, Box::new(|c| {
                items[fill[c] as usize] = n as u32;
                fill[c] += 1;
            }));
        }

        Some(Self { prims, entrances, cell, dims, half: half_extent, starts, items, chambers: chamber_count })
    }

    #[inline]
    fn cell_index(&self, p: Vec3) -> Option<usize> {
        let c = ((p + Vec3::splat(self.half)) / self.cell).floor().as_ivec3();
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(IVec3::splat(self.dims)).any() {
            return None;
        }
        Some((c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize)
    }

    #[inline]
    fn cell_items(&self, p: Vec3) -> &[u32] {
        self.cell_index(p)
            .map_or(&[][..], |c| &self.items[self.starts[c] as usize..self.starts[c + 1] as usize])
    }

    /// Whether any primitive may reach the grid cell holding `v` (position relative to the centre).
    #[inline]
    pub fn may_reach(&self, v: Vec3) -> bool {
        !self.cell_items(v).is_empty()
    }

    /// Whether the point (relative to the moon centre) lies in a cavity of layer `layer`.
    /// `roof_ok` tells whether it is deep enough for ordinary (non-entrance) cavities.
    pub fn carves(&self, v: Vec3, layer: usize, roof_ok: bool) -> bool {
        self.cell_items(v).iter().any(|&i| {
            let prim = &self.prims[i as usize];
            if prim.entrance {
                // Shafts run only through the outer layer, whatever the roof.
                if layer != 0 {
                    return false;
                }
            } else if !roof_ok || layer < prim.layers.0 || layer > prim.layers.1 {
                return false;
            }
            if v.cmplt(prim.min).any() || v.cmpgt(prim.max).any() {
                return false;
            }
            inside(&prim.shape, v)
        })
    }

    /// Conservative: `false` only when no primitive can overlap the box `[min, max]` (relative
    /// to the moon centre).
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        let lo = ((min + Vec3::splat(self.half)) / self.cell).floor().as_ivec3().clamp(IVec3::ZERO, IVec3::splat(self.dims - 1));
        let hi = ((max + Vec3::splat(self.half)) / self.cell).floor().as_ivec3().clamp(IVec3::ZERO, IVec3::splat(self.dims - 1));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let c = (x + y * self.dims + z * self.dims * self.dims) as usize;
                    for &i in &self.items[self.starts[c] as usize..self.starts[c + 1] as usize] {
                        let p = &self.prims[i as usize];
                        if p.min.cmple(max).all() && p.max.cmpge(min).all() {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Whether a point at `depth` below the surface along `dir` lies in the stone collar of an
    /// entrance (where sand must not rest).
    pub fn in_collar(&self, v: Vec3, dir: Vec3, depth: f32, depth_limit: f32) -> bool {
        if self.entrances.is_empty() || depth > depth_limit {
            return false;
        }
        let r = v.length();
        self.entrances.iter().any(|e| {
            let c = dir.dot(e.dir);
            c > 0.9 && (1.0 - c * c).max(0.0).sqrt() * r < e.radius + COLLAR_WIDTH
        })
    }

    pub fn entrances(&self) -> &[Entrance] {
        &self.entrances
    }

    /// Axis midpoints of tunnel segments with the layers they may carve, for tests and tools.
    pub fn tube_midpoints(&self) -> impl Iterator<Item = (Vec3, (usize, usize), bool)> + '_ {
        self.prims.iter().filter_map(|p| match p.shape {
            Shape::Tube { from, to, .. } => Some(((from + to) * 0.5, p.layers, p.entrance)),
            _ => None,
        })
    }

    /// Chamber centres with their layer, for tests and tools.
    pub fn chamber_centres(&self) -> impl Iterator<Item = (Vec3, usize)> + '_ {
        self.chambers_detailed().map(|(c, l, _)| (c, l))
    }

    /// Chamber centre, layer and larger horizontal radius.
    pub fn chambers_detailed(&self) -> impl Iterator<Item = (Vec3, usize, f32)> + '_ {
        self.prims.iter().filter_map(|p| match (p.shape, p.entrance) {
            (Shape::Chamber { centre, a, b, .. }, false) => Some((centre, p.layers.0, a.max(b))),
            _ => None,
        })
    }

    pub fn chamber_count(&self) -> usize {
        self.chambers
    }

    pub fn primitive_count(&self) -> usize {
        self.prims.len()
    }

    pub fn heap_bytes(&self) -> usize {
        self.prims.len() * std::mem::size_of::<Prim>() + (self.starts.len() + self.items.len()) * 4
    }
}

/// Smallest ceiling/floor distance to a layer boundary, voxels.
const EDGE: f32 = 6.0;
/// Angular distance from the spawn point free of chambers, radians.
const SPAWN_CLEAR: f32 = 0.75;
/// Angular distance from the spawn point free of surface entrances, radians.
const ENTRANCE_SPAWN_CLEAR: f32 = 0.9;

fn layer_of(layers: &[CaveLayer], adj: f32) -> Option<usize> {
    let mut found = None;
    for (i, l) in layers.iter().enumerate() {
        if adj <= l.top && adj > l.bottom {
            found = Some(i);
        }
    }
    found
}

/// Curved path as a few tube segments; `bend` is the sideways bow as a share of the length.
fn push_path(prims: &mut Vec<Prim>, from: Vec3, to: Vec3, radius: f32, layers: (usize, usize), entrance: bool, h: u32, bend: f32) {
    let chord = to - from;
    let length = chord.length();
    let radial = ((from + to) * 0.5).normalize_or_zero();
    let random = rand3(IVec3::new(h as i32, (h >> 8) as i32, 0x7e), h ^ 0x51ab);
    let mut side = (random - Vec3::splat(0.5)).normalize_or_zero();
    // Bow sideways, not up and down, so the passage stays inside its layer.
    side -= radial * side.dot(radial);
    let control = (from + to) * 0.5 + side.normalize_or_zero() * length * bend;
    let segments = ((length / (radius * 4.0)).ceil() as usize).clamp(2, 12);
    let at = |t: f32| from * (1.0 - t) * (1.0 - t) + control * 2.0 * t * (1.0 - t) + to * t * t;
    for s in 0..segments {
        let (a, b) = (at(s as f32 / segments as f32), at((s + 1) as f32 / segments as f32));
        let pad = Vec3::splat(radius * (1.0 + WOBBLE) + 1.0);
        prims.push(Prim {
            shape: Shape::Tube { from: a, to: b, radius, seed: h ^ s as u32 },
            layers,
            entrance,
            min: a.min(b) - pad,
            max: a.max(b) + pad,
        });
    }
}

#[inline]
fn inside(shape: &Shape, p: Vec3) -> bool {
    match *shape {
        Shape::Chamber { centre, u, v, w, a, b, up, down, seed } => {
            let d = p - centre;
            let (x, y, z) = (d.dot(u), d.dot(v), d.dot(w));
            let vertical = if z >= 0.0 { z / up } else { z / down };
            let norm = ((x / a).powi(2) + (y / b).powi(2) + vertical.powi(2)).sqrt();
            // Slow wall wobble; the ceiling stays smoother than the walls.
            let wobble = fbm(p * (1.0 / (a.max(b) * 0.55)), 2, seed) * WOBBLE;
            norm < 1.0 + wobble
        }
        Shape::Tube { from, to, radius, seed } => {
            let ab = to - from;
            let t = ((p - from).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = (p - (from + ab * t)).length();
            let wobble = fbm(p * (1.0 / (radius * 3.0)), 2, seed) * WOBBLE;
            d < radius * (1.0 + wobble)
        }
    }
}
