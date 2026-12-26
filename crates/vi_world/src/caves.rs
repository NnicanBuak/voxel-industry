//! Underground cave network: varied chambers joined by winding tunnels, long lava tubes in the
//! basalt, dead-end side passages, shafts between layers and a few surface openings.
//!
//! Internal cave sizes are shares of the moon radius tuned on the reference moon of
//! [`REFERENCE_RADIUS`] voxels: a larger moon gets proportionally larger caves and the same
//! number of them, so the build cost does not grow with the radius. Passages never get narrower
//! than a person needs. Surface entrance widths are fixed metre-based dimensions. Chambers lie entirely inside one rock layer and tunnels between chambers
//! of one layer stay in it; only narrow shafts join layers. A grid indexes the primitives'
//! boxes, so a voxel only tests the few that can reach it and nothing is stored per voxel.

use std::f32::consts::TAU;

use glam::{IVec3, Quat, Vec3};
use vi_core::config::CaveConfig;
use vi_core::noise::{fbm, hash3, rand3, unit_f32};

use crate::spatial::GridIndex;

/// Moon radius, voxels, on which the cave proportions were tuned (1 km at 0.1 m voxels).
pub const REFERENCE_RADIUS: f32 = 10_000.0;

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

/// Chamber archetype; each gives the space a different silhouette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChamberKind {
    /// Wide, low hall with a flat floor, often held up by rock columns.
    Hall,
    /// Tall vaulted room with hanging rock teeth.
    Dome,
    /// Long, narrow and tall fissure with jagged walls.
    Rift,
    /// Nest of small overlapping grottoes.
    Grotto,
}

/// Most rock columns a hall keeps.
const MAX_PILLARS: usize = 6;

#[derive(Clone, Copy, Debug)]
struct ChamberShape {
    centre: Vec3,
    /// Horizontal axes and the radial axis.
    u: Vec3,
    v: Vec3,
    w: Vec3,
    /// Horizontal radii, ceiling height and floor depth, voxels.
    a: f32,
    b: f32,
    up: f32,
    down: f32,
    /// Flat floor at `-down * floor`; 1 keeps the round bowl.
    floor: f32,
    /// Height of the floor's ledges as a share of `down`; 0 = one level.
    terrace: f32,
    /// Wall wobble amplitude (share of the size) and frequency factor.
    rough: f32,
    grain: f32,
    /// Columns in the chamber frame: x, y and waist radius, voxels.
    pillars: [Vec3; MAX_PILLARS],
    pillar_count: u8,
    /// Hanging teeth length as a share of the ceiling height; 0 = none.
    teeth: f32,
    /// Teeth grid cell, voxels.
    teeth_cell: f32,
    seed: u32,
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Chamber(ChamberShape),
    /// Tunnel segment whose radius goes from `r0` to `r1`. `squash` is height over width along
    /// `up` (zero for round shafts) and `floor` cuts a flat floor at `-floor` of the height.
    Tube { from: Vec3, to: Vec3, r0: f32, r1: f32, up: Vec3, squash: f32, floor: f32, seed: u32 },
}

#[derive(Clone, Copy, Debug)]
struct Prim {
    shape: Shape,
    /// Layers the primitive may carve, inclusive.
    layers: (usize, usize),
    /// Surface entrance shaft: ignores the roof rule.
    entrance: bool,
    /// Part of a lava tube.
    lava: bool,
    min: Vec3,
    max: Vec3,
}

/// A surface entrance: its solid regolith collar keeps loose sand out of the opening.
#[derive(Clone, Copy, Debug)]
pub struct Entrance {
    pub dir: Vec3,
    /// Nominal entrance radius, voxels.
    pub radius: f32,
    /// Wide opening in the ceiling of a hall rather than a narrow shaft.
    pub skylight: bool,
    /// Sloped walk-in tunnel (version 5+) instead of a vertical shaft; `dir` is its mouth.
    pub ramp: bool,
    /// Size of the cave it leads to: larger horizontal radius over the moon radius.
    pub cave_size: f32,
}

/// Cave size (see [`Entrance::cave_size`]) that gets the smallest and the largest entrance.
const ENTRANCE_CAVE_SIZE: (f32, f32) = (0.02, 0.14);
/// Walk-in ramp radius range, metres: the smallest caves get the first, the largest the second.
pub const ENTRANCE_RADIUS_M: (f32, f32) = (3.0, 6.0);

/// Nominal vertical shaft radius in metres, independent of world and chamber size.
pub const SHAFT_RADIUS_M: f32 = 3.0;

/// Walk-in ramp radius in metres for a cave of `cave_size`: linear, clamped to [`ENTRANCE_RADIUS_M`].
pub fn entrance_radius_for(cave_size: f32) -> f32 {
    let (lo, hi) = ENTRANCE_CAVE_SIZE;
    let t = ((cave_size - lo) / (hi - lo)).clamp(0.0, 1.0);
    ENTRANCE_RADIUS_M.0 + (ENTRANCE_RADIUS_M.1 - ENTRANCE_RADIUS_M.0) * t
}

/// A walk-in ramp from the surface down to a chamber floor (version 5+).
#[derive(Clone, Debug)]
pub struct Ramp {
    /// Axis polyline from the chamber end to the mouth, relative to the moon centre.
    pub points: Vec<Vec3>,
    /// Nominal tunnel radius, voxels.
    pub radius: f32,
    /// Distance from the axis down to the walkable floor, voxels.
    pub axis_above_floor: f32,
    /// Rise over run relative to the local horizontal.
    pub slope: f32,
}

/// Body height of the player (`vi_physics::PlayerConfig::height`), metres.
pub const PLAYER_HEIGHT_M: f32 = 2.0;
/// Free height a cave must give, metres: the body plus a margin for head bob and jumping.
const CLEAR_HEIGHT_M: f32 = 2.5;
/// Smallest share of a chamber's floor columns with `CLEAR_HEIGHT_M` of free height.
const CLEAR_SHARE: f32 = 0.6;
/// Steepest walkable rise over run; the player climbs 0.55 m ledges and jumps 1.4 m.
pub const MAX_RAMP_SLOPE: f32 = 0.40;
/// Ramp slope range, rise over run on the sphere; margin below `MAX_RAMP_SLOPE` for curvature.
const RAMP_SLOPE: (f32, f32) = (0.20, 0.30);
/// Ramp cross-section: height over width and flat floor depth as a share of the height.
const RAMP_SQUASH: f32 = 0.8;
const RAMP_FLOOR: f32 = 0.85;
/// Cave size multiplier of version 5 on top of the configured one.
const SPACIOUS_SIZE: f32 = 1.5;
/// Vertical growth tried until a chamber gives the player room.
const HEIGHT_STEPS: [f32; 6] = [1.0, 1.15, 1.35, 1.6, 1.9, 2.3];

/// Wall wobble amplitude as a share of the primitive's radius.
const WOBBLE: f32 = 0.28;
/// Tunnels with at least this bend factor wander on the cell grid instead of following a curve.
const WALK_MIN_BEND: f32 = 0.1;
/// Straight leg length of a wandering tunnel, in cells (inclusive range).
const WALK_LEG_CELLS: (f32, f32) = (3.0, 8.0);
/// Weight of the pull towards the target against the random turn choice.
const WALK_PULL: f32 = 1.2;
/// Score taken off a leg that would continue straight on.
const WALK_STRAIGHT_PENALTY: f32 = 0.6;
const WALK_MAX_LEGS: usize = 96;
/// Cohesive transition around the actual entrance wall, in voxels.
const SUPPORT_MAX_WIDTH: f32 = 10.0;
/// Narrowest walkable tunnel and climbable shaft radius, metres.
const MIN_TUNNEL_M: f32 = 1.3;
const MIN_SHAFT_M: f32 = 0.8;
/// Lowest chamber ceiling above its centre, metres.
const MIN_HEADROOM_M: f32 = 2.2;
/// Distance from the spawn point free of cavities and of entrances, metres. The start crater
/// and its surroundings stay exactly as the earlier generator made them.
const SPAWN_CLEAR_M: f32 = 77.0;
const ENTRANCE_SPAWN_CLEAR_M: f32 = 92.0;
/// Chamber lattice cell, share of the radius.
const SITE: f32 = 0.19;
/// Smallest ceiling/floor distance to a layer boundary, voxels.
const EDGE: f32 = 6.0;

pub struct CaveNetwork {
    prims: Vec<Prim>,
    entrances: Vec<Entrance>,
    grid: GridIndex,
    support_grid: GridIndex,
    support_prims: Vec<usize>,
    nodes: Vec<Node>,
    ramps: Vec<Ramp>,
}

/// A chamber (or grotto nest) as a node of the tunnel graph.
#[derive(Clone, Copy, Debug)]
struct Node {
    centre: Vec3,
    layer: usize,
    cell: IVec3,
    kind: ChamberKind,
    /// Larger horizontal radius, voxels.
    reach: f32,
    /// Smaller horizontal radius of the main chamber, voxels.
    narrow: f32,
    /// Index of the main chamber primitive.
    prim: usize,
}

/// Per-layer cave character, indexed by layer position (outermost first, clamped).
struct Kind {
    chance: f32,
    /// Weights of hall, dome, rift and grotto.
    mix: [f32; 4],
    /// Tunnel radius range, share of the moon radius.
    tunnel: (f32, f32),
    /// Tunnel height over width range.
    squash: (f32, f32),
    links: usize,
    /// Chance that a hall or dome grows hanging teeth.
    teeth: f32,
}

fn kind(layer: usize) -> Kind {
    match layer {
        // Breccia: crushed rock with grotto nests, low halls and fissures.
        0 => Kind { chance: 0.32, mix: [0.35, 0.10, 0.20, 0.35], tunnel: (0.0020, 0.0032), squash: (0.85, 1.5), links: 2, teeth: 0.0 },
        // Anorthosite: fractured crust, tall rifts and domes.
        1 => Kind { chance: 0.34, mix: [0.25, 0.25, 0.35, 0.15], tunnel: (0.0020, 0.0034), squash: (1.0, 1.7), links: 2, teeth: 0.3 },
        // Basalt: lava halls with columns and dripstone, joined by wide tubes.
        2 => Kind { chance: 0.62, mix: [0.45, 0.25, 0.12, 0.18], tunnel: (0.0028, 0.0050), squash: (0.7, 0.95), links: 3, teeth: 0.7 },
        // Deeper: rare, wide and tall spaces.
        _ => Kind { chance: 0.20, mix: [0.40, 0.40, 0.20, 0.0], tunnel: (0.0024, 0.0040), squash: (0.9, 1.3), links: 2, teeth: 0.5 },
    }
}

/// Builder state shared by the placement steps.
struct Builder<'a> {
    seed: u32,
    radius: f32,
    size: f32,
    layers: &'a [CaveLayer],
    terrain: &'a CaveTerrain<'a>,
    spawn: Option<Vec3>,
    /// Voxels.
    min_tunnel: f32,
    min_shaft: f32,
    headroom: f32,
    spawn_clear: f32,
    /// Version 5: chambers and tunnels are sized for the player.
    spacious: bool,
    /// Free height wanted, voxels.
    clear: f32,
    /// Tunnels keep a constant width, so their floor stays on one plane (ramps).
    steady: bool,
    /// Edge of the grid tunnels wander on, voxels; 0 keeps smooth curves.
    cell: f32,
    prims: Vec<Prim>,
}

impl Builder<'_> {
    fn pick(range: (f32, f32), t: f32) -> f32 {
        range.0 + (range.1 - range.0) * t
    }

    fn thickness(&self, layer: usize) -> f32 {
        let l = self.layers[layer];
        (l.top - l.bottom) * self.radius
    }

    /// Arc distance from the spawn point, voxels.
    fn from_spawn(&self, dir: Vec3) -> f32 {
        self.spawn.map_or(f32::INFINITY, |s| s.dot(dir).clamp(-1.0, 1.0).acos() * self.radius)
    }

    /// Radial position of a chamber centre along `dir` that keeps ceiling and floor inside the
    /// layer and the ceiling below the roof rule; `t` picks within the free range.
    fn fit(&self, dir: Vec3, layer: usize, up: f32, down: f32, t: f32) -> Option<Vec3> {
        let l = self.layers[layer];
        let offset = (self.terrain.offset)(dir);
        let lo = l.bottom + (down + EDGE) / self.radius;
        let mut hi = l.top - (up + EDGE) / self.radius;
        let surface = (self.terrain.surface)(dir);
        hi = hi.min((surface - (self.terrain.roof)(dir) - up - EDGE) / self.radius - offset);
        (hi > lo).then(|| dir * ((lo + (hi - lo) * t + offset) * self.radius))
    }

    /// Layer of a point, or `None` outside every cave-bearing layer.
    fn layer_at(&self, p: Vec3) -> Option<usize> {
        let dir = p.try_normalize()?;
        layer_of(self.layers, p.length() / self.radius - (self.terrain.offset)(dir)).filter(|&l| self.layers[l].allowed)
    }

    /// Whether a point sits below the roof rule with `clearance` voxels to spare.
    fn below_roof(&self, p: Vec3, clearance: f32) -> bool {
        let Some(dir) = p.try_normalize() else { return false };
        (self.terrain.surface)(dir) - p.length() >= (self.terrain.roof)(dir) + clearance
    }

    fn frame(dir: Vec3, turn: f32) -> (Vec3, Vec3) {
        let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = dir.cross(axis).normalize();
        let v = dir.cross(u);
        (u * turn.cos() + v * turn.sin(), v * turn.cos() - u * turn.sin())
    }

    /// Adds one deformed ellipsoid.
    #[allow(clippy::too_many_arguments)]
    fn chamber(&mut self, centre: Vec3, layer: usize, turn: f32, dims: (f32, f32, f32, f32), floor: f32, rough: (f32, f32), teeth: f32, pillars: usize, h: u32) {
        let prim = self.chamber_prim(centre, layer, turn, dims, floor, rough, teeth, pillars, h);
        self.prims.push(prim);
    }

    #[allow(clippy::too_many_arguments)]
    fn chamber_prim(&self, centre: Vec3, layer: usize, turn: f32, dims: (f32, f32, f32, f32), floor: f32, rough: (f32, f32), teeth: f32, pillars: usize, h: u32) -> Prim {
        let (a, b, up, down) = dims;
        let w = centre.normalize();
        let (u, v) = Self::frame(w, turn);
        let mut columns = [Vec3::ZERO; MAX_PILLARS];
        let count = pillars.min(MAX_PILLARS);
        for (k, column) in columns.iter_mut().enumerate().take(count) {
            let r = rand3(IVec3::new(k as i32, 0x91, 0x17), h);
            let (rho, angle) = (0.2 + 0.5 * r.x, r.y * TAU);
            let waist = (a.min(b) * (0.05 + 0.06 * r.z)).max(3.0);
            *column = Vec3::new(a * rho * angle.cos(), b * rho * angle.sin(), waist);
        }
        // The two wobble layers together reach 1.3 times the amplitude.
        let swell = 1.0 + rough.0 * 1.3;
        let extent = Vec3::splat((a.max(b) * swell).max(up.max(down) * swell) + 2.0);
        Prim {
            shape: Shape::Chamber(ChamberShape {
                centre, u, v, w, a, b, up, down, floor,
                // Walkable floors: version 5 keeps the ledges within a few voxels.
                terrace: if floor < 0.8 { if self.spacious { 0.08 } else { 0.3 } } else { 0.0 },
                rough: rough.0,
                grain: rough.1,
                pillars: columns,
                pillar_count: count as u8,
                teeth,
                teeth_cell: (a.min(b) * 0.22).max(8.0),
                seed: h,
            }),
            layers: (layer, layer),
            entrance: false,
            lava: false,
            min: centre - extent,
            max: centre + extent,
        }
    }

    /// Fits and adds one chamber. From version 5 the room grows taller until at least
    /// `CLEAR_SHARE` of its floor has the player's headroom; a room that cannot (or does not fit
    /// its layer) is rejected. Returns the centre and the index of the added primitive.
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, dir: Vec3, layer: usize, turn: f32, dims: (f32, f32, f32, f32), t: f32, floor: f32, rough: (f32, f32), teeth: f32, pillars: usize, h: u32) -> Option<(Vec3, usize)> {
        let (a, b, up, down) = dims;
        if !self.spacious {
            let centre = self.fit(dir, layer, up, down, t)?;
            self.chamber(centre, layer, turn, dims, floor, rough, teeth, pillars, h);
            return Some((centre, self.prims.len() - 1));
        }
        for grow in HEIGHT_STEPS {
            let (up, down) = (up * grow, down * grow);
            let centre = self.fit(dir, layer, up, down, t)?;
            let prim = self.chamber_prim(centre, layer, turn, (a, b, up, down), floor, rough, teeth, pillars, h);
            if self.roomy(&prim) {
                self.prims.push(prim);
                return Some((centre, self.prims.len() - 1));
            }
        }
        None
    }

    /// Whether the chamber primitive gives the player room over `CLEAR_SHARE` of its floor.
    fn roomy(&self, prim: &Prim) -> bool {
        let Shape::Chamber(c) = &prim.shape else { return true };
        clear_share(c, self.clear) >= CLEAR_SHARE
    }

    /// Places the chamber (or grotto nest) of one lattice site.
    fn site(&mut self, cell: IVec3, dir: Vec3, layer: usize) -> Option<Node> {
        let seed = self.seed;
        let k = kind(layer);
        let rolls = rand3(cell, seed ^ 0xca7e_0011);
        let more = rand3(cell, seed ^ 0xca7e_0012);
        let total: f32 = k.mix.iter().sum();
        let mut roll = unit_f32(hash3(cell, seed ^ 0xca7e_0013)) * total;
        let mut chosen = ChamberKind::Grotto;
        for (weight, kind) in k.mix.iter().zip([ChamberKind::Hall, ChamberKind::Dome, ChamberKind::Rift, ChamberKind::Grotto]) {
            if roll < *weight {
                chosen = kind;
                break;
            }
            roll -= weight;
        }
        let r = self.radius * self.size;
        let thick = self.thickness(layer);
        let turn = more.x * TAU;
        let h = hash3(cell, seed ^ 0xca7e_0005);
        let t = unit_f32(hash3(cell, seed ^ 0xca7e_0003));
        let wide_min = self.min_tunnel * 2.0;
        let headroom = self.headroom;
        let height = |share: f32| (share * thick).max(headroom);
        let teeth = if unit_f32(hash3(cell, seed ^ 0xca7e_0014)) < k.teeth { 0.6 + 0.4 * more.y } else { 0.0 };
        match chosen {
            ChamberKind::Hall => {
                let a = (Self::pick((0.035, 0.075), rolls.y) * r).max(wide_min);
                let b = a * (0.55 + 0.45 * rolls.z);
                let up = height(Self::pick((0.11, 0.20), rolls.x));
                let down = up * 0.7;
                let floor = 0.45 + 0.3 * more.z;
                // Columns only where the hall is wide enough to walk around them.
                let pillars = if b > 6.0 * self.min_tunnel { 1 + (h % 6) as usize } else { 0 };
                let (centre, prim) = self.place(dir, layer, turn, (a, b, up, down), t, floor, (WOBBLE, 1.0), teeth, pillars, h)?;
                Some(Node { centre, layer, cell, kind: chosen, reach: a, narrow: b, prim })
            }
            ChamberKind::Dome => {
                let a = (Self::pick((0.022, 0.045), rolls.y) * r).max(wide_min);
                let b = a * (0.8 + 0.2 * rolls.z);
                let up = height(Self::pick((0.24, 0.36), rolls.x));
                let down = up * 0.3;
                let teeth = if teeth > 0.0 { teeth } else { 0.5 * more.y };
                let (centre, prim) = self.place(dir, layer, turn, (a, b, up, down), t, 0.75, (WOBBLE, 1.3), teeth, 0, h)?;
                Some(Node { centre, layer, cell, kind: chosen, reach: a, narrow: b, prim })
            }
            ChamberKind::Rift => {
                let a = (Self::pick((0.05, 0.09), rolls.y) * r).max(wide_min * 2.0);
                let b = (Self::pick((0.005, 0.009), rolls.z) * r).max(self.min_tunnel * 1.4);
                let up = height(Self::pick((0.22, 0.34), rolls.x));
                let down = up * 0.9;
                let (centre, prim) = self.place(dir, layer, turn, (a, b, up, down), t, 0.92, (0.38, 2.4), 0.0, 0, h)?;
                Some(Node { centre, layer, cell, kind: chosen, reach: a, narrow: b, prim })
            }
            ChamberKind::Grotto => {
                let a0 = (Self::pick((0.016, 0.028), rolls.y) * r).max(wide_min);
                let up0 = height(Self::pick((0.07, 0.12), rolls.x));
                let (first, first_prim) = self.place(dir, layer, turn, (a0, a0 * 0.85, up0, up0 * 0.8), t, 0.8, (WOBBLE, 1.5), 0.0, 0, h)?;
                let mut reach = a0;
                // Each bubble overlaps the previous one, so the nest is always connected.
                let (mut prev, mut prev_a) = (first, a0);
                let bubbles = 2 + (h % 4) as usize;
                for n in 0..bubbles {
                    let rb = rand3(IVec3::new(n as i32, 0x6e, 0x57), h);
                    let a = (Self::pick((0.010, 0.020), rb.x) * r).max(wide_min);
                    let up = height(Self::pick((0.05, 0.10), rb.y));
                    let w = prev.normalize();
                    let (u, _) = Self::frame(w, rb.z * TAU);
                    let step = (prev_a + a) * 0.55;
                    let Some(next_dir) = (prev + u * step).try_normalize() else { break };
                    let lift = (prev.length() / self.radius - (self.terrain.offset)(w) - self.layers[layer].bottom)
                        / (self.layers[layer].top - self.layers[layer].bottom).max(1e-6);
                    if self.from_spawn(next_dir) < self.spawn_clear + a {
                        break;
                    }
                    let hb = hash3(IVec3::new(n as i32, 0x6e, 0x58), h);
                    let t = (lift + (rb.y - 0.5) * 0.15).clamp(0.0, 1.0);
                    let Some((centre, _)) = self.place(next_dir, layer, rb.z * TAU, (a, a * (0.7 + 0.3 * rb.x), up, up * 0.8), t, 0.8, (WOBBLE, 1.5), 0.0, 0, hb) else { break };
                    reach = reach.max((centre - first).length() + a);
                    prev = centre;
                    prev_a = a;
                }
                Some(Node { centre: first, layer, cell, kind: chosen, reach, narrow: a0 * 0.85, prim: first_prim })
            }
        }
    }

    /// Walk-in ramp from the surface down to the floor at the wall of the node's chamber, along
    /// `turn` (radians in the chamber's floor plane). The axis rises at a constant slope on the
    /// sphere until its floor clears the ground on gentle terrain; `None` when it cannot.
    fn ramp(&mut self, node: &Node, turn: f32, h: u32, entrance_clear: f32, radius_m: f32) -> Option<Ramp> {
        const MAX_STEPS: usize = 24;
        let Shape::Chamber(c) = self.prims[node.prim].shape else { return None };
        let vpm = self.clear / CLEAR_HEIGHT_M;
        let radius = (radius_m * vpm).max(self.clear / (RAMP_SQUASH * (1.0 + RAMP_FLOOR) * 0.7));
        let heading = c.u * turn.cos() + c.v * turn.sin();
        // Wall of the room along the heading, probed just above the flat floor; a gap wider than
        // a column ends the search.
        let probe = -c.down * c.floor + 3.0;
        let (mut wall, mut t) = (None, 0.0_f32);
        while t <= c.a.max(c.b) * 1.5 {
            // Ledges and teeth can block one height, so look at three.
            if [0.0, 6.0, 12.0].iter().any(|&dz| inside_chamber(&c, c.centre + heading * t + c.w * (probe + dz))) {
                wall = Some(t);
            } else if wall.is_some_and(|w| t - w > 30.0) {
                break;
            }
            t += 2.0;
        }
        let wall = wall.filter(|&w| w >= 0.5 * c.a.min(c.b))? - 2.0;
        let column = c.centre + heading * wall;
        let mut z = -c.down;
        let floor_z = loop {
            if z > c.up {
                return None;
            }
            if inside_chamber(&c, column + c.w * z) {
                break z;
            }
            z += 1.0;
        };
        let floor = column + c.w * floor_z;
        let (e, base) = (floor.normalize(), floor.length());
        let tangent = (heading - e * heading.dot(e)).normalize_or_zero();
        if tangent == Vec3::ZERO {
            return None;
        }
        let slope = Self::pick(RAMP_SLOPE, unit_f32(h));
        let lift = RAMP_FLOOR * radius * RAMP_SQUASH;
        let step = radius * 4.0;
        let mut points = vec![e * (base + lift)];
        for k in 1..=MAX_STEPS {
            let s = step * k as f32;
            let dir = (e * base + tangent * s).normalize();
            if self.from_spawn(dir) < entrance_clear {
                return None;
            }
            let rho = base + slope * s;
            points.push(dir * (rho + lift));
            if rho > (self.terrain.surface)(dir) + 2.0 {
                if !(self.terrain.gentle)(dir) {
                    return None;
                }
                // One more reach so the floor leaves the ground in a flat mouth.
                let dir = (e * base + tangent * (s + step)).normalize();
                points.push(dir * (base + slope * (s + step) + lift));
                break;
            }
            if k == MAX_STEPS {
                return None;
            }
        }
        // A tunnel or room under the floor would leave the ramp hanging in the air.
        let extent = Vec3::splat(radius * 2.0);
        let low = points.iter().fold(Vec3::splat(f32::MAX), |m, p| m.min(*p)) - extent;
        let high = points.iter().fold(Vec3::splat(f32::MIN), |m, p| m.max(*p)) + extent;
        let near: Vec<&Prim> = self.prims.iter().filter(|p| p.min.cmple(high).all() && p.max.cmpge(low).all()).collect();
        for pair in points.windows(2) {
            let along = (pair[1] - pair[0]).normalize_or_zero();
            let steps = ((pair[1] - pair[0]).length() / 4.0) as usize;
            for k in 0..steps {
                let p = pair[0].lerp(pair[1], k as f32 / steps as f32);
                let n = p.normalize();
                let lateral = along.cross(n).normalize_or_zero();
                for off in [-0.5, 0.0, 0.5] {
                    let q = p + lateral * (off * radius) - n * (lift + 4.0);
                    if near.iter().any(|prim| !q.cmplt(prim.min).any() && !q.cmpgt(prim.max).any() && inside(&prim.shape, q)) {
                        return None;
                    }
                }
            }
        }
        self.steady = true;
        for (n, pair) in points.windows(2).enumerate() {
            let hs = hash3(IVec3::new(n as i32, 0x4a, 0x3c), h);
            self.path(pair[0], pair[1], radius, RAMP_SQUASH, RAMP_FLOOR, (0, 0), hs, 0.0, true, false);
        }
        self.steady = false;
        Some(Ramp { points, radius, axis_above_floor: lift, slope })
    }

    /// Waypoints of a tunnel from `from` to `to`: a random walk over the cell grid with
    /// direction inertia. Every leg is 3 to 8 cells long and ends in a 45 or 90 degree turn
    /// (rarely none); a pull towards the target keeps the walk from wandering off. Only the
    /// end points are exact, the others sit on cell centres.
    fn walk(&self, from: Vec3, to: Vec3, h: u32) -> Vec<Vec3> {
        let cell = self.cell;
        let rnd = |leg: i32, salt: i32| unit_f32(hash3(IVec3::new(leg, salt, 0x6b), h ^ 0x57a1));
        let snap = |p: Vec3| ((p / cell).floor() + Vec3::splat(0.5)) * cell;
        let mut points = vec![from];
        let mut cur = from;
        let tangent = |p: Vec3, v: Vec3| {
            let w = p.normalize_or_zero();
            (v - w * v.dot(w)).normalize_or_zero()
        };
        let mut heading = tangent(from, to - from);
        for leg in 0..WALK_MAX_LEGS {
            let rest = to - cur;
            if rest.length() <= WALK_LEG_CELLS.1 * cell || leg + 1 == WALK_MAX_LEGS {
                break;
            }
            let w = cur.normalize_or_zero();
            let want = tangent(cur, rest);
            // Turn choices: straight on is allowed but unlikely.
            let mut best = (f32::MIN, 0.0f32);
            for (k, turn) in [0.0f32, 45.0, -45.0, 90.0, -90.0].into_iter().enumerate() {
                let dir = Quat::from_axis_angle(w, turn.to_radians()) * heading;
                let score = dir.dot(want) * WALK_PULL + rnd(leg as i32, 0x10 + k as i32) - if k == 0 { WALK_STRAIGHT_PENALTY } else { 0.0 };
                if score > best.0 {
                    best = (score, turn);
                }
            }
            heading = tangent(cur, Quat::from_axis_angle(w, best.1.to_radians()) * heading);
            if heading == Vec3::ZERO {
                heading = want;
            }
            let cells = (WALK_LEG_CELLS.0 + (WALK_LEG_CELLS.1 - WALK_LEG_CELLS.0 + 1.0) * rnd(leg as i32, 0x20)).floor().min(WALK_LEG_CELLS.1);
            let step = cells * cell;
            // Drift the depth towards the target's while staying on the sphere.
            let progress = (step / rest.length().max(1.0)).min(1.0);
            let depth = cur.length() + (to.length() - cur.length()) * progress;
            let next = snap((cur + heading * step).normalize_or_zero() * depth);
            if (next - cur).length() < cell {
                break;
            }
            points.push(next);
            cur = next;
        }
        points.push(to);
        points
    }

    /// Winding tunnel along a cubic curve, split into segments whose radius swells and pinches.
    #[allow(clippy::too_many_arguments)]
    fn path(&mut self, from: Vec3, to: Vec3, radius: f32, squash: f32, floor: f32, layers: (usize, usize), h: u32, bend: f32, entrance: bool, lava: bool) {
        let chord = to - from;
        let length = chord.length();
        if length < 1.0 {
            return;
        }
        let radial = ((from + to) * 0.5).normalize_or_zero();
        // Sideways bows, not up and down, so the passage stays inside its layer.
        let side = |salt: i32| {
            let random = rand3(IVec3::new(h as i32, (h >> 8) as i32, salt), h ^ 0x51ab) - Vec3::splat(0.5);
            let s = random - radial * random.dot(radial);
            s.normalize_or_zero() * length * bend
        };
        let (c1, c2) = (from + chord / 3.0 + side(0x7e), from + chord * (2.0 / 3.0) + side(0x7f));
        let segments = ((length / (radius * 3.0)).ceil() as usize).clamp(3, 32);
        let at = |t: f32| {
            let s = 1.0 - t;
            from * (s * s * s) + c1 * (3.0 * s * s * t) + c2 * (3.0 * s * t * t) + to * (t * t * t)
        };
        // Ordinary tunnels wander on the cell grid; ramps, shafts and entrances keep the smooth
        // curve (their walkability is checked against it).
        let walked = if !entrance && bend >= WALK_MIN_BEND && self.cell > 0.0 { Some(self.walk(from, to, h)) } else { None };
        let segments = walked.as_ref().map_or(segments, |w| w.len() - 1);
        let at = |t: f32| match &walked {
            Some(w) => w[((t * segments as f32).round() as usize).min(segments)],
            None => at(t),
        };
        // Smoothly varying radius: random values at a few knots, interpolated along the path.
        let steady = self.steady;
        let knot = |i: usize| if steady { 1.0 } else { 0.75 + 0.5 * unit_f32(hash3(IVec3::new(i as i32, 0x4b, 0x1d), h)) };
        let width = |t: f32| {
            let x = t * 3.0;
            let i = (x.floor() as usize).min(2);
            let f = x - i as f32;
            let f = f * f * (3.0 - 2.0 * f);
            radius * (knot(i) * (1.0 - f) + knot(i + 1) * f)
        };
        let min = if squash > 0.0 && self.spacious {
            // The ceiling must stay a person's height above the floor even where the wall wobbles in.
            self.min_tunnel.max(self.clear / (squash * (1.0 + floor) * 0.7))
        } else if squash > 0.0 {
            self.min_tunnel.min(radius)
        } else {
            self.min_shaft.min(radius)
        };
        for s in 0..segments {
            let (t0, t1) = (s as f32 / segments as f32, (s + 1) as f32 / segments as f32);
            let (a, b) = (at(t0), at(t1));
            let (r0, r1) = (width(t0).max(min), width(t1).max(min));
            let axis = (b - a).normalize_or_zero();
            let mid = ((a + b) * 0.5).normalize_or_zero();
            let up = mid - axis * mid.dot(axis);
            // Near-vertical segments are round: there is no floor to flatten.
            let (up, sq, fl) = if squash > 0.0 && up.length() > 0.5 { (up.normalize(), squash, floor) } else { (Vec3::ZERO, 0.0, 1.0) };
            let reach = r0.max(r1) * (1.0 + WOBBLE) * sq.max(1.0) + 1.0;
            self.prims.push(Prim {
                shape: Shape::Tube { from: a, to: b, r0, r1, up, squash: sq, floor: fl, seed: h ^ s as u32 },
                layers,
                entrance,
                lava,
                min: a.min(b) - Vec3::splat(reach),
                max: a.max(b) + Vec3::splat(reach),
            });
        }
    }
}

impl CaveNetwork {
    /// Builds the network. `None` when disabled or empty. `voxels_per_metre` converts metres.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        cfg: &CaveConfig,
        seed: u32,
        radius: f32,
        voxels_per_metre: f32,
        half_extent: f32,
        layers: &[CaveLayer],
        terrain: &CaveTerrain,
        spawn: Vec3,
        cell: f32,
    ) -> Option<Self> {
        let spacious = true;
        if !cfg.enabled || cfg.density <= 0.0 || layers.is_empty() {
            return None;
        }
        let mut b = Builder {
            seed,
            radius,
            size: cfg.size.clamp(0.25, 3.0) * if spacious { SPACIOUS_SIZE } else { 1.0 },
            layers,
            terrain,
            spawn: spawn.try_normalize(),
            min_tunnel: MIN_TUNNEL_M * voxels_per_metre,
            min_shaft: MIN_SHAFT_M * voxels_per_metre,
            headroom: MIN_HEADROOM_M * voxels_per_metre,
            spawn_clear: SPAWN_CLEAR_M * voxels_per_metre,
            spacious,
            clear: CLEAR_HEIGHT_M * voxels_per_metre,
            steady: false,
            cell,
            prims: Vec::new(),
        };
        let site = SITE * radius;
        let lattice = (radius / site).ceil() as i32 + 1;
        let mut nodes: Vec<Node> = Vec::new();

        for z in -lattice..=lattice {
            for y in -lattice..=lattice {
                for x in -lattice..=lattice {
                    let cell = IVec3::new(x, y, z);
                    let p = (cell.as_vec3() + rand3(cell, seed ^ 0xca7e_0001)) * site;
                    if p.length() > radius * 1.05 {
                        continue;
                    }
                    let Some(dir) = p.try_normalize() else { continue };
                    let Some(layer) = b.layer_at(p) else { continue };
                    if unit_f32(hash3(cell, seed ^ 0xca7e_0002)) > kind(layer).chance * cfg.density {
                        continue;
                    }
                    // The largest chamber reaches 0.09 R * size from its centre.
                    if b.from_spawn(dir) < b.spawn_clear + 0.1 * radius * b.size {
                        continue;
                    }
                    if let Some(node) = b.site(cell, dir, layer) {
                        nodes.push(node);
                    }
                }
            }
        }
        if nodes.is_empty() {
            return None;
        }

        // Tunnels: nearest neighbours of the same layer, plus shafts to the layers above and
        // below for some chambers and for every isolated one.
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let linked = |edges: &[(usize, usize)], i: usize, j: usize| edges.iter().any(|&(a, c)| (a == i && c == j) || (a == j && c == i));
        let reach = site * 2.7;
        for i in 0..nodes.len() {
            let near_of = |same: bool| -> Vec<(f32, usize)> {
                let mut near: Vec<(f32, usize)> = (0..nodes.len())
                    .filter(|&j| j != i && (nodes[j].layer == nodes[i].layer) == same)
                    .filter(|&j| same || nodes[j].layer.abs_diff(nodes[i].layer) == 1)
                    .filter(|&j| (nodes[j].cell - nodes[i].cell).abs().max_element() <= 3)
                    .map(|j| ((nodes[j].centre - nodes[i].centre).length(), j))
                    .filter(|(d, _)| *d < reach)
                    .collect();
                near.sort_by(|a, c| a.0.total_cmp(&c.0));
                near
            };
            let near = near_of(true);
            for &(_, j) in near.iter().take(kind(nodes[i].layer).links) {
                if !linked(&edges, i, j) {
                    edges.push((i, j));
                }
            }
            let isolated = near.is_empty() && !edges.iter().any(|&(a, c)| a == i || c == i);
            if isolated || unit_f32(hash3(nodes[i].cell, seed ^ 0xca7e_0021)) < 0.22 {
                if let Some(&(_, j)) = near_of(false).first() {
                    if !linked(&edges, i, j) {
                        edges.push((i, j));
                    }
                }
            }
        }
        for (n, &(i, j)) in edges.iter().enumerate() {
            let (ci, cj) = (nodes[i], nodes[j]);
            let h = hash3(IVec3::new(i as i32, j as i32, n as i32), seed ^ 0xca7e_0006);
            let k = kind(ci.layer.min(cj.layer));
            let layers_range = (ci.layer.min(cj.layer), ci.layer.max(cj.layer));
            if ci.layer == cj.layer {
                let tunnel = Builder::pick(k.tunnel, unit_f32(h)) * radius * b.size;
                let squash = Builder::pick(k.squash, unit_f32(h >> 7));
                let floor = if ci.layer == 2 { 0.55 } else { 0.8 };
                b.path(ci.centre, cj.centre, tunnel, squash, floor, layers_range, h, 0.16, false, false);
            } else {
                let shaft = 0.0016 * radius * b.size * (0.8 + 0.4 * unit_f32(h));
                b.path(ci.centre, cj.centre, shaft, 0.0, 1.0, layers_range, h, 0.05, false, false);
            }
        }

        // Dead-end side passages ending in a small grotto.
        for (n, node) in nodes.iter().enumerate() {
            let branches = hash3(node.cell, seed ^ 0xca7e_0031) % 3;
            for k in 0..branches {
                let r = rand3(IVec3::new(n as i32, k as i32, 0x5d), seed ^ 0xca7e_0032);
                let w = node.centre.normalize();
                let (u, _) = Builder::frame(w, r.x * TAU);
                let length = node.reach + site * (0.15 + 0.3 * r.y);
                let end = node.centre + u * length;
                let end = end.normalize() * node.centre.length();
                let a = (0.011 * radius * b.size).max(b.min_tunnel * 1.6);
                let up = (0.05 * b.thickness(node.layer)).max(b.headroom);
                if b.layer_at(end) != Some(node.layer) || !b.below_roof(end, up + EDGE) || b.from_spawn(end.normalize()) < b.spawn_clear + a {
                    continue;
                }
                let h = hash3(IVec3::new(n as i32, k as i32, 0x5e), seed ^ 0xca7e_0033);
                let tunnel = Builder::pick((0.0016, 0.0026), r.z) * radius * b.size;
                let room = b.chamber_prim(end, node.layer, r.z * TAU, (a, a * 0.8, up, up * 0.8), 0.8, (WOBBLE, 1.5), 0.0, 0, h);
                if spacious && !b.roomy(&room) {
                    continue;
                }
                b.path(node.centre, end, tunnel, Builder::pick((1.0, 1.6), r.y), 0.85, (node.layer, node.layer), h, 0.22, false, false);
                b.prims.push(room);
            }
        }

        // Lava tubes: long meandering wide tubes through the basalt at constant depth.
        let basalt: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i].layer == 2).collect();
        for (n, &i) in basalt.iter().enumerate() {
            let h = hash3(nodes[i].cell, seed ^ 0xca7e_0041);
            if unit_f32(h) > 0.4 {
                continue;
            }
            let tube = Builder::pick((0.0045, 0.0080), unit_f32(h >> 5)) * radius * b.size;
            let height = tube * 0.8;
            let mut p = nodes[i].centre;
            let depth = p.length();
            let mut heading = Builder::frame(p.normalize(), unit_f32(h >> 9) * TAU).0;
            let steps = 8 + (h % 10) as usize;
            let step = 0.03 * radius;
            let mut points = vec![p];
            for s in 0..steps {
                let w = p.normalize();
                let swing = (unit_f32(hash3(IVec3::new(n as i32, s as i32, 0x1a), seed ^ 0xca7e_0042)) - 0.5) * 1.1;
                let (u, v) = (heading, w.cross(heading));
                heading = (u * swing.cos() + v * swing.sin()).normalize();
                let next = (p + heading * step).normalize() * depth;
                if b.layer_at(next) != Some(2) || !b.below_roof(next, height + EDGE) || b.from_spawn(next.normalize()) < b.spawn_clear + tube * 2.0 {
                    break;
                }
                // Keep the tube tangent to the sphere for the next step.
                let nw = next.normalize();
                heading = (heading - nw * heading.dot(nw)).normalize_or(heading);
                points.push(next);
                p = next;
            }
            if points.len() < 3 {
                continue;
            }
            for (s, pair) in points.windows(2).enumerate() {
                let hs = hash3(IVec3::new(n as i32, s as i32, 0x1b), seed ^ 0xca7e_0043);
                let r = tube * (0.8 + 0.4 * unit_f32(hs));
                b.path(pair[0], pair[1], r, 0.8, 0.5, (2, 2), hs, 0.12, false, true);
            }
            // Half of the tubes end in another basalt chamber instead of a dead end.
            let last = *points.last().unwrap();
            if unit_f32(h >> 13) < 0.5 {
                let other = basalt
                    .iter()
                    .filter(|&&j| j != i)
                    .map(|&j| ((nodes[j].centre - last).length(), j))
                    .filter(|(d, _)| *d < site * 1.5)
                    .min_by(|a, c| a.0.total_cmp(&c.0));
                if let Some((_, j)) = other {
                    b.path(last, nodes[j].centre, tube * 0.8, 0.8, 0.5, (2, 2), h ^ 0x77, 0.12, false, true);
                }
            }
        }

        // Entrances: some outer-layer chambers get a shaft, halls and domes sometimes a wide
        // skylight where their ceiling caved in. From version 5 most openings are walk-in ramps.
        let mut entrances: Vec<Entrance> = Vec::new();
        let mut ramps: Vec<Ramp> = Vec::new();
        // Entrance radius follows the size of the cave it leads to (3 m for the smallest, 6 m for
        // the largest); a pure function of the seeded chamber, never of any shared RNG.
        let cave_size = |node: &Node| node.reach / radius;
        let entrance_clear = ENTRANCE_SPAWN_CLEAR_M * voxels_per_metre;
        // The shaft may rise from anywhere over the middle of the room: the first spot (of the
        // centre and six around it) with gentle ground above wins.
        let mut candidates: Vec<(usize, Vec3)> = (0..nodes.len())
            .filter(|&i| nodes[i].layer == 0)
            .filter_map(|i| {
                let node = nodes[i];
                let w = node.centre.normalize();
                let (u, v) = Builder::frame(w, 0.0);
                (0..7).find_map(|k| {
                    let angle = k as f32 * TAU / 6.0;
                    let offset = if k == 0 { Vec3::ZERO } else { (u * angle.cos() + v * angle.sin()) * node.narrow * 0.45 };
                    let start = node.centre + offset;
                    let dir = start.normalize();
                    ((terrain.gentle)(dir) && b.from_spawn(dir) > entrance_clear).then_some((i, start))
                })
            })
            .collect();
        candidates.sort_by_key(|&(i, _)| hash3(nodes[i].cell, seed ^ 0xca7e_0007));
        let mut wanted = ((candidates.len() as f32 * cfg.entrance_chance).round() as usize).max(candidates.len().min(3));
        let mut taken = vec![false; nodes.len()];
        if spacious {
            // Ramps are the common way in; vertical shafts keep about a third of the openings.
            let mut outer: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i].layer == 0).collect();
            outer.sort_by_key(|&i| hash3(nodes[i].cell, seed ^ 0xca7e_0007));
            let total = ((outer.len() as f32 * cfg.entrance_chance).round() as usize).max(outer.len().min(3));
            let shafts = (total / 3).max(usize::from(total >= 3));
            let want_ramps = total - shafts;
            for &i in &outer {
                if ramps.len() >= want_ramps {
                    break;
                }
                let node = nodes[i];
                let h = hash3(node.cell, seed ^ 0xca7e_0051);
                // Up to four headings; the first whose mouth lands on gentle ground wins.
                for k in 0..4 {
                    let turn = unit_f32(h) * TAU + k as f32 * TAU / 4.0;
                    if let Some(ramp) = b.ramp(&node, turn, hash3(node.cell, seed ^ 0xca7e_0052 ^ k), entrance_clear, entrance_radius_for(cave_size(&node))) {
                        let mouth = ramp.points[ramp.points.len() - 1].normalize();
                        entrances.push(Entrance { dir: mouth, radius: ramp.radius, skylight: false, ramp: true, cave_size: cave_size(&node) });
                        ramps.push(ramp);
                        taken[i] = true;
                        break;
                    }
                }
            }
            // Ramps that found no gentle mouth become shafts, so the entrance share holds.
            wanted = shafts + want_ramps.saturating_sub(ramps.len());
            candidates.retain(|&(i, _)| !taken[i]);
        }
        for &(i, start) in candidates.iter().take(wanted) {
            let node = nodes[i];
            let dir = start.normalize();
            let top = dir * ((terrain.surface)(dir) + 6.0);
            let h = hash3(node.cell, seed ^ 0xca7e_0008);
            let skylight = matches!(node.kind, ChamberKind::Hall | ChamberKind::Dome) && unit_f32(h) < 0.5;
            let shaft = SHAFT_RADIUS_M * voxels_per_metre;
            // Fixed nominal opening cross section in metres at every planet size, retaining
            // natural wall wobble but not the ordinary tunnel's radius-varying knots.
            b.steady = true;
            b.path(start, top, shaft, 0.0, 1.0, (0, 0), h, 0.0, true, false);
            b.steady = false;
            entrances.push(Entrance { dir, radius: shaft, skylight, ramp: false, cave_size: cave_size(&node) });
        }

        let prims = b.prims;
        let boxes: Vec<(Vec3, Vec3)> = prims.iter().map(|p| (p.min, p.max)).collect();
        let grid_cell = (site * 0.25).max(32.0);
        let grid = GridIndex::build(half_extent, grid_cell, &boxes);
        // Preindex expanded boxes only for entrance segments. The per-sand-voxel hot path
        // needs a single grid-cell lookup, not a scan of all entrances or neighbouring cells.
        let support_prims: Vec<usize> = prims.iter().enumerate().filter(|(_, p)| p.entrance).map(|(i, _)| i).collect();
        let margin = Vec3::splat(SUPPORT_MAX_WIDTH);
        let support_boxes: Vec<_> = support_prims.iter().map(|&i| (prims[i].min - margin, prims[i].max + margin)).collect();
        let support_grid = GridIndex::build(half_extent, grid_cell, &support_boxes);
        Some(Self { prims, entrances, grid, support_grid, support_prims, nodes, ramps })
    }

    /// Whether any primitive may reach the grid cell holding `v` (position relative to the centre).
    #[inline]
    pub fn may_reach(&self, v: Vec3) -> bool {
        !self.grid.at(v).is_empty()
    }

    /// Whether the point (relative to the moon centre) lies in a cavity of layer `layer`.
    /// `roof_ok` tells whether it is deep enough for ordinary (non-entrance) cavities.
    pub fn carves(&self, v: Vec3, layer: usize, roof_ok: bool) -> bool {
        self.grid.at(v).iter().any(|&i| {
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
        self.grid.for_each_near(min, max, |i| {
            let p = &self.prims[i as usize];
            p.min.cmple(max).all() && p.max.cmpge(min).all()
        })
    }

    /// Whether `v` lies within `margin` voxels of the box of an entrance primitive (shaft or
    /// ramp), where chunky generation keeps full resolution.
    pub fn near_entrance(&self, v: Vec3, margin: f32) -> bool {
        self.grid.at(v).iter().any(|&i| {
            let p = &self.prims[i as usize];
            p.entrance && v.cmpge(p.min - Vec3::splat(margin)).all() && v.cmple(p.max + Vec3::splat(margin)).all()
        })
    }

    /// Natural support follows the real entrance tubes (including sloping ramp roofs), not the
    /// nominal surface direction of the last segment. Call only for loose surface material.
    /// The pre-expanded support index includes the margin even across grid-cell boundaries;
    /// unrelated cave primitives and deeper rock never need this check.
    pub fn entrance_support(&self, v: Vec3) -> bool {
        let margin = Vec3::splat(SUPPORT_MAX_WIDTH);
        self.support_grid.at(v).iter().any(|&i| {
            let p = &self.prims[self.support_prims[i as usize]];
            p.entrance && v.cmpge(p.min - margin).all() && v.cmple(p.max + margin).all()
                && inside_entrance_support(&p.shape, v)
        })
    }

    pub fn entrances(&self) -> &[Entrance] {
        &self.entrances
    }

    /// Walk-in ramps (version 5+).
    pub fn ramps(&self) -> &[Ramp] {
        &self.ramps
    }

    /// Free height, voxels, through the axis midpoint of every walkable (flat-floored) tunnel
    /// segment along its up vector; `air` decides which points are open.
    pub fn tunnel_clearance(&self, air: &dyn Fn(Vec3) -> bool) -> Vec<(bool, f32, Vec3)> {
        self.prims.iter().filter_map(|p| match p.shape {
            Shape::Tube { from, to, r0, r1, up, squash, .. } if squash > 0.0 => {
                let mid = (from + to) * 0.5;
                if !air(mid) {
                    return Some((p.entrance, 0.0, mid));
                }
                let limit = r0.max(r1) * squash * 2.0 + 4.0;
                let reach = |dir: Vec3| {
                    let mut d = 0.0;
                    while d < limit && air(mid + dir * (d + 1.0)) {
                        d += 1.0;
                    }
                    d
                };
                Some((p.entrance, reach(up) + reach(-up) + 1.0, mid))
            }
            _ => None,
        }).collect()
    }

    /// Per chamber, the share of floor columns whose free height reaches `need` voxels, with
    /// `air` deciding which points are open. Columns run along the chamber's own up axis.
    pub fn floor_clearance(&self, air: &dyn Fn(Vec3) -> bool, need: f32) -> Vec<(usize, f32)> {
        self.prims.iter().filter_map(|p| match p.shape {
            Shape::Chamber(ref c) => Some((p.layers.0, column_share(c, need, 1.0, air))),
            _ => None,
        }).collect()
    }

    /// Axis midpoints of tunnel segments with the layers they may carve, for tests and tools.
    pub fn tube_midpoints(&self) -> impl Iterator<Item = (Vec3, (usize, usize), bool)> + '_ {
        self.prims.iter().filter_map(|p| match p.shape {
            Shape::Tube { from, to, .. } => Some(((from + to) * 0.5, p.layers, p.entrance)),
            _ => None,
        })
    }

    /// Axis end points of every flat-floored tunnel segment (no entrances, shafts or ramps), in build order, for tests.
    pub fn tunnel_segments(&self) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.prims.iter().filter(|p| !p.entrance).filter_map(|p| match p.shape {
            Shape::Tube { from, to, squash, .. } if squash > 0.0 => Some((from, to)),
            _ => None,
        })
    }

    /// Axis midpoints of lava tube segments with their radius, voxels.
    pub fn lava_tube_points(&self) -> impl Iterator<Item = (Vec3, f32)> + '_ {
        self.prims.iter().filter(|p| p.lava).filter_map(|p| match p.shape {
            Shape::Tube { from, to, r0, r1, .. } => Some(((from + to) * 0.5, r0.min(r1))),
            _ => None,
        })
    }

    /// Chamber centres with their layer, for tests and tools.
    pub fn chamber_centres(&self) -> impl Iterator<Item = (Vec3, usize)> + '_ {
        self.chambers_detailed().map(|(c, l, _)| (c, l))
    }

    /// Centre, layer and larger horizontal radius of every ellipsoid (grotto bubbles and side
    /// rooms included).
    pub fn chambers_detailed(&self) -> impl Iterator<Item = (Vec3, usize, f32)> + '_ {
        self.prims.iter().filter_map(|p| match p.shape {
            Shape::Chamber(c) => Some((c.centre, p.layers.0, c.a.max(c.b))),
            _ => None,
        })
    }

    /// Graph nodes: main chamber centre, layer, archetype and horizontal reach, voxels.
    pub fn rooms(&self) -> impl Iterator<Item = (Vec3, usize, ChamberKind, f32)> + '_ {
        self.nodes.iter().map(|n| (n.centre, n.layer, n.kind, n.reach))
    }

    /// Hall columns as (bottom, top, waist radius), positions relative to the moon centre.
    pub fn pillars(&self) -> impl Iterator<Item = (Vec3, Vec3, f32)> + '_ {
        self.prims.iter().filter_map(|p| match p.shape {
            Shape::Chamber(c) => Some(c),
            _ => None,
        }).flat_map(|c| {
            (0..c.pillar_count as usize).map(move |k| {
                let col = c.pillars[k];
                let base = c.centre + c.u * col.x + c.v * col.y;
                (base - c.w * c.down * c.floor, base + c.w * c.up * 0.5, col.z)
            })
        })
    }

    /// Number of graph nodes (chambers and grotto nests).
    pub fn chamber_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn primitive_count(&self) -> usize {
        self.prims.len()
    }

    /// FNV-1a digest of every primitive and entrance, for determinism and regression tests.
    pub fn digest(&self) -> u64 {
        fn mix(h: &mut u64, x: u32) {
            *h ^= x as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for p in &self.prims {
            for v in [p.min, p.max] {
                for c in v.to_array() {
                    mix(&mut h, c.to_bits());
                }
            }
            mix(&mut h, p.layers.0 as u32 | (p.layers.1 as u32) << 8 | (p.entrance as u32) << 16 | (p.lava as u32) << 17);
        }
        for e in &self.entrances {
            for c in e.dir.to_array() {
                mix(&mut h, c.to_bits());
            }
            mix(&mut h, e.radius.to_bits());
            mix(&mut h, e.skylight as u32);
            if e.ramp {
                mix(&mut h, 0x7a3b);
            }
        }
        h
    }

    pub fn heap_bytes(&self) -> usize {
        self.prims.len() * std::mem::size_of::<Prim>() + self.grid.heap_bytes() + self.nodes.len() * std::mem::size_of::<Node>()
            + self.support_grid.heap_bytes() + self.support_prims.len() * std::mem::size_of::<usize>()
    }
}

fn layer_of(layers: &[CaveLayer], adj: f32) -> Option<usize> {
    let mut found = None;
    for (i, l) in layers.iter().enumerate() {
        if adj <= l.top && adj > l.bottom {
            found = Some(i);
        }
    }
    found
}

#[inline]
fn inside(shape: &Shape, p: Vec3) -> bool {
    match *shape {
        Shape::Chamber(ref c) => inside_chamber(c, p),
        Shape::Tube { from, to, r0, r1, up, squash, floor, seed } => {
            let ab = to - from;
            let t = ((p - from).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = p - (from + ab * t);
            let radius = r0 + (r1 - r0) * t;
            let wobble = 1.0 + fbm(p * (1.0 / (radius * 3.0)), 2, seed) * WOBBLE;
            if squash <= 0.0 {
                return d.length() < radius * wobble;
            }
            let height = radius * squash;
            let dv = d.dot(up);
            if dv < -height * floor {
                return false;
            }
            let dh2 = (d.length_squared() - dv * dv).max(0.0);
            dh2 / (radius * radius) + (dv / height).powi(2) < wobble * wobble
        }
    }
}

/// Expand the same wobbly tube cross section that carves the opening. The solid transition
/// extends 6--10 voxels past the carved wall, including the floor and the end caps. Varying
/// width with the wall's noise makes the boundary geological rather than a circular rim.
fn inside_entrance_support(shape: &Shape, p: Vec3) -> bool {
    let Shape::Tube { from, to, r0, r1, up, squash, floor, seed } = *shape else { return false };
    let ab = to - from;
    let t = ((p - from).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    let d = p - (from + ab * t);
    let radius = r0 + (r1 - r0) * t;
    // Cheap bound before the noise lookup; entrance tubes have squash <= 1.
    let bound = radius * squash.max(1.0) * (1.0 + WOBBLE) + SUPPORT_MAX_WIDTH;
    if d.length_squared() >= bound * bound { return false; }
    let noise = fbm(p * (1.0 / (radius * 3.0)), 2, seed);
    let wobble = 1.0 + noise * WOBBLE;
    let margin = 8.0 + noise.clamp(-1.0, 1.0) * 2.0;
    let width = radius * wobble + margin;
    if squash <= 0.0 { return d.length_squared() < width * width; }
    let height = radius * squash;
    let dv = d.dot(up);
    if dv < -height * floor - margin { return false; }
    let dh2 = (d.length_squared() - dv * dv).max(0.0);
    dh2 / (width * width) + (dv / (height * wobble + margin)).powi(2) < 1.0
}

/// Share of floor columns of the chamber alone that have `need` voxels of free height.
fn clear_share(c: &ChamberShape, need: f32) -> f32 {
    column_share(c, need, 2.0, &|p| inside_chamber(c, p))
}

/// Share of the chamber's floor columns (those with any air) whose longest open run along the
/// chamber's up axis reaches `need` voxels; `air` samples every `step` voxels.
fn column_share(c: &ChamberShape, need: f32, step: f32, air: &dyn Fn(Vec3) -> bool) -> f32 {
    const N: i32 = 8;
    let (mut cells, mut roomy) = (0u32, 0u32);
    for iy in -N..=N {
        for ix in -N..=N {
            let (fx, fy) = (ix as f32 / N as f32, iy as f32 / N as f32);
            if fx * fx + fy * fy > 0.7 {
                continue;
            }
            let base = c.centre + c.u * (fx * c.a) + c.v * (fy * c.b);
            let (mut run, mut best) = (0.0_f32, 0.0_f32);
            let mut z = -c.down;
            while z <= c.up * 1.2 && best < need {
                if air(base + c.w * z) {
                    run += step;
                    best = best.max(run);
                } else {
                    run = 0.0;
                }
                z += step;
            }
            if best > 0.0 {
                cells += 1;
                roomy += u32::from(best >= need);
            }
        }
    }
    if cells == 0 { 0.0 } else { roomy as f32 / cells as f32 }
}

#[inline]
fn inside_chamber(c: &ChamberShape, p: Vec3) -> bool {
    let d = p - c.centre;
    let (x, y, z) = (d.dot(c.u), d.dot(c.v), d.dot(c.w));
    let size = c.a.max(c.b) * 0.55;
    let mut floor = -c.down * c.floor;
    // Stepped floor: ledges up and pits down, from a slow noise; only near the floor.
    if c.terrace > 0.0 && z < floor * 0.4 {
        let raw = fbm((c.u * x + c.v * y) * (1.6 / size), 2, c.seed ^ 0x7e44) * 1.6;
        let ledge = (raw * 3.0).round() / 3.0 * c.terrace * c.down;
        floor += ledge.clamp(-c.down * (1.0 - c.floor), c.down * c.floor * 0.6);
    }
    if z < floor {
        return false;
    }
    let vertical = if z >= 0.0 { z / c.up } else { z / c.down };
    let norm = ((x / c.a).powi(2) + (y / c.b).powi(2) + vertical.powi(2)).sqrt();
    // Slow wall wobble with a finer, weaker layer of knobs; the ceiling stays smoother.
    let q = p * (c.grain / size);
    let wobble = (fbm(q, 2, c.seed) + 0.3 * fbm(q * 4.0, 2, c.seed ^ 0x5eed)) * c.rough;
    if norm >= 1.0 + wobble {
        return false;
    }
    // Rock columns, waisted in the middle and flaring into floor and ceiling.
    for col in &c.pillars[..c.pillar_count as usize] {
        let flare = 1.0 + 1.4 * vertical * vertical;
        let (dx, dy) = (x - col.x, y - col.y);
        if dx * dx + dy * dy < (col.z * flare).powi(2) {
            return false;
        }
    }
    !(c.teeth > 0.0 && teeth_rock(c, x, y, z))
}

/// Hanging teeth from the ceiling and stubs rising from the floor, one cone per grid cell at
/// most. Returns `true` where the point is inside rock.
#[inline]
fn teeth_rock(c: &ChamberShape, x: f32, y: f32, z: f32) -> bool {
    let g = c.teeth_cell;
    let cell = IVec3::new((x / g).floor() as i32, (y / g).floor() as i32, 0);
    let r = rand3(cell, c.seed ^ 0x7ee7);
    // Cone axis inside the cell, base small enough to stay in it.
    let (cx, cy) = ((cell.x as f32 + 0.3 + 0.4 * r.x) * g, (cell.y as f32 + 0.3 + 0.4 * r.y) * g);
    let base = g * (0.2 + 0.1 * r.z);
    let dist = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
    if dist >= base {
        return false;
    }
    // Slightly convex profile: thick at the root, sharp at the tip.
    let s = (1.0 - dist / base).powf(0.7);
    let h = hash3(cell, c.seed ^ 0x7ee8);
    let roof = c.up * (1.0 - (cx / c.a).powi(2) - (cy / c.b).powi(2)).max(0.0).sqrt();
    if unit_f32(h) < 0.6 && z > roof - c.teeth * c.up * (0.35 + 0.45 * unit_f32(h >> 8)) * s {
        return true;
    }
    let floor = -c.down * c.floor.min((1.0 - (cx / c.a).powi(2) - (cy / c.b).powi(2)).max(0.0).sqrt());
    unit_f32(h >> 16) < 0.35 && z < floor + c.teeth * c.up * (0.15 + 0.25 * unit_f32(h >> 24)) * s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chamber(teeth: f32, pillars: usize) -> ChamberShape {
        let mut b = Builder {
            seed: 1,
            radius: 1000.0,
            size: 1.0,
            layers: &[],
            terrain: &CaveTerrain { surface: &|_| 0.0, offset: &|_| 0.0, roof: &|_| 0.0, gentle: &|_| true },
            spawn: None,
            min_tunnel: 13.0,
            min_shaft: 8.0,
            headroom: 22.0,
            spawn_clear: 0.0,
            spacious: false,
            clear: 25.0,
            steady: false,
            cell: 0.0,
            prims: Vec::new(),
        };
        b.chamber(Vec3::new(0.0, 900.0, 0.0), 0, 0.3, (80.0, 60.0, 40.0, 28.0), 0.5, (0.0, 1.0), teeth, pillars, 7);
        match b.prims[0].shape {
            Shape::Chamber(mut c) => {
                c.terrace = 0.0;
                c
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn terraced_floor_has_ledges_and_pits() {
        let mut c = chamber(0.0, 0);
        c.terrace = 0.3;
        let (mut raised, mut lowered) = (0, 0);
        for i in -30..30 {
            for j in -30..30 {
                let (x, y) = (i as f32 * 1.5, j as f32 * 1.2);
                if (x / c.a).powi(2) + (y / c.b).powi(2) > 0.3 {
                    continue;
                }
                let at = |z: f32| inside_chamber(&c, c.centre + c.u * x + c.v * y + c.w * z);
                raised += usize::from(!at(-c.down * 0.45));
                lowered += usize::from(at(-c.down * 0.55));
            }
        }
        assert!(raised > 0 && lowered > 0, "ledges {raised}, pits {lowered}");
    }

    #[test]
    fn flat_floor_cuts_the_bowl_and_the_centre_is_open() {
        let c = chamber(0.0, 0);
        assert!(inside_chamber(&c, c.centre));
        assert!(inside_chamber(&c, c.centre - c.w * (c.down * 0.45)));
        assert!(!inside_chamber(&c, c.centre - c.w * (c.down * 0.55)));
        assert!(inside_chamber(&c, c.centre + c.w * (c.up * 0.9)));
    }

    #[test]
    fn pillars_are_rock_from_floor_to_ceiling() {
        let c = chamber(0.0, 3);
        for col in &c.pillars[..3] {
            for z in [-0.4 * c.down, 0.0, 0.6 * c.up] {
                let p = c.centre + c.u * col.x + c.v * col.y + c.w * z;
                assert!(!inside_chamber(&c, p), "column open at {z}");
            }
        }
    }

    #[test]
    fn teeth_hang_from_the_ceiling_but_leave_the_middle_open() {
        let c = chamber(1.0, 0);
        let (mut rock_high, mut open_mid, mut total) = (0, 0, 0);
        for i in -20..20 {
            for j in -20..20 {
                let (x, y) = (i as f32 * 2.0, j as f32 * 1.5);
                if (x / c.a).powi(2) + (y / c.b).powi(2) > 0.5 {
                    continue;
                }
                total += 1;
                // Just under the ceiling.
                let roof = c.up * (1.0 - (x / c.a).powi(2) - (y / c.b).powi(2)).sqrt();
                let high = c.centre + c.u * x + c.v * y + c.w * (roof - 0.15 * c.up);
                rock_high += usize::from(!inside_chamber(&c, high));
                open_mid += usize::from(inside_chamber(&c, c.centre + c.u * x + c.v * y));
            }
        }
        assert!(rock_high * 25 > total, "teeth fill {rock_high} of {total} high points");
        assert_eq!(open_mid, total, "the middle of the room is open");
    }

    #[test]
    fn entrance_support_expands_real_walls_and_crosses_grid_boundaries() {
        // Both vertical shafts and shallow walkable tunnels, not an angular circle at a mouth.
        for (from, to, up, squash, floor) in [
            (Vec3::new(0.0, -50.0, 0.0), Vec3::new(0.0, 50.0, 0.0), Vec3::ZERO, 0.0, 1.0),
            (Vec3::new(-50.0, -10.0, 0.0), Vec3::new(50.0, 10.0, 0.0), Vec3::new(-0.2, 1.0, 0.0).normalize(), 0.8, 0.85),
        ] {
            let shape = Shape::Tube { from, to, r0: 20.0, r1: 20.0, up, squash, floor, seed: 3 };
            let reach = 20.0 * (1.0 + WOBBLE) + 1.0;
            let min = from.min(to) - Vec3::splat(reach);
            let max = from.max(to) + Vec3::splat(reach);
            let prim = Prim { shape, layers: (0, 0), entrance: true, lava: false, min, max };
            let mut network = CaveNetwork { prims: vec![prim], entrances: Vec::new(),
                grid: GridIndex::build(128.0, 8.0, &[(min, max)]),
                support_grid: GridIndex::build(128.0, 8.0, &[(min - Vec3::splat(SUPPORT_MAX_WIDTH), max + Vec3::splat(SUPPORT_MAX_WIDTH))]),
                support_prims: vec![0], nodes: Vec::new(), ramps: Vec::new() };
            for along in [0.2, 0.5, 0.8] {
                let axis = from.lerp(to, along);
                let axes = if squash > 0.0 { [Vec3::Z, up, -up] } else { [Vec3::X, Vec3::Z, -Vec3::X] };
                for side in axes {
                    let wall = (0..60).find(|&r| !inside(&shape, axis + side * r as f32)).unwrap() as f32;
                    assert!(inside(&shape, axis));
                    assert!(network.entrance_support(axis + side * (wall + 3.0)), "unprotected wall");
                    assert!(!network.entrance_support(axis + side * (wall + 15.0)), "too-wide support");
                }
            }
            // No support around ordinary underground cavities.
            network.prims[0].entrance = false;
            assert!(!network.entrance_support(from.lerp(to, 0.5)));
        }
    }

    #[test]
    fn flattened_tube_has_a_floor_and_open_axis() {
        let from = Vec3::new(0.0, 1000.0, 0.0);
        let to = Vec3::new(100.0, 1000.0, 0.0);
        let shape = Shape::Tube { from, to, r0: 20.0, r1: 20.0, up: Vec3::Y, squash: 0.8, floor: 0.5, seed: 3 };
        let mid = (from + to) * 0.5;
        assert!(inside(&shape, mid));
        assert!(inside(&shape, mid - Vec3::Y * 7.0));
        assert!(!inside(&shape, mid - Vec3::Y * 9.0));
        assert!(inside(&shape, mid + Vec3::Y * 12.0));
        assert!(inside(&shape, mid + Vec3::Z * 18.0));
    }
}
