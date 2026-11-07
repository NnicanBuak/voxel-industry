//! Mineral deposits as 3D bodies inside their host rock layer.
//!
//! Every deposit is a deformed ellipsoid with a kind, a host layer, a size and a richness; all
//! of them are generated once from the seed and indexed on a coarse grid. A voxel is ore when it
//! lies inside a body of the layer it belongs to, so caves that cut through a body expose its
//! cross-section on their walls and the body continues into the rock behind. Ores are real
//! mineable materials; nothing here is a texture.
//!
//! Helium-3 is deliberately absent: it is a concentration inside the regolith to be extracted
//! by processing loose soil, not a block of ore.

use glam::{IVec3, Vec3};
use vi_core::noise::{fbm, hash3, rand3, unit_f32};

use crate::caves::CaveLayer;
use crate::spatial::GridIndex;

/// Deposit kinds, each tied to a geological origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OreKind {
    /// Enriched layers and lenses in basalt.
    Ilmenite,
    /// Nests in deep basaltic rock.
    Olivine,
    /// Thin seams and pockets in the deep layers.
    Chromite,
    /// Impact debris clusters buried under craters.
    MeteoriticIron,
    /// Wide enriched zones in the upper crust.
    Kreep,
}

impl OreKind {
    pub const ALL: [OreKind; 5] = [Self::Ilmenite, Self::Olivine, Self::Chromite, Self::MeteoriticIron, Self::Kreep];

    pub fn index(self) -> usize {
        self as usize
    }

    /// Name of the solid material in `materials.ron`.
    pub fn material_name(self) -> &'static str {
        match self {
            Self::Ilmenite => "ilmenite_ore",
            Self::Olivine => "olivine_ore",
            Self::Chromite => "chromite_ore",
            Self::MeteoriticIron => "meteoritic_iron",
            Self::Kreep => "kreep_ore",
        }
    }

    /// Layer indices (outermost = 0) that can host the deposit.
    fn hosts(self) -> &'static [usize] {
        match self {
            Self::Ilmenite => &[2],
            Self::Olivine => &[2, 3],
            Self::Chromite => &[3, 4],
            Self::MeteoriticIron => &[0, 1],
            Self::Kreep => &[1, 2],
        }
    }

    /// Lattice cell edge (voxels at the reference radius 1024) and chance per cell.
    fn lattice(self) -> (f32, f32) {
        match self {
            Self::Ilmenite => (100.0, 0.30),
            Self::Olivine => (110.0, 0.20),
            Self::Chromite => (110.0, 0.22),
            Self::MeteoriticIron => (100.0, 0.45),
            Self::Kreep => (150.0, 0.12),
        }
    }
}

/// One ellipsoidal piece of a deposit. A nest or debris cluster is several of these.
#[derive(Clone, Copy, Debug)]
pub struct OreBody {
    pub kind: OreKind,
    /// Layer the body lives in; it never spills into another.
    pub host: usize,
    pub centre: Vec3,
    u: Vec3,
    v: Vec3,
    w: Vec3,
    /// Semi-axes along `u`, `v` and the radial `w`, voxels.
    pub radii: Vec3,
    /// Share of voxels inside the shape that are ore, 0..1.
    pub richness: f32,
    /// Wall irregularity as a share of the radius.
    wobble: f32,
    seed: u32,
    /// Placed on a cave wall rather than in solid rock.
    pub wall: bool,
}

/// A chamber a deposit can be attached to.
#[derive(Clone, Copy, Debug)]
pub struct ChamberHint {
    pub centre: Vec3,
    pub layer: usize,
    /// Horizontal radius, voxels.
    pub radius: f32,
}

/// Terrain queries, positions relative to the moon centre.
pub struct OreTerrain<'a> {
    pub surface: &'a (dyn Fn(Vec3) -> f32 + Sync),
    /// See [`crate::caves::CaveTerrain::offset`].
    pub offset: &'a (dyn Fn(Vec3) -> f32 + Sync),
    /// Signed impact relief along a direction, voxels; negative inside craters.
    pub impact: &'a (dyn Fn(Vec3) -> f32 + Sync),
}

pub struct OreField {
    bodies: Vec<OreBody>,
    grid: GridIndex,
}

impl OreField {
    /// Generates all bodies. `scale` is the moon radius over the reference radius of 1024: bodies
    /// grow with the moon and their number stays the same, so larger moons cost no more.
    pub fn build(
        seed: u32,
        radius: f32,
        half_extent: f32,
        layers: &[CaveLayer],
        terrain: &OreTerrain,
        chambers: &[ChamberHint],
        kinds: [bool; 5],
    ) -> Option<Self> {
        let scale = (radius / 1024.0).max(0.1);
        let mut bodies = Vec::new();
        for kind in OreKind::ALL.into_iter().filter(|k| kinds[k.index()]) {
            let (edge, chance) = kind.lattice();
            let edge = (edge * scale).max(24.0);
            let lattice = (radius / edge).ceil() as i32 + 1;
            for z in -lattice..=lattice {
                for y in -lattice..=lattice {
                    for x in -lattice..=lattice {
                        let cell = IVec3::new(x, y, z);
                        let salt = seed ^ (0x0e5e_0000 + kind.index() as u32 * 0x101);
                        if unit_f32(hash3(cell, salt)) > chance {
                            continue;
                        }
                        let rolls = rand3(cell, salt ^ 0x77);
                        let mut p = (cell.as_vec3() + rolls) * edge;
                        let Some(dir) = p.try_normalize() else { continue };
                        if kind == OreKind::MeteoriticIron {
                            // Debris lies under crater bowls, tens of voxels below the floor.
                            if (terrain.impact)(dir) > -3.0 * scale {
                                continue;
                            }
                            p = dir * ((terrain.surface)(dir) - (80.0 + 55.0 * rolls.z) * scale);
                        }
                        let Some(host) = host_layer(layers, kind, p, radius, terrain) else { continue };
                        push_deposit(&mut bodies, kind, host, p, cell, salt, Scale { factor: scale, radius }, layers, terrain, false);
                    }
                }
            }
        }
        // Deposits attached to cave chambers, so that cross-sections open on the walls.
        for (n, chamber) in chambers.iter().enumerate() {
            let cell = IVec3::new(n as i32, 0x3c, 0x1b);
            if unit_f32(hash3(cell, seed ^ 0x0e5e_9001)) > WALL_CHANCE {
                continue;
            }
            let kind = match chamber.layer {
                1 => OreKind::Kreep,
                2 => OreKind::Ilmenite,
                3 => if unit_f32(hash3(cell, seed ^ 0x0e5e_9002)) < 0.5 { OreKind::Olivine } else { OreKind::Chromite },
                4 => OreKind::Chromite,
                _ => continue,
            };
            if !kinds[kind.index()] {
                continue;
            }
            let dir = chamber.centre.normalize_or_zero();
            let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let u = dir.cross(axis).normalize();
            let v = dir.cross(u);
            let turn = unit_f32(hash3(cell, seed ^ 0x0e5e_9003)) * std::f32::consts::TAU;
            let p = chamber.centre + (u * turn.cos() + v * turn.sin()) * chamber.radius * 0.85;
            push_deposit(&mut bodies, kind, chamber.layer, p, cell, seed ^ 0x0e5e_9004, Scale { factor: scale, radius }, layers, terrain, true);
        }
        if bodies.is_empty() {
            return None;
        }
        let boxes: Vec<(Vec3, Vec3)> = bodies
            .iter()
            .map(|b| {
                let reach = Vec3::splat(b.radii.max_element() * (1.0 + b.wobble) + 2.0);
                (b.centre - reach, b.centre + reach)
            })
            .collect();
        let grid = GridIndex::build(half_extent, (110.0 * scale).max(32.0), &boxes);
        Some(Self { bodies, grid })
    }

    /// Ore at `v` (relative to the moon centre) in layer `layer`, if any.
    pub fn at(&self, v: Vec3, layer: usize) -> Option<OreKind> {
        self.grid.at(v).iter().find_map(|&i| {
            let b = &self.bodies[i as usize];
            (b.host == layer && inside(b, v)).then_some(b.kind)
        })
    }

    /// Conservative: `false` only when no body can reach the box (relative to the centre).
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        self.grid.for_each_near(min, max, |i| {
            let b = &self.bodies[i as usize];
            let reach = Vec3::splat(b.radii.max_element() * (1.0 + b.wobble) + 2.0);
            (b.centre - reach).cmple(max).all() && (b.centre + reach).cmpge(min).all()
        })
    }

    pub fn bodies(&self) -> &[OreBody] {
        &self.bodies
    }

    pub fn heap_bytes(&self) -> usize {
        self.bodies.len() * std::mem::size_of::<OreBody>() + self.grid.heap_bytes()
    }
}

/// Share of chambers (in ore-bearing layers) that get a deposit on a wall.
const WALL_CHANCE: f32 = 0.35;

fn host_layer(layers: &[CaveLayer], kind: OreKind, p: Vec3, radius: f32, terrain: &OreTerrain) -> Option<usize> {
    let dir = p.try_normalize()?;
    let adj = p.length() / radius - (terrain.offset)(dir);
    let layer = layers.iter().position(|l| adj <= l.top && adj > l.bottom)?;
    kind.hosts().contains(&layer).then_some(layer)
}

/// Size factor against the reference moon, and the moon radius, voxels.
#[derive(Clone, Copy)]
struct Scale {
    factor: f32,
    radius: f32,
}

#[allow(clippy::too_many_arguments)]
fn push_deposit(
    bodies: &mut Vec<OreBody>,
    kind: OreKind,
    host: usize,
    centre: Vec3,
    cell: IVec3,
    salt: u32,
    sizes: Scale,
    layers: &[CaveLayer],
    terrain: &OreTerrain,
    wall: bool,
) {
    let Scale { factor: scale, radius } = sizes;
    let r = rand3(cell, salt ^ 0x1001);
    let pick = |lo: f32, hi: f32, t: f32| (lo + (hi - lo) * t) * scale;
    let dir = centre.normalize_or_zero();
    if dir == Vec3::ZERO {
        return;
    }
    let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u0 = dir.cross(axis).normalize();
    let v0 = dir.cross(u0);
    let turn = unit_f32(hash3(cell, salt ^ 0x1002)) * std::f32::consts::TAU;
    let (u, v) = (u0 * turn.cos() + v0 * turn.sin(), v0 * turn.cos() - u0 * turn.sin());
    let make = |centre: Vec3, radii: Vec3, tilt: f32, wobble: f32, richness: f32, id: u32| {
        let d = centre.normalize_or_zero();
        let tilt_axis = if tilt > 0.0 { (u * (r.x - 0.5) + v * (r.y - 0.5)).normalize_or_zero() * tilt } else { Vec3::ZERO };
        OreBody {
            kind,
            host,
            centre,
            u,
            v,
            w: (d + tilt_axis).normalize_or_zero(),
            radii,
            richness,
            wobble,
            seed: hash3(cell, salt ^ id),
            wall,
        }
    };
    // Keep the body clear of the layer boundaries.
    let fits = |centre: Vec3, half_height: f32| -> bool {
        let Some(d) = centre.try_normalize() else { return false };
        let adj = centre.length() / radius - (terrain.offset)(d);
        layers.get(host).is_some_and(|l| (l.top - adj) * radius > half_height + 4.0 && (adj - l.bottom) * radius > half_height + 4.0)
    };
    match kind {
        OreKind::Ilmenite => {
            let a = pick(30.0, 70.0, r.x);
            let c = pick(5.0, 9.0, r.z);
            if fits(centre, c) {
                bodies.push(make(centre, Vec3::new(a, a * 0.6, c), 0.25, 0.3, 0.9, 1));
            }
        }
        OreKind::Chromite => {
            let a = pick(40.0, 90.0, r.x);
            let c = pick(2.5, 4.5, r.z);
            if fits(centre, c) {
                bodies.push(make(centre, Vec3::new(a, a * 0.6, c), 0.15, 0.25, 0.95, 2));
            }
        }
        OreKind::Kreep => {
            let a = pick(60.0, 110.0, r.x);
            let c = pick(18.0, 32.0, r.z);
            if fits(centre, c) {
                bodies.push(make(centre, Vec3::new(a, a * 0.7, c), 0.1, 0.45, 0.8, 3));
            }
        }
        OreKind::Olivine | OreKind::MeteoriticIron => {
            // Nest or debris cluster: several small, roundish pieces around the centre.
            let (count, lo, hi, spread, richness) = if kind == OreKind::Olivine {
                (3 + (r.x * 4.0) as u32, 7.0, 14.0, 22.0, 0.95)
            } else {
                (8 + (r.x * 7.0) as u32, 2.5, 5.0, 20.0, 1.0)
            };
            for n in 0..count {
                let o = rand3(cell, salt ^ (0x2000 + n));
                let offset = (o - Vec3::splat(0.5)) * 2.0 * spread * scale;
                let c = centre + offset;
                let size = pick(lo, hi, unit_f32(hash3(cell, salt ^ (0x3000 + n))));
                if fits(c, size) {
                    bodies.push(make(c, Vec3::splat(size), 0.0, 0.35, richness, 0x4000 + n));
                }
            }
        }
    }
}

#[inline]
fn inside(b: &OreBody, p: Vec3) -> bool {
    let d = p - b.centre;
    let reach = b.radii.max_element() * (1.0 + b.wobble) + 2.0;
    if d.length_squared() > reach * reach {
        return false;
    }
    let (x, y, z) = (d.dot(b.u), d.dot(b.v), d.dot(b.w));
    let norm = ((x / b.radii.x).powi(2) + (y / b.radii.y).powi(2) + (z / b.radii.z).powi(2)).sqrt();
    if norm > 1.0 + b.wobble {
        return false;
    }
    let scale = b.radii.min_element().max(3.0);
    let edge = fbm(p * (1.0 / (scale * 2.0)), 2, b.seed) * b.wobble;
    if norm >= 1.0 + edge {
        return false;
    }
    // Lumps of barren rock inside a lean body; rich bodies are nearly solid.
    b.richness >= 0.999 || fbm(p * 0.22, 2, b.seed ^ 0x5eed) < b.richness * 2.0 - 1.0
}
