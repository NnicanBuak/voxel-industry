use glam::{IVec3, Vec3};
use vi_core::noise::rand3;
use vi_core::{MaterialId, MaterialState, AIR};
use vi_world::World;

/// Converts a solid voxel into its loose fracture product in place.
/// Returns `false` for anything that is not solid rock.
pub fn fracture(world: &mut World, p: IVec3) -> bool {
    let m = world.get(p);
    let material = world.materials().get(m);
    if material.state != MaterialState::Solid {
        return false;
    }
    let product = material.fracture_product;
    world.set(p, product)
}

/// Result of one mining step.
#[derive(Clone, Copy, Debug, Default)]
pub struct MineOutcome {
    pub broken: u32,
    /// A solid voxel in range was too hard for this tool.
    pub too_hard: bool,
}

/// Breaks rock with a fixed power budget. Breaking a voxel costs its `hardness` in work units,
/// so deeper layers take proportionally longer, and anything above `max_hardness` is out of reach.
#[derive(Clone, Debug)]
pub struct Miner {
    /// Work units per second.
    pub power: f32,
    pub max_hardness: f32,
    work: f32,
}

impl Miner {
    pub fn new(power: f32, max_hardness: f32) -> Self {
        Self { power, max_hardness, work: 0.0 }
    }

    /// Spends `dt` seconds of work on solid voxels within `radius` of `target`, nearest first.
    pub fn mine(&mut self, world: &mut World, target: IVec3, radius: i32, dt: f32) -> MineOutcome {
        let mut outcome = MineOutcome::default();
        let mut candidates: Vec<(i32, IVec3, f32)> = Vec::new();
        for z in -radius..=radius {
            for y in -radius..=radius {
                for x in -radius..=radius {
                    let o = IVec3::new(x, y, z);
                    let d2 = o.length_squared();
                    if d2 > radius * radius {
                        continue;
                    }
                    let p = target + o;
                    let material = world.materials().get(world.get(p));
                    if material.state != MaterialState::Solid {
                        continue;
                    }
                    if material.hardness > self.max_hardness {
                        outcome.too_hard = true;
                        continue;
                    }
                    candidates.push((d2, p, material.hardness.max(0.05)));
                }
            }
        }
        if candidates.is_empty() {
            self.work = 0.0;
            return outcome;
        }
        candidates.sort_by_key(|c| c.0);
        self.work += self.power * dt;
        for (_, p, hardness) in candidates {
            if self.work < hardness {
                break;
            }
            if fracture(world, p) {
                self.work -= hardness;
                outcome.broken += 1;
            }
        }
        // Don't bank more than one second of work while waiting on a hard voxel.
        self.work = self.work.min(self.power.max(self.max_hardness));
        outcome
    }
}

/// Shatters rock in a sphere. The inner core is thrown out as ejecta that rains down around the
/// crater; the outer shell stays in place as loose rubble and slumps into the hole.
/// Rock harder than `max_hardness` and machines are untouched. Returns voxels affected.
pub fn explode(world: &mut World, center: IVec3, radius: f32, max_hardness: f32) -> u32 {
    let r = radius.ceil() as i32;
    let inner = radius * 0.65;
    let mut ejecta: Vec<MaterialId> = Vec::new();
    let mut broken = 0;
    for z in -r..=r {
        for y in -r..=r {
            for x in -r..=r {
                let o = IVec3::new(x, y, z);
                let dist = o.as_vec3().length();
                if dist > radius {
                    continue;
                }
                let p = center + o;
                let m = world.get(p);
                let material = world.materials().get(m);
                let product = match material.state {
                    MaterialState::Solid if material.hardness <= max_hardness => material.fracture_product,
                    MaterialState::Granular => m,
                    _ => continue,
                };
                if dist <= inner {
                    if product != AIR {
                        ejecta.push(product);
                    }
                    world.set(p, AIR);
                    broken += 1;
                } else if material.state == MaterialState::Solid {
                    world.set(p, product);
                    broken += 1;
                }
            }
        }
    }

    let up = world.up_at(center.as_vec3() + Vec3::splat(0.5));
    let side = up.any_orthonormal_vector();
    let side2 = up.cross(side);
    let up_step = crate::placement::dominant_axis(up);
    for (i, m) in ejecta.into_iter().enumerate() {
        let rnd = rand3(center, 0xe1ec_7a00 ^ i as u32);
        let angle = rnd.x * std::f32::consts::TAU;
        let dist = radius * (0.8 + 1.6 * rnd.y);
        let height = radius * (0.5 + 1.5 * rnd.z);
        let offset = (side * angle.cos() + side2 * angle.sin()) * dist + up * height;
        let mut p = (center.as_vec3() + Vec3::splat(0.5) + offset).floor().as_ivec3();
        for _ in 0..16 {
            if world.get(p) == AIR {
                world.set(p, m);
                break;
            }
            p += up_step;
        }
    }
    broken
}
