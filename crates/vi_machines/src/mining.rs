use std::collections::HashMap;

use glam::{IVec3, Vec3};
use vi_core::noise::rand3;
use vi_core::{MaterialId, MaterialState, AIR};
use vi_world::World;

/// Debris gravity, voxels per tick squared (along local down).
const DEBRIS_GRAVITY: f32 = 0.08;
/// Longest debris flight, ticks.
const MAX_FLIGHT_TICKS: f32 = 90.0;
/// Rays keep this fraction of their power when they reach a cell that is thrown out, not just cracked.
const THROW_FRACTION: f32 = 0.4;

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

/// Blast in the style of Minecraft: rays fan out from `center` in every direction, each with a
/// randomized power of about `radius` that is spent on the cells it crosses (harder rock costs
/// more). Cells a ray reaches with power to spare are thrown out as debris along that ray, cells at
/// the end of its range are only cracked into rubble in place. Rock harder than `max_hardness` and
/// machines stop a ray. Debris flies a ballistic arc ([`vi_world::Flight`]) and lands where it
/// hits the ground. Returns voxels affected.
pub fn explode(world: &mut World, center: IVec3, radius: f32, max_hardness: f32) -> u32 {
    // Pass 1 reads the untouched world: per cell, the best remaining power and its ray direction.
    let reach = radius * 1.3;
    let ray_count = (4.0 * std::f32::consts::PI * reach * reach * 1.5).ceil() as u32;
    let origin = center.as_vec3() + Vec3::splat(0.5);
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let mut reached: HashMap<IVec3, (f32, Vec3)> = HashMap::new();
    for i in 0..ray_count {
        let rnd = rand3(center, 0xb1a5_7000 ^ i);
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / ray_count as f32;
        let ring = (1.0 - y * y).sqrt();
        let angle = golden * i as f32;
        let dir = Vec3::new(ring * angle.cos(), y, ring * angle.sin());
        let initial = radius * (0.7 + 0.6 * rnd.x);
        let mut power = initial;
        let mut last = IVec3::MIN;
        let mut t = 0.0;
        while power > 0.0 && t < reach {
            let cell = (origin + dir * t).floor().as_ivec3();
            t += 0.5;
            if cell == last {
                continue;
            }
            last = cell;
            let m = world.get(cell);
            let cost = if m == AIR {
                0.25
            } else {
                let material = world.materials().get(m);
                match material.state {
                    MaterialState::Solid if material.hardness <= max_hardness => 1.0 + material.hardness * 0.4,
                    MaterialState::Granular => 1.0,
                    _ => break,
                }
            };
            power -= cost;
            if m != AIR && power > 0.0 {
                let frac = power / initial;
                let entry = reached.entry(cell).or_insert((0.0, dir));
                if frac > entry.0 {
                    *entry = (frac, dir);
                }
            }
        }
    }

    // Pass 2: apply in a fixed order so the result does not depend on hash iteration order.
    let mut cells: Vec<(IVec3, f32, Vec3)> = reached.into_iter().map(|(c, (f, d))| (c, f, d)).collect();
    cells.sort_by_key(|(c, _, _)| (c.x, c.y, c.z));
    let mut debris: Vec<(IVec3, MaterialId, Vec3)> = Vec::new();
    let mut broken = 0;
    for (cell, frac, dir) in cells {
        let m = world.get(cell);
        let material = world.materials().get(m);
        let product = match material.state {
            MaterialState::Solid => material.fracture_product,
            _ => m,
        };
        if frac >= THROW_FRACTION {
            if product != AIR {
                debris.push((cell, product, dir));
            }
            world.set(cell, AIR);
            broken += 1;
        } else if material.state == MaterialState::Solid {
            world.set(cell, product);
            broken += 1;
        }
    }

    let up = world.up_at(origin);
    let gravity = -up * DEBRIS_GRAVITY;
    let throw_speed = (DEBRIS_GRAVITY * radius * 2.5).sqrt();
    for (i, (cell, m, dir)) in debris.into_iter().enumerate() {
        let rnd = rand3(center, 0xe1ec_7a00 ^ i as u32);
        // Outward along the ray with an upward kick, like a real eruption.
        let velocity = (dir + up * 0.5).normalize() * throw_speed * (0.5 + 0.9 * rnd.x);
        let (landing, time) = trace_debris(world, cell, velocity, gravity);
        let ticks = time.ceil().max(1.0);
        world.launch(cell, landing, m, ticks as u16, up * (DEBRIS_GRAVITY * ticks * ticks / 8.0));
    }
    broken
}

/// Follows a ballistic path from `start` and returns the last free cell before it hits something
/// (or leaves the world) and the flight time in ticks.
fn trace_debris(world: &World, start: IVec3, velocity: Vec3, gravity: Vec3) -> (IVec3, f32) {
    const DT: f32 = 0.25;
    let origin = start.as_vec3() + Vec3::splat(0.5);
    let mut last = start;
    let mut t = DT;
    while t <= MAX_FLIGHT_TICKS {
        let cell = (origin + velocity * t + gravity * (0.5 * t * t)).floor().as_ivec3();
        if cell != last {
            if !world.in_bounds(cell) || world.get(cell) != AIR {
                return (last, t);
            }
            last = cell;
        }
        t += DT;
    }
    (last, MAX_FLIGHT_TICKS)
}

#[cfg(test)]
mod tests {
    use vi_world::test_util::small_world;

    use super::*;

    fn solid_count(world: &World, center: IVec3, extent: i32) -> u32 {
        let mut n = 0;
        for z in -extent..=extent {
            for y in -extent..=extent {
                for x in -extent..=extent {
                    n += (world.get(center + IVec3::new(x, y, z)) != AIR) as u32;
                }
            }
        }
        n
    }

    #[test]
    fn blast_digs_a_crater_and_debris_conserves_matter() {
        let mut world = small_world(96);
        let surface = world.generator().surface_radius(Vec3::Y);
        let center = (world.center() + Vec3::Y * (surface - 2.0)).as_ivec3();
        let before = solid_count(&world, center, 40);

        let broken = explode(&mut world, center, 6.0, 6.0);
        assert!(broken > 100, "blast too weak: {broken}");
        let in_transit = world.flights().iter().filter(|f| f.in_transit).count() as u32;
        assert!(in_transit > 0);
        assert_eq!(solid_count(&world, center, 40) + in_transit, before, "matter lost when thrown");

        // Flight times stay within the tracer's limits.
        for f in world.flights().iter().filter(|f| f.in_transit) {
            assert!(f.duration >= 1 && f.duration <= 90, "bad duration {}", f.duration);
        }
    }
}
