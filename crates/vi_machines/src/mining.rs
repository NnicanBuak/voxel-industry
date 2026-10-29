use std::collections::HashMap;

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::noise::rand3;
use vi_core::{MaterialId, MaterialState, AIR};
use vi_world::World;

/// Most debris grains one blast throws; the rest of the thrown rock is cracked into rubble in
/// place, so a blast never costs more than a fixed amount of flight simulation.
const MAX_THROWN: usize = 24_000;
/// Rays are traced in this many parallel blocks.
const RAY_BLOCKS: u32 = 64;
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

/// Fractures one rock voxel and transfers the kick to its real loose material.
/// Velocity is in m/s; mass moves from the grid to debris exactly once.
pub fn fracture_with_impulse(world: &mut World, p: IVec3, velocity_m_s: Vec3) -> bool {
    let material = world.materials().get(world.get(p));
    if material.state != MaterialState::Solid {
        return false;
    }
    let product = material.fracture_product;
    if !world.materials().is_granular(product) {
        return fracture(world, p);
    }
    if !world.set(p, AIR) {
        return false;
    }
    // Deterministic spread keeps chips from following identical trajectories. Preserve
    // speed, so the kick's energy per unit mass does not depend on voxel size or spread.
    let speed = velocity_m_s.length();
    let direction = (velocity_m_s.normalize_or_zero() + (rand3(p, 0xc41f_1200) - Vec3::splat(0.5)) * 0.5)
        .normalize_or_zero();
    world.launch_grain(p, product, direction * speed);
    true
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

    /// Strike along the hit normal, widening only with the head and penetrating deeper with work.
    pub fn strike(&mut self, world: &mut World, target: IVec3, normal: IVec3, radius: i32, dt: f32, velocity_m_s: Vec3) -> MineOutcome {
        let mut outcome = MineOutcome::default();
        let axis = if normal.x != 0 { 0 } else if normal.y != 0 { 1 } else { 2 };
        let direction = if normal[axis] == 0 { 1 } else { -normal[axis].signum() };
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut disk = Vec::new();
        for x in -radius..=radius { for y in -radius..=radius {
            if x * x + y * y <= radius * radius { disk.push((x * x + y * y, x, y)); }
        } }
        disk.sort_by_key(|p| p.0);
        let mut blocked = vec![false; disk.len()];
        self.work += self.power * dt;
        let depth = ((self.work / disk.len().max(1) as f32).ceil() as i32 + 1).clamp(1, 1000);
        let mut found = false;
        for layer in 0..depth {
            for (index, &(_, x, y)) in disk.iter().enumerate() {
                if blocked[index] { continue; }
                let mut offset = IVec3::ZERO;
                offset[axis] = direction * layer;
                offset[a] = x;
                offset[b] = y;
                let p = target + offset;
                let material = world.materials().get(world.get(p));
                if material.state != MaterialState::Solid { continue; }
                if material.hardness > self.max_hardness { outcome.too_hard = true; blocked[index] = true; continue; }
                found = true;
                let hardness = material.hardness.max(0.05);
                if self.work < hardness { blocked[index] = true; continue; }
                if fracture_with_impulse(world, p, velocity_m_s) {
                    self.work -= hardness;
                    outcome.broken += 1;
                }
            }
        }
        if !found { self.work = 0.0; }
        self.work = self.work.min(self.power.max(self.max_hardness));
        outcome
    }

    /// Spends `dt` seconds of work on solid voxels within `radius` of `target`, nearest first.
    /// Every broken voxel becomes physical debris with the supplied chip velocity in m/s.
    pub fn mine(&mut self, world: &mut World, target: IVec3, radius: i32, dt: f32, velocity_m_s: Vec3) -> MineOutcome {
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
            if fracture_with_impulse(world, p, velocity_m_s) {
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
/// machines stop a ray.
///
/// Debris flies under the moon's gravity field ([`World::launch_grain`]) and rains down around the
/// crater. Launch speeds follow a calibrated energy budget and the actual thrown mass.
/// Weaker gravity then carries the same grains farther. Returns voxels affected.
pub fn explode(world: &mut World, center: IVec3, radius: f32, max_hardness: f32) -> u32 {
    let energy_j = blast_energy_j(radius * world.body().voxel_m());
    explode_impl(world, center, radius, max_hardness, energy_j)
}

/// Calibrated game energy: a one-metre dynamite charge delivers 100 kJ.
/// Equal material resistance makes affected volume proportional to energy, radius to its cube root.
pub fn blast_energy_j(radius_m: f32) -> f32 { 100_000.0 * radius_m.powi(3) }

/// Same fracture rays and debris as dynamite, supplied with an explicit energy budget in joules.
pub fn explode_energy(world: &mut World, center: IVec3, energy_j: f32, max_hardness: f32) -> u32 {
    if !energy_j.is_finite() || energy_j <= 0.0 { return 0; }
    let radius = (energy_j / blast_energy_j(1.0)).cbrt() / world.body().voxel_m();
    explode_impl(world, center, radius, max_hardness, energy_j)
}

fn explode_impl(world: &mut World, center: IVec3, radius: f32, max_hardness: f32, energy_j: f32) -> u32 {
    if !radius.is_finite() || radius <= 0.0 { return 0; }
    // Pass 1 reads the untouched world: per cell, the best remaining power and its ray direction.
    let reach = radius * 1.3;
    let ray_count = (4.0 * std::f32::consts::PI * reach * reach * 1.5).ceil() as u32;
    let origin = center.as_vec3() + Vec3::splat(0.5);
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let per_block = ray_count.div_ceil(RAY_BLOCKS);
    let readonly: &World = world;
    let blocks: Vec<HashMap<IVec3, (f32, Vec3)>> = (0..RAY_BLOCKS)
        .into_par_iter()
        .map(|block| {
            let mut reached: HashMap<IVec3, (f32, Vec3)> = HashMap::new();
            for i in block * per_block..((block + 1) * per_block).min(ray_count) {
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
                    let m = readonly.get(cell);
                    let cost = if m == AIR {
                        0.25
                    } else {
                        let material = readonly.materials().get(m);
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
            reached
        })
        .collect();
    // Merged in block order, which is ray order, so ties go to the lowest ray as they would in a
    // single sequential pass.
    let mut reached: HashMap<IVec3, (f32, Vec3)> = HashMap::new();
    for block in blocks {
        for (cell, (frac, dir)) in block {
            let entry = reached.entry(cell).or_insert((0.0, dir));
            if frac > entry.0 {
                *entry = (frac, dir);
            }
        }
    }

    // Pass 2: apply in a fixed order so the result does not depend on hash iteration order.
    let mut cells: Vec<(IVec3, f32, Vec3)> = reached.into_iter().map(|(c, (f, d))| (c, f, d)).collect();
    cells.sort_by_key(|(c, _, _)| (c.x, c.y, c.z));
    let product_of = |world: &World, cell: IVec3| {
        let m = world.get(cell);
        let material = world.materials().get(m);
        let product = match material.state {
            MaterialState::Solid => material.fracture_product,
            _ => m,
        };
        (material.state, product)
    };
    let throwable = cells.iter().filter(|(cell, frac, _)| *frac >= THROW_FRACTION && product_of(world, *cell).1 != AIR).count();
    let stride = throwable.div_ceil(MAX_THROWN).max(1);
    let mut debris: Vec<(IVec3, MaterialId, Vec3)> = Vec::new();
    let mut broken = 0;
    let mut candidate = 0;
    for (cell, frac, dir) in cells {
        let (state, product) = product_of(world, cell);
        if frac >= THROW_FRACTION {
            if product != AIR {
                candidate += 1;
                if (candidate - 1) % stride != 0 {
                    // Over the grain budget: cracked in place like the rim of the blast.
                    world.set(cell, product);
                    broken += 1;
                    continue;
                }
                debris.push((cell, product, dir));
            }
            world.set(cell, AIR);
            broken += 1;
        } else if state == MaterialState::Solid {
            world.set(cell, product);
            broken += 1;
        }
    }

    let up = world.up_at(origin);
    // Allocate 8% of the charge to kinetic energy, distributed over the actual thrown mass.
    // Random speeds are normalized together so the grain cap cannot multiply the energy.
    let mut weighted_mass = 0.0;
    for (i, (_, material, _)) in debris.iter().enumerate() {
        let weight = 0.5 + 0.9 * rand3(center, 0xe1ec_7a00 ^ i as u32).x;
        let mass = world.materials().get(*material).density * 1000.0 * world.body().voxel_m().powi(3);
        weighted_mass += mass * weight * weight;
    }
    let speed = if weighted_mass > 0.0 { (2.0 * energy_j * 0.08 / weighted_mass).sqrt() } else { 0.0 };
    for (i, (cell, m, dir)) in debris.into_iter().enumerate() {
        let rnd = rand3(center, 0xe1ec_7a00 ^ i as u32);
        let velocity = (dir + up * 0.5).normalize() * speed * (0.5 + 0.9 * rnd.x);
        world.launch_grain(cell, m, velocity);
    }
    broken
}

#[cfg(test)]
mod tests {
    use vi_world::test_util::small_world;

    use super::*;

    #[test]
    fn mining_kick_preserves_material_speed_and_direction() {
        let mut world = small_world(96);
        let target = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        let rubble = world.materials().get(rock).fracture_product;
        world.set(target, rock);
        let mut miner = Miner::new(100.0, 7.0);
        let out = miner.mine(&mut world, target, 0, 1.0, Vec3::X * 3.5);
        assert_eq!(out.broken, 1);
        assert_eq!(world.get(target), AIR);
        assert_eq!(world.grain_count(), 1);
        let (mass, energy, momentum) = world.debris_kinetics();
        let expected_mass = world.materials().get(rubble).density as f64 * 1000.0 * (world.body().voxel_m() as f64).powi(3);
        assert!((mass - expected_mass).abs() < 1e-6);
        assert!((energy - 0.5 * mass * 3.5f64.powi(2)).abs() < 1e-5);
        assert!((momentum - mass * 3.5).abs() < 1e-5);
        world.step_debris(1.0 / 30.0);
        let caught = world.catch_grains_with_positions(target.as_vec3(), 20.0);
        assert_eq!(caught.len(), 1);
        assert_eq!(caught[0].1, rubble);
        assert!(caught[0].0.x > target.x as f32 + 1.5, "the real chip must move away from the impact");
        assert_eq!(world.debris_stats().lost, 0);
    }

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
        let thrown = world.grain_count() as u32;
        assert!(thrown > 0);
        assert_eq!(solid_count(&world, center, 40) + thrown, before, "matter lost when thrown");
    }

    #[test]
    fn tenfold_energy_increases_crater_and_obeys_the_ejecta_energy_budget() {
        let mut previous = (0, 0.0);
        for multiplier in [1.0, 10.0] {
            let mut world = small_world(640);
            let surface = world.generator().surface_radius(Vec3::Y);
            let center = (world.center() + Vec3::Y * (surface - 3.0)).as_ivec3();
            let before = solid_count(&world, center, 65);
            let energy = blast_energy_j(1.0) * multiplier;
            let broken = explode_energy(&mut world, center, energy, 6.0);
            let (_, kinetic, _) = world.debris_kinetics();
            assert!(broken > previous.0 && kinetic > previous.1);
            assert!((kinetic / (energy as f64 * 0.08) - 1.0).abs() < 1e-4, "kinetic {kinetic}, charge {energy}");
            assert!(world.grain_count() <= MAX_THROWN);
            assert_eq!(solid_count(&world, center, 65) + world.grain_count() as u32, before);
            previous = (broken, kinetic);
        }
    }

    #[test]
    fn a_huge_blast_throws_a_bounded_number_of_grains_and_keeps_the_rest() {
        let mut world = small_world(640);
        let surface = world.generator().surface_radius(Vec3::Y);
        let center = (world.center() + Vec3::Y * (surface - 4.0)).as_ivec3();
        let before = solid_count(&world, center, 70);

        explode(&mut world, center, 40.0, 6.0);
        let thrown = world.grain_count();
        assert!(thrown > 1000 && thrown <= MAX_THROWN, "{thrown} grains");
        assert_eq!(solid_count(&world, center, 70) + thrown as u32, before, "matter lost when thrown");
    }
}
