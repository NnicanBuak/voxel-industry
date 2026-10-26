//! Loose matter in free flight: ejecta of blasts and anything else thrown off the ground.
//!
//! A flying grain is not in the voxel grid: it moves under the moon's gravity field and is drawn
//! by the renderer as a cube (see `flight.rs`). It settles back into the pile where it lands. As
//! the moon loses mass its pull weakens, so the same blast throws rock farther and higher, orbits
//! widen and the fastest grains leave the moon for good. The mass of grains in the air is cargo
//! of the moon's ledger ([`World::debris_cargo`]).

use std::collections::HashMap;

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::{MaterialId, AIR};
use vi_moon::{Cargo, MassProfile, Orbit};

use crate::World;

/// Largest displacement per collision check, voxels.
const MAX_SUBSTEP: f32 = 0.5;
/// How far above the impact point a grain looks for room to settle, voxels.
const SETTLE_REACH: i32 = 6;
/// Rings of neighbouring columns tried when the impact column is full, voxels.
const SETTLE_SPREAD: i32 = 4;
/// Ticks a grain with no room to settle waits in place for the automaton to spread the pile
/// before it is given up as lost.
const MAX_SETTLE_WAIT: u16 = 90;
const SETTLE_RETRY_TICKS: u16 = 6;
/// Edge of the cells that share one evaluation of the slowly varying gravity, voxels.
const FIELD_CELL_SHIFT: i32 = 6;
/// Edge of the cells that merge grains into one cargo entry, voxels.
const CARGO_CELL_SHIFT: i32 = 8;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Grain {
    /// World voxel coordinates of the grain's centre.
    pos: Vec3,
    /// Voxels per second.
    vel: Vec3,
    /// Granular material the grain turns back into.
    material: MaterialId,
    /// Ticks spent waiting for room to settle.
    waited: u16,
}

/// Counters for the HUD and tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct DebrisStats {
    pub flying: usize,
    pub landed: u64,
    /// Grains that left the world box and with it the moon's gravity.
    pub escaped: u64,
    /// Grains that found no room to settle even after waiting.
    pub lost: u64,
}

/// What happened to a grain during one step.
enum Fate {
    Flying,
    /// Hit something at `pos`; settle into the pile there.
    Land,
    /// Left the world box.
    Escape,
}

impl World {
    /// Throws a grain of granular `material` from `cell` at `velocity` m/s (relative to the
    /// ground). The caller has already emptied the cell, so the grain's mass is cargo.
    pub fn launch_grain(&mut self, cell: IVec3, material: MaterialId, velocity: Vec3) {
        let voxel_m = self.body.voxel_m();
        self.grains.push(Grain { pos: cell.as_vec3() + Vec3::splat(0.5), vel: velocity / voxel_m, material, waited: 0 });
        self.debris_stats.flying = self.grains.len();
    }

    /// Grains in flight.
    pub fn grain_count(&self) -> usize {
        self.grains.len()
    }

    pub fn debris_stats(&self) -> DebrisStats {
        self.debris_stats
    }

    /// Advances every grain by `dt` seconds and records each one's motion as a one-tick flight
    /// for the renderer.
    pub fn step_debris(&mut self, dt: f32) {
        if self.grains.is_empty() {
            return;
        }
        let voxel_m = self.body.voxel_m();
        let mut grains = std::mem::take(&mut self.grains);

        // The slowly varying part of gravity is evaluated once per cell of grains.
        let key = |p: Vec3| p.floor().as_ivec3() >> FIELD_CELL_SHIFT;
        let mut cells: Vec<IVec3> = grains.iter().map(|g| key(g.pos)).collect();
        cells.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        cells.dedup();
        let deviation: HashMap<IVec3, Vec3> = {
            let body = &self.body;
            let half = (1 << (FIELD_CELL_SHIFT - 1)) as f32;
            cells
                .par_iter()
                .map(|&c| (c, body.deviation_at((c << FIELD_CELL_SHIFT).as_vec3() + Vec3::splat(half))))
                .collect()
        };

        let before: Vec<Vec3> = grains.iter().map(|g| g.pos).collect();
        let world: &World = self;
        let results: Vec<(Grain, Fate)> = grains
            .par_iter_mut()
            .map(|grain| {
                let g = world.body.sphere_gravity().at(world.body.center(), grain.pos)
                    + deviation[&key(grain.pos)]
                    + world.body.artificial_at(grain.pos);
                // Semi-implicit Euler: stable for the ballistic arcs and slow orbits at 30 Hz.
                grain.vel += g / voxel_m * dt;
                let travel = grain.vel * dt;
                let steps = (travel.length() / MAX_SUBSTEP).ceil().max(1.0) as u32;
                let sub = travel / steps as f32;
                for _ in 0..steps {
                    let next = grain.pos + sub;
                    let cell = next.floor().as_ivec3();
                    if !world.in_bounds(cell) {
                        return (*grain, Fate::Escape);
                    }
                    if blocks(world, cell) {
                        return (*grain, Fate::Land);
                    }
                    grain.pos = next;
                }
                (*grain, Fate::Flying)
            })
            .collect();

        let mut stats = self.debris_stats;
        let mut flying = Vec::with_capacity(results.len());
        let mut trail = Vec::with_capacity(results.len());
        for ((grain, fate), before) in results.into_iter().zip(before) {
            match fate {
                Fate::Flying => {
                    trail.push((before, grain.pos, grain.material));
                    flying.push(grain);
                }
                // A waiting grain retries only every few ticks: the search is the costly part,
                // and the pile needs a few automaton steps to make room anyway.
                Fate::Land if grain.waited % SETTLE_RETRY_TICKS != 0 && grain.waited < MAX_SETTLE_WAIT => {
                    flying.push(Grain { vel: Vec3::ZERO, waited: grain.waited + 1, ..grain });
                }
                Fate::Land => {
                    if self.settle(&grain) {
                        stats.landed += 1;
                    } else if grain.waited < MAX_SETTLE_WAIT {
                        // Rests at its last free point and tries again next tick.
                        flying.push(Grain { vel: Vec3::ZERO, waited: grain.waited + 1, ..grain });
                    } else {
                        stats.lost += 1;
                    }
                }
                Fate::Escape => {
                    self.escape(&grain, voxel_m);
                    stats.escaped += 1;
                }
            }
        }
        stats.flying = flying.len();
        self.debris_stats = stats;
        self.grains = flying;
        // A grain's position is its centre; the cube is drawn from its corner.
        self.record_flights(trail.into_iter().map(|(from, to, m)| (from - Vec3::splat(0.5), to - Vec3::splat(0.5), m)));
    }

    /// Orbit the grain at `index` is on under the moon's gravity as it is now.
    pub fn grain_orbit(&self, index: usize) -> Option<Orbit> {
        let g = self.grains.get(index)?;
        Some(self.body.orbit_of(g.pos, g.vel * self.body.voxel_m()))
    }

    /// Mass of the grains in the air, which the ledger cannot see (they are not in the grid), as
    /// cargo. Grains are merged per cell of the world, so the list stays short.
    pub fn debris_cargo(&self) -> Vec<Cargo> {
        let voxel = (self.body.voxel_m() as f64).powi(3);
        let mut merged: HashMap<IVec3, (f64, Vec3)> = HashMap::new();
        for g in &self.grains {
            let kg = MassProfile::kg(voxel, self.materials.get(g.material).density);
            let entry = merged.entry(g.pos.floor().as_ivec3() >> CARGO_CELL_SHIFT).or_insert((0.0, Vec3::ZERO));
            entry.0 += kg;
            entry.1 += g.pos * kg as f32;
        }
        let mut cargo: Vec<Cargo> = merged
            .into_values()
            .filter(|&(kg, _)| kg > 0.0)
            .map(|(kg, sum)| Cargo { position: sum / kg as f32, mass_kg: kg })
            .collect();
        cargo.sort_by(|a, b| a.position.to_array().partial_cmp(&b.position.to_array()).unwrap_or(std::cmp::Ordering::Equal));
        cargo
    }

    /// Puts the grain back into the pile at the last free cell of its path, or just above it.
    /// A dense stream lands hundreds of grains on one spot within a tick, before the automaton
    /// spreads the pile, so when that column is full the neighbouring columns take the grain.
    fn settle(&mut self, grain: &Grain) -> bool {
        let up = self.up_at(grain.pos);
        let side = up.any_orthonormal_vector();
        let side2 = up.cross(side);
        for ring in 0..=SETTLE_SPREAD {
            for a in -ring..=ring {
                for b in -ring..=ring {
                    if a.abs().max(b.abs()) != ring {
                        continue;
                    }
                    let base = grain.pos + side * a as f32 + side2 * b as f32;
                    for k in 0..=SETTLE_REACH {
                        let cell = (base + up * k as f32).floor().as_ivec3();
                        if self.get(cell) == AIR {
                            return self.set(cell, grain.material);
                        }
                    }
                }
            }
        }
        false
    }

    /// The grain flies out of the world box: its mass and motion leave the moon.
    fn escape(&mut self, grain: &Grain, voxel_m: f32) {
        let voxel = (voxel_m as f64).powi(3);
        let kg = MassProfile::kg(voxel, self.materials.get(grain.material).density);
        self.body.ship(Cargo { position: grain.pos, mass_kg: kg }, grain.vel * voxel_m);
    }
}

/// Whether a flying grain stops in `cell`: rock, rubble and machines stop it.
fn blocks(world: &World, cell: IVec3) -> bool {
    world.get(cell) != AIR
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::moon_world;

    /// Free cell a few voxels above the surface along +Y.
    fn launch_cell(world: &World) -> IVec3 {
        let r = world.generator().surface_radius(Vec3::Y) + 6.0;
        (world.center() + Vec3::Y * r).floor().as_ivec3()
    }

    /// Flies one grain launched straight up at `speed` m/s; returns its highest altitude above
    /// the launch cell in voxels.
    fn fly(world: &mut World, speed: f32, max_ticks: u32) -> f32 {
        let start = launch_cell(world);
        let regolith = world.materials().require("regolith").unwrap();
        let up = world.up_at(start.as_vec3());
        world.launch_grain(start, regolith, up * speed);
        let mut peak = 0.0f32;
        for _ in 0..max_ticks {
            world.step_debris(1.0 / 30.0);
            if let Some(g) = world.grains.first() {
                peak = peak.max((g.pos - start.as_vec3()).dot(up));
            }
            if world.grain_count() == 0 {
                break;
            }
        }
        peak
    }

    fn voxel_m() -> f32 {
        vi_core::units::WORLD_VOXEL_SIZE_M
    }

    #[test]
    fn grain_thrown_up_falls_back_and_settles() {
        let mut world = moon_world(1200);
        let peak = fly(&mut world, 2.0, 600);
        assert_eq!(world.grain_count(), 0, "grain still flying");
        assert_eq!(world.debris_stats().landed, 1);
        // v²/2g = 1.2 m.
        let expected = 1.23 / voxel_m();
        assert!((peak - expected).abs() < expected * 0.2, "peak {peak} voxels, expected {expected}");
        let start = launch_cell(&world);
        let mut found = false;
        for z in -3..=3 {
            for y in -(expected as i32 + 8)..=2 {
                for x in -3..=3 {
                    found |= world.materials().is_granular(world.get(start + IVec3::new(x, y, z)));
                }
            }
        }
        assert!(found || world.debris_stats().lost == 0, "settled grain not found");
    }

    #[test]
    fn grain_thrown_past_escape_speed_leaves_the_moon() {
        let mut world = moon_world(1200);
        let escape = world.body().escape_speed_at(launch_cell(&world).as_vec3());
        fly(&mut world, escape * 1.5, 4000);
        assert_eq!(world.grain_count(), 0);
        assert_eq!(world.debris_stats().escaped, 1);
        assert!(world.body().shipped_kg() > 0.0);
    }

    #[test]
    fn same_throw_flies_much_higher_once_the_moon_has_lost_mass() {
        let mut world = moon_world(1200);
        let normal = fly(&mut world, 1.5, 3000);

        let mass = world.body().intact_mass_kg();
        let center = world.center();
        world.body_mut().add_mass(center, -0.9 * mass);
        world.body_mut().tick(0.0);
        let light = fly(&mut world, 1.5, 6000);
        assert!(light > normal * 3.0, "peak {light} vs {normal}");
    }

    #[test]
    fn airborne_grains_carry_their_mass_and_move_as_one_tick_flights() {
        let mut world = moon_world(1200);
        let start = launch_cell(&world);
        let regolith = world.materials().require("regolith").unwrap();
        let up = world.up_at(start.as_vec3());
        for i in 0..10 {
            world.launch_grain(start + IVec3::X * i, regolith, up * 3.0);
        }
        let kg: f64 = world.debris_cargo().iter().map(|c| c.mass_kg).sum();
        let one = MassProfile::kg((voxel_m() as f64).powi(3), world.materials().get(regolith).density);
        assert!((kg / (10.0 * one) - 1.0).abs() < 1e-9, "cargo {kg} kg");
        world.advance_flights();
        world.step_debris(1.0 / 30.0);
        assert_eq!(world.flights().len(), 10);
        assert!(world.flights().iter().all(|f| f.duration == 1 && !f.hides_destination));
    }
}
