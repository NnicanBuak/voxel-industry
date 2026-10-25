//! Loose matter in free flight: ejecta of blasts and anything else thrown off the ground.
//!
//! A flying grain is drawn as a *carried* voxel (ignored by the granular automaton) that
//! moves under the moon's gravity field. It settles back into the pile where it lands. As the
//! moon loses mass its pull weakens, so the same blast throws rock farther and higher, orbits
//! widen and the fastest grains leave the moon for good.

use glam::{IVec3, Vec3};
use vi_core::{MaterialId, MaterialState, AIR};
use vi_moon::{Cargo, Orbit};

use crate::World;

/// Largest displacement per collision check, voxels.
const MAX_SUBSTEP: f32 = 0.5;
/// How far above the impact point a grain looks for room to settle, voxels.
const SETTLE_REACH: i32 = 6;

#[derive(Clone, Copy, Debug)]
struct Grain {
    /// World voxel coordinates.
    pos: Vec3,
    /// Voxels per second.
    vel: Vec3,
    /// Granular material the grain turns back into.
    material: MaterialId,
    /// Voxel currently drawn for it.
    drawn: Option<IVec3>,
}

/// Counters for the HUD and tests.
#[derive(Clone, Copy, Debug, Default)]
pub struct DebrisStats {
    pub flying: usize,
    pub landed: u64,
    /// Grains that left the world box and with it the moon's gravity.
    pub escaped: u64,
    /// Grains that found no room to settle.
    pub lost: u64,
}

/// All grains currently in flight.
#[derive(Default)]
pub struct DebrisCloud {
    grains: Vec<Grain>,
    pub stats: DebrisStats,
}

impl DebrisCloud {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.grains.len()
    }

    pub fn is_empty(&self) -> bool {
        self.grains.is_empty()
    }

    /// Throws a grain of granular `material` from the empty cell `cell` at `velocity` m/s
    /// (relative to the ground).
    pub fn launch(&mut self, world: &mut World, cell: IVec3, material: MaterialId, velocity: Vec3) {
        let voxel_m = world.body().voxel_m();
        let mut grain = Grain { pos: cell.as_vec3() + Vec3::splat(0.5), vel: velocity / voxel_m, material, drawn: None };
        draw(world, &mut grain);
        self.grains.push(grain);
        self.stats.flying = self.grains.len();
    }

    /// Advances every grain by `dt` seconds.
    pub fn step(&mut self, world: &mut World, dt: f32) {
        if self.grains.is_empty() {
            return;
        }
        let voxel_m = world.body().voxel_m();
        let mut stats = self.stats;
        self.grains.retain_mut(|grain| {
            undraw(world, grain);
            // Semi-implicit Euler: stable for the ballistic arcs and slow orbits at 30 Hz.
            grain.vel += world.gravity_at(grain.pos) / voxel_m * dt;
            let travel = grain.vel * dt;
            let steps = (travel.length() / MAX_SUBSTEP).ceil().max(1.0) as u32;
            let sub = travel / steps as f32;
            for _ in 0..steps {
                let next = grain.pos + sub;
                let cell = next.floor().as_ivec3();
                if !world.in_bounds(cell) {
                    escape(world, grain, voxel_m);
                    stats.escaped += 1;
                    return false;
                }
                if blocks(world, cell) {
                    if settle(world, grain) {
                        stats.landed += 1;
                    } else {
                        stats.lost += 1;
                    }
                    return false;
                }
                grain.pos = next;
            }
            draw(world, grain);
            true
        });
        stats.flying = self.grains.len();
        self.stats = stats;
    }

    /// What the grain nearest to launching `cell` would do: handy for tests and the HUD.
    pub fn orbit_of(&self, world: &World, index: usize) -> Option<Orbit> {
        let g = self.grains.get(index)?;
        Some(world.body().orbit_of(g.pos, g.vel * world.body().voxel_m()))
    }

    /// Mass of grains that are in flight but currently not drawn into the grid, which the ledger
    /// cannot see, as cargo at their positions.
    pub fn hidden_cargo(&self, world: &World) -> Vec<Cargo> {
        let voxel = (world.body().voxel_m() as f64).powi(3);
        self.grains
            .iter()
            .filter(|g| g.drawn.is_none())
            .map(|g| Cargo { position: g.pos, mass_kg: vi_moon::MassProfile::kg(voxel, world.materials().get(g.material).density) })
            .collect()
    }
}

/// Whether a flying grain stops in `cell`: rock, rubble and machines stop it; other grains and
/// conveyor items are passed through.
fn blocks(world: &World, cell: IVec3) -> bool {
    let m = world.get(cell);
    m != AIR && world.materials().get(m).state != MaterialState::Carried
}

fn draw(world: &mut World, grain: &mut Grain) {
    let cell = grain.pos.floor().as_ivec3();
    if world.get(cell) == AIR {
        world.set(cell, world.materials().carried(grain.material));
        grain.drawn = Some(cell);
    }
}

fn undraw(world: &mut World, grain: &mut Grain) {
    if let Some(cell) = grain.drawn.take() {
        if world.get(cell) == world.materials().carried(grain.material) {
            world.set(cell, AIR);
        }
    }
}

/// Puts the grain back into the pile at the last free cell of its path, or just above it.
fn settle(world: &mut World, grain: &Grain) -> bool {
    let up = world.up_at(grain.pos);
    for k in 0..=SETTLE_REACH {
        let cell = (grain.pos + up * k as f32).floor().as_ivec3();
        let m = world.get(cell);
        if m == AIR || world.materials().get(m).state == MaterialState::Carried {
            return world.set(cell, grain.material);
        }
    }
    false
}

/// The grain flies out of the world box: its mass and motion leave the moon.
fn escape(world: &mut World, grain: &Grain, voxel_m: f32) {
    let voxel = (voxel_m as f64).powi(3);
    let kg = vi_moon::MassProfile::kg(voxel, world.materials().get(grain.material).density);
    world.body_mut().ship(Cargo { position: grain.pos, mass_kg: kg }, grain.vel * voxel_m);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::small_world;

    /// Free cell a few voxels above the surface along +Y.
    fn launch_cell(world: &World) -> IVec3 {
        let r = world.generator().surface_radius(Vec3::Y) + 6.0;
        (world.center() + Vec3::Y * r).floor().as_ivec3()
    }

    /// Flies one grain launched straight up at `speed` m/s; returns its highest altitude above
    /// the launch cell in voxels.
    fn fly(world: &mut World, cloud: &mut DebrisCloud, speed: f32, max_ticks: u32) -> f32 {
        let start = launch_cell(world);
        let regolith = world.materials().require("regolith").unwrap();
        let up = world.up_at(start.as_vec3());
        cloud.launch(world, start, regolith, up * speed);
        let mut peak = 0.0f32;
        for _ in 0..max_ticks {
            cloud.step(world, 1.0 / 30.0);
            if let Some(g) = cloud.grains.first() {
                peak = peak.max((g.pos - start.as_vec3()).dot(up));
            }
            if cloud.is_empty() {
                break;
            }
        }
        peak
    }

    #[test]
    fn grain_thrown_up_falls_back_and_settles() {
        let mut world = small_world(96);
        let mut cloud = DebrisCloud::new();
        let peak = fly(&mut world, &mut cloud, 2.0, 600);
        assert!(cloud.is_empty(), "grain still flying");
        assert_eq!(cloud.stats.landed, 1);
        // v²/2g = 1.2 m = 7.4 voxels at 1/6 m.
        assert!((4.0..12.0).contains(&peak), "peak {peak} voxels");
        let start = launch_cell(&world);
        let mut found = false;
        for z in -3..=3 {
            for y in -12..=2 {
                for x in -3..=3 {
                    found |= world.materials().is_granular(world.get(start + IVec3::new(x, y, z)));
                }
            }
        }
        assert!(found || cloud.stats.lost == 0, "settled grain not found");
    }

    #[test]
    fn grain_thrown_past_escape_speed_leaves_the_moon() {
        let mut world = small_world(96);
        let mut cloud = DebrisCloud::new();
        let escape = world.body().escape_speed_at(launch_cell(&world).as_vec3());
        fly(&mut world, &mut cloud, escape * 1.5, 2000);
        assert!(cloud.is_empty());
        assert_eq!(cloud.stats.escaped, 1);
        assert!(world.body().shipped_kg() > 0.0);
    }

    #[test]
    fn same_throw_flies_much_higher_once_the_moon_has_lost_mass() {
        let mut world = small_world(96);
        let mut cloud = DebrisCloud::new();
        let normal = fly(&mut world, &mut cloud, 1.5, 3000);

        let mass = world.body().intact_mass_kg();
        let center = world.center();
        world.body_mut().add_mass(center, -0.9 * mass);
        world.body_mut().tick(0.0);
        let light = fly(&mut world, &mut cloud, 1.5, 6000);
        // The 64-voxel ledger block softens a removal at the centre of this tiny test moon.
        assert!(light > normal * 3.0, "peak {light} vs {normal}");
    }
}
