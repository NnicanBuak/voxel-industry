//! Scripted setups for offscreen verification and stress tests (`--scenario`).

use std::time::Instant;

use anyhow::{bail, Context, Result};
use glam::{IVec3, Quat, Vec3};
use vi_core::AIR;
use vi_machines::{explode, gravity_rotation, BeltSpec, MachineKind, Placement};
use vi_render::Camera;

use crate::game::{Game, SIM_HZ};
use crate::tools::{spawn_blob, ToolInput};

/// Air cell resting on the ground in the column through `p` along local up.
fn ground_cell(game: &Game, p: Vec3) -> IVec3 {
    let up = game.world.up_at(p);
    let scale = vi_core::units::VOXELS_PER_METRE;
    let surface = game.world.generator().surface_radius(up);
    let start = game.world.center() + up * (surface + 16.0 * scale);
    vi_world::raycast(&game.world, start, -up, 80.0 * scale)
        .map(|hit| hit.cell + hit.normal)
        .unwrap_or_else(|| (game.world.center() + up * (surface + 1.0)).floor().as_ivec3())
}

/// Ground point under `p`: bottom of the air cell resting on the ground, along local up.
fn ground_point(game: &Game, p: Vec3) -> Vec3 {
    let c = ground_cell(game, p).as_vec3() + Vec3::splat(0.5);
    c - game.world.up_at(c) * 0.5
}

fn look_at(position: Vec3, target: Vec3, up: Vec3) -> Camera {
    Camera { position, forward: (target - position).normalize(), up, fov_y: 70f32.to_radians() }
}

fn place(game: &mut Game, placement: Placement) -> Result<u32> {
    match game.machines.place(&mut game.world, placement) {
        Ok(id) => Ok(id),
        Err(e) => bail!("failed to place {:?}: {e:?}", placement.kind),
    }
}

/// Lays a belt from `source`'s free output port to the nearest free input port of `sink`, or
/// to `open_end` (spilling there) when `sink` is `None`.
fn belt_from(game: &mut Game, source: u32, sink: Option<u32>, open_end: Vec3) -> Result<u32> {
    let out = game.machines.ports(true).into_iter().find(|p| p.machine == source).context("source has no free output")?;
    let (end, end_dir) = match sink {
        Some(sink) => {
            let input = game
                .machines
                .ports(false)
                .into_iter()
                .filter(|p| p.machine == sink)
                .min_by(|a, b| a.position.distance(out.position).total_cmp(&b.position.distance(out.position)))
                .context("sink has no input")?;
            (input.position, input.direction)
        }
        None => (open_end, Vec3::ZERO),
    };
    let _ = end_dir;
    let spec = BeltSpec { start: out.position, end, source: Some(source), sink };
    place(game, Placement::belt(spec))
}

/// Production lines in a factory of the given scale.
fn factory_lines(scale: u32) -> u32 {
    48 * scale
}

/// Grid of factory cells (columns east, rows north); each cell holds one production line.
fn factory_grid(scale: u32) -> (u32, u32) {
    let lines = factory_lines(scale);
    let cols = ((lines as f32 * 1.1).sqrt().ceil() as u32).max(1);
    (cols, lines.div_ceil(cols))
}

/// Cell size, metres (east, north).
const CELL_EAST_M: f32 = 5.0;
const CELL_NORTH_M: f32 = 12.0;
/// Lift height of the elevated lines, metres.
const TOWER_M: f32 = 8.0;

/// Factory footprint, metres (east, north).
fn factory_extent(scale: u32) -> (f32, f32) {
    let (cols, rows) = factory_grid(scale);
    (cols as f32 * CELL_EAST_M, rows as f32 * CELL_NORTH_M)
}

/// Stress test: a grid of production lines that never stop moving matter, on two levels.
/// Lines cycle through four kinds:
/// 0. ground: drill -> belt -> hopper;
/// 1. tower: drill -> belt -> 8 m elevator -> elevated belt -> hopper on a raised platform;
/// 2. cascade: drill -> belt -> elevator -> elevated belt with an open end, raining 8 m down;
/// 3. spill: drill -> belt with an open end on the ground.
fn build_factory(game: &mut Game, site: Vec3, scale: u32) -> Result<()> {
    let v = vi_core::units::WORLD_VOXEL_SIZE_M;
    let m = |metres: f32| metres / v;
    let frame = game.spawn.frame;
    let (north, east) = (frame.north, frame.east);
    let (cols, rows) = factory_grid(scale);
    let started = Instant::now();
    let mut built = [0u32; 4];
    let mut failed = 0;
    let west_edge = site - east * m(CELL_EAST_M * (cols - 1) as f32 * 0.5);
    for i in 0..factory_lines(scale) {
        let (col, row) = (i % cols, i / cols);
        let base = west_edge + east * m(col as f32 * CELL_EAST_M) + north * m(row as f32 * CELL_NORTH_M);
        let kind = (i % 4) as usize;
        match build_line(game, base, kind) {
            Ok(()) => built[kind] += 1,
            Err(e) => {
                failed += 1;
                log::debug!("factory line {i} skipped: {e}");
            }
        }
    }
    log::info!(
        "factory x{scale}: {} lines (ground {}, tower {}, cascade {}, spill {}), {failed} skipped, {} machines, \
         {:.0} x {:.0} m, built in {:.1}s",
        built.iter().sum::<u32>(),
        built[0],
        built[1],
        built[2],
        built[3],
        game.machines.count(),
        cols as f32 * CELL_EAST_M,
        rows as f32 * CELL_NORTH_M,
        started.elapsed().as_secs_f32()
    );
    Ok(())
}

fn build_line(game: &mut Game, base: Vec3, kind: usize) -> Result<()> {
    let v = vi_core::units::WORLD_VOXEL_SIZE_M;
    let m = |metres: f32| metres / v;
    let north = game.spawn.frame.north;
    let drill_at = ground_point(game, base);
    let up = game.world.up_at(drill_at);
    let rot = gravity_rotation(up, north, 15f32.to_radians());
    let drill = place(game, Placement::new(MachineKind::Drill, drill_at, rot))?;
    match kind {
        0 => {
            let hopper = place(game, Placement::new(MachineKind::Hopper, ground_point(game, base + north * m(5.5)), rot))?;
            belt_from(game, drill, Some(hopper), Vec3::ZERO)?;
        }
        1 | 2 => {
            let mut lift = Placement::new(MachineKind::Elevator, ground_point(game, base + north * m(4.0)), rot);
            lift.length_m = TOWER_M;
            let elevator = place(game, lift)?;
            belt_from(game, drill, Some(elevator), Vec3::ZERO)?;
            let top = game.machines.ports(true).into_iter().find(|p| p.machine == elevator).context("elevator output")?;
            if kind == 1 {
                // Raised platform: hopper floating at the elevator's output level.
                let pad = top.position + north * m(4.0) - up * m(0.85);
                let hopper = place(game, Placement::new(MachineKind::Hopper, pad, rot))?;
                belt_from(game, elevator, Some(hopper), Vec3::ZERO)?;
            } else {
                belt_from(game, elevator, None, top.position + north * m(3.0))?;
            }
        }
        _ => {
            let end = ground_point(game, base + north * m(5.0)) + up * m(0.9);
            belt_from(game, drill, None, end)?;
        }
    }
    Ok(())
}

/// Per-tick timing collected while a scenario runs.
#[derive(Default)]
struct Timings {
    total: Vec<f32>,
    sim: Vec<f32>,
    active_peak: usize,
    bricks_peak: usize,
    deferred_peak: usize,
    budget_ticks: usize,
    moves_peak: u64,
}

impl Timings {
    fn percentile(values: &[f32], p: f32) -> f32 {
        if values.is_empty() {
            return 0.0;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(f32::total_cmp);
        sorted[((sorted.len() - 1) as f32 * p).round() as usize]
    }

    fn report(&self, name: &str, game: &Game) {
        let n = self.total.len();
        if n == 0 {
            return;
        }
        let machines: Vec<f32> = self.total.iter().zip(&self.sim).map(|(t, s)| (t - s).max(0.0)).collect();
        let budget_ms = 1000.0 / SIM_HZ;
        let total_ms: f32 = self.total.iter().sum();
        log::info!(
            "scenario '{name}': {n} ticks, {} machines | tick p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms (budget {:.1} ms) | \
             sim p50 {:.2} p99 {:.2} | machines p50 {:.2} p99 {:.2} | peak active regions {}, peak moves/tick {} | \
             real-time factor {:.1}x | active chunks peak {}, deferred peak {}, budget-limited ticks {}/{}",
            game.machines.count(),
            Self::percentile(&self.total, 0.5),
            Self::percentile(&self.total, 0.99),
            self.total.iter().copied().fold(0.0, f32::max),
            budget_ms,
            Self::percentile(&self.sim, 0.5),
            Self::percentile(&self.sim, 0.99),
            Self::percentile(&machines, 0.5),
            Self::percentile(&machines, 0.99),
            self.active_peak,
            self.moves_peak,
            n as f32 * budget_ms / total_ms.max(1e-3),
            self.bricks_peak,
            self.deferred_peak,
            self.budget_ticks,
            n,
        );
    }
}

/// Builds the named scenario and runs `ticks` simulation ticks.
pub fn run(game: &mut Game, name: &str, ticks: u32, scale: u32) -> Result<()> {
    let v = vi_core::units::WORLD_VOXEL_SIZE_M;
    // Metres to voxels.
    let m = |metres: f32| metres / v;
    let frame = game.spawn.frame;
    let site = game.spawn.feet + frame.north * m(9.0);
    let up = frame.up;
    let north = frame.north;
    let east = frame.east;
    let rot = gravity_rotation(up, north, 15f32.to_radians());
    let offset = |rot: Quat, local_m: Vec3| (rot * (local_m / v)).round().as_ivec3();
    // Ongoing load added each tick by stress scenarios: (ticks between sand drops, blasts).
    let mut churn: Option<(u32, u32, Vec<Vec3>)> = None;

    match name {
        "visual" => {
            // A single long, rotated belt wall under grazing sunlight. No production load:
            // this view exposes interpolation seams and self-shadowing on planar faces.
            let start = ground_point(game, site) + up * m(0.7) - east * m(2.0);
            let end = start + east * m(4.0);
            place(game, Placement::belt(BeltSpec { start, end, source: None, sink: None }))?;
            // Simulate a settled, idle structure rather than keeping placement wake flags.
            game.world.drain_wake_bricks();
            let middle = (start + end) * 0.5;
            game.camera_override = Some(look_at(middle - north * m(3.0) + up * m(0.35), middle + up * m(0.1), up));
        }
        "explode" => {
            let c = ground_cell(game, site);
            explode(&mut game.world, c - offset(rot, Vec3::new(0.0, 1.0, 0.0)), m(3.0), 6.0);
            explode(&mut game.world, c - offset(rot, Vec3::new(0.0, 3.5, -1.5)), m(3.0), 6.0);
            let c = c.as_vec3();
            game.camera_override = Some(look_at(c + up * m(7.0) - north * m(8.0), c, up));
        }
        "dig" => {
            // Drop light anorthosite sand from above so the pile stands out against regolith.
            let c = ground_cell(game, site);
            let sand = game.materials.require("anorthosite_sand")?;
            for k in 0..4 {
                spawn_blob(&mut game.world, c + offset(rot, Vec3::new(0.0, 5.0 + k as f32 * 3.5, 0.0)), m(1.5) as i32, sand);
            }
            let c = c.as_vec3();
            game.camera_override = Some(look_at(c + up * m(5.0) - north * m(7.0), c, up));
        }
        "chain" => {
            // Drill rig -> belt curving to the side -> hopper.
            let drill_at = ground_point(game, site);
            let drill = place(game, Placement::new(MachineKind::Drill, drill_at, rot))?;
            let hopper_at = ground_point(game, drill_at + north * m(6.0) + east * m(3.0));
            let hopper_rot = gravity_rotation(game.world.up_at(hopper_at), east, 15f32.to_radians());
            let hopper = place(game, Placement::new(MachineKind::Hopper, hopper_at, hopper_rot))?;
            belt_from(game, drill, Some(hopper), Vec3::ZERO)?;
            let mid = (drill_at + hopper_at) * 0.5;
            game.camera_override = Some(look_at(mid + up * m(5.0) - east * m(4.0) - north * m(4.0), mid, up));
        }
        "pit" => {
            // Sandustry-style quarry: rubble at the bottom is lifted out by an elevator, then a
            // belt takes it to a hopper.
            let rim = ground_cell(game, site);
            let depth = 7.0;
            let radius = m(3.0);
            let r = radius.ceil() as i32;
            let d = m(depth).ceil() as i32;
            let inv = rot.inverse();
            for z in -r..=r {
                for y in -d - 1..=1 {
                    for x in -r..=r {
                        let c = rim + IVec3::new(x, y, z);
                        let l = inv * (c.as_vec3() + Vec3::splat(0.5) - rim.as_vec3());
                        if l.x * l.x + l.z * l.z <= radius * radius && l.y > -m(depth) && l.y < 1.0 {
                            game.world.set(c, AIR);
                        }
                    }
                }
            }
            // Break the lower walls into rubble; it slumps onto the pit floor.
            for k in 0..6 {
                let a = k as f32 * std::f32::consts::TAU / 6.0;
                let local = Vec3::new(a.cos() * 3.5, 1.5 - depth, a.sin() * 3.5);
                explode(&mut game.world, rim + offset(rot, local), m(1.8), 6.0);
            }
            let floor = ground_point(game, rim.as_vec3() - up * m(depth - 1.0));
            let mut lift = Placement::new(MachineKind::Elevator, floor, rot);
            lift.length_m = depth + 0.5;
            let elevator = place(game, lift)?;
            let hopper_at = ground_point(game, rim.as_vec3() + north * m(9.0));
            let hopper = place(game, Placement::new(MachineKind::Hopper, hopper_at, rot))?;
            belt_from(game, elevator, Some(hopper), Vec3::ZERO)?;
            let focus = rim.as_vec3() + north * m(3.0) - up * m(2.0);
            game.camera_override = Some(look_at(focus + up * m(9.0) + east * m(10.0) - north * m(6.0), focus, up));
        }
        "factory" => {
            build_factory(game, site, scale)?;
            let spread = factory_extent(scale);
            let spots: Vec<Vec3> = (0..(12 * scale) as usize)
                .map(|i| {
                    let a = i as f32 * 2.399;
                    let r = (i as f32 / (12 * scale) as f32).sqrt();
                    site + east * m(a.cos() * r * spread.0 * 0.5) + north * m(spread.1 * 0.5 + a.sin() * r * spread.1 * 0.5)
                })
                .collect();
            churn = Some(((6 / scale).max(1), (90 / scale).max(10), spots));
            let focus = site + north * m(spread.1 * 0.5);
            let back = spread.0.max(spread.1);
            game.camera_override = Some(look_at(focus + up * m(back * 0.45) - north * m(back * 0.7), focus, up));
        }
        "dismantle" => {
            // Quarry a large pit out of one flank and ship the rock off-world: gravity weakens
            // and leans, the spin changes, a blast now throws rubble much farther. A pit that
            // size holds billions of voxels, so a ball of it is carved voxel by voxel and the
            // rest of the removed mass is booked in one lump at the same place.
            let before = game.moon_report();
            let radius = game.world.radius();
            let flank = (east * 0.7 + north * 0.3).normalize();
            let pit = game.world.center() + flank * (radius - m(2.0));
            let before_kg = game.world.body().mass_kg();
            carve_ball(game, pit, m(2.0));
            let lump = 0.1 * game.world.body().intact_mass_kg();
            game.world.body_mut().add_mass(pit, -lump);
            game.world.body_mut().tick(0.0);
            let removed_kg = before_kg - game.world.body().mass_kg();
            let launch = game.world.center() + flank * radius;
            game.world.body_mut().ship(vi_moon::Cargo { position: launch, mass_kg: removed_kg }, Vec3::ZERO);
            game.world.body_mut().tick(0.0);
            log::info!(
                "dismantle: shipped {:.0} t ({:.2}% of the moon)",
                removed_kg / 1000.0,
                removed_kg / game.world.body().intact_mass_kg() * 100.0
            );
            log_moon("before", &before);
            let c = game.world.center();
            game.camera_override = Some(look_at(c + (flank + up * 0.4).normalize() * game.world.radius() * 2.6, c, north));
        }
        other => bail!("unknown scenario '{other}' (explode, dig, chain, pit, factory, visual, dismantle)"),
    }

    let sand = game.materials.require("regolith")?;
    let mut timings = Timings::default();
    for tick in 0..ticks {
        if let Some((drop_every, blast_every, spots)) = &churn {
            if tick % drop_every == 0 {
                let p = spots[(tick / drop_every) as usize % spots.len()];
                let c = ground_cell(game, p) + (game.world.up_at(p) * m(6.0)).round().as_ivec3();
                spawn_blob(&mut game.world, c, m(0.8) as i32, sand);
            }
            if tick % blast_every == blast_every / 2 {
                let p = spots[(tick / blast_every) as usize * 5 % spots.len()];
                let c = ground_cell(game, p) - (game.world.up_at(p) * m(1.0)).round().as_ivec3();
                explode(&mut game.world, c, m(2.0), 6.0);
            }
        }
        let started = Instant::now();
        game.tick(ToolInput::default());
        timings.total.push(started.elapsed().as_secs_f32() * 1000.0);
        timings.sim.push(game.sim.stats.tick_ms);
        timings.active_peak = timings.active_peak.max(game.sim.stats.active_chunks);
        timings.bricks_peak = timings.bricks_peak.max(game.sim.stats.active_bricks);
        timings.deferred_peak = timings.deferred_peak.max(game.sim.stats.deferred_bricks);
        timings.budget_ticks += usize::from(game.sim.stats.budget_exhausted);
        timings.moves_peak = timings.moves_peak.max(game.sim.stats.moves);
    }
    timings.report(name, game);
    log_moon("now", &game.moon_report());
    let contents = game.machines.hopper_contents();
    if !contents.is_empty() {
        let summary: Vec<String> =
            contents.iter().map(|(&m, &n)| format!("{} x{n}", game.materials.get(m).display_name)).collect();
        log::info!("hoppers: {}", summary.join(", "));
    }
    Ok(())
}

/// Empties every voxel inside a ball, as if quarried; the mass ledger sees each one go.
fn carve_ball(game: &mut Game, center: Vec3, radius: f32) {
    let lo = (center - Vec3::splat(radius)).floor().as_ivec3();
    let hi = (center + Vec3::splat(radius)).ceil().as_ivec3();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let p = IVec3::new(x, y, z);
                if (p.as_vec3() + Vec3::splat(0.5)).distance(center) <= radius && game.world.get(p) != AIR {
                    game.world.set(p, AIR);
                }
            }
        }
    }
}

fn log_moon(label: &str, moon: &crate::game::MoonReport) {
    log::info!(
        "moon {label}: mass {:.4}%, gravity at spawn {:.3} m/s² ({:.1}%), leaning {:.2}°, spin {:.3} d ({:.4}x orbital rate)",
        moon.mass_fraction * 100.0,
        moon.gravity,
        moon.gravity_fraction * 100.0,
        moon.tilt_deg,
        moon.spin_period_days,
        moon.spin_ratio
    );
}

#[cfg(test)]
mod tests {
    use vi_world::test_util::{load_config, load_materials};

    use super::*;

    #[test]
    fn distant_factory_cells_find_the_actual_planet_surface() {
        let game = Game::new(load_config(640), load_materials()).unwrap();
        let p = game.world.center() + Vec3::Y * game.world.radius() + Vec3::Z * (40.0 * vi_core::units::VOXELS_PER_METRE);
        let cell = ground_cell(&game, p);
        assert!(game.world.in_bounds(cell));
        assert_eq!(game.world.get(cell), AIR);
        assert!(vi_world::FACE_NEIGHBORS.iter().any(|offset| game.world.get(cell + offset) != AIR), "factory anchor is floating");
        let radius = (cell.as_vec3() - game.world.center()).length();
        let expected = game.world.generator().surface_radius(game.world.up_at(cell.as_vec3()));
        assert!((radius - expected).abs() < 4.0, "factory anchor misses surface: {radius} vs {expected}");
    }
}
