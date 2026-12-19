//! Scripted setups for offscreen verification and stress tests (`--scenario`).

use std::time::Instant;

use anyhow::{bail, Result};
use glam::{IVec3, Quat, Vec3};
use vi_core::AIR;
use vi_machines::{explode, gravity_rotation, MachineKind};
use vi_machines::rail::{RailBuild, RailEndpoint, RailLane};
use vi_machines::rail_geometry::RailMode;
#[cfg(any())] // Imports for retained transport stress scenarios.
use vi_machines::{LineSpec, Placement, BLOCK_M};
#[cfg(any())]
use anyhow::Context;
use vi_render::Camera;

use crate::game::{Game, SIM_HZ};
use crate::tool_model::{Basis, HeldTool};
use crate::tools::{spawn_blob, Tool, ToolInput};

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

pub(crate) fn build_monorail(game: &mut Game) -> Result<(u32, u32, u32)> {
    let frame = game.spawn.frame;
    let center = game.spawn.feet + frame.east * (14.0 * vi_core::units::VOXELS_PER_METRE);
    let rotation = vi_machines::basis_rotation(frame.up, frame.north);
    build_monorail_at(game, center, frame.up, rotation, MachineKind::Container)
}

fn build_monorail_at(
    game: &mut Game,
    center: Vec3,
    up: Vec3,
    rotation: Quat,
    receiver: MachineKind,
) -> Result<(u32, u32, u32)> {
    use vi_machines::{Placement, PortKind};
    let vpm = vi_core::units::VOXELS_PER_METRE;
    let forward = rotation * Vec3::Z;
    let half_spacing_m = MachineKind::Container.size_m(0.0).z * 0.5
        + vi_machines::rail_geometry::PORT_REACH_M
        + 1.6;
    let receiver_spacing_m = half_spacing_m
        + (receiver.size_m(0.0).z - MachineKind::Container.size_m(0.0).z) * 0.5;
    let level = (-10..=10)
        .map(|i| ground_point(game, center + forward * (i as f32 * 0.1 * half_spacing_m * vpm)).dot(up))
        .fold(f32::NEG_INFINITY, f32::max) + 0.06 * vpm;
    let origin = center + up * (level - center.dot(up));
    let source = game.machines.place(&mut game.world, Placement::new(
        MachineKind::Container, origin - forward * (half_spacing_m * vpm), rotation,
    )).map_err(|error| anyhow::anyhow!("monorail source: {error:?}"))?;
    let sink = game.machines.place(&mut game.world, Placement::new(
        receiver, origin + forward * (receiver_spacing_m * vpm),
        if receiver == MachineKind::Container { rotation * Quat::from_rotation_y(std::f32::consts::PI) } else { rotation },
    )).map_err(|error| anyhow::anyhow!("monorail sink: {error:?}"))?;
    place_monorail(game, RailBuild::Section {
        from: RailEndpoint::Port { machine: source, kind: PortKind::Output },
        to: RailEndpoint::Port { machine: sink, kind: PortKind::Input },
        mode: RailMode::Auto,
    })?;
    let section = game.machines.rails().sections().last().expect("just built a rail section").id;
    Ok((source, sink, section))
}

pub(crate) fn place_monorail(game: &mut Game, command: RailBuild) -> Result<()> {
    let plan = game.machines.rail_plan(&game.world, command)
        .map_err(|error| anyhow::anyhow!("monorail preview: {error:?}"))?;
    game.machines.rail_commit(&game.world, plan)
        .map_err(|error| anyhow::anyhow!("monorail placement: {error:?}"))
}

#[cfg(any())] // Used by the retained transport scenarios.
fn place(game: &mut Game, placement: Placement) -> Result<u32> {
    match game.machines.place(&mut game.world, placement) {
        Ok(id) => Ok(id),
        Err(e) => bail!("failed to place {:?}: {e:?}", placement.kind),
    }
}

/// Builds a row of `count` blocks from `origin` along the local axis `step` of `rotation`.
#[cfg(any())] // Retained for future stress-scenario adaptation.
fn row(game: &mut Game, kind: MachineKind, origin: Vec3, rotation: Quat, step: IVec3, count: usize) -> Result<()> {
    let spec = LineSpec { kind, origin, rotation, step, count, height_m: kind.default_length_m() };
    match game.machines.place_line(&mut game.world, &spec) {
        (_, None) => Ok(()),
        (built, Some(e)) => bail!("{count} x {kind:?}: only {} built ({e:?})", built.len()),
    }
}

/// Origin of the block `blocks` steps along local `axis` from `origin`.
#[cfg(any())] // Retained for future stress-scenario adaptation.
fn block_from(origin: Vec3, rotation: Quat, axis: Vec3, blocks: f32) -> Vec3 {
    origin + rotation * axis * (blocks * BLOCK_M / vi_core::units::WORLD_VOXEL_SIZE_M)
}

/// Belts from the block a machine delivers onto, `count` blocks straight ahead; returns the
/// block just past the last belt.
#[cfg(any())] // Retained for future stress-scenario adaptation.
fn belts_from(game: &mut Game, source: u32, count: usize) -> Result<(Vec3, Quat)> {
    let (start, rot) = game.machines.output_block(source).context("source has no output")?;
    row(game, MachineKind::Conveyor, start, rot, IVec3::Z, count)?;
    Ok((block_from(start, rot, Vec3::Z, count as f32), rot))
}

/// A dense field of active monorail lines, with enough buffered ore for the full benchmark.
fn build_industrial_factory(game: &mut Game, scale: u32) -> Result<Vec<u32>> {
    anyhow::ensure!((1..=8).contains(&scale), "factory scale must be between 1 and 8");
    let line_count = 16 * scale;
    let columns = (line_count as f32).sqrt().ceil() as u32;
    let rows = line_count.div_ceil(columns);
    let vpm = vi_core::units::VOXELS_PER_METRE;
    let frame = game.spawn.frame;
    let site = game.spawn.feet + frame.east * 22.0 * vpm;
    let ore = game.world.materials().require("regolith")?;
    let mut receivers = Vec::with_capacity(line_count as usize);

    for index in 0..line_count {
        let lateral = (index % columns) as f32 - (columns - 1) as f32 * 0.5;
        let longitudinal = (index / columns) as f32 - (rows - 1) as f32 * 0.5;
        let center = ground_point(game, site
            + frame.east * (lateral * 12.0 * vpm)
            + frame.north * (longitudinal * 28.0 * vpm));
        let up = game.world.up_at(center);
        let rotation = vi_machines::basis_rotation(up, frame.north);
        let receiver = if index % 4 == 0 { MachineKind::Compressor } else { MachineKind::Container };
        let (source, sink, section) = build_monorail_at(game, center, up, rotation, receiver)
            .map_err(|error| anyhow::anyhow!("factory line {index}: {error:#}"))?;
        let stocked = game.machines.inventory_add(source, ore, 12_000, game.world.materials());
        anyhow::ensure!(stocked == 12_000, "industrial factory line {index} not fully stocked");
        let length = game.machines.rails().sections().last().unwrap().path.len_m();
        place_monorail(game, RailBuild::Cart { section, distance_m: length * 0.3, lane: RailLane::Lower })?;
        receivers.push(sink);
    }

    // Keep drills in their own corridor so the tall rigs cannot overlap adjoining rail terminals
    // when the local bases tilt towards one another on small moons.
    let drill_lateral = -((columns - 1) as f32 * 0.5 * 12.0 + 14.0) * vpm;
    for row in 0..rows {
        let longitudinal = (row as f32 - (rows - 1) as f32 * 0.5) * 28.0 * vpm;
        let origin = ground_point(game, site + frame.east * drill_lateral + frame.north * longitudinal);
        let rotation = vi_machines::basis_rotation(game.world.up_at(origin), frame.north);
        game.machines.place(&mut game.world, vi_machines::Placement::new(MachineKind::Drill, origin, rotation))
            .map_err(|error| anyhow::anyhow!("factory drill {row}: {error:?}"))?;
    }

    let focus = ground_point(game, site);
    game.player.feet = focus;
    let approach = ground_point(game, focus - frame.north * (20.0 * vpm));
    game.camera_override = Some(look_at(approach + frame.up * (17.0 * vpm), focus, frame.up));
    log::info!("factory x{scale}: {} active lines, {} buildings including {rows} drills, {} carts",
        receivers.len(), receivers.len() * 2 + rows as usize, receivers.len());
    Ok(receivers)
}

/// Production lines in a factory of the given scale.
#[cfg(any())] // Retained for future stress-scenario adaptation.
fn factory_lines(scale: u32) -> u32 {
    48 * scale
}

/// Grid of factory cells (columns east, rows north); each cell holds one production line.
#[cfg(any())] // Retained for future stress-scenario adaptation.
fn factory_grid(scale: u32) -> (u32, u32) {
    let lines = factory_lines(scale);
    let cols = ((lines as f32 * 1.1).sqrt().ceil() as u32).max(1);
    (cols, lines.div_ceil(cols))
}

/// Cell size, metres (east, north).
#[cfg(any())]
const CELL_EAST_M: f32 = 5.0;
#[cfg(any())]
const CELL_NORTH_M: f32 = 12.0;
/// Lift height of the elevated lines, metres.
#[cfg(any())]
const TOWER_M: f32 = 8.0;

/// Factory footprint, metres (east, north).
#[cfg(any())] // Retained for future stress-scenario adaptation.
fn factory_extent(scale: u32) -> (f32, f32) {
    let (cols, rows) = factory_grid(scale);
    (cols as f32 * CELL_EAST_M, rows as f32 * CELL_NORTH_M)
}

/// Stress test: a grid of production lines that never stop moving matter, on two levels.
/// Lines cycle through four kinds:
/// 0. ground: drill -> 8 belts with an open end;
/// 1. tower: drill -> 4 belts -> 8 m elevator -> 6 elevated belts with an open end;
/// 2. cascade: the same as the tower, raining 8 m down;
/// 3. spill: drill -> 8 belts with an open end.
/// NOTE: kinds 0 and 1 ended in hoppers until hoppers were removed; the one cargo rocket of the
/// game cannot serve a grid of lines, so every line now spills.
#[cfg(any())] // Retained for future stress-scenario adaptation.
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

#[cfg(any())] // Retained for future stress-scenario adaptation.
fn build_line(game: &mut Game, base: Vec3, kind: usize) -> Result<()> {
    let north = game.spawn.frame.north;
    let drill_at = ground_point(game, base);
    let up = game.world.up_at(drill_at);
    let rot = gravity_rotation(up, north, 15f32.to_radians());
    let drill = place(game, Placement::new(MachineKind::Drill, drill_at, rot))?;
    match kind {
        1 | 2 => {
            let (foot, rot) = belts_from(game, drill, 4)?;
            let mut lift = Placement::new(MachineKind::Elevator, foot, rot);
            lift.length_m = TOWER_M;
            let elevator = place(game, lift)?;
            belts_from(game, elevator, 6)?;
        }
        _ => {
            belts_from(game, drill, 8)?;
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
    moves_total: u64,
    processed_chunks: u64,
    processed_machines: u64,
    deferred_machines_peak: usize,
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
        log::info!(
            "simulation work: {:.2} ticks/s over {:.3} s | chunks processed {} | material moves {} | \
             machines processed {}, deferred peak {}, last {}",
            n as f32 * 1000.0 / total_ms.max(1e-3),
            total_ms / 1000.0,
            self.processed_chunks,
            self.moves_total,
            self.processed_machines,
            self.deferred_machines_peak,
            game.machines.stats.deferred,
        );
    }
}

/// Builds the named scenario and runs `ticks` simulation ticks.
pub fn run(game: &mut Game, name: &str, ticks: u32, scale: u32) -> Result<()> {
    run_impl(game, name, ticks, scale, None)
}

pub fn run_with_progress(game: &mut Game, name: &str, ticks: u32, scale: u32, progress: &std::sync::atomic::AtomicU32) -> Result<()> {
    run_impl(game, name, ticks, scale, Some(progress))
}

fn run_impl(game: &mut Game, name: &str, ticks: u32, scale: u32, progress: Option<&std::sync::atomic::AtomicU32>) -> Result<()> {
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
    #[allow(unused_mut)] // Factory churn is retained in the disabled scenario below.
    let mut churn: Option<(u32, u32, Vec<Vec3>)> = None;

    match name {
        "transport" | "visual" | "chain" | "pit" => bail!("scenario '{name}' awaits adaptation after conveyor and elevator removal"),
        "factory" => { build_industrial_factory(game, scale)?; }
        "excavators" => {
            let rotation = vi_machines::basis_rotation(up, north);
            let centre = game.spawn.feet + east * m(48.0);
            for (kind, lateral) in [
                (MachineKind::Excavator, -14.0),
                (MachineKind::MiniExcavator, 5.0),
                (MachineKind::Drill, 17.0),
            ] {
                let origin = ground_point(game, centre + east * m(lateral));
                let placement = vi_machines::Placement::new(kind, origin, rotation);
                game.machines.place(&mut game.world, placement)
                    .map_err(|error| anyhow::anyhow!("placing {kind:?}: {error:?}"))?;
            }
            let focus = ground_point(game, centre) + up * m(7.0);
            game.camera_override = Some(look_at(focus - north * m(43.0) + up * m(14.0), focus, up));
        }
        "monorail" => {
            let (source, _, section) = build_monorail(game)?;
            let material = game.world.materials().require("regolith")?;
            game.machines.inventory_add(source, material, 256, game.world.materials());
            let path = &game.machines.rails().sections().last().expect("monorail scenario section").path;
            let length = path.len_m();
            let focus = path.sample(length * 0.5).position;
            place_monorail(game, RailBuild::Cart { section, distance_m: 0.0, lane: RailLane::Lower })?;
            for _ in 0..1000 {
                game.machines.tick(&mut game.world);
                let cart = &game.machines.rails().carts()[0];
                if cart.lane == RailLane::Upper && cart.distance_m >= length * 0.5 && !cart.cargo.is_empty() { break; }
            }
            game.camera_override = Some(look_at(focus + east * m(3.7) + north * m(0.6) + up * m(1.3), focus, up));
        }
        "cataclysm" => {
            game.cataclysm = Some(crate::cataclysm::Cataclysm::new_with_progress(&game.world, progress)?);
            log::info!("cataclysm: original generator, radius {}, {} original voxels in fragments",
                game.world.radius(), game.cataclysm.as_ref().unwrap().voxel_count());
            // Space/Ctrl are camera zoom controls, not player jumps.
            game.player.noclip = true;
            log::info!("cataclysm: impact at 6 s, {} physical bodies, {} protected cheese voxels, {} granular voxels; orbit: mouse/WASD, zoom: wheel/Space/Ctrl, P: pause, R: replay",
                game.cataclysm.as_ref().unwrap().fragment_count(), game.cataclysm.as_ref().unwrap().cheese_voxels,
                game.cataclysm.as_ref().unwrap().sand_voxels);
        }
        #[cfg(any())] // Retained for adaptation.
        "transport" => {
            let start=ground_point(game,site)+up*m(0.7)-east*m(1.5);
            row(game,MachineKind::Conveyor,start,rot,IVec3::Z,6)?;
            let foot=block_from(start,rot,Vec3::Z,6.0);
            let mut lift=Placement::new(MachineKind::Elevator,foot,rot);
            lift.length_m=3.0;
            let id=place(game,lift)?;
            belts_from(game,id,4)?;
            let focus=foot+up*m(1.3);
            game.camera_override=Some(look_at(focus+east*m(4.0)-north*m(5.0)+up*m(2.0),focus,up));
        }
        #[cfg(any())] // Retained for adaptation.
        "visual" => {
            // A long row under grazing sunlight. The elevated view exposes the bed's sides,
            // moving treads and wall joins without hiding them behind the nearer wall.
            let start = ground_point(game, site) + up * m(0.7) - east * m(2.0);
            let east_rot = gravity_rotation(up, east, 15f32.to_radians());
            row(game, MachineKind::Conveyor, start, east_rot, IVec3::Z, 8)?;
            let end = block_from(start, east_rot, Vec3::Z, 8.0);
            // Simulate a settled, idle structure rather than keeping placement wake flags.
            game.world.drain_wake_bricks();
            let middle = (start + end) * 0.5;
            game.camera_override = Some(look_at(middle - north * m(2.0) + up * m(4.0), middle + up * m(0.1), up));
        }
        "explode" => {
            let c = ground_cell(game, site);
            explode(&mut game.world, c - offset(rot, Vec3::new(0.0, 1.0, 0.0)), m(3.0), 6.0);
            explode(&mut game.world, c - offset(rot, Vec3::new(0.0, 3.5, -1.5)), m(3.0), 6.0);
            let c = c.as_vec3();
            game.camera_override = Some(look_at(c + up * m(7.0) - north * m(8.0), c, up));
        }
        // Drone model check (`--scenario drone|drone-world`): the researched drone hovers beside
        // the spawn; `drone` is a close-up, `drone-world` shows it with the player in the scene.
        "drone" | "drone-world" => {
            let mut campaign = game.machines.campaign().clone();
            campaign.research.drone = 1;
            game.machines.set_campaign(campaign);
            let feet = game.spawn.feet;
            let hover = ground_point(game, feet + east * m(1.3)) + up * m(1.3);
            game.tools.drone.position = Some(hover);
            let (eye, look) = if name == "drone" {
                (hover - north * m(1.1) + east * m(0.8) + up * m(0.5), hover)
            } else {
                (feet - north * m(4.0) - east * m(2.0) + up * m(1.8), hover - up * m(0.3))
            };
            game.camera_override = Some(look_at(eye, look, up));
        }
        // Renderer comparison scenes (`--bench-scenario moon-surface|horizon|cave|underground|mass-destruction`).
        "rt-surface" => {
            // Open ground seen from standing height; the launch pad stays behind the camera.
            let at = ground_point(game, game.spawn.feet - north * m(20.0) + east * m(5.0)) + up * m(1.7);
            game.camera_override = Some(look_at(at, at - north * m(30.0) + east * m(10.0) - up * m(2.0), up));
        }
        "rt-cave" => {
            // A chamber under the ground reached by a shaft: many enclosed, open surfaces.
            let top = ground_point(game, site + east * m(30.0));
            let centre = top - up * m(10.0);
            carve_ball(game, centre, m(9.0));
            for step in 0..10 {
                carve_ball(game, top - up * m(step as f32), m(2.0));
            }
            let eye = centre - up * m(6.0);
            game.camera_override = Some(look_at(eye, centre + north * m(7.0) + up * m(1.0), up));
        }
        // Material showcase (`--scenario materials|materials-dark`, `--bench-scenario materials`):
        // a sealed chamber whose walls are ice (north), glowing ore (east), basalt (west) and
        // anorthosite (south). `materials-dark` has no flashlight, so only the ore lights the room.
        "materials" | "materials-dark" => {
            let top = ground_point(game, site + east * m(30.0));
            let centre = top - up * m(10.0);
            let (inner, outer) = (m(9.0), m(13.0));
            let ids = ["ice", "kreep_ore", "basalt", "anorthosite"]
                .map(|n| game.world.materials().id(n));
            let [Some(ice), Some(ore), Some(basalt), Some(anorthosite)] = ids else {
                anyhow::bail!("materials scenario needs ice, kreep_ore, basalt and anorthosite");
            };
            let lo = (centre - Vec3::splat(outer)).floor().as_ivec3();
            let hi = (centre + Vec3::splat(outer)).ceil().as_ivec3();
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let p = IVec3::new(x, y, z);
                        let d = p.as_vec3() + Vec3::splat(0.5) - centre;
                        let r = d.length();
                        if r < inner || r > outer {
                            continue;
                        }
                        let (n, e) = (d.dot(north), d.dot(east));
                        // North: a thin ice skin over ore, so the volume of the ice and the glow behind it show.
                        let id = if n.abs() > e.abs() {
                            if n > 0.0 { if r < inner + m(0.6) { ice } else { ore } } else { anorthosite }
                        } else if e > 0.0 { ore } else { basalt };
                        game.world.set(p, id);
                    }
                }
            }
            carve_ball(game, centre, inner);
            for step in 0..10 {
                carve_ball(game, top - up * m(step as f32), m(2.0));
            }
            game.player.noclip = true;
            game.flashlight = name == "materials";
            let eye = centre - up * m(4.5) - north * m(3.0);
            // The dark variant looks away from the ore, at the rock lit by its glow.
            let (n_look, e_look) = if name == "materials" { (8.0, 2.5) } else { (-8.0, -5.0) };
            game.camera_override = Some(look_at(eye, centre + north * m(n_look) + east * m(e_look) - up * m(1.0), up));
        }
        // Generation checks (`--scenario gen-hall|gen-dome|gen-rift|gen-grotto|gen-lava|
        // gen-skylight|gen-entrance|gen-ore-wall|gen-ice`): the camera is placed from the
        // generated world, not from the launch site.
        "gen-hall" | "gen-dome" | "gen-rift" | "gen-grotto" => {
            use vi_world::caves::ChamberKind;
            let generator = game.world.generator().clone();
            let caves = generator.caves().ok_or_else(|| anyhow::anyhow!("world has no caves"))?;
            let wanted = match name {
                "gen-hall" => ChamberKind::Hall,
                "gen-dome" => ChamberKind::Dome,
                "gen-rift" => ChamberKind::Rift,
                _ => ChamberKind::Grotto,
            };
            // The largest room of the kind; halls prefer the basalt, where columns and teeth grow.
            let (centre, _, _, _) = caves
                .rooms()
                .filter(|r| r.2 == wanted)
                .max_by(|a, b| (a.3 * if a.1 == 2 { 2.0 } else { 1.0 }).total_cmp(&(b.3 * if b.1 == 2 { 2.0 } else { 1.0 })))
                .ok_or_else(|| anyhow::anyhow!("no {wanted:?}"))?;
            let up = centre.normalize();
            let c = game.world.center();
            // Stand near the floor at one end and look along the longest open line.
            let floor = cave_floor(&generator, centre, up);
            let (dir, length) = longest_view(&generator, floor + up * m(1.6), up);
            let eye = floor + up * m(1.6) - dir * (length * 0.45).min(m(4.0));
            let lift = if wanted == ChamberKind::Dome { m(6.0) } else { m(1.0) };
            game.player.noclip = true;
            game.flashlight = true;
            game.camera_override = Some(look_at(c + eye, c + eye + dir * m(10.0) + up * lift, up));
        }
        "gen-lava" => {
            let generator = game.world.generator().clone();
            let caves = generator.caves().ok_or_else(|| anyhow::anyhow!("world has no caves"))?;
            let (point, _) = caves.lava_tube_points().nth(6).ok_or_else(|| anyhow::anyhow!("no lava tube"))?;
            let up = point.normalize();
            let floor = cave_floor(&generator, point, up);
            let eye = floor + up * m(1.6);
            let (dir, _) = longest_view(&generator, eye, up);
            let c = game.world.center();
            game.player.noclip = true;
            game.flashlight = true;
            game.camera_override = Some(look_at(c + eye, c + eye + dir * m(10.0) + up * m(0.3), up));
        }
        "gen-skylight" => {
            let generator = game.world.generator().clone();
            let caves = generator.caves().ok_or_else(|| anyhow::anyhow!("world has no caves"))?;
            let entrance = *caves
                .entrances()
                .iter()
                .find(|e| e.skylight)
                .or_else(|| caves.entrances().first())
                .ok_or_else(|| anyhow::anyhow!("no entrance"))?;
            let up = entrance.dir;
            // Walk down the shaft to the floor of the room under it.
            let surface = up * generator.surface_radius(up);
            let mut floor = surface;
            let mut open = false;
            for step in 1..4000 {
                let p = surface - up * step as f32;
                let air = generator.voxel((generator.center() + p).floor().as_ivec3()) == vi_core::AIR;
                if open && !air {
                    floor = p + up;
                    break;
                }
                open |= air;
            }
            let side = up.cross(Vec3::Y).normalize_or(Vec3::X);
            let eye = floor + up * m(1.6) + side * (entrance.radius * 2.5).max(m(5.0));
            let c = game.world.center();
            game.player.noclip = true;
            game.flashlight = true;
            game.camera_override = Some(look_at(c + eye, c + floor + up * (surface - floor).length() * 0.6, up));
        }
        "gen-entrance" => {
            let generator = game.world.generator().clone();
            let caves = generator.caves().ok_or_else(|| anyhow::anyhow!("world has no caves"))?;
            let entrance = *caves.entrances().first().ok_or_else(|| anyhow::anyhow!("no entrance"))?;
            let top = game.world.center() + entrance.dir * generator.surface_radius(entrance.dir);
            let side = entrance.dir.cross(Vec3::Y).normalize_or(Vec3::X);
            game.player.noclip = true;
            game.camera_override = Some(look_at(top + side * m(5.0) + entrance.dir * m(3.0), top - entrance.dir * m(1.0), entrance.dir));
        }
        "gen-ore-wall" => {
            let generator = game.world.generator().clone();
            let (caves, ores) = (generator.caves(), generator.ores());
            let (Some(caves), Some(ores)) = (caves, ores) else { bail!("world has no caves or ores") };
            let mut target = None;
            for (centre, _, radius) in caves.chambers_detailed() {
                if let Some(b) = ores.bodies().iter().find(|b| b.wall && b.centre.distance(centre) < radius) {
                    target = Some((centre, b.centre));
                    break;
                }
            }
            let (from, at) = target.ok_or_else(|| anyhow::anyhow!("no wall deposit"))?;
            let up = from.normalize();
            game.player.noclip = true;
            game.flashlight = true;
            let c = game.world.center();
            game.camera_override = Some(look_at(c + from - (at - from).normalize() * m(2.0), c + at, up));
        }
        "gen-ice" => {
            let generator = game.world.generator().clone();
            let ice = generator.ice().ok_or_else(|| anyhow::anyhow!("world has no ice"))?;
            let mut best = (0.0, Vec3::Y);
            for i in 0..40_000 {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / 40_000.0;
                let ring = (1.0 - y * y).sqrt();
                let d = Vec3::new(ring * (i as f32 * 2.399_963).cos(), y, ring * (i as f32 * 2.399_963).sin());
                let t = ice.thickness_at(d);
                if t > best.0 && generator.spawn_direction().dot(d) < 0.5 {
                    best = (t, d);
                }
            }
            let dir = best.1;
            let surface = game.world.center() + dir * generator.surface_radius(dir);
            // A wide funnel from the surface through the sand into the ice.
            let (top, _) = ice.span_at(dir, generator.radius() * 0.0 + 55.0).unwrap_or((60.0, 90.0));
            for step in 0..=((top + 8.0) as i32 / 3) {
                let depth = step as f32 * 3.0;
                carve_ball(game, surface - dir * depth, 14.0 + (top - depth).max(0.0) * 0.55);
            }
            let side = dir.cross(Vec3::Y).normalize_or(Vec3::X);
            game.player.noclip = true;
            game.flashlight = true;
            game.camera_override = Some(look_at(surface + side * m(4.0) - dir * m(2.0), surface - dir * (top + 6.0), dir));
        }
        "rt-horizon" => {
            // Eye 1.5 m above the basin floor looking level east at the crater rim and the sky:
            // most primary rays graze the ground and end in the far field or the sky, the worst
            // case for the hand-over between tracers. The launch pad stays out of the frame.
            let at = game.spawn.feet - north * m(20.0) + east * m(5.0) + up * m(1.5);
            game.camera_override = Some(look_at(at, game.spawn.feet + east * m(400.0) + up * m(4.0), up));
        }
        "rt-underground" => {
            // A long, narrow tunnel 14 m under the ground: the camera sits inside solid rock with
            // every ray ending on a close wall, plus a few side chambers along the bore.
            let entry = ground_point(game, site - east * m(30.0)) - up * m(14.0);
            for step in 0..40 {
                carve_ball(game, entry + north * m(step as f32), m(1.6));
            }
            for k in 1..4 {
                carve_ball(game, entry + north * m(10.0 * k as f32) + east * m(3.0), m(3.0));
            }
            let eye = entry + up * m(0.4);
            game.camera_override = Some(look_at(eye, eye + north * m(30.0), up));
        }
        "rt-destruction" => {
            // Ten blasts in a ring while sand rains onto it: the geometry keeps changing as the
            // granular simulation settles, so frame-loop runs measure the cost of edits.
            let sand = game.materials.require("anorthosite_sand")?;
            let centre = ground_cell(game, site).as_vec3();
            for k in 0..10 {
                let a = k as f32 * std::f32::consts::TAU / 10.0;
                let cell = ground_cell(game, centre + north * m(a.cos() * 12.0) + east * m(a.sin() * 12.0));
                explode(&mut game.world, cell - offset(rot, Vec3::new(0.0, 1.5, 0.0)), m(3.0), 6.0);
                spawn_blob(&mut game.world, cell + offset(rot, Vec3::new(0.0, 6.0 + k as f32, 0.0)), m(1.5) as i32, sand);
            }
            game.camera_override = Some(look_at(centre + up * m(14.0) - north * m(18.0), centre, up));
        }
        "tools" | "suction" | "suction-one" | "suction-many" | "suction-occlusion" => {
            // Every hand tool at levels I..IV in a grid: tools in rows, levels in columns.
            let regolith = game.materials.require("regolith")?;
            let tools = [Tool::Shovel, Tool::Pickaxe, Tool::Vacuum, Tool::HandDrill, Tool::Dynamite];
            let base = ground_point(game, site) + up * m(0.9) - east * m(1.4);
            for (row, &tool) in tools.iter().enumerate() {
                for level in 1..=4u8 {
                    let origin = base + east * m(0.95 * (level - 1) as f32) + north * m(1.15 * row as f32);
                    let basis = Basis { origin, right: east, up, forward: north };
                    let payload = (tool == Tool::Shovel).then(|| (u32::from(regolith), 0.7));
                    let held = HeldTool { tool, fill: 0.6, working: name.starts_with("suction") && tool == Tool::Vacuum, time: 0.2, swing: None, visual_swing: None, level, payload };
                    game.showcase.push((basis, held));
                }
            }
            if name.starts_with("suction") {
                game.showcase.retain(|(_, held)| held.tool == Tool::Vacuum && held.level == 1);
                let (basis, held) = game.showcase[0];
                let origin = basis.origin;
                let (mouth, axis) = crate::tool_model::held_mouth(basis, held);
                let sand = game.materials.require("anorthosite_sand")?;
                if name == "suction-one" || name == "suction-many" {
                    let count = if name == "suction-one" { 1 } else { 7 };
                    for i in 0..count {
                        let angle = i as f32 * 2.4;
                        let from = mouth + axis * (8.0 + i as f32 * 0.7)
                            + east * (4.0 * angle.cos()) + up * (3.0 * angle.sin());
                        game.world.fly_intake(from - Vec3::splat(0.5), mouth - Vec3::splat(0.5), sand, 40);
                    }
                }
                if name == "suction-occlusion" {
                    let center = (mouth + axis * 8.0).floor().as_ivec3();
                    for z in -2..=2 { for y in -2..=2 { for x in -2..=2 {
                        game.world.set(center + IVec3::new(x,y,z), sand);
                    } } }
                }
                // Capture different animation phases without advancing the fixed fixture.
                game.time = ticks as f32 / 60.0;
                game.camera_override = Some(look_at(origin + north * m(2.4) + east * m(1.4) + up * m(0.5), origin + north * m(1.2), up));
                return Ok(());
            }
            let middle = base + east * m(1.4) + north * m(2.3);
            game.camera_override = Some(look_at(middle - north * m(2.6) + up * m(3.2), middle, up));
        }
        "tutorial-resource-natural" => {
            game.install_launch_site();
            game.tutorial.enter(crate::tutorial::Step::Gather);
            let (origin, rotation) = game.machines.rocket_placement().unwrap();
            let v = vi_core::units::VOXELS_PER_METRE;
            let rock = game.materials.require("breccia")?;
            for center_x in [-3.0, 3.0] {
                for dx in -16_i32..=16 { for dz in -16_i32..=16 {
                    if dx * dx + dz * dz > 16 * 16 { continue; }
                    let local = Vec3::new(center_x + dx as f32 / v, 12.0, 17.0 + dz as f32 / v);
                    let from = origin + rotation * local * v;
                    if let Some(hit) = vi_world::raycast(&game.world, from, rotation * Vec3::NEG_Y, 30.0 * v) {
                        game.world.set(hit.cell, rock);
                    }
                } }
            }
            game.camera_override = Some(look_at(origin + rotation * Vec3::new(0.0, 2.0, 6.0) * v,
                origin + rotation * Vec3::new(0.0, -0.7, 20.0) * v, rotation * Vec3::Y));
        }
        "tutorial-resource" => {
            game.install_launch_site();
            game.tutorial.enter(crate::tutorial::Step::Gather);
            let (origin, rotation) = game.machines.rocket_placement().unwrap();
            let v = vi_core::units::VOXELS_PER_METRE;
            let center = (origin + rotation * Vec3::new(20.0, 10.0, 0.0) * v).round().as_ivec3();
            let rock = game.materials.require("anorthosite")?;
            let sand = game.materials.require("regolith")?;
            for y in -12..=12 { for x in -18..=18 {
                game.world.set(center + IVec3::new(x, y, 0), rock);
                if ((-14..=-4).contains(&x) && (-6..=7).contains(&y))
                    || ((4..=13).contains(&x) && (-8..=4).contains(&y)) {
                    game.world.set(center + IVec3::new(x, y, -1), sand);
                }
            } }
            game.camera_override = Some(look_at(center.as_vec3() - Vec3::Z * 45.0,
                center.as_vec3(), Vec3::Y));
        }
        "landing-intro" => {
            game.install_starting_capsule();
            game.tutorial.elapsed = 4.0;
        }
        "receiver-zones" => {
            game.install_launch_site();
            let (origin, rotation) = game.machines.rocket_placement().unwrap();
            let v = vi_core::units::VOXELS_PER_METRE;
            game.camera_override = Some(look_at(origin + rotation * Vec3::new(21.0, 12.0, -22.0) * v,
                origin + rotation * Vec3::new(0.0, 0.0, 0.0) * v, rotation * Vec3::Y));
        }
        "intake-funnel" => {
            game.install_launch_site();
            let (origin, rotation) = game.machines.rocket_placement().unwrap();
            let v = vi_core::units::VOXELS_PER_METRE;
            let hull = (origin + rotation * Vec3::Y * (1.5 * v)).floor().as_ivec3();
            let source = origin + rotation * Vec3::new(0.0, 0.6, 2.5) * v;
            let receiver = game.machines.rocket_receiver_at(hull, source).unwrap();
            let material = game.materials.require("regolith")?;
            for dx in [-3.0, 0.0, 3.0] {
                game.world.fly_rocket_intake(source + rotation * Vec3::X * dx, receiver - Vec3::splat(0.5), material, 40);
            }
            game.camera_override = Some(look_at(origin + rotation * Vec3::new(2.6, 1.5, 3.2) * v,
                origin + rotation * Vec3::new(0.0, 0.6, 1.4) * v, rotation * Vec3::Y));
        }
        "rewards" => {
            game.install_launch_site();
            let mut campaign = game.machines.campaign().clone();
            campaign.offers = vec![vi_machines::Reward::Pickaxe, vi_machines::Reward::Backpack,
                vi_machines::Reward::Jetpack, vi_machines::Reward::Building(MachineKind::Container)];
            campaign.selected_offers = vec![0, 1, 2, 3];
            campaign.deliver_selected(0);
            game.machines.set_campaign(campaign);
            for _ in 0..45 { game.tick(ToolInput::default()); }
            let (origin, rotation) = game.machines.rocket_placement().unwrap();
            let v = vi_core::units::VOXELS_PER_METRE;
            game.camera_override = Some(look_at(origin + rotation * Vec3::new(3.3, 2.2, 3.5) * v,
                origin + rotation * Vec3::new(0.0, 0.4, 1.1) * v, rotation * Vec3::Y));
        }
        "quota-full" | "quota-countdown" => {
            game.install_launch_site();
            game.machines.set_quota_voxels(2);
            let mut campaign = game.machines.campaign().clone();
            campaign.refresh_offers(19);
            game.machines.set_campaign(campaign);
            let (origin, rotation) = game.machines.rocket_placement().unwrap();
            let v = vi_core::units::VOXELS_PER_METRE;
            let hull = (origin + rotation * Vec3::Y * (1.5 * v)).floor().as_ivec3();
            for requirement in game.machines.rocket().unwrap().requirements {
                game.machines.load_rocket_at(game.world.materials(), hull, requirement.material, requirement.required);
            }
            if name == "quota-countdown" {
                game.machines.toggle_reward(0);
                game.machines.toggle_reward(1);
                for _ in 0..62 { game.tick(ToolInput::default()); }
            }
            game.camera_override = Some(look_at(origin + rotation * Vec3::new(0.0, 5.4, 8.0) * v,
                origin + rotation * Vec3::new(0.0, 5.4, 0.0) * v, rotation * Vec3::Y));
        }
        "hammer" => {
            game.install_launch_site();
            game.tools.tool = Tool::Pickaxe;
        }
        "menu" => {
            // The rocket card menu over the launch site, with the first two cards picked.
            game.install_launch_site();
            game.rocket_menu_open = true;
            game.queue_reward_toggle(0);
            game.queue_reward_toggle(1);
        }
        "meteor-sky" => {
            let landing = ground_point(game, site);
            let start = landing + (up * 37.0 - east * 30.0) / v;
            game.meteors.spawn_towards(1, start, landing - start, &game.world);
            let camera = landing + up * m(1.7) - north * m(95.0);
            game.camera_override = Some(look_at(camera, start, up));
        }
        "asteroid" | "meteor" => {
            // Asteroid in flight towards the ground; `--ticks` advances it until impact.
            let c = ground_point(game, site);
            let start = c + up * m(2.0) - north * m(0.8);
            let direction = -up * 0.9 + north * 0.1;
            game.meteors.spawn_towards(1, start, direction, &game.world);
            game.camera_override = Some(look_at(start - east * m(1.6) + up * m(0.2), start, up));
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
        "shovel-full" | "shovel-half" => {
            // Shovel in hand with a load on the blade; `--pitch -30` shows the dish from above.
            let sand = game.materials.require("anorthosite_sand")?;
            let share = if name == "shovel-full" { 1.0 } else { 0.5 };
            game.tools.select(Tool::Shovel);
            let amount = (game.tools.shovel_capacity() as f32 * share) as u32;
            game.tools.shovel_load.insert(sand, amount.max(1));
        }
        #[cfg(any())] // Retained for adaptation.
        "chain" => {
            // Drill rig -> belts north, a corner, belts east with an open end.
            let drill_at = ground_point(game, site);
            let drill = place(game, Placement::new(MachineKind::Drill, drill_at, rot))?;
            let (corner, rot) = belts_from(game, drill, 8)?;
            row(game, MachineKind::Conveyor, corner, rot, IVec3::X, 6)?;
            let end = block_from(corner, rot, Vec3::X, 6.0);
            let mid = (drill_at + end) * 0.5;
            game.camera_override = Some(look_at(mid + up * m(8.0) - east * m(9.0) - north * m(6.0), mid + up * m(1.5), up));
        }
        #[cfg(any())] // Retained for adaptation.
        "pit" => {
            // Sandustry-style quarry: rubble at the bottom is lifted out by an elevator, then a
            // belt carries it away and spills it.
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
            belts_from(game, elevator, 16)?;
            let focus = rim.as_vec3() + north * m(3.0) - up * m(2.0);
            game.camera_override = Some(look_at(focus + up * m(9.0) + east * m(10.0) - north * m(6.0), focus, up));
        }
        #[cfg(any())] // Retained for adaptation.
        "factory-legacy" => {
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
        // The launch site as play starts there; `launch` sends the rocket off at once, so
        // `--ticks` picks the moment of the flight to capture.
        "rocket" | "launch" => {
            game.install_launch_site();
            if name == "launch" {
                game.debug_send_rocket();
            }
        }
        // A full tier-IV vacuum portion thrown at the ground in front of the player; `--ticks`
        // picks the moment of flight, impact or settling to capture.
        "vacuum-ball" => {
            let sand = game.materials.require("regolith")?;
            let ground = ground_cell(game, site).as_vec3() + Vec3::splat(0.5);
            let count = std::env::var("VI_BALL_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(1200u32);
            let radius = game.world.sand_ball_radius(count);
            let env = |name: &str, default: f32| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
            let start = ground + up * (radius + m(env("VI_BALL_HEIGHT_M", 1.0))) - north * m(1.0);
            let still = env("VI_BALL_STILL", 0.0) > 0.0;
            let velocity = if still { Vec3::ZERO } else { (north * 0.8 - up * 0.2).normalize() * 4.0 };
            anyhow::ensure!(game.world.launch_sand_ball(start, sand, count, velocity), "ball does not fit");
            // A 3-voxel cube of rock beside the impact: the scale to judge the fragments' size by.
            let basalt = game.materials.require("basalt")?;
            // A hovering ball gets its reference cube at its own depth, beside it.
            let corner = if still { (start + east * (radius + 6.0) - Vec3::splat(1.5)).floor().as_ivec3() } else { (ground + east * m(1.2)).floor().as_ivec3() };
            for z in 0..3 { for y in 0..3 { for x in 0..3 { game.world.set(corner + IVec3::new(x, y, z), basalt); } } }
            let (back, height) = (env("VI_BALL_BACK_M", 2.6), env("VI_BALL_UP_M", 1.6));
            let target = if still { start } else { ground + north * m(0.4) };
            game.camera_override = Some(look_at(ground - north * m(back) + up * m(height), target, up));
        }
        other => bail!("unknown scenario '{other}' (vacuum-ball, cataclysm, explode, dig, chain, pit, factory, visual, dismantle, rocket, launch, rt-surface, rt-horizon, rt-cave, rt-underground, rt-destruction)"),
    }

    if game.cataclysm.is_some() {
        for _ in 0..ticks { game.tick(ToolInput::default()); }
        log::info!("cataclysm: cinematic time {:.2} s; granular simulation disabled", game.time);
        return Ok(());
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
        timings.moves_total += game.sim.stats.moves;
        timings.processed_chunks += game.sim.stats.processed_bricks as u64;
        timings.processed_machines += game.machines.stats.processed as u64;
        timings.deferred_machines_peak = timings.deferred_machines_peak.max(game.machines.stats.deferred);
    }
    timings.report(name, game);
    for line in game.machines.describe_all(&game.world).iter().take(40) {
        log::info!("  {line}");
    }
    log_moon("now", &game.moon_report());
    Ok(())
}

/// Empties every voxel inside a ball, as if quarried; the mass ledger sees each one go.
/// Floor under a point inside a cave: the last open voxel before rock, straight down.
fn cave_floor(generator: &vi_world::Generator, from: Vec3, up: Vec3) -> Vec3 {
    let mut p = from;
    for _ in 0..2000 {
        let next = p - up;
        if generator.voxel((generator.center() + next).floor().as_ivec3()) != vi_core::AIR {
            break;
        }
        p = next;
    }
    p
}

/// Horizontal direction (of 24) with the longest open run from `eye`, and that run, voxels.
fn longest_view(generator: &vi_world::Generator, eye: Vec3, up: Vec3) -> (Vec3, f32) {
    let u = up.cross(Vec3::Y).normalize_or(Vec3::X);
    let v = up.cross(u);
    let mut best = (u, 0.0);
    for k in 0..24 {
        let angle = k as f32 * std::f32::consts::TAU / 24.0;
        let dir = u * angle.cos() + v * angle.sin();
        let mut length = 0.0;
        while length < 3000.0 && generator.voxel((generator.center() + eye + dir * length).floor().as_ivec3()) == vi_core::AIR {
            length += 2.0;
        }
        if length > best.1 {
            best = (dir, length);
        }
    }
    best
}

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
    fn industrial_factory_builds_scaled_lines_and_delivers_ore() {
        let mut game = Game::new(load_config(1280), load_materials()).unwrap();
        let receivers = build_industrial_factory(&mut game, 2).unwrap();
        let ore = game.world.materials().require("regolith").unwrap();
        assert_eq!(receivers.len(), 32);
        assert_eq!(game.machines.rails().sections().len(), receivers.len());
        assert_eq!(game.machines.rails().carts().len(), receivers.len());
        for _ in 0..360 { game.machines.tick(&mut game.world); }
        let active_drills = game.machines.drill_placements().filter(|(_, _, depth, _)| *depth > 0.0).count();
        assert!(active_drills > 0, "the industrial stress scene must change terrain");
        let compressed = game.world.materials().compressed(ore).unwrap();
        for (index, receiver) in receivers.into_iter().enumerate() {
            let product = if index % 4 == 0 { compressed } else { ore };
            assert!(game.machines.inventory_take(receiver, product, u32::MAX) > 0,
                "receiver {receiver} produced or received no cargo");
        }
    }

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
