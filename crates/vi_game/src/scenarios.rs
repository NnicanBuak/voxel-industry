//! Scripted setups for offscreen verification (`--scenario`).

use anyhow::{bail, Context, Result};
use glam::{IVec3, Quat, Vec3};
use vi_core::AIR;
use vi_machines::{explode, gravity_rotation, BeltSpec, MachineKind, Placement};
use vi_render::Camera;

use crate::game::Game;
use crate::tools::{spawn_blob, ToolInput};

/// Air cell resting on the ground in the column through `p` along local up.
fn ground_cell(game: &Game, p: Vec3) -> IVec3 {
    let up = game.world.up_at(p);
    let mut q = p + up * 60.0;
    for _ in 0..240 {
        let below = (q - up).floor().as_ivec3();
        if game.world.get(below) != AIR {
            return q.floor().as_ivec3();
        }
        q -= up;
    }
    q.floor().as_ivec3()
}

fn look_at(position: Vec3, target: Vec3, up: Vec3) -> Camera {
    Camera { position, forward: (target - position).normalize(), up, fov_y: 70f32.to_radians() }
}

/// Builds the named scenario and runs `ticks` simulation ticks.
pub fn run(game: &mut Game, name: &str, ticks: u32) -> Result<()> {
    let v = game.config.voxel_size_m;
    // Metres to voxels.
    let m = |metres: f32| metres / v;
    let frame = game.spawn.frame;
    let site = game.spawn.feet + frame.north * m(9.0);
    let up = frame.up;
    let north = frame.north;
    let east = frame.east;
    let rot = gravity_rotation(up, north, 15f32.to_radians());
    let offset = |rot: Quat, local_m: Vec3| (rot * (local_m / v)).round().as_ivec3();

    match name {
        "explode" => {
            let c = ground_cell(game, site);
            explode(&mut game.world, &mut game.debris, c - offset(rot, Vec3::new(0.0, 1.0, 0.0)), m(3.0), 6.0);
            explode(&mut game.world, &mut game.debris, c - offset(rot, Vec3::new(0.0, 3.5, -1.5)), m(3.0), 6.0);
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
            // Drill rig → belt curving to the side → hopper.
            let drill_anchor = ground_cell(game, site);
            let drill = game.machines.place(&mut game.world, Placement::new(MachineKind::Drill, drill_anchor, rot)).ok().context("place drill")?;
            let hopper_site = drill_anchor.as_vec3() + north * m(6.0) + east * m(3.0);
            let hopper_anchor = ground_cell(game, hopper_site);
            let hopper_rot = gravity_rotation(game.world.up_at(hopper_anchor.as_vec3()), east, 15f32.to_radians());
            let hopper = game
                .machines
                .place(&mut game.world, Placement::new(MachineKind::Hopper, hopper_anchor, hopper_rot))
                .ok()
                .context("place hopper")?;
            belt_between(game, drill, hopper)?;
            let mid = (drill_anchor.as_vec3() + hopper_anchor.as_vec3()) * 0.5;
            game.camera_override = Some(look_at(mid + up * m(6.0) - east * m(4.0) - north * m(5.0), mid, up));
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
            let floor = rim - offset(rot, Vec3::new(0.0, depth, 0.0));
            // Break the lower walls into rubble; it slumps onto the pit floor.
            for k in 0..6 {
                let a = k as f32 * std::f32::consts::TAU / 6.0;
                let local = Vec3::new(a.cos() * 3.5, 1.5 - depth, a.sin() * 3.5);
                explode(&mut game.world, &mut game.debris, rim + offset(rot, local), m(1.8), 6.0);
            }
            let mut lift = Placement::new(MachineKind::Elevator, floor, rot);
            lift.length_m = depth + 0.5;
            let elevator = game.machines.place(&mut game.world, lift).ok().context("place elevator")?;
            let hopper_anchor = ground_cell(game, rim.as_vec3() + north * m(9.0));
            let hopper = game
                .machines
                .place(&mut game.world, Placement::new(MachineKind::Hopper, hopper_anchor, rot))
                .ok()
                .context("place hopper")?;
            belt_between(game, elevator, hopper)?;
            let focus = rim.as_vec3() + north * m(3.0) - up * m(2.0);
            game.camera_override = Some(look_at(focus + up * m(9.0) + east * m(10.0) - north * m(6.0), focus, up));
        }
        "dismantle" => {
            // Quarry a large pit out of one flank and ship the rock off-world: gravity weakens
            // and leans, the spin changes, a blast now throws rubble much farther.
            let before = game.moon_report();
            let radius = game.world.radius();
            let pit_radius = (radius * 0.42).min(140.0);
            let flank = (east * 0.7 + north * 0.3).normalize();
            let pit = game.world.center() + flank * (radius - pit_radius * 0.55);
            let before_kg = game.world.body().mass_kg();
            carve_ball(game, pit, pit_radius);
            game.world.body_mut().tick(0.0);
            let removed_kg = before_kg - game.world.body().mass_kg();
            let launch = game.world.center() + flank * radius;
            game.world.body_mut().ship(vi_moon::Cargo { position: launch, mass_kg: removed_kg }, Vec3::ZERO);
            game.world.body_mut().tick(0.0);
            log::info!(
                "dismantle: pit radius {:.0} m, shipped {:.0} t ({:.2}% of the moon)",
                pit_radius * v,
                removed_kg / 1000.0,
                removed_kg / game.world.body().intact_mass_kg() * 100.0
            );
            log_moon("before", &before);
            let c = game.world.center();
            game.camera_override = Some(look_at(c + (flank + up * 0.4).normalize() * game.world.radius() * 2.6, c, north));
        }
        other => bail!("unknown scenario '{other}' (explode, dig, chain, pit, dismantle)"),
    }

    let mut tick_ms = 0.0f32;
    let mut peak_ms = 0.0f32;
    let mut peak_active = 0;
    for _ in 0..ticks {
        game.tick(ToolInput::default());
        tick_ms += game.sim.stats.tick_ms;
        peak_ms = peak_ms.max(game.sim.stats.tick_ms);
        peak_active = peak_active.max(game.sim.stats.active_chunks);
    }
    if ticks > 0 {
        log::info!(
            "scenario '{name}': {ticks} ticks, sim avg {:.2} ms, peak {:.2} ms, peak active chunks {peak_active}, now active {}",
            tick_ms / ticks as f32,
            peak_ms,
            game.sim.stats.active_chunks
        );
    }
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

/// Lays a belt from `source`'s free output port to the nearest free input port of `sink`.
fn belt_between(game: &mut Game, source: u32, sink: u32) -> Result<()> {
    let out = game.machines.ports(true).into_iter().find(|p| p.machine == source).context("source has no free output")?;
    let input = game
        .machines
        .ports(false)
        .into_iter()
        .filter(|p| p.machine == sink)
        .min_by(|a, b| a.position.distance(out.position).total_cmp(&b.position.distance(out.position)))
        .context("sink has no input")?;
    let spec = BeltSpec {
        start: out.position,
        start_dir: out.direction,
        end: input.position,
        end_dir: input.direction,
        source: Some(source),
        sink: Some(sink),
    };
    if let Err(e) = game.machines.place(&mut game.world, Placement::belt(spec)) {
        bail!("failed to place belt: {e:?}");
    }
    Ok(())
}
