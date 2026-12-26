//! The moon's physical body inside a simulation tick: gravity sources, mass held outside the
//! voxel grid, shipping cargo off the moon. Shared by the inline tick and the worker thread, so
//! both drive the body identically.

use glam::Vec3;
use vi_machines::MachineSystem;
use vi_moon::Cargo;
use vi_world::VoxelWorld;

use crate::tools::Toolbelt;

/// Pushes machine-side facts into the moon's physics and advances its rotation by `dt` seconds.
/// `position` is where the player stands (world voxels): the backpack's mass sits there.
pub(crate) fn step_body(
    world: &mut VoxelWorld,
    machines: &MachineSystem,
    tools: &Toolbelt,
    position: Vec3,
    generator_revision: &mut u64,
    dt: f32,
) {
    step_body_for_actors(world, machines, std::iter::once((tools, position)), generator_revision, dt);
}

/// One shared body update with all players' conserved material at their
/// respective positions, in canonical actor order. Retired inventories may
/// remain at their last position until persisted or explicitly handed off.
pub(crate) fn step_body_for_actors<'a>(
    world: &mut VoxelWorld,
    machines: &MachineSystem,
    actors: impl IntoIterator<Item = (&'a Toolbelt, Vec3)>,
    generator_revision: &mut u64,
    dt: f32,
) {
    if *generator_revision != machines.generator_revision() {
        *generator_revision = machines.generator_revision();
        let new = machines.gravity_sources();
        world.body_mut().set_generators(new);
    }
    refresh_cargo(world, machines, actors);
    let rules = world.rules();
    if rules.day_night_cycle {
        if let Some(seconds) = rules.day_length_s { world.body_mut().tick_with_day_length(dt, seconds); }
        else { world.body_mut().tick(dt); }
    } else {
        world.body_mut().refresh();
    }
}

/// Mass held outside the voxel grid still belongs to the moon: machine buffers, a rocket on
/// its pad, the backpack, grains that are in flight.
fn refresh_cargo<'a>(world: &mut VoxelWorld, machines: &MachineSystem, actors: impl IntoIterator<Item = (&'a Toolbelt, Vec3)>) {
    let mut cargo = machines.cargo(world.materials());
    for (tools, position) in actors {
        let kg = tools.backpack_mass_kg(world);
        if kg > 0.0 {
            cargo.push(Cargo { position, mass_kg: kg });
        }
        if let Some(position) = tools.drone.position {
            let voxel = (world.body().voxel_m() as f64).powi(3);
            let mass_kg: f64 = tools.drone.inventory.iter().map(|(&id, &count)| vi_moon::MassProfile::kg(voxel * count as f64, world.materials().get(id).density)).sum();
            if mass_kg > 0.0 { cargo.push(Cargo { position, mass_kg }); }
        }
    }
    cargo.extend(world.debris_cargo());
    world.body_mut().set_cargo(cargo);
}

/// Test aid: ships off `fraction` of the intact moon's mass without touching the voxels, taken
/// evenly from the eight octants so gravity stays symmetric.
pub(crate) fn ship_fraction(world: &mut VoxelWorld, fraction: f64) {
    let body = world.body_mut();
    let kg = fraction * body.intact_mass_kg();
    let center = body.center();
    let reach = 0.3 * body.mean_radius();
    for i in 0..8 {
        let sign = Vec3::new(
            if i & 1 == 0 { 1.0 } else { -1.0 },
            if i & 2 == 0 { 1.0 } else { -1.0 },
            if i & 4 == 0 { 1.0 } else { -1.0 },
        );
        let at = center + sign * reach;
        body.add_mass(at, -kg / 8.0);
        body.ship(Cargo { position: at, mass_kg: kg / 8.0 }, Vec3::ZERO);
    }
    body.tick(0.0);
}
