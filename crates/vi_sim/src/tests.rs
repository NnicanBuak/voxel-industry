use glam::{IVec3, Vec3};
use vi_core::AIR;
use vi_world::test_util::small_world;
use vi_world::World;

use super::*;

/// Drops a ball of regolith above the surface along +Y and returns the voxels it occupied.
fn drop_blob(world: &mut World, height: f32, radius: i32) -> Vec<IVec3> {
    let regolith = world.materials().require("regolith").unwrap();
    let surface = world.generator().surface_radius(Vec3::Y);
    let c = (world.center() + Vec3::Y * (surface + height)).as_ivec3();
    let mut cells = Vec::new();
    for z in -radius..=radius {
        for y in -radius..=radius {
            for x in -radius..=radius {
                let o = IVec3::new(x, y, z);
                if o.length_squared() <= radius * radius && world.get(c + o) == AIR {
                    world.set(c + o, regolith);
                    cells.push(c + o);
                }
            }
        }
    }
    cells
}

/// Counts voxels of each material inside a box around the blob.
fn census(world: &World, around: IVec3, extent: i32) -> Vec<u32> {
    let mut counts = vec![0u32; 256];
    for z in -extent..=extent {
        for y in -extent..=extent {
            for x in -extent..=extent {
                counts[world.get(around + IVec3::new(x, y, z)) as usize] += 1;
            }
        }
    }
    counts
}

fn run(world: &mut World, sim: &mut GranularSim, ticks: u32) {
    for _ in 0..ticks {
        sim.step(world);
    }
}

#[test]
fn falling_blob_conserves_mass_and_settles_lower() {
    let mut world = small_world(96);
    let cells = drop_blob(&mut world, 20.0, 5);
    let center_cell = cells[cells.len() / 2];
    let before = census(&world, center_cell, 40);
    // Highest regolith voxel in the region: the blob top before, the pile top after.
    let top = |w: &World| {
        let regolith = w.materials().require("regolith").unwrap();
        let mut best = 0.0f32;
        for z in -40..=40 {
            for y in -40..=40 {
                for x in -40..=40 {
                    let p = center_cell + IVec3::new(x, y, z);
                    if w.get(p) == regolith {
                        best = best.max((p.as_vec3() - w.center()).length());
                    }
                }
            }
        }
        best
    };
    let top_before = top(&world);

    let mut sim = GranularSim::new(&world);
    run(&mut world, &mut sim, 300);

    let after = census(&world, center_cell, 40);
    assert_eq!(before, after, "material counts changed");
    let top_after = top(&world);
    assert!(top_after < top_before - 15.0, "blob did not fall: {top_before} -> {top_after}");
}

#[test]
fn pile_falls_asleep() {
    let mut world = small_world(96);
    drop_blob(&mut world, 10.0, 4);
    let mut sim = GranularSim::new(&world);
    run(&mut world, &mut sim, 600);
    assert_eq!(sim.active_chunks().len(), 0, "chunks still awake: {:?}", sim.stats);
}

#[test]
fn parallel_result_matches_single_thread() {
    let simulate = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let mut world = small_world(96);
            let cells = drop_blob(&mut world, 12.0, 6);
            let mut sim = GranularSim::new(&world);
            run(&mut world, &mut sim, 120);
            census_cells(&world, cells[0], 30)
        })
    };
    assert_eq!(simulate(1), simulate(8));
}

fn census_cells(world: &World, around: IVec3, extent: i32) -> Vec<u8> {
    let mut out = Vec::new();
    for z in -extent..=extent {
        for y in -extent..=extent {
            for x in -extent..=extent {
                out.push(world.get(around + IVec3::new(x, y, z)));
            }
        }
    }
    out
}

#[test]
fn undisturbed_world_stays_asleep() {
    let mut world = small_world(96);
    let mut sim = GranularSim::new(&world);
    run(&mut world, &mut sim, 5);
    assert_eq!(sim.active_chunks().len(), 0);
}

/// Mean position of all regolith in a box around `around`.
fn regolith_centroid(world: &World, around: IVec3, extent: i32) -> Vec3 {
    let regolith = world.materials().require("regolith").unwrap();
    let (mut sum, mut n) = (Vec3::ZERO, 0.0);
    for z in -extent..=extent {
        for y in -extent..=extent {
            for x in -extent..=extent {
                let p = around + IVec3::new(x, y, z);
                if world.get(p) == regolith {
                    sum += p.as_vec3();
                    n += 1.0;
                }
            }
        }
    }
    sum / n
}

/// Height of the blob's centroid above its starting point after `ticks`, voxels (positive = fell).
fn fall_distance(world: &mut World, ticks: u32) -> f32 {
    let cells = drop_blob(world, 40.0, 4);
    let start = cells[cells.len() / 2];
    let before = regolith_centroid(world, start, 30);
    let mut sim = GranularSim::new(world);
    run(world, &mut sim, ticks);
    (before - regolith_centroid(world, start, 30)).dot(Vec3::Y)
}

#[test]
fn rubble_settles_slower_when_the_moon_has_lost_its_pull() {
    let mut normal = small_world(96);
    let fast = fall_distance(&mut normal, 30);

    let mut hollow = small_world(96);
    let mass = hollow.body().intact_mass_kg();
    let center = hollow.center();
    hollow.body_mut().add_mass(center, -mass);
    hollow.body_mut().tick(0.0);
    let probe = center + Vec3::Y * 136.0;
    assert!(hollow.gravity_at(probe).length() < 0.4 * 1.62, "test setup: gravity not weak enough");
    let slow = fall_distance(&mut hollow, 30);

    assert!(fast > 10.0, "normal blob only fell {fast}");
    assert!(slow < fast * 0.75, "weak gravity should slow the fall: {slow} vs {fast}");
}

#[test]
fn artificial_gravity_redirects_falling_rubble() {
    let mut world = small_world(96);
    let cells = drop_blob(&mut world, 40.0, 4);
    let start = cells[cells.len() / 2];
    let before = regolith_centroid(&world, start, 30);
    // A strong generator whose pull points along +X, centred on the blob.
    world.body_mut().set_generators(vec![vi_moon::GravityGenerator {
        center: start.as_vec3(),
        down: Vec3::X,
        radius: 60.0,
        strength: 16.0,
    }]);
    let mut sim = GranularSim::new(&world);
    run(&mut world, &mut sim, 30);
    let moved = regolith_centroid(&world, start, 30) - before;
    assert!(moved.x > 5.0, "blob did not follow the generator: {moved:?}");
    assert!(moved.x > moved.y.abs() * 3.0, "generator should dominate: {moved:?}");
}
