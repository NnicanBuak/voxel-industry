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

#[test]
fn moves_are_recorded_as_one_tick_flights() {
    let mut world = small_world(96);
    drop_blob(&mut world, 12.0, 3);
    let mut sim = GranularSim::new(&world);
    sim.step(&mut world);
    assert!(!world.flights().is_empty());
    assert!(world.flights().iter().all(|f| f.duration == 1 && f.age == 0 && !f.in_transit));
    for f in world.flights() {
        assert_eq!(world.get(f.to), f.material, "destination already holds the voxel");
    }
}

#[test]
fn ejecta_lands_after_its_duration() {
    let mut world = small_world(96);
    let regolith = world.materials().require("regolith").unwrap();
    let surface = world.generator().surface_radius(Vec3::Y);
    let to = (world.center() + Vec3::Y * (surface + 3.0)).as_ivec3();
    assert_eq!(world.get(to), AIR);
    world.launch(to + IVec3::Y * 4, to, regolith, 5, Vec3::Y * 8.0);
    let mut sim = GranularSim::new(&world);
    for _ in 0..4 {
        sim.step(&mut world);
        assert_eq!(world.get(to), AIR, "landed early");
    }
    sim.step(&mut world);
    assert!(world.flights().iter().all(|f| !f.in_transit));
    let census: u32 = (-1..=8).map(|y| (world.get(to + IVec3::Y * y) == regolith) as u32).sum();
    assert_eq!(census, 1, "ejecta not deposited exactly once");
}
