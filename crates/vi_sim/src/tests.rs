use glam::{IVec3, Vec3};
use vi_core::{OrientedBox, AIR};
use vi_world::test_util::{moon_world, small_world};
use vi_world::{Chunk, VoxelWorld};

use super::*;

/// Drops a ball of regolith above the surface along +Y and returns the voxels it occupied.
fn drop_blob(world: &mut VoxelWorld, height: f32, radius: i32) -> Vec<IVec3> {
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
fn census(world: &VoxelWorld, around: IVec3, extent: i32) -> Vec<u32> {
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

fn run(world: &mut VoxelWorld, sim: &mut GranularSim, ticks: u32) {
    for _ in 0..ticks {
        sim.step(world);
    }
}

fn sky_point(world: &VoxelWorld) -> IVec3 {
    let c = world.center().as_ivec3();
    IVec3::new(c.x - 44, world.size_voxels() - 28, c.z + 4)
}

#[test]
fn player_shape_is_a_solid_target_for_grains() {
    let world = small_world(96);
    let sim = GranularSim::new(&world);
    let cell = IVec3::new(12, 12, 12);
    let shape = OrientedBox {
        center: cell.as_vec3() + Vec3::splat(0.5),
        axes: [Vec3::X, Vec3::Y, Vec3::Z],
        half: Vec3::splat(1.0),
    };
    let obstacles = [CollisionShape::Box(shape)];
    let mut outcome = Outcome::default();
    let context = ChunkCtx {
        sim: &sim,
        world: &world,
        body: world.body(),
        origin: IVec3::ZERO,
        center: world.center(),
        deviation: Vec3::ZERO,
        generators: Vec::new(),
        obstacles: &obstacles,
        fall_line: FallLine::new(Vec3::NEG_Y),
        moved: [0; 512],
        production: false,
        pending: FastSet::default(),
        out: &mut outcome,
    };
    assert_eq!(context.read(&Chunk::Uniform(AIR), cell), BLOCKED);
}

#[test]
fn hard_landing_pressure_launches_grains_from_the_loaded_foot() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let surface = world.generator().surface_radius(Vec3::Y);
    let from = (world.center() + Vec3::Y * (surface + 10.0)).as_ivec3();
    assert!(world.set(from, sand));
    // Support the sole centre on rock; the adjacent black tread stripe presses the sand.
    let rock = world.materials().require("anorthosite").unwrap();
    world.set(from - IVec3::X * 2, rock);
    let before = world.grain_count();
    let sim = GranularSim::new(&world);
    let capsule = vi_core::OrientedCapsule {
        center: from.as_vec3() + Vec3::new(0.5, 9.2, 1.0),
        axis: Vec3::Y, radius: 3.0, half_segment: 5.0,
    };
    let moved = sim.apply_capsule_pressure(&mut world, capsule, Vec3::NEG_Z,
        FootPressure { mass_kg: 100.0, load_factor: 1.0, impact_speed_m_s: 4.0, feet: 3 });

    assert_eq!(moved, 1, "only the loaded foot's grain should move");
    assert_eq!(world.get(from), AIR);
    assert_eq!(
        world.grain_count(),
        before + moved as usize,
        "pressure must conserve the sand"
    );
    assert_eq!(world.debris_stats().lost, 0);
}

#[test]
fn falling_blob_conserves_mass_and_settles_lower() {
    let mut world = small_world(96);
    let cells = drop_blob(&mut world, 20.0, 5);
    let center_cell = cells[cells.len() / 2];
    let before = census(&world, center_cell, 40);
    // Highest regolith voxel in the region: the blob top before, the pile top after.
    let top = |w: &VoxelWorld| {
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
    assert!(
        top_after < top_before - 15.0,
        "blob did not fall: {top_before} -> {top_after}"
    );
}

#[test]
fn pile_falls_asleep() {
    let mut world = small_world(96);
    drop_blob(&mut world, 10.0, 4);
    let mut sim = GranularSim::new(&world);
    run(&mut world, &mut sim, 600);
    assert_eq!(
        sim.active_chunks().len(),
        0,
        "chunks still awake: {:?}",
        sim.stats
    );
}

#[test]
fn parallel_result_matches_single_thread() {
    let simulate = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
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

fn census_cells(world: &VoxelWorld, around: IVec3, extent: i32) -> Vec<u8> {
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
fn a_voxel_edit_wakes_only_touching_bricks() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let origin = IVec3::new(96, 224, 128);
    world.set(origin + IVec3::splat(4), sand);
    let wakes = world.drain_wake_bricks();
    assert_eq!(
        wakes,
        vec![(
            world.chunk_index(VoxelWorld::chunk_of(origin)).unwrap() as u32,
            1
        )]
    );

    world.set(origin + IVec3::splat(7), sand);
    let wakes = world.drain_wake_bricks();
    let expected = [0, 1, 4, 5, 16, 17, 20, 21]
        .into_iter()
        .fold(0u64, |mask, b| mask | (1 << b));
    assert_eq!(wakes.len(), 1);
    assert_eq!(
        wakes[0].1, expected,
        "brick corner must wake all touching neighbours"
    );

    world.set(origin + IVec3::splat(31), sand);
    let wakes = world.drain_wake_bricks();
    assert_eq!(wakes.len(), 8, "chunk corner must reach eight chunks");
    assert!(wakes.iter().all(|(_, mask)| mask.count_ones() == 1));
}

#[test]
fn a_budget_prioritizes_nearby_work_and_eventually_serves_distant_work() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let near = sky_point(&world);
    let far = near + IVec3::X * 96;
    world.set(near, sand);
    world.set(far, sand);
    let mut sim = GranularSim::new(&world);
    let budget = SimBudget {
        max_bricks: 1,
    };
    sim.step_budgeted(&mut world, near.as_vec3(), budget);
    assert_eq!(world.get(near), AIR, "nearby grain should move first");
    assert_eq!(world.get(far), sand, "distant grain should initially wait");
    assert_eq!(sim.stats.processed_bricks, 1);
    assert_eq!(sim.stats.deferred_bricks, 1);
    assert!(sim.stats.budget_exhausted);

    for _ in 0..30 {
        sim.step_budgeted(&mut world, near.as_vec3(), budget);
        assert!(sim.stats.processed_bricks <= 1);
        if world.get(far) == AIR {
            return;
        }
    }
    panic!("distant work starved despite increasing age");
}

#[test]
fn simulation_area_filters_individual_activity_cells_and_keeps_their_timers() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let near = sky_point(&world);
    let far = near + IVec3::X * 8;
    assert_eq!(VoxelWorld::chunk_of(near), VoxelWorld::chunk_of(far));
    world.set(near, sand);
    world.set(far, sand);
    let before = census(&world, near, 20);
    let mut sim = GranularSim::new(&world);
    sim.set_simulation_area(&world, near.as_vec3(), 1.0);
    for _ in 0..SLEEP_TICKS * 3 {
        sim.step(&mut world);
        assert_eq!(world.get(far), sand, "an excluded activity cell must not run");
        let i = world.chunk_index(VoxelWorld::chunk_of(far)).unwrap() as u32;
        let local = far & IVec3::splat(CHUNK_SIZE - 1);
        let b = vi_world::chunk::brick_index(local.x, local.y, local.z);
        assert_eq!(sim.activity[&i].ttl[b], SLEEP_TICKS);
        assert!(sim.stats.frozen_bricks > 0);
        assert_eq!(sim.stats.deferred_bricks, 0, "frozen work does not consume a budget");
    }
    assert_eq!(world.get(near), AIR);
    sim.set_simulation_area(&world, far.as_vec3(), 1.0);
    sim.step(&mut world);
    assert_eq!(world.get(far), AIR, "entering an area must resume its saved work");
    assert_eq!(before, census(&world, near, 20), "all materials must be conserved");
}

#[test]
fn moving_player_area_resumes_saved_edits_without_catch_up() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let p = sky_point(&world);
    let mut sim = GranularSim::new(&world);
    let focus = p.as_vec3() + Vec3::X * 1024.0;
    sim.set_simulation_area(&world, focus, 1.0);
    // New edits outside an already configured area must also stay frozen.
    world.set(p, sand);
    sim.step(&mut world);
    assert_eq!(world.get(p), sand);
    assert!(sim.active_chunks().is_empty());
    sim.set_simulation_area(&world, p.as_vec3(), 16.0);
    sim.step(&mut world);
    assert_eq!(world.get(p), AIR, "returning to an edited area must resume work");
    let saved = census_cells(&world, p, 20);
    sim.set_simulation_area(&world, focus, 1.0);
    for _ in 0..SLEEP_TICKS * 3 {
        sim.step(&mut world);
        assert_eq!(sim.stats.processed_bricks, 0);
        assert!(sim.active_chunks().is_empty());
    }
    assert_eq!(saved, census_cells(&world, p, 20));
    sim.set_simulation_area(&world, p.as_vec3(), 16.0);
    sim.step(&mut world);
    assert_eq!(sim.stats.moves, 1, "resume exactly one step, with no catch-up");
}

#[test]
fn shared_focus_union_moves_both_players_loose_matter_once() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let a = sky_point(&world);
    let b = a + IVec3::X * 16;
    let excluded = a + IVec3::X * 32;
    for cell in [a,b,excluded] { world.set(cell, sand); }
    let before = census(&world, a, 48);
    let mut sim = GranularSim::new(&world);
    let focuses = [a.as_vec3(), b.as_vec3()];
    sim.set_simulation_areas(&world, &focuses, 1.0);
    sim.step_budgeted_with_focuses(&mut world, &focuses, SimBudget::default(), &[]);
    assert_eq!(sim.tick_count(), 1);
    assert_eq!(world.get(a), AIR);
    assert_eq!(world.get(b), AIR);
    assert_eq!(world.get(excluded), sand);
    assert_eq!(before, census(&world,a,48));
}

#[test]
fn falling_across_an_area_boundary_does_not_spread_simulation_beyond_it() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let c = world.center().as_ivec3();
    let p = IVec3::new(c.x + 4, world.size_voxels() - 32, c.z + 4);
    world.set(p, sand);
    let mut sim = GranularSim::new(&world);
    sim.set_simulation_area(&world, p.as_vec3() + Vec3::Y * 4.0, 1.0);
    let index = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
    let destination = p + FallLine::new(world.gravity_at(chunk_center(&world, index))).step(p);
    assert_eq!(destination.y, p.y - 1);
    sim.step(&mut world);
    assert_eq!(world.get(destination), sand);
    for _ in 0..SLEEP_TICKS * 3 {
        sim.step(&mut world);
        assert_eq!(world.get(destination), sand, "a boundary wake cannot enlarge the area");
    }
    assert!(sim.active_chunks().is_empty());
    assert!(sim.stats.frozen_bricks > 0);
}

#[test]
fn frozen_work_survives_detail_eviction_and_resumes_one_step() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let p = sky_point(&world);
    let i = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
    world.set(p, sand);
    let mut sim = GranularSim::new(&world);
    sim.set_simulation_area(&world, p.as_vec3() + Vec3::X * 1024.0, 1.0);
    sim.step(&mut world);
    world.protect_simulation(sim.active_chunks());
    world.set_idle_eviction(Some(240));
    for _ in 0..250 {
        world.stream_visible(&[], Vec3::ZERO);
    }
    assert!(matches!(world.chunk(i), Chunk::Coarse(_)));
    assert_eq!(world.get(p), sand);
    sim.set_simulation_area(&world, p.as_vec3(), 2.0);
    sim.step(&mut world);
    assert_eq!(world.get(p), AIR);
    assert_eq!(sim.stats.moves, 1);
    assert!(!matches!(world.chunk(i), Chunk::Coarse(_) | Chunk::Procedural));
}

#[test]
fn deferred_bricks_keep_their_sleep_timers() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let p = sky_point(&world);
    world.set(p, sand);
    let mut sim = GranularSim::new(&world);
    for tick in 0..SLEEP_TICKS * 2 {
        sim.step_budgeted(
            &mut world,
            p.as_vec3(),
            SimBudget {
                max_bricks: 0,
            },
        );
        assert_eq!(sim.stats.processed_bricks, 0);
        assert_eq!(sim.stats.active_bricks, 1);
        assert_eq!(sim.stats.deferred_bricks, 1);
        assert_eq!(world.get(p), sand);
    }
    sim.step(&mut world);
    assert_eq!(world.get(p), AIR, "deferred grain should still be awake");
}

#[test]
fn removing_support_wakes_a_sleeping_grain_across_a_chunk_boundary() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let hull = world.materials().require("machine_hull").unwrap();
    let mut p = sky_point(&world);
    p.y = p.y / 32 * 32;
    for z in -2..=2 {
        for x in -2..=2 {
            world.set(p + IVec3::new(x, -1, z), hull);
        }
    }
    // Isolate support waking from stochastic sideways rolling on the test platform.
    for z in -1..=1 {
        for x in -1..=1 {
            if x != 0 || z != 0 {
                world.set(p + IVec3::new(x, 0, z), hull);
            }
        }
    }
    world.set(p, sand);
    let mut sim = GranularSim::new(&world);
    run(&mut world, &mut sim, 2 * SLEEP_TICKS as u32);
    assert!(sim.active_chunks().is_empty());
    assert_eq!(world.get(p), sand);
    // The support is the cell the straight fall enters, which is not -Y at this tilted spot.
    let index = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
    let below = p + FallLine::new(world.gravity_at(chunk_center(&world, index))).step(p);
    assert_eq!(below.y, p.y - 1, "test setup: the support must lie in the chunk below");
    // Open the support under the grain and its diagonal clearance route. Removing only
    // a diagonal destination leaves the solid slab blocking every face-connected path.
    for z in -1..=1 {
        for x in -1..=1 {
            world.set(p + IVec3::new(x, -1, z), AIR);
        }
    }
    sim.step(&mut world);
    assert_eq!(world.get(p), AIR);
    assert_eq!(world.get(below), sand, "a grain must move only once even across chunk passes");
}

#[test]
fn a_partial_budget_conserves_every_material() {
    let mut world = small_world(96);
    let cells = drop_blob(&mut world, 20.0, 5);
    let center = cells[cells.len() / 2];
    let before = census(&world, center, 40);
    let mut sim = GranularSim::new(&world);
    for _ in 0..180 {
        sim.step_budgeted(
            &mut world,
            center.as_vec3(),
            SimBudget {
                max_bricks: 16,
            },
        );
        assert!(sim.stats.processed_bricks <= 16);
    }
    assert_eq!(before, census(&world, center, 40));
}

#[test]
fn selecting_partial_bricks_rotates_without_starvation() {
    let mut activity = Activity::new(0);
    activity.wake(u64::MAX);
    let mut visited = 0;
    for _ in 0..64 {
        let selected = activity.select(1);
        assert_eq!(selected.count_ones(), 1);
        assert_eq!(
            selected & visited,
            0,
            "a brick repeated before all others were served"
        );
        visited |= selected;
    }
    assert_eq!(visited, u64::MAX);
}

#[test]
fn budgeted_results_match_across_worker_counts() {
    let simulate = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut world = small_world(96);
            let cells = drop_blob(&mut world, 12.0, 5);
            let focus = cells[0];
            let mut sim = GranularSim::new(&world);
            for _ in 0..90 {
                sim.step_budgeted(
                    &mut world,
                    focus.as_vec3(),
                    SimBudget {
                        max_bricks: 7,
                    },
                );
            }
            census_cells(&world, focus, 30)
        })
    };
    assert_eq!(simulate(1), simulate(8));
}

#[test]
fn moves_are_recorded_as_one_tick_flights() {
    let mut world = small_world(96);
    drop_blob(&mut world, 12.0, 3);
    let mut sim = GranularSim::new(&world);
    sim.step(&mut world);
    assert!(!world.flights().is_empty());
    assert!(world
        .flights()
        .iter()
        .all(|f| f.duration == 1 && f.age == 0 && f.hides_destination));
    for f in world.flights() {
        assert_eq!(
            world.get(f.destination()),
            f.material,
            "destination already holds the voxel"
        );
    }
}

/// Mean position of all regolith in a box around `around`.
fn regolith_centroid(world: &VoxelWorld, around: IVec3, extent: i32) -> Vec3 {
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
fn fall_distance(world: &mut VoxelWorld, ticks: u32) -> f32 {
    let cells = drop_blob(world, 40.0, 4);
    let start = cells[cells.len() / 2];
    let before = regolith_centroid(world, start, 30);
    let mut sim = GranularSim::new(world);
    run(world, &mut sim, ticks);
    (before - regolith_centroid(world, start, 30)).dot(Vec3::Y)
}

#[test]
fn rubble_settles_slower_when_the_moon_has_lost_its_pull() {
    let mut normal = moon_world(1200);
    let fast = fall_distance(&mut normal, 30);

    let mut hollow = moon_world(1200);
    let mass = hollow.body().intact_mass_kg();
    let center = hollow.center();
    hollow.body_mut().add_mass(center, -mass);
    hollow.body_mut().tick(0.0);
    let probe = center + Vec3::Y * (hollow.generator().radius() + 40.0);
    assert!(
        hollow.gravity_at(probe).length() < 0.4 * 1.62,
        "test setup: gravity not weak enough"
    );
    let slow = fall_distance(&mut hollow, 30);

    assert!(fast > 10.0, "normal blob only fell {fast}");
    assert!(
        slow < fast * 0.75,
        "weak gravity should slow the fall: {slow} vs {fast}"
    );
}

#[test]
fn artificial_gravity_redirects_falling_rubble() {
    let mut world = moon_world(1200);
    let cells = drop_blob(&mut world, 40.0, 4);
    let start = cells[cells.len() / 2];
    let before = regolith_centroid(&world, start, 30);
    // A strong generator whose pull points along +X, centred on the blob.
    world
        .body_mut()
        .set_generators(vec![vi_moon::GravityGenerator {
            center: start.as_vec3(),
            down: Vec3::X,
            radius: 60.0,
            strength: 16.0,
        }]);
    let mut sim = GranularSim::new(&world);
    run(&mut world, &mut sim, 30);
    let moved = regolith_centroid(&world, start, 30) - before;
    assert!(
        moved.x > 5.0,
        "blob did not follow the generator: {moved:?}"
    );
    assert!(
        moved.x > moved.y.abs() * 3.0,
        "generator should dominate: {moved:?}"
    );
}

#[test]
fn grains_fall_parallel_to_gravity_between_lattice_directions() {
    // 20° off the axis: the nearest neighbour alone would fall straight along -Y.
    for g in [Vec3::new(0.364, -1.0, 0.0), Vec3::new(-0.3, -1.0, 0.55), Vec3::new(1.0, 0.7, -0.2)] {
        let line = FallLine::new(g);
        let start = IVec3::new(5000, 7000, 3000);
        let mut p = start;
        for _ in 0..400 {
            p += line.step(p);
        }
        let path = (p - start).as_vec3().normalize();
        let angle = path.dot(g.normalize()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(angle < 0.5, "path {path} off gravity {g} by {angle}°");
        // A falling layer moves as one: the step depends only on the dominant coordinate.
        let mut sideways = IVec3::new(3, -2, 5);
        sideways[line.major] = 0;
        assert_eq!(line.step(start), line.step(start + sideways));
    }
}

/// Grain moves over `ticks` of a freshly generated moon with every chunk awake.
fn moves_after_generation(cfg: &vi_core::config::WorldConfig, ticks: u32) -> u64 {
    let mut world = VoxelWorld::generate(cfg, vi_world::test_util::load_materials()).expect("generate").0;
    let mut sim = GranularSim::new(&world);
    let reach = cfg.radius_voxels as f32 * 1.6;
    world.wake_ball(world.center(), reach);
    let mut moves = 0;
    for _ in 0..ticks {
        sim.step(&mut world);
        moves += sim.stats.moves;
    }
    moves
}

#[test]
fn mountainous_terrain_does_not_shed_after_generation() {
    let mut cfg = vi_world::test_util::load_config(320);
    cfg.physics.flow_gravity_fraction = 0.0;
    cfg.physics.float_gravity_fraction = 0.0;
    cfg.terrain.mountain_height = 0.08;
    cfg.terrain.mountain_scale = 0.18;
    cfg.terrain.mountain_coverage = 0.8;
    cfg.terrain.mountain_erosion = 40;
    cfg.terrain.mountain_uplift = 0.85;
    // NOTE: craters are generated without the rest check and may settle after an update; only
    // protruding terrain (mountains, hills, mesas) must already be at rest.
    cfg.terrain.craters.clear();

    cfg.terrain.max_slope = 0.0;
    let unlimited = moves_after_generation(&cfg, 20);
    cfg.terrain.max_slope = 0.35;
    let limited = moves_after_generation(&cfg, 20);
    eprintln!("moves unlimited={unlimited} limited={limited}");
    assert!(unlimited > 1000, "control terrain should shed, got {unlimited}");
    // A lone grain at a mountain/mesa seam is noise next to the control run.
    assert!(limited * 1000 <= unlimited, "a slope-limited moon must already be at rest, got {limited} of {unlimited}");
}



#[test]
fn obstacle_broadphase_preserves_every_neighbor_halo_direction() {
    use vi_core::{OrientedCapsule, OrientedCylinder};
    let origin = Vec3::new(64.0, 96.0, 128.0);
    let center = origin + Vec3::splat(CHUNK_SIZE as f32 * 0.5);
    let rotation = glam::Quat::from_rotation_y(0.7) * glam::Quat::from_rotation_x(0.4);
    for z in [-1, 16, 32] {
        for y in [-1, 16, 32] {
            for x in [-1, 16, 32] {
                let cell = origin.as_ivec3() + IVec3::new(x, y, z);
                let at = cell.as_vec3() + Vec3::splat(0.5);
                let shapes = [
                    CollisionShape::Box(OrientedBox {
                        center: at,
                        axes: [rotation * Vec3::X, rotation * Vec3::Y, rotation * Vec3::Z],
                        half: Vec3::new(0.2, 0.3, 0.4),
                    }),
                    CollisionShape::Cylinder(OrientedCylinder {
                        center: at, axis: rotation * Vec3::Y, radius: 0.3, half_height: 0.4,
                    }),
                    CollisionShape::Capsule(OrientedCapsule {
                        center: at, axis: rotation * Vec3::Y, radius: 0.3, half_segment: 0.4,
                    }),
                ];
                for shape in shapes {
                    assert!(shape.overlaps_cell(cell), "fixture shape must occupy {cell:?}");
                    assert!(obstacle_reaches_chunk(shape, center), "lost halo collision at {cell:?}");
                    let distant = center + Vec3::splat(256.0);
                    assert!(!obstacle_reaches_chunk(shape, distant), "distant region must skip narrow phase");
                }
            }
        }
    }
}

#[test]
fn distant_player_shapes_keep_full_and_budgeted_simulation_identical() {
    let simulate = |with_obstacles: bool, budgeted: bool| {
        let mut world = small_world(96);
        let cells = drop_blob(&mut world, 12.0, 3);
        let focus = cells[0];
        let obstacles = [CollisionShape::Box(OrientedBox {
            center: world.center() + Vec3::splat(1000.0),
            axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::splat(5.0),
        })];
        let obstacles = if with_obstacles { &obstacles[..] } else { &[] };
        let mut sim = GranularSim::new(&world);
        let mut work = Vec::new();
        for _ in 0..45 {
            if budgeted {
                sim.step_budgeted_with_obstacles(&mut world, focus.as_vec3(),
                    SimBudget { max_bricks: 7 }, obstacles);
            } else {
                sim.step_with_obstacles(&mut world, obstacles);
            }
            work.push((sim.stats.moves, sim.stats.processed_bricks, sim.stats.deferred_bricks));
        }
        (census_cells(&world, focus, 24), work)
    };
    for budgeted in [false, true] {
        assert_eq!(simulate(false, budgeted), simulate(true, budgeted));
    }
}

#[test]
fn proximity_and_obstacles_do_not_wake_untouched_sand_but_player_contact_does() {
    let mut world = small_world(96);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let p = sky_point(&world);
    world.set_quiet(p, sand);
    let mut sim = GranularSim::new(&world);
    let mut body = vi_core::OrientedCapsule {
        center: p.as_vec3() + Vec3::new(0.5, 1.51, 0.5),
        axis: Vec3::Y,
        radius: 0.5,
        half_segment: 0.0,
    };
    for offset in [8.0, 0.0] {
        sim.set_simulation_area(&world, p.as_vec3() + Vec3::X * offset, 500.0);
        // Obstacles may belong to buildings: their presence must never be a trigger.
        sim.step_with_obstacles(&mut world, &[CollisionShape::Capsule(body)]);
        assert_eq!(world.get(p), sand);
        assert_eq!(sim.stats.processed_bricks, 0);
    }
    body.center.x += 4.0;
    sim.wake_player_contacts(&mut world, body);
    sim.step(&mut world);
    assert_eq!(world.get(p), sand, "nearby player without contact must not wake sand");
    body.center.x -= 4.0;
    sim.wake_player_contacts(&mut world, body);
    sim.step_with_obstacles(&mut world, &[CollisionShape::Capsule(body)]);
    assert_eq!(world.get(p), AIR, "contact across the physics skin must start falling");
    assert!(sim.stats.moves > 0);
}

#[test]
fn loading_saved_sand_does_not_trigger_gravity() {
    let mut world = small_world(96);
    let p = sky_point(&world);
    let sand = world.materials().require("anorthosite_sand").unwrap();
    world.set(p, sand);
    let edits = world.export_edits();
    let mut restored = small_world(96);
    restored.import_edits(edits);
    let mut sim = GranularSim::new(&restored);
    sim.set_simulation_area(&restored, p.as_vec3(), 500.0);
    sim.step(&mut restored);
    assert_eq!(restored.get(p), sand);
    assert_eq!(sim.stats.processed_bricks, 0);
    restored.wake_around(p);
    sim.step(&mut restored);
    assert_eq!(restored.get(p), AIR);
}

#[test]
fn autonomous_production_wakes_follow_falling_grains_and_expire() {
    let mut world = small_world(96);
    let sand = world.materials().require("regolith").unwrap();
    let rock = world.materials().require("breccia").unwrap();
    let center = world.center().as_ivec3();
    let p = IVec3::new(center.x, ((center.y + 170) / CHUNK_SIZE) * CHUNK_SIZE + 3, center.z);
    let rest = p - IVec3::Y * 19;
    let unrelated = p + IVec3::X * 12;
    let later = p + IVec3::Z * 48;
    for y in rest.y - 1..=p.y + 1 {
        for z in -3i32..=3 {
            for x in -3i32..=3 {
                if x.abs() == 3 || z.abs() == 3 || y == rest.y - 1 {
                    world.set(IVec3::new(p.x+x, y, p.z+z), rock);
                }
            }
        }
    }
    world.set(p - IVec3::Y, rock);
    world.set(p, sand);
    world.set(unrelated, sand);
    let focus = Vec3::ZERO;
    let mut sim = GranularSim::new(&world);
    sim.set_simulation_area(&world, focus, 1.0);
    sim.step_budgeted(&mut world, focus, SimBudget::default());
    assert_eq!(world.get(p), sand);
    // Represents a machine removing a supporting voxel after the granular phase.
    world.set(p - IVec3::Y, AIR);
    sim.capture_production_wakes(&mut world);
    // E.g. an unrelated meteor edit later in the same logical tick is ordinary work.
    world.set(later, sand);
    let mut fork_world = world.simulation_snapshot();
    let mut fork_sim = sim.clone();
    for _ in 0..80 {
        sim.step_budgeted(&mut world, focus, SimBudget::default());
        assert_eq!(world.get(unrelated), sand);
        assert_eq!(world.get(later), sand);
        fork_sim.step_budgeted(&mut fork_world, focus, SimBudget::default());
    }
    let mut hash = vi_core::determinism::StateHasher::new();
    let mut fork_hash = vi_core::determinism::StateHasher::new();
    sim.hash_state(&mut hash);
    fork_sim.hash_state(&mut fork_hash);
    assert_eq!(hash.finish(), fork_hash.finish(), "production pending masks survive deterministic fork/replay");
    assert_eq!(world.get(p), AIR);
    let settled = (-2..=2).flat_map(|x| (-2..=2).map(move |z| rest + IVec3::new(x, 0, z))).filter(|&cell| world.get(cell) == sand).count();
    assert_eq!(settled, 1, "autonomous fall crossed a region boundary and moved beyond the original machine wake");
    assert_eq!(sim.stats.active_bricks, 0, "settled production wakes must expire");
    assert!(sim.stats.frozen_bricks > 0, "ordinary distant activity remains saved and frozen");
}
