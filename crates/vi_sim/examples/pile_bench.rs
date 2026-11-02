//! CPU-only pile reproduction: cargo run --release -p vi_sim --example pile_bench -- grid 48 600
//! Append `obstacles` to measure a distant player collider without changing the pile.
use std::time::Instant;

use glam::{IVec3, Vec3};
use vi_core::{units::WORLD_VOXEL_SIZE_M, CollisionShape, OrientedCapsule, AIR};
use vi_sim::{GranularSim, SimBudget};
use vi_world::{test_util::moon_world, CHUNK_SIZE};

fn percentile(values: &[f64], p: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map_or("grid", String::as_str);
    assert!(matches!(mode, "grid" | "rain" | "tower"));
    let side: i32 = args.get(2).map_or(48, |v| v.parse().unwrap());
    let ticks: usize = args.get(3).map_or(600, |v| v.parse().unwrap());
    assert!(side > 0 && side <= 128 && ticks > 0);
    let height = if mode == "tower" { side * 8 } else { side };
    let spawned = (side * side * height) as u64;
    let mut world = moon_world(1200);
    let material = world.materials().require("anorthosite_sand").unwrap();
    let solid = world.materials().require("anorthosite").unwrap();
    let base = (world.center()
        + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 12.0))
        .floor().as_ivec3();
    for z in -side..=side {
        for x in -side..=side {
            world.set(base + IVec3::new(x, 0, z), solid);
        }
    }
    for z in 0..side {
        for y in 0..height {
            for x in 0..side {
                let lean = if mode == "tower" { y / 2 } else { 0 };
                let p = base + IVec3::new(x - side / 2 + lean, y + side + 8, z - side / 2);
                assert!(world.in_bounds(p), "construction exceeds the fixture world");
                assert_eq!(world.get(p), AIR);
                if mode == "rain" {
                    world.launch_grain(p, material, Vec3::NEG_Y);
                } else {
                    world.set(p, material);
                }
            }
        }
    }
    // Optional player-sized obstacles well outside the pile, as in remote factory regions.
    let obstacles: Vec<_> = if args.get(4).is_some_and(|arg| arg == "obstacles") {
        (0..5).map(|i| CollisionShape::Capsule(OrientedCapsule {
            center: base.as_vec3() + Vec3::new((side * 4) as f32, 10.0 + i as f32, 0.0),
            axis: Vec3::Y,
            radius: 2.0,
            half_segment: 8.0,
        })).collect()
    } else { Vec::new() };
    let mut sim = GranularSim::new(&world);
    let budget = (mode == "tower").then_some(SimBudget::default());
    if budget.is_some() {
        sim.set_simulation_area(&world, base.as_vec3(), 24.0 / WORLD_VOXEL_SIZE_M, &[]);
    }
    let mut total = Vec::new();
    let mut granular = Vec::new();
    let mut debris = Vec::new();
    let mut body = Vec::new();
    let mut moves = 0;
    let mut processed = 0;
    let mut deferred = 0;
    let started = Instant::now();
    println!("mode={mode} side={side} height={height} grains={spawned} ticks={ticks} voxel_m={WORLD_VOXEL_SIZE_M} radius_m={} budget={budget:?} threads={} warmup=0 render=none machines=0 obstacles={}", 1200.0 * WORLD_VOXEL_SIZE_M, rayon::current_num_threads(), obstacles.len());
    for tick in 0..ticks {
        let t = Instant::now();
        world.advance_flights();
        if let Some(budget) = budget {
            sim.step_budgeted_with_obstacles(&mut world, base.as_vec3(), budget, &obstacles);
        } else {
            sim.step_with_obstacles(&mut world, &obstacles);
        }
        let a = t.elapsed().as_secs_f64() * 1000.0;
        world.step_debris(1.0 / 30.0);
        let b = t.elapsed().as_secs_f64() * 1000.0;
        let cargo = world.debris_cargo();
        world.body_mut().set_cargo(cargo);
        world.body_mut().tick(1.0 / 30.0);
        let c = t.elapsed().as_secs_f64() * 1000.0;
        total.push(c);
        granular.push(a);
        debris.push(b - a);
        body.push(c - b);
        moves += sim.stats.moves;
        processed += sim.stats.processed_bricks;
        deferred += sim.stats.deferred_bricks;
        world.drain_dirty();
        if (tick + 1) % 60 == 0 {
            println!("tick={} total_p50_ms={:.3} total_p99_ms={:.3} granular_p50_ms={:.3} debris_p50_ms={:.3} body_p50_ms={:.3} active_chunks={} moves={} flying={} landed={} lost={}", tick + 1, percentile(&total[tick-59..], 0.5), percentile(&total[tick-59..], 0.99), percentile(&granular[tick-59..], 0.5), percentile(&debris[tick-59..], 0.5), percentile(&body[tick-59..], 0.5), sim.stats.active_bricks, sim.stats.moves, world.grain_count(), world.debris_stats().landed, world.debris_stats().lost);
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let mut count = 0u64;
    let mut checksum = 0u64;
    for (index, chunk) in world.resident_chunks() {
        let origin = world.chunk_coord(index) * CHUNK_SIZE;
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    if chunk.get(x, y, z) == Some(material) {
                        count += 1;
                        let p = origin + IVec3::new(x, y, z);
                        checksum = checksum.wrapping_add(vi_core::noise::hash3(p, 0) as u64);
                    }
                }
            }
        }
    }
    let stats = world.debris_stats();
    assert_eq!(count + world.grain_count() as u64 + stats.escaped + stats.lost, spawned);
    println!("summary p50_ms={:.3} p99_ms={:.3} max_ms={:.3} wall_s={elapsed:.3} throughput_tps={:.2} moves={moves} processed_chunks={processed} deferred_chunks={deferred} stored={count} checksum={checksum} flying={} escaped={} lost={}", percentile(&total, 0.5), percentile(&total, 0.99), total.iter().copied().fold(0.0, f64::max), ticks as f64 / elapsed, stats.flying, stats.escaped, stats.lost);
}
