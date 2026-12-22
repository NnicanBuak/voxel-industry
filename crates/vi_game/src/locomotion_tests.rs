use std::time::Instant;

use glam::IVec3;
use super::*;
use vi_world::test_util::{load_config, load_materials};

#[test]
fn sprint_animates_continuously_up_small_voxel_stairs() {
    let mut game = Game::new(load_config(640), load_materials()).unwrap();
    let rock = game.world.materials().require("anorthosite").unwrap();
    let base = (game.world.center() + Vec3::Y * (game.world.generator().surface_radius(Vec3::Y) + 12.0)).floor().as_ivec3();
    for z in -24..=110 {
        let rise = z.max(0) / 6;
        for x in -8..=8 {
            for y in -1..=rise {
                game.world.set(base + IVec3::new(x, y, z), rock);
            }
        }
    }
    let start = base.as_vec3() + Vec3::new(0.5, 3.0, -12.0);
    game.player.relocate(&game.world, start, false);
    game.player.heading = Vec3::Z;
    let dt = 1.0 / PHYSICS_HZ;
    for _ in 0..60 {
        game.player.update(&game.world, &PlayerInput::default(), dt);
    }
    let start = game.player.feet;
    let input = PlayerInput { forward: 1.0, sprint: true, ..Default::default() };
    let mut phase = 0.0;
    for frame in 0..120 {
        game.player.update(&game.world, &input, dt);
        game.update_body_rig(dt, true);
        if frame < 10 { continue; }
        let pose = game.scene.avatar().rig.pose();
        assert_eq!(pose.leg_clip, crate::body_rig::Clip::Run, "lost run at frame {frame}");
        assert!(pose.leg_time >= phase, "reset stride at frame {frame}");
        phase = pose.leg_time;
    }
    assert!(phase > 1.0 && game.player.feet.y > start.y + 5.0, "the player must climb while the stride advances");
}

fn percentile(values: &[f64], p: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[ignore = "120 simulated seconds of walking with soil pressure and all displaced grains"]
fn pressure_walk_load() {
    let mut game = Game::new(load_config(1200), load_materials()).unwrap();
    game.sim_budget = None;
    let input = PlayerInput { forward: 1.0, look: Vec2::new(0.006, 0.0), ..Default::default() };
    for _ in 0..180 {
        game.player.update(&game.world, &PlayerInput::default(), 1.0 / PHYSICS_HZ);
    }
    let mut tick_times = Vec::new();
    let mut granular_times = Vec::new();
    let mut physics_times = Vec::new();
    let mut contacts = 0;
    let mut distance_m = 0.0;
    let mut peak_grains = 0;
    let mut moves = 0_u64;
    let mut processed = 0_u64;
    let mut deferred = 0_u64;
    let started = Instant::now();
    println!("pressure walk: duration=120s warmup=3s voxel_m={} radius_m={} mass_kg=80 machines=0 lines=0 budget=none physics_hz=60 sim_hz=30 render=none UI=none vsync=none", vi_core::units::WORLD_VOXEL_SIZE_M, 1200.0 * vi_core::units::WORLD_VOXEL_SIZE_M);
    for tick in 0..3600 {
        let physics_started = Instant::now();
        for _ in 0..2 {
            let from = game.player.feet;
            game.player.update(&game.world, &input, 1.0 / PHYSICS_HZ);
            distance_m += (game.player.feet - from).length() * vi_core::units::WORLD_VOXEL_SIZE_M;
        }
        physics_times.push(physics_started.elapsed().as_secs_f64() * 1000.0);
        contacts += usize::from(game.player.pending_foot_pressure().feet != 0);
        let tick_started = Instant::now();
        game.tick(ToolInput::default());
        tick_times.push(tick_started.elapsed().as_secs_f64() * 1000.0);
        granular_times.push(game.sim.stats.tick_ms as f64);
        peak_grains = peak_grains.max(game.world.grain_count());
        moves += game.sim.stats.moves as u64;
        processed += game.sim.stats.processed_bricks as u64;
        deferred += game.sim.stats.deferred_bricks as u64;
        if (tick + 1) % 900 == 0 {
            println!(
                "elapsed_sim_s={} distance_m={distance_m:.1} contacts={contacts} flying={} peak_flying={peak_grains}",
                (tick + 1) / 30,
                game.world.grain_count()
            );
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    println!("CPU tick p50/p99/max={:.3}/{:.3}/{:.3}ms; granular={:.3}/{:.3}/{:.3}ms; two physics steps={:.3}/{:.3}/{:.3}ms; unpaced actual_ticks_per_wall_second={:.1}; wall_s={seconds:.2}; moves={moves}; processed_chunks={processed}; deferred_chunks={deferred}; contacts={contacts}; distance_m={distance_m:.1}; peak_flying={peak_grains}; lost={}",
        percentile(&tick_times, 0.5), percentile(&tick_times, 0.99), percentile(&tick_times, 1.0),
        percentile(&granular_times, 0.5), percentile(&granular_times, 0.99), percentile(&granular_times, 1.0),
        percentile(&physics_times, 0.5), percentile(&physics_times, 0.99), percentile(&physics_times, 1.0),
        3600.0 / seconds, game.world.debris_stats().lost);
    assert!(distance_m > 80.0, "did not traverse enough terrain: {distance_m}m");
    assert!(contacts > 100 && peak_grains > 0, "the load must include walking pressure and flying soil");
    assert!(peak_grains < 10_000, "unbounded contact debris: {peak_grains}");
    assert_eq!(deferred, 0);
    assert_eq!(game.world.debris_stats().lost, 0);
}
