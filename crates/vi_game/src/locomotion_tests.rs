use std::time::Instant;

use super::*;
use vi_world::test_util::{load_config, load_materials};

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

#[test]
fn the_player_walks_down_and_back_up_the_block_stairs_of_the_launch_site() {
    let mut game = Game::new(load_config(1200), load_materials()).unwrap();
    game.install_launch_site();
    let center = game.world.center();
    let height_m = |feet: Vec3| (feet - center).length() * vi_core::units::WORLD_VOXEL_SIZE_M;
    for _ in 0..60 {
        game.player.update(&game.world, &PlayerInput::default(), 1.0 / PHYSICS_HZ);
    }
    let deck = height_m(game.player.feet);
    let north = game.spawn.frame.north;
    let walk = |game: &mut Game, heading: Vec3, seconds: f32| {
        game.player = Player::new(game.player.feet, heading, game.player.config);
        let input = PlayerInput { forward: 1.0, ..Default::default() };
        for _ in 0..(seconds * PHYSICS_HZ) as usize {
            game.player.update(&game.world, &input, 1.0 / PHYSICS_HZ);
        }
    };
    // Away from the rocket, down the flight on the player's side onto the crater floor.
    walk(&mut game, -north, 3.0);
    let floor = height_m(game.player.feet);
    assert!(deck - floor > 2.8, "did not get down to the crater floor: {:.2} m below the deck", deck - floor);
    // And back up the one-block steps.
    walk(&mut game, north, 4.0);
    let back = height_m(game.player.feet);
    assert!((back - deck).abs() < 0.1, "stuck {:.2} m below the deck", deck - back);
    // Every flight lies differently against the voxel lattice; each must be climbable.
    let v = vi_core::units::WORLD_VOXEL_SIZE_M;
    let frame = game.spawn.frame;
    let rocket = game.spawn.feet + north * (1.5 / v);
    for side in [north, -north, frame.east, -frame.east] {
        let start = rocket + side * (8.5 / v) + frame.up * (1.0 / v);
        game.player = Player::new(start, -side, game.player.config);
        walk(&mut game, -side, 3.0);
        let top = height_m(game.player.feet);
        assert!((top - deck).abs() < 0.1, "flight {side}: {:.2} m below the deck", deck - top);
    }
}
