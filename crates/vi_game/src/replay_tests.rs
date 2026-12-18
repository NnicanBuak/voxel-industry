//! Replay tests: one command log must give the same authoritative state after every tick,
//! whatever the thread count, run, or worker timing. A failure names the first diverging tick
//! and subsystem.

use std::thread;
use std::time::{Duration, Instant};

use glam::{IVec3, Quat, Vec3};
use vi_core::{CollisionShape, FootPressure, OrientedBox};
use vi_machines::{MachineKind, MachineSystem, Placement};
use vi_sim::{GranularSim, SimBudget};
use vi_world::test_util::small_world;

use crate::meteors::MeteorSystem;
use crate::sim_worker::{AuthoritativeSim, SimWorker, StateHashes, TickRequest};
use crate::tools::{Tool, ToolInput, Toolbelt};

const WORLD_RADIUS: u32 = 640;

/// A started scenario: terrain with a drill, loose sand in the air, dynamite and random meteors.
pub(crate) fn scenario() -> (AuthoritativeSim, Vec3) {
    let mut world = small_world(WORLD_RADIUS);
    let mut machines = MachineSystem::new(world.materials()).unwrap();
    let sand = world.materials().require("anorthosite_sand").unwrap();
    let top = world.generator().surface_radius(Vec3::Y);
    let base = world.center() + Vec3::Y * (top + 30.0);
    machines.place(&mut world, Placement::new(MachineKind::Drill, base, Quat::IDENTITY)).unwrap();
    let pile = (base + Vec3::new(40.0, 24.0, 0.0)).floor().as_ivec3();
    for z in 0..6 {
        for y in 0..6 {
            for x in 0..6 {
                world.set(pile + IVec3::new(x, y, z), sand);
            }
        }
    }
    let mut tools = Toolbelt::new();
    tools.tool = Tool::Dynamite;
    let mut config = vi_machines::ProgressionConfig::load_default().unwrap().meteors;
    config.mean_interval_s = [1.0, 2.0, 4.0];
    let meteors = MeteorSystem::new(config, 0x5EED);
    let sim = GranularSim::new(&world);
    (AuthoritativeSim::new(world, sim, machines, tools, meteors, 0), base)
}

pub(crate) fn command(tick: u64, focus: Vec3, budget: Option<SimBudget>) -> TickRequest {
    command_with_clicks(tick, focus, budget, |t| t == 2 || t == 40)
}

fn command_with_clicks(tick: u64, focus: Vec3, budget: Option<SimBudget>, click: impl Fn(u64) -> bool) -> TickRequest {
    let shape = CollisionShape::Box(OrientedBox {
        center: Vec3::ZERO, axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::ONE,
    });
    let foot = OrientedBox { center: Vec3::ZERO, axes: [Vec3::X, Vec3::Y, Vec3::Z], half: Vec3::ONE };
    let mut controls = Toolbelt::new();
    controls.tool = Tool::Dynamite;
    TickRequest {
        controls,
        input: ToolInput {
            // A throw is started at tick 2 and another at tick 40; sticks appear on their release ticks.
            primary_pressed: click(tick),
            primary: click(tick),
            ..Default::default()
        },
        target: None,
        eye: focus,
        look: Vec3::new(1.0, 0.4, 0.0).normalize(),
        focus,
        collision_shapes: [shape; 5],
        player_noclip: true,
        player_mass_kg: 100.0,
        foot_shapes: [foot; 2],
        foot_pressure: FootPressure::default(),
        paused: false,
        capsule_landed: true,
        day_night_cycle: true,
        ship_fraction: None,
        send_rocket: false,
        grant_progression: tick == 1,
        reward_toggles: Vec::new(),
        reward_pickups: Vec::new(),
        inventory_actions: Vec::new(),
        network_observations: None, budget,
    }
}

#[test]
fn lockstep_replay_keeps_two_simulators_in_sync() {
    use vi_core::determinism::TickId;
    use vi_core::lockstep::{Input, Lockstep};

    let (mut a, focus_a) = scenario();
    let (mut b, focus_b) = scenario();
    let mut left = Lockstep::new([1, 2], TickId::ZERO).unwrap();
    let mut right = Lockstep::new([2, 1], TickId::ZERO).unwrap();

    for number in 1..=4 {
        let tick = TickId(number);
        let a_hash = a.state_hashes().total;
        let b_hash = b.state_hashes().total;
        let a_input = Input { previous_hash: a_hash, commands: vec![number == 2] };
        let b_input = Input { previous_hash: b_hash, commands: vec![number == 3] };

        left.submit(tick, 1, a_input.clone()).unwrap();
        right.submit(tick, 2, b_input.clone()).unwrap();
        assert_eq!(left.take_ready(a_hash), Ok(None));
        assert_eq!(right.take_ready(b_hash), Ok(None));
        left.submit(tick, 2, b_input.clone()).unwrap();
        left.submit(tick, 2, b_input).unwrap();
        right.submit(tick, 1, a_input).unwrap();

        // The replay fixture has one toolbelt. Combine both peers' trigger intents into
        // the one request this fixture supports, then advance the normal simulation once.
        let left_inputs = left.take_ready(a_hash).unwrap().unwrap();
        let right_inputs = right.take_ready(b_hash).unwrap().unwrap();
        assert_eq!(left_inputs, right_inputs);
        let left_trigger = left_inputs.values().flat_map(|input| &input.commands).any(|&pressed| pressed);
        let right_trigger = right_inputs.values().flat_map(|input| &input.commands).any(|&pressed| pressed);
        a.tick(&command_with_clicks(number, focus_a, None, |_| left_trigger), 0.0);
        b.tick(&command_with_clicks(number, focus_b, None, |_| right_trigger), 0.0);
        assert_eq!(a.state_hashes(), b.state_hashes(), "tick {number}");
    }
}

fn run_inline(threads: usize, ticks: u64, budget: Option<SimBudget>) -> Vec<StateHashes> {
    run_inline_hashing(threads, ticks, budget, AuthoritativeSim::state_hashes, false)
}

fn run_inline_hashing(
    threads: usize, ticks: u64, budget: Option<SimBudget>,
    hash: fn(&AuthoritativeSim) -> StateHashes, legacy_sizing: bool,
) -> Vec<StateHashes> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let (mut state, focus) = scenario();
        if legacy_sizing { state.meteors.use_legacy_reference_sizing(); }
        (1..=ticks).map(|tick| {
            state.tick(&command(tick, focus, budget), 0.0);
            hash(&state)
        }).collect()
    })
}

fn assert_same(label: &str, expected: &[StateHashes], actual: &[StateHashes]) {
    assert_eq!(expected.len(), actual.len(), "{label}: tick count");
    for (e, a) in expected.iter().zip(actual) {
        if e != a {
            let parts = [
                ("voxels", e.voxels == a.voxels), ("granular", e.granular == a.granular),
                ("grains", e.grains == a.grains), ("body", e.body == a.body),
                ("machines", e.machines == a.machines), ("tools", e.tools == a.tools),
                ("meteors", e.meteors == a.meteors),
            ];
            let diverged: Vec<_> = parts.iter().filter(|(_, same)| !same).map(|(n, _)| *n).collect();
            panic!("{label}: first divergence at tick {} in {diverged:?}", e.tick.0);
        }
    }
}

/// The scenario must exercise the systems whose order matters, or equality proves nothing.
fn assert_busy(hashes: &[StateHashes]) {
    let picks: [fn(&StateHashes) -> u64; 5] =
        [|h| h.voxels, |h| h.granular, |h| h.machines, |h| h.tools, |h| h.body];
    for pick in picks {
        let distinct: std::collections::HashSet<u64> = hashes.iter().map(pick).collect();
        assert!(distinct.len() > 5, "the scenario left a subsystem idle");
    }
}

#[test]
fn a_replay_gives_the_same_state_after_every_tick() {
    let first = run_inline(4, 90, None);
    assert_busy(&first);
    assert_same("second run", &first, &run_inline(4, 90, None));
}

#[test]
fn thread_count_does_not_change_any_tick() {
    let one = run_inline(1, 90, None);
    for threads in [4, 16] {
        assert_same(&format!("{threads} threads"), &one, &run_inline(threads, 90, None));
    }
}

#[test]
fn a_work_budget_is_deterministic_across_threads_and_runs() {
    let budget = Some(SimBudget { max_bricks: 7 });
    let one = run_inline(1, 60, budget);
    assert_same("budgeted rerun", &one, &run_inline(1, 60, budget));
    for threads in [3, 16] {
        assert_same(&format!("budgeted, {threads} threads"), &one, &run_inline(threads, 60, budget));
    }
}

#[test]
fn worker_timing_does_not_change_any_tick() {
    let inline = run_inline(4, 60, None);
    let (state, focus) = scenario();
    let mut worker = SimWorker::new(state.world, state.sim, state.machines, state.tools, state.meteors, 0).unwrap();
    let mut hashes = Vec::new();
    for tick in 1..=60u64 {
        worker.submit(command(tick, focus, None)).unwrap();
        // Uneven frame pacing: the main thread polls late or early, never changing the log.
        thread::sleep(Duration::from_millis(tick % 7 * 3));
        let started = Instant::now();
        loop {
            if worker.poll().unwrap().is_some() { break; }
            assert!(started.elapsed() < Duration::from_secs(30), "worker timed out");
            thread::sleep(Duration::from_millis(1));
        }
        hashes.push(worker.request_state_hashes().unwrap().recv().unwrap());
    }
    assert_same("worker", &inline, &hashes);
}

/// Residency and level of detail are render concerns: streaming regions in and out around a far
/// camera between ticks must leave the authoritative state untouched.
#[test]
fn render_residency_and_lod_do_not_change_any_tick() {
    let plain = run_inline(4, 60, None);
    let (mut state, focus) = scenario();
    let far = [Vec3::new(0.0, 0.0, 0.0), focus + Vec3::X * 900.0, focus - Vec3::Y * 500.0];
    let hashes: Vec<StateHashes> = (1..=60u64).map(|tick| {
        state.world.stream_visible(&[], far[tick as usize % far.len()]);
        state.world.prepare_region(focus - Vec3::splat(64.0), focus + Vec3::splat(64.0));
        state.tick(&command(tick, focus, None), 0.0);
        state.world.stream_visible(&[], far[(tick as usize + 1) % far.len()]);
        state.state_hashes()
    }).collect();
    assert_same("residency churn", &plain, &hashes);
}

#[test]
#[ignore = "long replay; run after changes to simulation order or numeric rules"]
fn ten_thousand_ticks_replay_identically() {
    const TICKS: u64 = 10_000;
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let (mut state, focus) = scenario();
            let mut checkpoints = Vec::new();
            for tick in 1..=TICKS {
                state.tick(&command(tick, focus, Some(SimBudget::default())), 0.0);
                if tick % 50 == 0 { checkpoints.push(state.state_hashes()); }
            }
            checkpoints
        })
    };
    let reference = run(2);
    assert_same("10k ticks, 7 threads", &reference, &run(7));
}

#[test]
fn a_throw_replays_identically_and_clicks_during_it_change_nothing() {
    let run = |threads: usize, click: fn(u64) -> bool| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let (mut state, focus) = scenario();
            (1..=45u64).map(|tick| {
                state.tick(&command_with_clicks(tick, focus, None, click), 0.0);
                state.state_hashes()
            }).collect::<Vec<_>>()
        })
    };
    let single: fn(u64) -> bool = |t| t == 2;
    // Clicks on every following tick of the throw (it lasts 14 ticks) are ignored.
    let double: fn(u64) -> bool = |t| (2..=14).contains(&t);
    let reference = run(2, single);
    assert_same("same throw, other thread count", &reference, &run(5, single));
    assert_same("clicks during the throw", &reference, &run(2, double));
}

/// Scenario with a container-to-container monorail and one cart, carrying 60 voxels of regolith.
fn rail_scenario() -> (AuthoritativeSim, Vec3) {
    use vi_machines::rail::{RailBuild, RailEndpoint, RailLane};
    use vi_machines::rail_geometry::RailMode;
    use vi_machines::PortKind;
    let (mut state, focus) = scenario();
    let regolith = state.world.materials().require("regolith").unwrap();
    let materials = state.world.materials().clone();
    let centre = state.world.center().as_ivec3();
    let mut y = state.world.size_voxels() - 1;
    while y > 0 && state.world.get(IVec3::new(centre.x, y, centre.z)) == vi_core::AIR { y -= 1; }
    let rock = state.world.get(IVec3::new(centre.x, y - 3, centre.z));
    // Flat 6 m x 26 m pad of rock under open sky, away from the drill and the sand pile.
    let pad = IVec3::new(centre.x, y, centre.z + 400);
    for z in -130..130 { for x in -30..30 {
        for dy in -6..0 { state.world.set(pad + IVec3::new(x, dy, z), rock); }
        for dy in 0..40 { state.world.set(pad + IVec3::new(x, dy, z), vi_core::AIR); }
    } }
    let origin = Vec3::new(pad.x as f32 + 0.5, pad.y as f32 + 10.0, pad.z as f32 - 95.5);
    let a = state.machines.place(&mut state.world, vi_machines::Placement::new(vi_machines::MachineKind::Container, origin, Quat::IDENTITY)).unwrap();
    let b = state.machines.place(&mut state.world, vi_machines::Placement::new(vi_machines::MachineKind::Container, origin + Vec3::Z * 192.0, Quat::IDENTITY)).unwrap();
    state.machines.inventory_add(a, regolith, 60, &materials);
    let from = RailEndpoint::Port { machine: a, kind: PortKind::Output };
    let to = RailEndpoint::Port { machine: b, kind: PortKind::Input };
    let plan = state.machines.rail_plan(&state.world, RailBuild::Section { from, to, mode: RailMode::Straight }).expect("rail plan");
    state.machines.rail_commit(&state.world, plan).unwrap();
    let section = state.machines.rails().sections()[0].id;
    let plan = state.machines.rail_plan(&state.world, RailBuild::Cart { section, distance_m: 0.0, lane: RailLane::Lower }).unwrap();
    state.machines.rail_commit(&state.world, plan).unwrap();
    (state, focus)
}

#[test]
fn a_replay_with_monorail_carts_gives_equal_hashes_on_any_thread_count() {
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let (mut state, focus) = rail_scenario();
            (1..=200u64).map(|tick| { state.tick(&command(tick, focus, None), 0.0); state.state_hashes() }).collect::<Vec<_>>()
        })
    };
    let one = run(1);
    assert_same("rail rerun", &one, &run(1));
    assert_same("rail, 4 threads", &one, &run(4));
    let distinct: std::collections::HashSet<u64> = one.iter().map(|h| h.machines).collect();
    assert!(distinct.len() > 20, "the cart must move and change machine state");
}

#[test]
fn production_progress_changes_machine_and_total_hashes() {
    use vi_machines::progression::ProductionProgress;

    let (mut state, _) = scenario();
    let before = state.state_hashes();
    let legacy = state.state_hashes_v7_reference();
    for progress in [
        ProductionProgress { drilled: 1, ..Default::default() },
        ProductionProgress { delivered: 1, ..Default::default() },
        ProductionProgress { compressed: 1, ..Default::default() },
    ] {
        let mut campaign = state.machines.campaign().clone();
        campaign.production = progress;
        state.machines.set_campaign(campaign);
        let after = state.state_hashes();
        assert_ne!(before.machines, after.machines);
        assert_ne!(before.total, after.total);
        assert_eq!(legacy, state.state_hashes_v7_reference());
    }
}

/// Pin the simulation across engine migrations, even if a change is repeatable.
#[test]
fn bevy_replays_match_the_reference_ticks() {
    let reference = include_str!("../../../docs/bevy-migration/baseline-hashes.md")
        .split_once("## Rules v7 reference")
        .expect("Bevy reference section").1;
    let expected: Vec<_> = reference.lines().take_while(|line| !line.starts_with("## "))
        .filter(|line| line.starts_with("HASH ")).collect();
    assert_eq!(expected.len(), 13);
    // Keep the independent v7 reference for scenes without an impact while hashing
    // live v9 simulations with their actual rule version.
    assert_eq!(baseline_hashes(Some(7)), expected);
}

#[test]
#[ignore = "baseline dump: cargo test -p vi_game print_baseline_hashes -- --ignored --nocapture"]
fn print_baseline_hashes() {
    for row in baseline_hashes(None) { println!("{row}"); }
}

fn baseline_hashes(reference_rules: Option<u32>) -> Vec<String> {
    let mut rows = Vec::new();
    let mut dump = |label: &str, hashes: &[StateHashes], every: usize| {
        for (i, h) in hashes.iter().enumerate() {
            let n = i + 1;
            if n % every == 0 || n == hashes.len() {
                let total = reference_rules.map_or(h.total, |version| {
                    let mut total = vi_core::determinism::StateHasher::new();
                    total.write_u32(version);
                    total.write_u64(h.tick.0);
                    for part in [h.voxels, h.granular, h.grains, h.body, h.machines, h.tools, h.meteors] {
                        total.write_u64(part);
                    }
                    total.finish()
                });
                rows.push(format!("HASH {label} tick={} voxels={:016x} granular={:016x} grains={:016x} body={:016x} machines={:016x} tools={:016x} meteors={:016x} total={:016x}",
                    h.tick.0, h.voxels, h.granular, h.grains, h.body, h.machines, h.tools, h.meteors, total));
            }
        }
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        let legacy_sizing = reference_rules == Some(7);
        let hash: fn(&AuthoritativeSim) -> StateHashes = if legacy_sizing {
            |state| {
                // The old baseline predates impact deposits; don't silently compare a
                // scene that has crossed that versioned gameplay boundary.
                assert_eq!(state.meteors.impacts, 0, "v7 reference must not contain meteor impacts");
                state.state_hashes_v7_reference()
            }
        } else {
            AuthoritativeSim::state_hashes
        };
        dump("scenario_90", &run_inline_hashing(4, 90, None, hash, legacy_sizing), 30);
        dump("scenario_budget7_60", &run_inline_hashing(4, 60, Some(SimBudget { max_bricks: 7 }), hash, legacy_sizing), 20);
        let (mut state, focus) = scenario();
        if legacy_sizing { state.meteors.use_legacy_reference_sizing(); }
        let throw: Vec<_> = (1..=45u64).map(|t| { state.tick(&command_with_clicks(t, focus, None, |t| t == 2), 0.0); hash(&state) }).collect();
        dump("throw_45", &throw, 15);
        let (mut state, focus) = rail_scenario();
        if legacy_sizing { state.meteors.use_legacy_reference_sizing(); }
        let rail: Vec<_> = (1..=200u64).map(|t| { state.tick(&command(t, focus, None), 0.0); hash(&state) }).collect();
        dump("rail_200", &rail, 50);
    });
    rows
}
