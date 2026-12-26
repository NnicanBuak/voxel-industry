//! One simulation tick in flight; rendering and player movement use the last complete snapshot.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use crate::network_profile::NetworkProfile;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{anyhow, Result};
use glam::Vec3;
use vi_core::determinism::{StateHasher, TickId, NETWORK_SIMULATION_RULES_VERSION, SIMULATION_RULES_VERSION};
use vi_core::{CollisionShape, FootPressure, OrientedBox, OrientedCapsule};
use vi_machines::{MachineBudget, MachineSystem};
use vi_moon::MoonBody;
use vi_sim::{GranularSim, SimBudget, SimStats};
use vi_world::{Chunk, Flight, Fragment, RayHit, VoxelWorld};

use crate::game::SIM_HZ;
use crate::meteors::MeteorSystem;
use crate::profiling::SimTimings;
use crate::moon_step::{ship_fraction, step_body, step_body_for_actors};
use crate::save::{capture_world, WorldCapture};
use crate::tools::{InventoryAction, ToolInput, Toolbelt};

/// Shared by inline and worker ticks. The world rule controls player radius; autonomous production wakes are separate.
pub(crate) fn configure_simulation_area(
    sim: &mut GranularSim,
    world: &VoxelWorld,
    _machines: &MachineSystem,
    focus: Vec3,
) {
    sim.set_simulation_area(world, focus, world.rules().simulation_radius_m as f32 * vi_core::units::VOXELS_PER_METRE);
}

fn obstacle(bounds: vi_machines::Obb) -> CollisionShape {
    CollisionShape::Box(OrientedBox {
        center: bounds.center,
        half: bounds.half_extents,
        axes: [bounds.rotation * Vec3::X, bounds.rotation * Vec3::Y, bounds.rotation * Vec3::Z],
    })
}

/// Granular voxels and coherent portions collide with terrain/buildings only.
pub(crate) fn granular_obstacles(machines: &MachineSystem) -> Vec<CollisionShape> {
    machines.launch_site_colliders().map(obstacle).collect()
}

/// Grains, sand balls and rock fragments; shared by inline and worker ticks so both give the
/// same state. Model collision geometry is independent of terrain and never wakes granular
/// activity.
pub(crate) fn step_loose_matter(world: &mut VoxelWorld, machines: &MachineSystem, dt: f32) -> f32 {
    step_loose_matter_with_backend(world,machines,dt,None)
}

fn step_loose_matter_with_backend(world:&mut VoxelWorld,machines:&MachineSystem,dt:f32, accelerator:Option<&mut dyn vi_world::debris::GrainFlightAccelerator>)->f32 {
    if world.grain_count() == 0 && world.fragment_count() == 0 { return 0.0; }
    let buildings: Vec<_> = machines.model_colliders().map(obstacle).collect();
    if world.fragment_count() > 0 {
        vi_physics::fragments::step_fragments(world, dt, &buildings);
    }
    if world.grain_count() == 0 { return 0.0; }
    if let Some(accelerator)=accelerator {world.step_debris_accelerated(dt,&buildings,accelerator)}
    else {world.step_debris_with_contacts(dt,&[],&buildings)}
}

#[derive(Clone)]
pub struct TickRequest {
    pub controls: Toolbelt,
    pub input: ToolInput,
    pub target: Option<RayHit>,
    pub eye: Vec3,
    pub look: Vec3,
    pub focus: Vec3,
    pub player_capsule: OrientedCapsule,
    pub player_noclip: bool,
    pub player_mass_kg: f32,
    pub foot_pressure: FootPressure,
    pub paused: bool,
    pub capsule_landed: bool,
    /// An owner-requested atomic update at this tick, not an actor-local preference.
    pub world_rules: Option<vi_core::config::WorldRules>,
    /// Fraction of the moon's mass to ship off (debug key).
    pub ship_fraction: Option<f64>,
    /// Launch the rocket now (debug key).
    pub send_rocket: bool,
    /// Grant every upgrade and unlock every building (debug key).
    pub grant_progression: bool,
    /// Reward cards selected since the last tick, guarded by their observed offer-set quota.
    pub reward_toggles: Vec<(u32, usize)>,
    pub reward_pickups: Vec<u64>,
    pub(crate) inventory_actions: Vec<InventoryAction>,
    /// None for singleplayer/replays. Network proposals always carry guards.
    pub(crate) network_observations: Option<Vec<ObservedTarget>>,
    pub budget: Option<SimBudget>,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum ObservedObject {
    Machine(u32),
    Rail(u32),
    Cart(u32),
    Endpoint(vi_machines::rail::RailEndpoint),
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct ObservedTarget { object: ObservedObject, signature: u64 }

impl ObservedObject {
    fn for_action(action: InventoryAction) -> Option<Self> {
        match action {
            InventoryAction::Machine { id, .. } | InventoryAction::ControlRig { id, .. }
                | InventoryAction::ControlExcavator { id, .. } => Some(Self::Machine(id)),
            InventoryAction::RemoveRail { id } => Some(Self::Rail(id)),
            InventoryAction::RemoveRailCart { id } | InventoryAction::TakeRailDepotCart { id, .. } => Some(Self::Cart(id)),
            InventoryAction::AddRailDepotCart { endpoint } => Some(Self::Endpoint(endpoint)),
            InventoryAction::RemoveTurnaround { endpoint } => Some(Self::Endpoint(endpoint)),
            _ => None,
        }
    }

    fn signature(self, machines: &MachineSystem) -> Option<u64> {
        let bytes = match self {
            Self::Machine(id) => bincode::serialize(&machines.placement_by_id(id)?).ok()?,
            Self::Rail(id) => {
                if let Some(section) = machines.rails().sections().iter().find(|s| s.id == id) {
                    let a = section.path.sample(0.0);
                    let b = section.path.sample(section.path.len_m());
                    bincode::serialize(&(section.from, section.to, a.position, a.rotation, b.position, b.rotation)).ok()?
                } else {
                    bincode::serialize(machines.rails().supports().iter().find(|s| s.id == id)?).ok()?
                }
            }
            Self::Cart(id) => {
                let cart = machines.rails().carts().iter().find(|c| c.id == id)?;
                // Exact observed pose/phase avoids removing a different provisional
                // cart with the same ID on the same section. If a correction
                // changes its movement, the stale remove is conservatively rejected.
                bincode::serialize(&(cart.section, cart.lane, cart.distance_m, cart.phase, Self::Rail(cart.section).signature(machines)?)).ok()?
            }
            Self::Endpoint(endpoint) => bincode::serialize(&machines.rail_endpoint_anchor(endpoint)?).ok()?,
        };
        let mut h = StateHasher::new();
        h.write_bytes(&bytes);
        Some(h.finish())
    }
}

impl TickRequest {
    pub(crate) fn observed_targets(&self, machines: &MachineSystem) -> Vec<ObservedTarget> {
        self.input.remove.map(ObservedObject::Machine).into_iter()
            .chain(self.inventory_actions.iter().copied().filter_map(ObservedObject::for_action))
            .filter_map(|object| object.signature(machines).map(|signature| ObservedTarget { object, signature }))
            .collect()
    }

    fn target_matches(&self, machines: &MachineSystem, object: ObservedObject) -> bool {
        let Some(observations) = self.network_observations.as_ref() else { return true };
        let Some(signature) = object.signature(machines) else { return false };
        observations.iter().any(|o| o.object == object && o.signature == signature)
    }
}

/// A checksum is a diagnostic checkpoint, not permission to predict a tick.
pub(crate) const NETWORK_HASH_INTERVAL: u64 = 8;
pub(crate) struct NetworkRoundCompletion { pub tick: TickId, pub checkpoint: Option<StateHashes> }
enum RoundReceipt { Full(Sender<StateHashes>), Peer(Sender<NetworkRoundCompletion>) }

/// Work for the simulation thread.
enum Job {
    Tick(Box<TickRequest>, bool),
    /// One agreed lockstep world tick including all active actor requests.
    /// Its hash is taken at the exact shared step boundary.
    NetworkBatch { requests: Vec<(u32, TickRequest)>, prediction: Option<(TickId, u32)>, reply: RoundReceipt, profile: Option<Arc<NetworkProfile>> },
    /// A locally captured, immutable action sequence. Never emits a hash or save.
    Predict { sequence: TickId, actor: u32, active_mask: u8, request: Box<TickRequest>, known: Vec<(u32,TickRequest)> },
    /// Capture the world part of a save between ticks; `eye` and `look` place the hand tool.
    Save { eye: Vec3, look: Vec3, host_checkpoint: bool, reply: Sender<WorldCapture> },
    /// Hash the authoritative state between ticks.
    Hash { reply: Sender<StateHashes> },
}

#[derive(Clone)]
pub struct TickResult {
    /// Tick this result completes.
    pub tick: TickId,
    /// False for local speculative presentation; canonical TPS does not count it.
    pub confirmed: bool,
    /// Canonical receipt only: keep the currently displayed speculative world
    /// and inventory; deliver accepted effects and tick progress exactly once.
    pub(crate) preserve_prediction: bool,
    pub updates: Vec<(u32, u64, Chunk, bool)>,
    pub machines: MachineSystem,
    pub tools: Toolbelt,
    pub meteors: MeteorSystem,
    pub stats: SimStats,
    pub active: Vec<u32>,
    /// Voxels in flight after this tick, for the renderer to animate.
    pub flights: Vec<Flight>,
    /// Rock fragments after this tick; shapes are shared, so the copy is cheap.
    pub fragments: Vec<Fragment>,
    /// The moon's field after this tick (gravity, spin, sky), without its mass ledger.
    pub body: MoonBody,
    pub world_rules: vi_core::config::WorldRules,
    /// Confirmed rules can differ from a reconciled speculative render branch.
    pub confirmed_world_rules: vi_core::config::WorldRules,
    /// Grains of debris in flight.
    pub grains: usize,
    pub tick_ms: f32,
    /// Where the tick spent its time and how long the worker idled before it.
    pub timings: SimTimings,
    pub player_impulse_m_s: Vec3,
    /// Network results carry one common world snapshot, and one independent
    /// tool/impulse outcome per participating actor. Empty in singleplayer.
    pub(crate) network_actors: Vec<ActorTickResult>,
}

#[derive(Clone)]
pub(crate) struct ActorTickResult {
    pub actor: u32,
    pub tools: Toolbelt,
    pub player_impulse_m_s: Vec3,
}

/// Hashes of the authoritative state, per subsystem so the first diverging one is visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateHashes {
    pub tick: TickId,
    pub voxels: u64,
    pub granular: u64,
    pub grains: u64,
    pub body: u64,
    pub machines: u64,
    pub tools: u64,
    pub meteors: u64,
    pub total: u64,
}

/// Everything one authoritative tick reads and writes. The worker thread owns one; tests and
/// replays drive the same type inline, so both paths run the same code in the same order.
pub(crate) struct AuthoritativeSim {
    pub world: VoxelWorld,
    pub sim: GranularSim,
    pub machines: MachineSystem,
    pub tools: Toolbelt,
    pub meteors: MeteorSystem,
    pub generator_revision: u64,
    pub tick: TickId,
}

impl AuthoritativeSim {
    pub fn new(world: VoxelWorld, sim: GranularSim, machines: MachineSystem, tools: Toolbelt,
        meteors: MeteorSystem, generator_revision: u64) -> Self {
        Self { world, sim, machines, tools, meteors, generator_revision, tick: TickId(0) }
    }

    /// Fork this worker simulation for deterministic replay, never by mutating
    /// the confirmed instance or carrying over asynchronous render streaming.
    fn fork_for_replay(&self) -> Self {
        Self {
            world: self.world.simulation_snapshot(),
            sim: self.sim.clone(),
            machines: self.machines.clone(),
            tools: self.tools.clone(),
            meteors: self.meteors.clone(),
            generator_revision: self.generator_revision,
            tick: self.tick,
        }
    }

    /// Runs one tick. Stage order is the protocol (see `SIMULATION_RULES_VERSION`): commands
    /// and tools, then granular matter, machines, meteors, loose debris, and the moon.
    /// `wait_ms` is profiling only and never read by the rules.
    pub fn tick(&mut self, request: &TickRequest, wait_ms: f32) -> TickResult {
        self.tick_with_grain_backend(request,wait_ms,None)
    }

    fn tick_with_grain_backend(&mut self,request:&TickRequest,wait_ms:f32,accelerator:Option<&mut dyn vi_world::debris::GrainFlightAccelerator>) -> TickResult {
        let Self { world, sim, machines, tools, meteors, generator_revision, tick } = self;
        *tick = tick.next();
        if let Some(rules) = request.world_rules { world.set_rules(rules); }
        let started = Instant::now();
        let mut timings = SimTimings { wait_ms, ..Default::default() };
        tools.copy_controls_from(&request.controls);
        tools.message = None;
        #[cfg(any(debug_assertions, test))]
        tools.debug_results.clear();
        if request.capsule_landed { machines.finish_capsule_descent(); }
        if request.grant_progression {
            machines.grant_all_upgrades_and_buildings();
            machines.credits = crate::game::DEBUG_MAX_CREDITS;
            tools.message = Some("Test: upgrades, buildings and maximum credits granted".into());
        }
        for &(quota, index) in &request.reward_toggles { machines.choose_observed_reward(quota, index); }
        for &id in &request.reward_pickups { machines.collect_reward(id, request.eye, request.look); }
        let progression = machines.progression().clone();
        tools.sync_campaign(
            machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
            progression.shovel_capacity_voxels, progression.dynamite_energy,
        );
        for &action in &request.inventory_actions { tools.apply_inventory_action(action, machines, world); }
        world.advance_flights();
        let input = ToolInput { player_capsule: (!request.player_noclip).then_some(request.player_capsule), ..request.input };
        tools.apply_tick(world, machines, request.target, request.eye, request.look, input, 1.0 / SIM_HZ, !request.paused);
        let player_impulse_m_s = if request.paused { Vec3::ZERO } else {
            let blast = if request.player_noclip { Vec3::ZERO } else {
                crate::blast::player_impulse(
                    &tools.blast_events, request.player_capsule.center,
                    world.up_at(request.focus), world.body().voxel_m(), request.player_mass_kg,
                )
            };
            blast + tools.recoil_m_s
        };
        if let Some(fraction) = request.ship_fraction {
            ship_fraction(world, fraction);
        }
        if request.send_rocket {
            machines.send_rockets_off();
        }
        timings.tools_ms = started.elapsed().as_secs_f32() * 1000.0;
        if !request.paused {
            let drone_eye = request.focus + world.up_at(request.focus) * (1.5 * vi_core::units::VOXELS_PER_METRE);
            tools.step_drone(world, drone_eye, request.look, 1.0 / SIM_HZ);
            if !request.player_noclip && request.foot_pressure.feet != 0 {
                sim.apply_capsule_pressure(world, request.player_capsule, request.look, request.foot_pressure);
            }
            if !request.player_noclip {
                sim.wake_player_contacts(world, request.player_capsule);
            }
            configure_simulation_area(sim, world, machines, request.focus);
            let obstacles = granular_obstacles(machines);
            let granular_started = Instant::now();
            if let Some(budget) = request.budget {
                sim.step_budgeted_with_obstacles(world, request.focus, budget, &obstacles);
                timings.granular_ms = granular_started.elapsed().as_secs_f32() * 1000.0;
                let machines_started = Instant::now();
                machines.tick_budgeted(world, request.focus, MachineBudget { max_machines: 1024 });
                timings.machines_ms = machines_started.elapsed().as_secs_f32() * 1000.0;
            } else {
                sim.step_with_obstacles(world, &obstacles);
                timings.granular_ms = granular_started.elapsed().as_secs_f32() * 1000.0;
                let machines_started = Instant::now();
                machines.tick(world);
                timings.machines_ms = machines_started.elapsed().as_secs_f32() * 1000.0;
            }
            sim.capture_production_wakes(world);
            meteors.set_observer(request.focus);
            if let Some(strike) = meteors.step(world, 1.0 / SIM_HZ).last() {
                tools.message = Some(crate::meteors::strike_message(strike));
            }
            let debris_started = Instant::now();
            let hit_energy = step_loose_matter_with_backend(world,machines,1.0/SIM_HZ,accelerator);
            timings.debris_ms = debris_started.elapsed().as_secs_f32() * 1000.0;
            if hit_energy > 0.0 {
                tools.suit_hit_count += 1;
                tools.suit_hit_energy = hit_energy;
            }
            step_body(world, machines, tools, request.focus, generator_revision, 1.0 / SIM_HZ);
        }
        let progression = machines.progression().clone();
        tools.sync_campaign(
            machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
            progression.shovel_capacity_voxels, progression.dynamite_energy,
        );
        let world_started = Instant::now();
        world.protect_simulation(sim.active_chunks());
        world.stream_visible(&[], request.focus);
        let updates = world.drain_simulation_updates();
        timings.world_updates_ms = world_started.elapsed().as_secs_f32() * 1000.0;
        let snapshot_started = Instant::now();
        let mut result = TickResult {
            tick: *tick,
            player_impulse_m_s,
            updates,
            machines: machines.clone(),
            tools: tools.clone(),
            meteors: meteors.clone(),
            stats: sim.stats,
            active: sim.active_chunks().to_vec(),
            flights: world.flights().to_vec(),
            fragments: world.fragments().to_vec(),
            body: world.body_query_copy(), world_rules: world.rules(), confirmed_world_rules: world.rules(),
            grains: world.grain_count(),
            tick_ms: 0.0,
            timings,
            network_actors: Vec::new(), confirmed: true, preserve_prediction: false,
        };
        result.timings.snapshot_ms = snapshot_started.elapsed().as_secs_f32() * 1000.0;
        result.timings.tick_ms = started.elapsed().as_secs_f32() * 1000.0;
        result.tick_ms = result.timings.tick_ms;
        result
    }

    /// One authoritative *world* tick per complete network round, independent
    /// of actor count. Actor-local commands, inventories, drones and contact
    /// requests run in stable actor order before any shared-time subsystem.
    /// Only then does the world advance its global clocks and emit one snapshot.
    pub(crate) fn network_round(
        &mut self,
        requests: &[(u32, TickRequest)],
        actor_tools: &mut BTreeMap<u32, Toolbelt>,
        actor_positions: &mut BTreeMap<u32, Vec3>,
        wait_ms: f32,
    ) -> Result<TickResult> {
        self.network_round_inner(requests, actor_tools, actor_positions, wait_ms, true)
    }

    fn network_round_inner(
        &mut self,
        requests: &[(u32, TickRequest)],
        actor_tools: &mut BTreeMap<u32, Toolbelt>,
        actor_positions: &mut BTreeMap<u32, Vec3>,
        wait_ms: f32, stream: bool,
    ) -> Result<TickResult> {
        anyhow::ensure!((1..=vi_core::lockstep::MAX_PLAYERS).contains(&requests.len())
            && requests.windows(2).all(|pair| pair[0].0 < pair[1].0), "invalid canonical actor batch");
        anyhow::ensure!(actor_tools.keys().all(|actor| actor_positions.contains_key(actor)
            || requests.binary_search_by_key(actor, |(id, _)| *id).is_ok()),
            "retained actor inventory is missing its last position");
        let Self { world, sim, machines, tools, meteors, generator_revision, tick } = self;
        *tick = tick.next();
        // Stable actor zero is the world owner/host. Unauthorized proposals never mutate rules.
        if let Some(rules) = requests.iter().find(|(actor, _)| *actor == 0).and_then(|(_, request)| request.world_rules) {
            world.set_rules(rules);
        }
        let started = Instant::now();
        let mut timings = SimTimings { wait_ms, ..Default::default() };
        let dt = 1.0 / SIM_HZ;
        // All intake/debris flights use this same world clock. In particular a
        // new flight emitted by actor 0 is not aged again by actor 1's command.
        world.advance_flights();
        for (actor, request) in requests {
            actor_positions.insert(*actor, request.focus);
            actor_tools.entry(*actor).or_insert_with(|| {
                if *actor == 0 { tools.clone() } else { Toolbelt::new() }
            });
        }
        // The legacy optional actor target is accepted only if it exists. The
        // grant itself always changes the shared, persisted world campaign.
        if requests.iter().any(|(actor, request)| request.inventory_actions.iter().any(|action| {
            matches!(action, InventoryAction::GrantAll { target }
                if requests.binary_search_by_key(&target.unwrap_or(*actor), |(id, _)| *id).is_ok())
        })) {
            machines.grant_all_world_progression();
        }
        for (&actor, inventory) in actor_tools.iter_mut() {
            let Ok(index) = requests.binary_search_by_key(&actor, |(id, _)| *id) else {
                // A retired actor supplies no contacts or commands, but its
                // already launched world objects and conserved cargo survive.
                inventory.step_disconnected(world, machines, dt);
                machines.finish_actor_capsule_descent(actor);
                continue;
            };
            let request = &requests[index].1;
            inventory.copy_controls_from(&request.controls);
            inventory.message = None;
            #[cfg(any(debug_assertions, test))]
            inventory.debug_results.clear();
            if request.capsule_landed { machines.finish_actor_capsule_descent(actor); }
            for &(quota, index) in &request.reward_toggles { machines.choose_observed_reward(quota, index); }
            for &id in &request.reward_pickups { machines.collect_reward(id, request.eye, request.look); }
            let progression = machines.progression().clone();
            inventory.sync_campaign(
                machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
                progression.shovel_capacity_voxels, progression.dynamite_energy,
            );
            for &action in &request.inventory_actions {
                if ObservedObject::for_action(action).is_none_or(|object| request.target_matches(machines, object)) {
                    inventory.apply_inventory_action(action, machines, world);
                }
            }
            let mut input = ToolInput { player_capsule: (!request.player_noclip).then_some(request.player_capsule), ..request.input };
            if input.remove.is_some_and(|id| !request.target_matches(machines, ObservedObject::Machine(id))) {
                input.remove = None;
                input.primary = false; input.secondary = false;
                input.primary_pressed = false; input.secondary_pressed = false;
            }
            inventory.apply_tick(world, machines, request.target, request.eye, request.look, input, dt, true);
            let drone_eye = request.focus + world.up_at(request.focus) * (1.5 * vi_core::units::VOXELS_PER_METRE);
            inventory.step_drone(world, drone_eye, request.look, dt);
            if !request.player_noclip && request.foot_pressure.feet != 0 {
                sim.apply_capsule_pressure(world, request.player_capsule, request.look, request.foot_pressure);
            }
            if !request.player_noclip { sim.wake_player_contacts(world, request.player_capsule); }
        }
        // Any accepted explosion affects each active actor, not just its owner.
        // Recoil is still produced only by that actor's own tool.
        let blasts: Vec<_> = actor_tools.values().flat_map(|inventory| inventory.blast_events.iter().copied()).collect();
        let impulses: BTreeMap<_, _> = requests.iter().map(|(actor, request)| {
            let impulse = if request.player_noclip { Vec3::ZERO } else {
                crate::blast::player_impulse(&blasts, request.player_capsule.center,
                    world.up_at(request.focus), world.body().voxel_m(), request.player_mass_kg)
            };
            (*actor, impulse + actor_tools[actor].recoil_m_s)
        }).collect();
        timings.tools_ms = started.elapsed().as_secs_f32() * 1000.0;

        let focuses: Vec<_> = requests.iter().map(|(_, request)| request.focus).collect();
        sim.set_simulation_areas(world, &focuses,
            world.rules().simulation_radius_m as f32 * vi_core::units::VOXELS_PER_METRE);
        let obstacles = granular_obstacles(machines);
        let granular_started = Instant::now();
        sim.step_budgeted_with_focuses(world, &focuses, SimBudget::default(), &obstacles);
        timings.granular_ms = granular_started.elapsed().as_secs_f32() * 1000.0;
        let machines_started = Instant::now();
        machines.tick_budgeted_with_focuses(world, &focuses, MachineBudget { max_machines: 1024 });
        timings.machines_ms = machines_started.elapsed().as_secs_f32() * 1000.0;

        sim.capture_production_wakes(world);

        // A single global meteor event stream; rotate the observer through
        // active stable actor IDs using the shared tick, not wall time.
        let observer = focuses[((tick.0 - 1) % focuses.len() as u64) as usize];
        meteors.set_observer(observer);
        if let Some(strike) = meteors.step(world, dt).last() {
            for (actor, _) in requests {
                actor_tools.get_mut(actor).unwrap().message = Some(crate::meteors::strike_message(strike));
            }
        }
        let debris_started = Instant::now();
        if world.grain_count() != 0 || world.fragment_count() != 0 {
            let buildings: Vec<_> = machines.model_colliders().map(obstacle).collect();
            if world.fragment_count() > 0 { vi_physics::fragments::step_fragments(world, dt, &buildings); }
            if world.grain_count() > 0 {
                // Do not add actor capsules to loose-matter world geometry: a player
                // must never burst a coherent sand portion, regardless of prediction.
                world.step_debris_with_contacts(dt, &[], &buildings);
            }
        }
        timings.debris_ms = debris_started.elapsed().as_secs_f32() * 1000.0;
        step_body_for_actors(world, machines,
            actor_tools.iter().map(|(actor, inventory)| (inventory, actor_positions[actor])),
            generator_revision, dt);

        let progression = machines.progression().clone();
        for inventory in actor_tools.values_mut() {
            inventory.sync_campaign(
                machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
                progression.shovel_capacity_voxels, progression.dynamite_energy,
            );
        }
        let world_started = Instant::now();
        world.protect_simulation(sim.active_chunks());
        if stream && (tick.0==1 || tick.0.is_multiple_of(8)) {
            let mut visible=Vec::new();
            for &focus in &focuses {
                let center=focus.floor().as_ivec3().div_euclid(glam::IVec3::splat(vi_world::CHUNK_SIZE));
                for z in -1..=1 {for y in -1..=1 {for x in -1..=1 {visible.extend(world.chunk_index(center+glam::IVec3::new(x,y,z)).map(|i|i as u32));}}}
            }
            visible.sort_unstable();visible.dedup();world.stream_visible(&visible,focuses[0]);
        }
        let updates=world.drain_network_updates();
        timings.world_updates_ms = world_started.elapsed().as_secs_f32() * 1000.0;
        let snapshot_started = Instant::now();
        let network_actors = requests.iter().map(|(actor, _)| ActorTickResult {
            actor: *actor, tools: actor_tools[actor].clone(), player_impulse_m_s: impulses[actor],
        }).collect();
        let mut result = TickResult {
            tick: *tick, updates, machines: machines.clone(), tools: tools.clone(), meteors: meteors.clone(),
            stats: sim.stats, active: sim.active_chunks().to_vec(), flights: world.flights().to_vec(),
            fragments: world.fragments().to_vec(), body: world.body_query_copy(), world_rules: world.rules(), confirmed_world_rules: world.rules(), grains: world.grain_count(),
            tick_ms: 0.0, timings, player_impulse_m_s: Vec3::ZERO, network_actors, confirmed: true, preserve_prediction: false,
        };
        result.timings.snapshot_ms = snapshot_started.elapsed().as_secs_f32() * 1000.0;
        result.timings.tick_ms = started.elapsed().as_secs_f32() * 1000.0;
        result.tick_ms = result.timings.tick_ms;
        Ok(result)
    }

    /// Hash of the authoritative state between ticks. Reads only; render data (GPU buffers,
    /// flights, which regions are resident) is not part of it.
    pub fn state_hashes(&self) -> StateHashes {
        self.state_hashes_for(SIMULATION_RULES_VERSION, true)
    }

    /// Keep the approved v7 physics baseline comparable after adding production counters.
    #[cfg(test)]
    pub(crate) fn state_hashes_v7_reference(&self) -> StateHashes {
        self.state_hashes_for(7, false)
    }

    fn state_hashes_for(&self, rules_version: u32, hash_production: bool) -> StateHashes {
        self.state_hashes_with_voxels(rules_version,hash_production,None)
    }

    fn state_hashes_with_voxels(&self, rules_version:u32, hash_production:bool, cached_voxels:Option<u64>) -> StateHashes {
        let serialized = |bytes: Vec<u8>| { let mut h = StateHasher::new(); h.write_bytes(&bytes); h.finish() };
        let voxels=cached_voxels.unwrap_or_else(|| {
            let mut h=StateHasher::new();
            self.world.visit_edits(|index,cells| {h.write_u32(index);h.write_bytes(&cells);});
            h.finish()
        });
        let mut granular = StateHasher::new();
        self.sim.hash_state_with_production(&mut granular, rules_version >= 35);
        let mut grains = StateHasher::new();
        let individual = self.world.export_individual_grains();
        grains.write_u64(individual.len() as u64);
        for (p, v, m) in individual {
            grains.write_f32s(&p.to_array());
            grains.write_f32s(&v.to_array());
            grains.write_u32(m as u32);
        }
        let balls = self.world.export_sand_balls();
        grains.write_u64(balls.len() as u64);
        for (p, v, m, n) in balls {
            grains.write_f32s(&p.to_array());
            grains.write_f32s(&v.to_array());
            grains.write_u32(m as u32);
            grains.write_u32(n);
        }
        if rules_version >= 20 {
            self.world.hash_fragments(&mut grains);
        }
        let body = if rules_version >= 35 {
            serialized(bincode::serialize(&(self.world.body().save_state(), self.world.rules())).unwrap_or_default())
        } else { serialized(bincode::serialize(&self.world.body().save_state()).unwrap_or_default()) };
        let mut machines = StateHasher::new();
        machines.write_bytes(&bincode::serialize(&self.machines.save_state()).unwrap_or_default());
        let rails = self.machines.rails_save();
        if !rails.is_empty() {
            machines.write_bytes(&bincode::serialize(&rails).expect("serializing rail state for replay"));
        }
        let campaign = self.machines.campaign();
        crate::save::hash_campaign(campaign, &mut machines, rules_version >= 34);
        if hash_production {
            machines.write_u64(campaign.production.drilled);
            machines.write_u64(campaign.production.delivered);
            machines.write_u64(campaign.production.compressed);
        }
        let mut tools = StateHasher::new();
        self.tools.hash_state(&mut tools, rules_version >= 10, rules_version >= 34);
        let meteors = serialized(bincode::serialize(&self.meteors).unwrap_or_default());
        let parts = [voxels, granular.finish(), grains.finish(), body, machines.finish(), tools.finish(), meteors];
        let mut total = StateHasher::new();
        total.write_u32(rules_version);
        total.write_u64(self.tick.0);
        parts.iter().for_each(|&p| total.write_u64(p));
        StateHashes {
            tick: self.tick, voxels: parts[0], granular: parts[1], grains: parts[2], body: parts[3],
            machines: parts[4], tools: parts[5], meteors: parts[6], total: total.finish(),
        }
    }
}

/// The speculative branch owns independent voxel storage and its own actor
/// inventories. The worker's original state is always canonical, including
/// hashes, save captures and the irreversible effect counters.
struct PredictionBranch {
    state: AuthoritativeSim,
    actors: BTreeMap<u32, Toolbelt>,
    positions: BTreeMap<u32, Vec3>,
}

#[derive(Clone)]
struct PendingRound {
    sequence: TickId,
    request: TickRequest,
    known: Vec<(u32, TickRequest)>,
    mask: u8,
    signature: Option<Vec<u8>>,
    local_digest: Option<u64>,
    updates: Vec<(u32, u64, Chunk, bool)>,
}

/// Up to two non-conflicting authoritative corrections can be coalesced. The
/// third confirmation, a local outcome change, overlapping changed bricks,
/// roster change or an empty prediction suffix always repairs immediately.
const MAX_DEFERRED_RECONCILIATIONS: u8 = 2;
const MAX_RECONCILIATION_AGE: std::time::Duration = std::time::Duration::from_millis(100);

#[derive(Default)]
struct NetworkPrediction {
    pending: VecDeque<PendingRound>,
    branch: Option<PredictionBranch>,
    // Most recent authoritative remote poses/controls, with no repeated clicks.
    remote: BTreeMap<u32, TickRequest>,
    touched: BTreeSet<u32>,
    promotable: Option<(TickId,Vec<u8>,TickResult)>,
    deferred: u8,
    deferred_since: Option<Instant>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ReconciliationKind { Exact, Deferred, Corrected }
struct Reconciliation {
    result: TickResult,
    kind: ReconciliationKind,
    replayed: usize,
    fork_ms: f64,
    replay_ms: f64,
    delta_ms: f64,
}
impl Reconciliation {
    fn receipt(result: TickResult, kind: ReconciliationKind) -> Self {
        Self { result, kind, replayed: 0, fork_ms: 0.0, replay_ms: 0.0, delta_ms: 0.0 }
    }
}

fn neutral_remote(request: &TickRequest) -> TickRequest {
    let mut r = request.clone();
    r.input = ToolInput { anchor: r.input.anchor, ..Default::default() };
    r.foot_pressure = FootPressure::default();
    r.world_rules = None;
    r.inventory_actions.clear();
    r.reward_toggles.clear();
    r.reward_pickups.clear();
    r.ship_fraction = None;
    r.send_rocket = false;
    r.grant_progression = false;
    r
}

impl NetworkPrediction {
    fn fork(state: &AuthoritativeSim, actors: &BTreeMap<u32, Toolbelt>,
        positions: &BTreeMap<u32, Vec3>) -> PredictionBranch {
        PredictionBranch { state: state.fork_for_replay(), actors: actors.clone(), positions: positions.clone() }
    }

    fn guessed_batch(remote:&BTreeMap<u32,TickRequest>,actor:u32,mask:u8,local:&TickRequest,known:&[(u32,TickRequest)]) -> Vec<(u32,TickRequest)> {
        let mut batch:Vec<_>=remote.iter().filter(|(id,_)|**id!=actor && mask&(1<<**id)!=0).map(|(&id,r)|(id,neutral_remote(r))).collect();
        for (id,r) in known {
            if *id==actor || mask&(1<<*id)==0 {continue;}
            if let Some((_,old))=batch.iter_mut().find(|(candidate,_)|candidate==id) {*old=r.clone();} else {batch.push((*id,r.clone()));}
        }
        batch.push((actor,local.clone())); batch.sort_unstable_by_key(|(id,_)|*id); batch
    }

    fn step(branch:&mut PredictionBranch,batch:&[(u32,TickRequest)]) -> Result<TickResult> {
        branch.state.network_round_inner(batch,&mut branch.actors,&mut branch.positions,0.0,false)
    }

    fn signature(batch:&[(u32,TickRequest)]) -> Option<Vec<u8>> {
        #[cfg(any(debug_assertions,test,vi_eos))]
        {
            #[cfg(any(debug_assertions,test))] use crate::recording::format::TickCommand;
            #[cfg(not(any(debug_assertions,test)))] use crate::network_tick::TickCommand;
            let records:Vec<_>=batch.iter().map(|(actor,r)|(*actor,TickCommand::from_request(r),&r.network_observations,r.controls.rail_mode)).collect();
            bincode::serialize(&records).ok()
        }
        #[cfg(not(any(debug_assertions,test,vi_eos)))] { let _=batch;None }
    }

    /// Reuse the existing single speculative world when its normalized inputs
    /// match exactly. No extra world checkpoint is allocated for this fast path.
    fn promote_single(&mut self,state:&mut AuthoritativeSim,actors:&mut BTreeMap<u32,Toolbelt>,positions:&mut BTreeMap<u32,Vec3>,sequence:TickId,canonical:&[(u32,TickRequest)]) -> Option<TickResult> {
        let (tick,signature,_)=self.promotable.as_ref()?;
        if self.deferred != 0 || self.pending.len()!=1 || *tick!=sequence || self.pending.front()?.sequence!=sequence || Self::signature(canonical).as_ref()!=Some(signature) {return None;}
        let branch=self.branch.take()?;
        if branch.state.tick!=sequence {self.branch=Some(branch);return None;}
        let (_,_,mut result)=self.promotable.take()?;
        self.pending.pop_front();self.touched.clear();
        self.remote=canonical.iter().map(|(id,r)|(*id,r.clone())).collect();
        *state=branch.state;*actors=branch.actors;*positions=branch.positions;
        result.confirmed=true;result.updates.clear();self.deferred_since=None;Some(result)
    }

    fn confirmed_effects(result: &mut TickResult, state: &AuthoritativeSim,
        actors: &BTreeMap<u32, Toolbelt>, local: u32, impulse: Vec3) {
        // Inventories, terrain, machine placements and tools are predicted.
        // Discrete external sounds/VFX and physical impulses are delivered
        // only once, from the canonical result, never from replayed guesses.
        result.meteors = state.meteors.clone();
        result.confirmed_world_rules = state.world.rules();
        let fallback = Toolbelt::new();
        let canonical = actors.get(&local).unwrap_or(if local == 0 { &state.tools } else { &fallback });
        if let Some(view) = result.network_actors.iter_mut().find(|r| r.actor == local) {
            view.tools.copy_confirmed_effects_from(canonical);
            view.player_impulse_m_s = impulse;
        }
    }

    fn local_digest(result: &TickResult, actor: u32) -> Option<u64> {
        let tools = &result.network_actors.iter().find(|r| r.actor == actor)?.tools;
        let mut hash = StateHasher::new();
        tools.hash_state(&mut hash, true, true);
        tools.hash_network_progression(&mut hash);
        Some(hash.finish())
    }

    fn complete_signature(batch: &[(u32, TickRequest)], mask: u8) -> Option<Vec<u8>> {
        if batch.len() == mask.count_ones() as usize { Self::signature(batch) } else { None }
    }

    // Only an actual changed 8-cube brick that a later prediction also wrote
    // requires an immediate repair, not another player's changing pose alone.
    fn overlapping_conflict(head: &PendingRound, pending: &VecDeque<PendingRound>, result: &TickResult) -> bool {
        if pending.is_empty() { return false; }
        let mut future = BTreeMap::<u32,u64>::new();
        for p in pending { for (index, mask, _, _) in &p.updates { *future.entry(*index).or_default() |= mask; } }
        if future.is_empty() { return false; }
        let predicted: BTreeMap<_,_> = head.updates.iter().map(|u| (u.0,u)).collect();
        let actual: BTreeMap<_,_> = result.updates.iter().map(|u| (u.0,u)).collect();
        for (index, future_mask) in future {
            let p = predicted.get(&index); let a = actual.get(&index);
            let affected = (p.map_or(0, |u|u.1) | a.map_or(0, |u|u.1)) & future_mask;
            if affected == 0 { continue; }
            match (p,a) {
                (Some(p),Some(a)) if p.3 == a.3 && (p.2.changed_bricks(&a.2) & affected) == 0 => {},
                _ => return true,
            }
        }
        false
    }

    fn receipt_only(mut result: TickResult, kind: ReconciliationKind) -> Reconciliation {
        result.updates.clear();
        result.preserve_prediction = true;
        Reconciliation::receipt(result, kind)
    }

    fn predict(&mut self, state: &AuthoritativeSim, actors: &BTreeMap<u32, Toolbelt>,
        positions: &BTreeMap<u32, Vec3>, sequence: TickId, actor: u32, mask: u8,
        request: TickRequest) -> Result<TickResult> { self.predict_known(state,actors,positions,sequence,actor,mask,request,Vec::new()) }

    fn predict_known(&mut self,state:&AuthoritativeSim,actors:&BTreeMap<u32,Toolbelt>,positions:&BTreeMap<u32,Vec3>,sequence:TickId,actor:u32,mask:u8,request:TickRequest,known:Vec<(u32,TickRequest)>) -> Result<TickResult> {
        anyhow::ensure!(self.pending.len() < vi_core::prediction::MAX_PREDICTED_ROUNDS,
            "Prediction window is full");
        anyhow::ensure!(sequence.0 == state.tick.0 + self.pending.len() as u64 + 1,
            "Non-consecutive prediction");
        let branch = self.branch.get_or_insert_with(|| Self::fork(state, actors, positions));
        let batch=Self::guessed_batch(&self.remote,actor,mask,&request,&known);
        let mut result=Self::step(branch,&batch)?;
        let signature = Self::complete_signature(&batch,mask);
        self.promotable=if self.pending.is_empty() && self.deferred == 0 {signature.clone().map(|sig|(sequence,sig,result.clone()))} else {None};
        self.touched.extend(result.updates.iter().map(|u| u.0));
        self.pending.push_back(PendingRound { sequence, request, known, mask, signature,
            local_digest: Self::local_digest(&result, actor), updates: result.updates.clone() });
        result.confirmed = false;
        Self::confirmed_effects(&mut result, state, actors, actor, Vec3::ZERO);
        if let Some(view) = result.network_actors.iter_mut().find(|r| r.actor == actor) {
            view.tools.message = None;
            #[cfg(any(debug_assertions, test))]
            view.tools.debug_results.clear();
        }
        Ok(result)
    }

    fn reconcile(&mut self, state: &AuthoritativeSim, actors: &BTreeMap<u32, Toolbelt>,
        positions: &BTreeMap<u32, Vec3>, sequence: TickId, actor: u32,
        canonical: &[(u32, TickRequest)], mut result: TickResult) -> Result<Reconciliation> {
        anyhow::ensure!(result.tick == sequence, "Incorrect confirmed tick");
        let Some(head) = self.pending.pop_front() else { anyhow::bail!("Missing local prediction"); };
        anyhow::ensure!(head.sequence == sequence, "Incorrect prediction acknowledgement");
        self.remote = canonical.iter().map(|(id, r)| (*id, r.clone())).collect();
        let mask = canonical.iter().fold(0u8, |mask, (id, _)| mask | (1 << id));
        let exact = self.deferred == 0 && head.signature.is_some() && head.signature == Self::signature(canonical);
        if exact {
            // Canonical state reached the same head state: the existing suffix
            // is still valid. No fork, replay or GPU upload is necessary.
            self.touched = self.pending.iter().flat_map(|p| p.updates.iter().map(|u|u.0)).collect();
            self.promotable = None;
            if self.pending.is_empty() {
                self.branch = None;
                result.updates.clear();
                return Ok(Reconciliation::receipt(result, ReconciliationKind::Exact));
            }
            return Ok(Self::receipt_only(result, ReconciliationKind::Exact));
        }
        let local = canonical.iter().find(|(id,_)| *id == actor);
        let command_same = local.is_some_and(|(id,request)| Self::signature(&[(*id,request.clone())])
            == Self::signature(&[(actor,head.request.clone())]));
        let local_same = head.local_digest.is_some() && head.local_digest == Self::local_digest(&result,actor);
        let now = Instant::now();
        if !self.pending.is_empty() && head.signature.is_some() && head.mask == mask && command_same && local_same
            && !canonical.iter().any(|(_, request)| request.world_rules.is_some())
            && self.deferred < MAX_DEFERRED_RECONCILIATIONS
            && self.deferred_since.is_none_or(|since| now.saturating_duration_since(since) < MAX_RECONCILIATION_AGE)
            && !Self::overlapping_conflict(&head,&self.pending,&result) {
            // A harmless remote discrepancy can be reconciled with the next
            // receipts. Keep displaying the locally advanced branch. Any
            // canonical edits still join the eventual replacement union.
            self.touched.extend(result.updates.iter().map(|u|u.0));
            self.deferred += 1;
            self.deferred_since.get_or_insert(now);
            self.promotable = None;
            return Ok(Self::receipt_only(result, ReconciliationKind::Deferred));
        }
        let timings = result.timings;
        let tick_ms = result.tick_ms;
        let impulse = result.network_actors.iter().find(|r| r.actor == actor)
            .map_or(Vec3::ZERO, |r| r.player_impulse_m_s);
        let mut replace = std::mem::take(&mut self.touched);
        replace.extend(result.updates.iter().map(|u| u.0));
        let old_branch = self.branch.take();
        self.promotable=None;
        self.deferred = 0;
        self.deferred_since = None;
        let mut fork_ms = 0.0;
        let mut replay_ms = 0.0;
        let replayed = self.pending.len();
        if replayed != 0 {
            let began = Instant::now();
            let mut branch = Self::fork(state, actors, positions);
            fork_ms = began.elapsed().as_secs_f64()*1000.0;
            let began = Instant::now();
            for round in &mut self.pending {
                let batch=Self::guessed_batch(&self.remote,actor,mask,&round.request,&round.known);
                let replay=Self::step(&mut branch,&batch)?;
                round.mask = mask;
                round.signature = Self::complete_signature(&batch,mask);
                round.local_digest = Self::local_digest(&replay,actor);
                round.updates = replay.updates.clone();
                if replayed==1 { self.promotable=round.signature.clone().map(|sig|(round.sequence,sig,replay.clone())); }
                anyhow::ensure!(replay.tick == round.sequence, "Incorrect replay tick");
                self.touched.extend(replay.updates.iter().map(|u| u.0));
                result = replay;
            }
            replay_ms = began.elapsed().as_secs_f64()*1000.0;
            replace.extend(self.touched.iter().copied());
            self.branch = Some(branch);
        }
        // Compare the previous displayed branch to the corrected branch. A
        // region with equal bytes does not need replacing, and only the actual
        // differing 8-cube bricks are dirtied when it does change.
        let began = Instant::now();
        let corrected = self.branch.as_ref().map_or(&state.world, |branch| &branch.state.world);
        result.updates = replace.into_iter().filter_map(|index| match &old_branch {
            Some(old) => corrected.reconciliation_delta(&old.state.world,index),
            None => Some(corrected.reconciliation_update(index)),
        }).collect();
        drop(old_branch);
        let delta_ms = began.elapsed().as_secs_f64()*1000.0;
        // Expose the authoritative tick number even when presentation is ahead.
        result.tick = sequence;
        result.confirmed = true;
        result.preserve_prediction = false;
        result.timings = timings;
        result.tick_ms = tick_ms;
        Self::confirmed_effects(&mut result, state, actors, actor, impulse);
        Ok(Reconciliation { result, kind: ReconciliationKind::Corrected, replayed, fork_ms, replay_ms, delta_ms })
    }

}

pub struct SimWorker {
    requests: Option<SyncSender<Job>>,
    results: Receiver<TickResult>,
    thread: Option<JoinHandle<()>>,
    /// One immutable world snapshot per job, including a complete network round.
    pending_results: usize,
    network_profile: Option<Arc<NetworkProfile>>,
}

fn network_hashes(state: &AuthoritativeSim, actor_tools: &BTreeMap<u32, Toolbelt>,
    actor_positions: &BTreeMap<u32, Vec3>) -> StateHashes {
    network_hashes_cached(state,actor_tools,actor_positions).0
}

fn network_hashes_cached(state:&AuthoritativeSim,actor_tools:&BTreeMap<u32,Toolbelt>,actor_positions:&BTreeMap<u32,Vec3>) -> (StateHashes,usize) {
    if actor_tools.is_empty() { return (state.state_hashes(),0); }
    let (digest,recomputed)=state.world.network_voxel_digest();
    let mut hashes=state.state_hashes_with_voxels(SIMULATION_RULES_VERSION,true,Some(digest));
    if !actor_tools.is_empty() {
        let mut h = StateHasher::new();
        for (&actor, tools) in actor_tools {
            h.write_u32(actor);
            tools.hash_state(&mut h, true, true);
            h.write_f32s(&actor_positions[&actor].to_array());
        }
        hashes.tools = h.finish();
        let mut total = StateHasher::new();
        total.write_u32(NETWORK_SIMULATION_RULES_VERSION);
        total.write_u64(hashes.tick.0);
        for part in [hashes.voxels, hashes.granular, hashes.grains, hashes.body,
            hashes.machines, hashes.tools, hashes.meteors] { total.write_u64(part); }
        hashes.total = total.finish();
    }
    (hashes,recomputed)
}

/// Wall-clock telemetry only. Keep the four phases separate to distinguish
/// a slow network from repeated speculative simulation on a busy CPU.
#[derive(Default)]
struct NetworkWorkTimings {
    count: [u32; 4],
    total_ms: [f64; 4],
    max_ms: [f64; 4],
    replayed: usize,
    local_advances: u32,
    promoted: usize,
    matched_heads: usize,
    deferred_receipts: usize,
    fork_ms: f64,
    replay_ms: f64,
    delta_ms: f64,
    recomputed_regions:usize,
}

impl NetworkWorkTimings {
    fn record(&mut self, phase: usize, began: Instant) {
        let ms = began.elapsed().as_secs_f64() * 1000.0;
        self.count[phase] += 1;
        self.total_ms[phase] += ms;
        self.max_ms[phase] = self.max_ms[phase].max(ms);
    }

    fn mean(&self, phase: usize) -> f64 {
        self.total_ms[phase] / f64::from(self.count[phase].max(1))
    }

    fn report(&self, seconds: f64, profile: Option<&NetworkProfile>, world: &VoxelWorld) {
        log::info!(
            "network worker: {:.1} confirmed TPS, prediction {:.2}/{:.2}ms, canonical {:.2}/{:.2}ms, reconciliation {:.2}/{:.2}ms, hash {:.2}/{:.2}ms (mean/max), {} speculative ticks replayed",
            f64::from(self.count[1]) / seconds,
            self.mean(0), self.max_ms[0], self.mean(1), self.max_ms[1],
            self.mean(2), self.max_ms[2], self.mean(3), self.max_ms[3], self.replayed,
        );
        if let Some(profile) = profile {
            let modified_regions=world.modified_region_count();
            let raw_voxel_bytes=modified_regions.saturating_mul((vi_world::CHUNK_SIZE as usize).pow(3)).saturating_mul(std::mem::size_of::<vi_core::MaterialId>());
            let (individual_grains,sand_balls)=world.debris_profile_counts();
            profile.record(format_args!("worker seconds={seconds:.3} confirmed_tps={:.2} local_tps={:.2} exact_promotions={} matched_heads={} deferred_receipts={} recomputed_regions={} prediction_count={} prediction_mean_ms={:.2} prediction_max_ms={:.2} canonical_count={} canonical_mean_ms={:.2} canonical_max_ms={:.2} replay_count={} reconciliation_count={} reconciliation_mean_ms={:.2} reconciliation_max_ms={:.2} fork_total_ms={:.2} replay_total_ms={:.2} delta_total_ms={:.2} hash_count={} hash_mean_ms={:.2} hash_max_ms={:.2} modified_regions_last_tick={modified_regions} raw_voxel_bytes_last_tick={raw_voxel_bytes} individual_grains_last_tick={individual_grains} sand_balls_last_tick={sand_balls} fragments_last_tick={}", f64::from(self.count[1])/seconds,f64::from(self.local_advances)/seconds,self.promoted,self.matched_heads,self.deferred_receipts,self.recomputed_regions,self.count[0],self.mean(0),self.max_ms[0],self.count[1],self.mean(1),self.max_ms[1],self.replayed,self.count[2],self.mean(2),self.max_ms[2],self.fork_ms,self.replay_ms,self.delta_ms,self.count[3],self.mean(3),self.max_ms[3],world.fragment_count()));
        }
    }
}

impl SimWorker {
    pub fn new(
        world: VoxelWorld,
        sim: GranularSim,
        machines: MachineSystem,
        tools: Toolbelt,
        meteors: MeteorSystem,
        generator_revision: u64,
    ) -> Result<Self> {
        let (requests, receiver) = mpsc::sync_channel::<Job>(6);
        let (sender, results) = mpsc::channel();
        let mut state = AuthoritativeSim::new(world, sim, machines, tools, meteors, generator_revision);
        let thread = thread::Builder::new()
            .name("voxel-simulation".into())
            .spawn(move || {
                let mut idle_since = Instant::now();
                let mut gpu_grains=None::<crate::gpu_grains::GpuGrains>;
                let mut gpu_failed=false;
                let mut gpu_initializing=None::<Receiver<Result<Option<crate::gpu_grains::GpuGrains>>>>;
                let mut actor_tools = BTreeMap::<u32, Toolbelt>::new();
                let mut actor_positions = BTreeMap::<u32, Vec3>::new();
                let mut prediction = NetworkPrediction::default();
                let mut network_timings = NetworkWorkTimings::default();
                let mut network_report_since = None::<Instant>;
                use crate::diagnostics::{sim_scope, sim_stage, StallStage};
                while let Ok(job) = receiver.recv() {
                    let _job_stage = sim_scope(StallStage::WorkerTick);
                    let waited = idle_since.elapsed();
                    match job {
                        Job::Tick(request,use_gpu_grains) => {
                            if let Some(rx)=&gpu_initializing {
                                match rx.try_recv(){
                                    Ok(Ok(backend))=>{gpu_grains=backend;gpu_initializing=None;},
                                    Ok(Err(error))=>{gpu_failed=true;gpu_initializing=None;log::warn!("GPU grain backend unavailable; CPU fallback: {error:#}");},
                                    Err(TryRecvError::Disconnected)=>{gpu_failed=true;gpu_initializing=None;},
                                    Err(TryRecvError::Empty)=>{},
                                }
                            }
                            if use_gpu_grains && gpu_grains.is_none() && gpu_initializing.is_none() && !gpu_failed && crate::gpu_grains::GpuGrains::registered_device_available() {
                                // Driver pipeline compilation is not a simulation tick. The
                                // worker continues using CPU until the background job is ready.
                                let (tx,rx)=mpsc::channel();
                                match thread::Builder::new().name("gpu-grain-pipeline".into()).spawn(move||{let _=tx.send(crate::gpu_grains::GpuGrains::from_registered_device());}) {
                                    Ok(_)=>gpu_initializing=Some(rx),Err(error)=>{gpu_failed=true;log::warn!("Could not start GPU grain pipeline; CPU fallback: {error}");}
                                }
                            }
                            let accelerator=if use_gpu_grains {gpu_grains.as_mut().map(|a|a as &mut dyn vi_world::debris::GrainFlightAccelerator)} else {None};
                            let result=state.tick_with_grain_backend(&request,waited.as_secs_f32()*1000.0,accelerator);
                            sim_stage(StallStage::Publish); if sender.send(result).is_err() {
                                break;
                            }
                        }
                        Job::Predict { sequence, actor, active_mask, request, known } => {
                            sim_stage(StallStage::Prediction);
                            let started = Instant::now();
                            network_report_since.get_or_insert(started);
                            match prediction.predict_known(&state,&actor_tools,&actor_positions,sequence,actor,active_mask,*request,known) {
                                Ok(result) => {
                                    network_timings.record(0, started);
                                    network_timings.local_advances+=1;
                                    sim_stage(StallStage::Publish); if sender.send(result).is_err() { break; }
                                }
                                Err(error) => { log::error!("Prediction failed: {error:#}"); break; }
                            }
                        }
                        Job::NetworkBatch { requests, prediction: ack, reply, profile } => {
                            sim_stage(StallStage::Canonical);
                            let started = Instant::now();
                            network_report_since.get_or_insert(started);
                            let promoted=ack.and_then(|(sequence,_)|prediction.promote_single(&mut state,&mut actor_tools,&mut actor_positions,sequence,&requests));
                            let was_promoted=promoted.is_some();
                            let result=match promoted {Some(result)=>result,None=>match state.network_round(&requests,&mut actor_tools,&mut actor_positions,waited.as_secs_f32()*1000.0) {
                                Ok(result)=>result,Err(error)=>{log::error!("network round rejected: {error:#}");break;}
                            }};
                            network_timings.record(1,started);
                            if ack.is_none(){network_timings.local_advances+=1;}
                            let result=if was_promoted {
                                network_timings.promoted+=1;
                                // Promotion skips authoritative execution, not bounded cache maintenance.
                                if state.tick.0.is_multiple_of(NETWORK_HASH_INTERVAL) {
                                    state.world.stream_visible(&[],requests[0].1.focus);
                                    let _=state.world.drain_network_updates();
                                }
                                result
                            } else if let Some((sequence,actor))=ack {
                                let started = Instant::now();
                                sim_stage(StallStage::Reconciliation);
                                match prediction.reconcile(&state, &actor_tools, &actor_positions, sequence, actor, &requests, result) {
                                    Ok(outcome) => {
                                        network_timings.replayed += outcome.replayed;
                                        match outcome.kind {
                                            ReconciliationKind::Exact => network_timings.matched_heads += 1,
                                            ReconciliationKind::Deferred => network_timings.deferred_receipts += 1,
                                            ReconciliationKind::Corrected => {
                                                network_timings.record(2, started);
                                                network_timings.fork_ms += outcome.fork_ms;
                                                network_timings.replay_ms += outcome.replay_ms;
                                                network_timings.delta_ms += outcome.delta_ms;
                                            }
                                        }
                                        outcome.result
                                    },
                                    Err(error) => { log::error!("Reconciliation failed: {error:#}"); break; }
                                }
                            } else { result };
                            sim_stage(StallStage::Publish); if sender.send(result).is_err() { break; }
                            sim_stage(StallStage::Hash);
                            let hash_due=matches!(&reply,RoundReceipt::Full(_))||state.tick.0.is_multiple_of(NETWORK_HASH_INTERVAL);
                            let checkpoint=if hash_due {
                                let hashing=Instant::now();let (hashes,recomputed)=network_hashes_cached(&state,&actor_tools,&actor_positions);
                                network_timings.recomputed_regions+=recomputed;network_timings.record(3,hashing);Some(hashes)
                            } else {None};
                            match reply {RoundReceipt::Full(tx)=>{let _=tx.send(checkpoint.expect("full hash requested"));},RoundReceipt::Peer(tx)=>{let _=tx.send(NetworkRoundCompletion{tick:state.tick,checkpoint});}}
                            if let Some(since) = network_report_since {
                                let elapsed = since.elapsed().as_secs_f64();
                                if elapsed >= 2.0 {
                                    network_timings.report(elapsed, profile.as_deref(), &state.world);
                                    network_timings = NetworkWorkTimings::default();
                                    network_report_since = Some(Instant::now());
                                }
                            }
                        }
                        Job::Save { eye, look, host_checkpoint, reply } => {
                            sim_stage(StallStage::Checkpoint);
                            let AuthoritativeSim { world, machines, tools, meteors, .. } = &mut state;
                            if host_checkpoint {
                                // The base inventory is stale once actor 0 has stepped.
                                // Save its real inventory and never mutate the hashed world.
                                let host = actor_tools.get(&0).unwrap_or(tools);
                                let _ = reply.send(crate::save::capture_host_world(world, machines, host, eye, look, meteors));
                            } else {
                                // Released tool matter reaches the render world with
                                // the next tick's updates in a single-player game.
                                let _ = reply.send(capture_world(world, machines, tools, eye, look, meteors));
                            }
                        }
                        Job::Hash { reply } => {
                            sim_stage(StallStage::Hash);
                            let started = Instant::now();
                            let hashes = network_hashes(&state, &actor_tools, &actor_positions);
                            log::info!("state hash worker: tick={} elapsed_ms={:.2} edited_regions={}",
                                hashes.tick.0, started.elapsed().as_secs_f64()*1000.0,
                                state.world.modified_region_count());
                            let _ = reply.send(hashes);
                        }
                    }
                    idle_since = Instant::now();
                }
            })?;
        Ok(Self {
            requests: Some(requests),
            results,
            thread: Some(thread),
            pending_results: 0, network_profile: None,
        })
    }

    /// Hash of the worker's authoritative state, taken after the tick in flight (if any).
    pub fn request_state_hashes(&mut self) -> Result<Receiver<StateHashes>> {
        let (reply, receiver) = mpsc::channel();
        self.requests
            .as_ref()
            .expect("live simulation worker")
            .send(Job::Hash { reply })
            .map_err(|_| anyhow!("simulation worker stopped"))?;
        Ok(receiver)
    }

    pub(crate) fn set_network_profile(&mut self, profile: Arc<NetworkProfile>) {
        self.network_profile = Some(profile);
    }

    pub fn busy(&self) -> bool {
        self.pending_results != 0
    }

    pub(crate) fn network_queue_available(&self)->bool {self.pending_results<6}
    pub(crate) fn prediction_queue_available(&self)->bool {self.pending_results<4}

    pub fn submit(&mut self, request: TickRequest) -> Result<()> {
        self.submit_interactive(request,false)
    }

    pub(crate) fn submit_interactive(&mut self,request:TickRequest,gpu_grains:bool)->Result<()> {
        if self.busy() {
            return Err(anyhow!("simulation tick already in flight"));
        }
        self.requests
            .as_ref()
            .expect("live simulation worker")
            .send(Job::Tick(Box::new(request),gpu_grains))
            .map_err(|_| anyhow!("simulation worker stopped"))?;
        self.pending_results = 1;
        Ok(())
    }

    /// Enqueue one fully validated canonical actor batch; the reply hashes its
    /// single world tick. Neither side may queue a second round while the
    /// current shared result remains to apply.
    pub fn submit_network_batch(&mut self,requests:Vec<(u32,TickRequest)>) -> Result<Receiver<StateHashes>> {
        anyhow::ensure!(!self.busy(),"simulation round already in flight");let (tx,rx)=mpsc::channel();self.submit_network_batch_inner(requests,None,RoundReceipt::Full(tx))?;Ok(rx)
    }
    pub(crate) fn submit_predicted_batch(&mut self,requests:Vec<(u32,TickRequest)>,sequence:TickId,actor:u32)->Result<Receiver<StateHashes>> {
        anyhow::ensure!(!self.busy(),"simulation round already in flight");let(tx,rx)=mpsc::channel();self.submit_network_batch_inner(requests,Some((sequence,actor)),RoundReceipt::Full(tx))?;Ok(rx)
    }
    pub(crate) fn submit_peer_round(&mut self,requests:Vec<(u32,TickRequest)>,prediction:Option<(TickId,u32)>)->Result<Receiver<NetworkRoundCompletion>> {
        let(tx,rx)=mpsc::channel();self.submit_network_batch_inner(requests,prediction,RoundReceipt::Peer(tx))?;Ok(rx)
    }
    fn submit_network_batch_inner(&mut self,requests:Vec<(u32,TickRequest)>,prediction:Option<(TickId,u32)>,reply:RoundReceipt)->Result<()> {
        anyhow::ensure!(self.network_queue_available(),"simulation network queue full");
        anyhow::ensure!((1..=vi_core::lockstep::MAX_PLAYERS).contains(&requests.len()) && requests.windows(2).all(|pair|pair[0].0<pair[1].0),"invalid canonical actor batch");
        self.requests.as_ref().expect("live simulation worker").send(Job::NetworkBatch{requests,prediction,reply,profile:self.network_profile.clone()}).map_err(|_|anyhow!("simulation worker stopped"))?;
        self.pending_results+=1;Ok(())
    }
    pub(crate) fn submit_prediction(&mut self,sequence:TickId,actor:u32,active_mask:u8,request:TickRequest)->Result<()> { self.submit_prediction_known(sequence,actor,active_mask,request,Vec::new()) }
    pub(crate) fn submit_prediction_known(&mut self,sequence:TickId,actor:u32,active_mask:u8,request:TickRequest,known:Vec<(u32,TickRequest)>)->Result<()> {
        anyhow::ensure!(self.prediction_queue_available(),"simulation prediction queue full");
        self.requests.as_ref().expect("live simulation worker").send(Job::Predict{sequence,actor,active_mask,request:Box::new(request),known}).map_err(|_|anyhow!("simulation worker stopped"))?;
        self.pending_results+=1;Ok(())
    }

    /// Asks for the world part of a save, captured after the tick in flight (if any).
    /// Blocks only while a submitted tick still waits to be picked up.
    pub fn request_save(&mut self, eye: Vec3, look: Vec3) -> Result<Receiver<WorldCapture>> {
        self.request_save_inner(eye, look, false)
    }

    /// Checkpoint of the host's canonical world and actor-0 inventory.
    pub fn request_host_save(&mut self, eye: Vec3, look: Vec3) -> Result<Receiver<WorldCapture>> {
        anyhow::ensure!(!self.busy(), "A canonical actor batch is still in flight");
        self.request_save_inner(eye, look, true)
    }

    fn request_save_inner(&mut self, eye: Vec3, look: Vec3, host_checkpoint: bool) -> Result<Receiver<WorldCapture>> {
        let (reply, receiver) = mpsc::channel();
        self.requests
            .as_ref()
            .expect("live simulation worker")
            .send(Job::Save { eye, look, host_checkpoint, reply })
            .map_err(|_| anyhow!("simulation worker stopped"))?;
        Ok(receiver)
    }

    pub fn poll(&mut self) -> Result<Option<TickResult>> {
        match self.results.try_recv() {
            Ok(result) => {
                self.pending_results = self.pending_results.checked_sub(1)
                    .ok_or_else(|| anyhow!("unexpected simulation result"))?;
                Ok(Some(result))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err(anyhow!("simulation worker stopped unexpectedly"))
            }
        }
    }
}

impl Drop for SimWorker {
    fn drop(&mut self) {
        // No queued catch-up rounds: closing waits for at most the current batch.
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::time::Duration;

    use glam::{IVec3, Quat};
    use vi_core::AIR;
    use vi_machines::{MachineKind, Placement};
    #[cfg(any())] // Import for the retained factory stress test.
    use vi_machines::BLOCK_M;
    use vi_world::test_util::small_world;

    use super::*;

    #[test]
    fn falling_and_settled_voxels_stay_on_the_model_deck() {
        let mut world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let top = world.generator().surface_radius(Vec3::Y);
        let deck = (world.center() + Vec3::Y * (top + 30.0)).ceil();
        machines.place_launch_site(&mut world, deck, Quat::IDENTITY).unwrap();

        let sand = world.materials().require("regolith").unwrap();
        let landing = deck.as_ivec3() + IVec3::Z * 20;
        assert_eq!(world.get(landing), AIR);
        world.launch_grain(landing + IVec3::Y * 4, sand, -Vec3::Y * 100.0);
        for _ in 0..8 {
            step_loose_matter(&mut world, &machines, 1.0 / SIM_HZ);
        }
        assert_eq!(world.grain_count(), 0);
        assert_eq!(world.get(landing), sand);

        let mut sim = GranularSim::new(&world);
        let obstacles = granular_obstacles(&machines);
        for _ in 0..4 {
            sim.step_with_obstacles(&mut world, &obstacles);
        }
        assert_eq!(world.get(landing), sand);
        assert_ne!(world.get(landing - IVec3::Y), AIR);
    }

    pub(crate) fn request(focus: Vec3, paused: bool) -> TickRequest {
        TickRequest {
            capsule_landed: true,
            player_mass_kg: 100.0,
            controls: Toolbelt::new(),
            input: ToolInput::default(),
            target: None,
            eye: focus,
            look: Vec3::Z,
            focus,
            player_capsule: OrientedCapsule { center: Vec3::ZERO, axis: Vec3::Y, radius: 1.0, half_segment: 1.0 },
            player_noclip: false,
            foot_pressure: FootPressure::default(),
            paused,
            world_rules: None,
            ship_fraction: None,
            send_rocket: false,
            grant_progression: false,
            reward_toggles: Vec::new(),
            reward_pickups: Vec::new(),
            inventory_actions: Vec::new(),
            network_observations: None,
            budget: None,
        }
    }

    pub(crate) fn finish(worker: &mut SimWorker) -> TickResult {
        let started = Instant::now();
        loop {
            if let Some(result) = worker.poll().unwrap() {
                return result;
            }
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "simulation worker timed out"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn multiplayer_grant_all_is_world_wide_and_survives_campaign_sync() {
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * (world.radius() + 16.0);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let initial_credits = machines.credits;
        let mut state = AuthoritativeSim::new(world, sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0);
        let mut actors = BTreeMap::new();
        let mut positions = BTreeMap::new();
        let mut batch = [0, 1, 2].map(|actor| (actor, request(focus, false)));

        // A stale actor target cannot grant anything.
        batch[0].1.inventory_actions.push(InventoryAction::GrantAll { target: Some(99) });
        state.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap();
        assert!(state.machines.campaign().jetpack < 4);
        assert!(!actors.contains_key(&99));
        batch[0].1.inventory_actions.clear();
        // A valid guest grant updates the single shared machine campaign.
        batch[1].1.inventory_actions.push(InventoryAction::GrantAll { target: Some(2) });
        state.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap();
        for progress in std::iter::once(state.machines.campaign()).chain(actors.values().map(Toolbelt::campaign)) {
            assert_eq!([
                progress.shovel, progress.pickaxe, progress.vacuum, progress.drill,
                progress.backpack, progress.dynamite, progress.jetpack, progress.light_cube,
            ], [4; 8]);
            assert_eq!([
                progress.research.drone, progress.research.suction,
                progress.research.storage, progress.research.drill,
            ], [1, 4, 4, 4]);
            assert!(MachineKind::ALL.into_iter().all(|kind| progress.unlocked(kind)));
        }
        batch[1].1.inventory_actions.clear();
        state.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(actors[&0].campaign().jetpack, 4);
        assert_eq!(state.machines.credits, initial_credits);
    }

    #[test]
    fn simultaneous_final_drill_vacuum_choice_unlocks_once_for_all_four() {
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * (world.radius() + 16.0);
        let sim = GranularSim::new(&world);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut progress = machines.campaign().clone();
        progress.drill = 4; progress.vacuum = 4;
        progress.record_credits(450.0);
        assert_eq!(progress.offers[0], vi_machines::progression::Reward::DrillVacuum);
        let quota = progress.quota;
        machines.set_campaign(progress);
        let mut state = AuthoritativeSim::new(world, sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0);
        let mut actors = BTreeMap::from([(0, Toolbelt::new()), (1, Toolbelt::new()), (2, Toolbelt::new()), (3, Toolbelt::new())]);
        let mut positions = BTreeMap::new();
        let mut batch = [0, 1, 2, 3].map(|actor| (actor, request(focus, false)));
        for (_, request) in &mut batch { request.reward_toggles.push((quota, 0)); }
        let result = state.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap();
        assert!(result.machines.campaign().drill_vacuum);
        assert_eq!(result.machines.campaign().credit_progress.pending, 1);
        assert_eq!(result.network_actors.len(), 4);
        assert!(result.network_actors.iter().all(|actor| actor.tools.campaign().drill_vacuum));
    }

    #[test]
    fn simultaneous_shared_research_and_upgrade_choices_do_not_buy_unseen_tiers() {
        use vi_machines::research::ResearchProject;
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * (world.radius() + 16.0);
        let a = world.materials().require("regolith").unwrap();
        let b = world.materials().require("breccia_rubble").unwrap();
        let c = world.materials().require("anorthosite_sand").unwrap();
        let sim = GranularSim::new(&world);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut progress = machines.campaign().clone();
        progress.research.analyzed.extend(["breccia_rubble".into(), "anorthosite_sand".into()]);
        progress.record_credits(450.0);
        let quota = progress.quota;
        let mut expected = progress.clone();
        assert!(expected.choose_credit_reward(0));
        machines.set_campaign(progress);
        let mut state = AuthoritativeSim::new(world, sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0);
        let mut actors = BTreeMap::from([(0, Toolbelt::new()), (1, Toolbelt::new())]);
        for inventory in actors.values_mut() {
            inventory.backpack.extend([(a, 1000), (b, 1000), (c, 1000)]);
        }
        let mut positions = BTreeMap::new();
        let mut batch = [0, 1].map(|actor| (actor, request(focus, false)));
        for (_, request) in &mut batch {
            request.inventory_actions.push(InventoryAction::Analyze { material: a });
            request.reward_toggles.push((quota, 0));
        }
        let result = state.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(actors[&0].backpack[&a], 999);
        assert_eq!(actors[&1].backpack[&a], 1000);
        let shared = result.machines.campaign();
        assert_eq!(shared.research.spent[&a], 1);
        assert_eq!(shared.credit_progress.pending, 1);
        assert_eq!(shared.quota, expected.quota);
        assert_eq!(shared.offers, expected.offers);
        for actor in &result.network_actors {
            let progress = actor.tools.campaign();
            assert_eq!(progress.research, shared.research);
            assert_eq!([progress.shovel, progress.pickaxe, progress.jetpack, progress.light_cube],
                [expected.shovel, expected.pickaxe, expected.jetpack, expected.light_cube]);
        }
        for (_, request) in &mut batch { request.inventory_actions.clear(); request.reward_toggles.clear(); }
        let kind = vi_machines::BUILDING_ORDER[0];
        let project = ResearchProject::Building(kind);
        // Only the guest purchases level one; the host sees the unlock instantly in the result.
        batch[1].1.inventory_actions.push(InventoryAction::Research { project, expected_level: 0 });
        let result = state.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(actors[&0].backpack[&a], 999);
        assert_eq!(actors[&1].backpack[&a], 900);
        assert_eq!(result.machines.campaign().research.spent[&a], 101);
        assert!(result.network_actors.iter().all(|actor| actor.tools.campaign().building_level(kind) == 1));
        for (_, request) in &mut batch {
            request.inventory_actions.clear();
            request.inventory_actions.push(InventoryAction::Research { project, expected_level: 1 });
        }
        let result = state.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap();
        // Both could afford tier 2 and tier 3. Only one payment is accepted for the observed tier.
        assert_eq!(actors[&0].backpack[&b], 800);
        assert_eq!(actors[&1].backpack[&b], 1000);
        assert_eq!(actors[&1].backpack[&c], 1000);
        assert_eq!(result.machines.campaign().building_level(kind), 2);
        assert_eq!(result.machines.campaign().research.spent[&b], 200);
        assert!(result.network_actors.iter().all(|actor| actor.tools.campaign().building_level(kind) == 2));
    }

    #[test]
    fn exact_single_prediction_is_promoted_without_rerunning_world_step() {
        let world=small_world(96);
        let focus=world.center()+Vec3::Y*(world.radius()+16.0);
        let make_state=|| {let world=world.simulation_snapshot();let sim=GranularSim::new(&world);let machines=MachineSystem::new(world.materials()).unwrap();AuthoritativeSim::new(world,sim,machines,Toolbelt::new(),MeteorSystem::quiet(),0)};
        let(mut state,mut reference)=(make_state(),make_state());
        let(mut actors,mut positions,mut reference_actors,mut reference_positions)=(BTreeMap::new(),BTreeMap::new(),BTreeMap::new(),BTreeMap::new());
        let request=request(focus,false);let mut prediction=NetworkPrediction::default();
        prediction.predict(&state,&actors,&positions,TickId(1),0,1,request.clone()).unwrap();
        let mut conflicting=request.clone();conflicting.focus+=Vec3::X;
        assert!(prediction.promote_single(&mut state,&mut actors,&mut positions,TickId(1),&[(0,conflicting)]).is_none());
        let batch=[(0,request)];let result=prediction.promote_single(&mut state,&mut actors,&mut positions,TickId(1),&batch).unwrap();
        reference.network_round(&batch,&mut reference_actors,&mut reference_positions,0.0).unwrap();
        assert!(result.confirmed);assert!(result.updates.is_empty());assert!(prediction.pending.is_empty());
        assert_eq!(network_hashes(&state,&actors,&positions),network_hashes(&reference,&reference_actors,&reference_positions));
    }

    #[test]
    fn guarded_network_remove_does_not_delete_reassigned_speculative_id() {
        let mut world = small_world(640);
        let focus = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 32.0);
        let mut actual = MachineSystem::new(world.materials()).unwrap();
        let mut imagined = actual.clone();
        let mut imagined_world = world.simulation_snapshot();
        let id = imagined.place(&mut imagined_world,
            Placement::new(MachineKind::Platform, focus - Vec3::Y * 16.0, Quat::IDENTITY)).unwrap();
        let actual_id = actual.place(&mut world,
            Placement::new(MachineKind::Platform, focus - Vec3::Y * 16.0 + Vec3::X * 100.0, Quat::IDENTITY)).unwrap();
        assert_eq!(actual_id, id);
        let mut remove = request(focus, false);
        remove.input.remove = Some(id);
        remove.network_observations = Some(remove.observed_targets(&imagined));
        assert!(!remove.target_matches(&actual, ObservedObject::Machine(id)));
        let sim = GranularSim::new(&world);
        let mut canonical = AuthoritativeSim::new(world, sim, actual, Toolbelt::new(), MeteorSystem::quiet(), 0);
        canonical.network_round(&[(0, remove)], &mut BTreeMap::new(), &mut BTreeMap::new(), 0.0).unwrap();
        assert!(canonical.machines.exists(actual_id), "do not remove a different actor's building");
    }

    #[test]
    fn exact_head_reuses_multiple_predictions_without_replaying_suffix() {
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * (world.radius()+16.0);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut state = AuthoritativeSim::new(world,sim,machines,Toolbelt::new(),MeteorSystem::quiet(),0);
        let (mut actors,mut positions) = (BTreeMap::new(), BTreeMap::new());
        let mut prediction = NetworkPrediction::default();
        let local = request(focus,false);
        let remote = request(focus + Vec3::X,false);
        let batch = vec![(0,local.clone()),(1,remote.clone())];
        for tick in 1..=4 {
            prediction.predict_known(&state,&actors,&positions,TickId(tick),0,3,local.clone(),vec![(1,remote.clone())]).unwrap();
        }
        let expected = { let b = prediction.branch.as_ref().unwrap(); network_hashes(&b.state,&b.actors,&b.positions) };
        for tick in 1..=4 {
            let canonical = state.network_round(&batch,&mut actors,&mut positions,0.0).unwrap();
            let result = prediction.reconcile(&state,&actors,&positions,TickId(tick),0,&batch,canonical).unwrap();
            assert_eq!(result.kind,ReconciliationKind::Exact);
            assert_eq!(result.replayed,0);
            assert_eq!(result.result.preserve_prediction,tick<4);
            assert!(result.result.updates.is_empty());
        }
        assert!(prediction.pending.is_empty() && prediction.branch.is_none());
        assert_eq!(network_hashes(&state,&actors,&positions),expected);
    }

    #[test]
    fn coalesces_harmless_remote_pose_drift_but_corrects_at_bound() {
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * (world.radius()+20.0);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut state = AuthoritativeSim::new(world,sim,machines,Toolbelt::new(),MeteorSystem::quiet(),0);
        let (mut actors,mut positions) = (BTreeMap::new(), BTreeMap::new());
        let mut prediction = NetworkPrediction::default();
        let local = request(focus,false);
        let guess = request(focus+Vec3::X*2.0,false);
        for tick in 1..=5 {
            prediction.predict_known(&state,&actors,&positions,TickId(tick),0,3,local.clone(),vec![(1,guess.clone())]).unwrap();
        }
        let mut replayed = 0;
        for tick in 1..=5 {
            let remote = request(focus+Vec3::X*(2.0+tick as f32),false);
            let batch = vec![(0,local.clone()),(1,remote)];
            let canonical = state.network_round(&batch,&mut actors,&mut positions,0.0).unwrap();
            // Make the wall-clock safeguard deterministic under a slow CI host;
            // the independent confirmed-count bound still must trigger.
            if prediction.deferred_since.is_some() { prediction.deferred_since = Some(Instant::now()); }
            let outcome = prediction.reconcile(&state,&actors,&positions,TickId(tick),0,&batch,canonical).unwrap();
            replayed += outcome.replayed;
            if tick <= 2 {
                assert_eq!(outcome.kind,ReconciliationKind::Deferred);
                assert!(outcome.result.preserve_prediction);
                assert_eq!(outcome.replayed,0);
            } else if tick == 3 {
                assert_eq!(outcome.kind,ReconciliationKind::Corrected);
                assert_eq!(outcome.replayed,2);
                assert!(!outcome.result.preserve_prediction);
                assert_eq!(prediction.branch.as_ref().unwrap().state.tick,TickId(5));
            }
        }
        assert!(prediction.pending.is_empty() && prediction.branch.is_none());
        assert_eq!(prediction.deferred,0);
        assert!(replayed < 4+3+2+1, "coalescing must reduce the old replay-every-ack count");
    }

    #[test]
    fn future_overlap_checks_actual_8_cube_brick_content() {
        let world = small_world(96);
        let focus = world.center()+Vec3::Y*(world.radius()+20.0);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut state = AuthoritativeSim::new(world,sim,machines,Toolbelt::new(),MeteorSystem::quiet(),0);
        let (mut actors,mut positions) = (BTreeMap::new(), BTreeMap::new());
        let request = request(focus,false);
        let mut canonical = state.network_round(&[(0,request.clone())],&mut actors,&mut positions,0.0).unwrap();
        let mut a = Chunk::Uniform(1); a.set(1,1,1,2);
        let mut b = a.clone(); b.set(1,1,1,3);
        let round = |chunk: Chunk, mask| PendingRound { sequence:TickId(1), request:request.clone(), known:vec![], mask:1,
            signature:None, local_digest:None, updates:vec![(7,mask,chunk,true)] };
        let head = round(a.clone(),1);
        let future_disjoint = VecDeque::from([round(a.clone(),2)]);
        canonical.updates = vec![(7,1,b.clone(),true)];
        assert!(!NetworkPrediction::overlapping_conflict(&head,&future_disjoint,&canonical));
        let future_overlap = VecDeque::from([round(b,1)]);
        assert!(NetworkPrediction::overlapping_conflict(&head,&future_overlap,&canonical));
        canonical.updates = vec![(7,1,a,true)];
        assert!(!NetworkPrediction::overlapping_conflict(&head,&future_overlap,&canonical));
    }

    #[test]
    fn live_worker_predicts_inventory_and_rolls_back_rejected_world_edit() {
        let mut world = small_world(640);
        let focus = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 32.0);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = focus - Vec3::Y * 16.0;
        let id = machines.place(&mut world, Placement::new(MachineKind::Platform, origin, Quat::IDENTITY)).unwrap();
        let original_edits = world.export_edits();
        assert!(!original_edits.is_empty());
        let mut view = world.simulation_snapshot();
        let a = world.materials().require("regolith").unwrap();
        let mut tools = Toolbelt::new();
        tools.backpack.insert(a, 4);
        let sim = GranularSim::new(&world);
        let mut worker = SimWorker::new(world.simulation_snapshot(), sim, machines, tools, MeteorSystem::quiet(), 0).unwrap();
        let initial = worker.request_state_hashes().unwrap().recv().unwrap();
        let neutral = request(focus, false);
        let mut remove = neutral.clone();
        remove.input.remove = Some(id);
        worker.submit_prediction(TickId(1), 0, 0b11, remove).unwrap();
        let first = finish(&mut worker);
        assert!(!first.confirmed);
        assert_eq!(first.machines.count(), 0);
        view.apply_simulation_updates(first.updates);
        assert_ne!(view.export_edits(), original_edits, "speculative removal must change actual voxels");
        assert_eq!(worker.request_state_hashes().unwrap().recv().unwrap(), initial);
        let mut analyze = neutral.clone();
        analyze.inventory_actions.push(InventoryAction::Analyze { material: a });
        worker.submit_prediction(TickId(2), 0, 0b11, analyze.clone()).unwrap();
        let second = finish(&mut worker);
        assert!(!second.confirmed);
        assert_eq!(second.network_actors[0].tools.backpack[&a], 3);
        assert_eq!(worker.request_host_save(focus, Vec3::Z).unwrap().recv().unwrap().saved_backpack_count(a), 4);
        view.apply_simulation_updates(second.updates);
        // Reject the building removal but keep the subsequent sample analysis.
        let receipt = worker.submit_predicted_batch(vec![(0, neutral.clone()), (1, neutral.clone())], TickId(1), 0).unwrap();
        let corrected = finish(&mut worker);
        let hash1 = receipt.recv().unwrap();
        assert!(corrected.confirmed);
        assert_eq!(corrected.tick, TickId(1));
        assert_eq!(corrected.machines.count(), 1);
        assert_eq!(corrected.network_actors[0].tools.backpack[&a], 3);
        view.apply_simulation_updates(corrected.updates);
        assert_eq!(view.export_edits(), original_edits, "reconciliation restores the removed voxel hull");
        let receipt = worker.submit_predicted_batch(vec![(0, analyze), (1, neutral)], TickId(2), 0).unwrap();
        let confirmed = finish(&mut worker);
        assert_eq!(confirmed.tick, TickId(2));
        assert_eq!(confirmed.network_actors[0].tools.backpack[&a], 3);
        assert_eq!(confirmed.machines.count(), 1);
        assert_eq!(hash1.tick, TickId(1));
        assert_eq!(receipt.recv().unwrap().tick, TickId(2));
        view.apply_simulation_updates(confirmed.updates);
        assert_eq!(view.export_edits(), original_edits);
    }

    #[test]
    fn confirmed_simulation_can_fork_and_replay_after_divergent_local_input() {
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * 160.0;
        let material = world.materials().require("regolith").unwrap();
        let second = world.materials().require("anorthosite_sand").unwrap();
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = Toolbelt::new();
        tools.backpack.insert(material, 4);
        tools.backpack.insert(second, 4);
        let mut confirmed = AuthoritativeSim::new(world.simulation_snapshot(), sim, machines, tools.clone(), MeteorSystem::quiet(), 0);
        let neutral = request(focus, false);
        confirmed.tick(&neutral, 0.0);
        let checkpoint = confirmed.state_hashes();
        let mut analyze = neutral.clone();
        analyze.inventory_actions.push(crate::tools::InventoryAction::Analyze { material });
        let mut analyze_second = neutral.clone();
        analyze_second.inventory_actions.push(crate::tools::InventoryAction::Analyze { material: second });
        let mut reference = confirmed.fork_for_replay();
        let apply = |state: &mut AuthoritativeSim, command: &u8| {
            state.tick(match *command { 1 => &analyze, 2 => &analyze_second, _ => &neutral }, 0.0);
        };
        use vi_core::prediction::{PredictionWindow, Reconcile};
        let mut window = PredictionWindow::new(confirmed, checkpoint.tick, AuthoritativeSim::fork_for_replay);
        assert_eq!(window.predicted().state_hashes(), checkpoint);
        window.predict(TickId(2), 1, apply).unwrap();
        window.predict(TickId(3), 2, apply).unwrap();
        assert_eq!(window.predicted().tools.backpack[&material], 3);
        assert_eq!(window.predicted().tools.backpack[&second], 3);
        assert_eq!(window.confirmed().state_hashes(), checkpoint);

        // The host rejected the first local analyze; its inventory edit is
        // undone, but the second still-pending analyze is replayed exactly once.
        assert_eq!(window.confirm(TickId(2), 0, AuthoritativeSim::fork_for_replay, apply, |_, _| {}).unwrap(),
            Reconcile::Corrected { replayed: 1 });
        assert_eq!(window.confirmed().tools.backpack[&material], 4);
        assert_eq!(window.predicted().tools.backpack[&material], 4);
        assert_eq!(window.predicted().tools.backpack[&second], 3);
        reference.tick(&neutral, 0.0);
        reference.tick(&analyze_second, 0.0);
        assert_eq!(window.predicted().state_hashes(), reference.state_hashes());
        assert_eq!(window.confirm(TickId(3), 2, AuthoritativeSim::fork_for_replay, apply, |_, _| {}).unwrap(),
            Reconcile::Matched);
        assert_eq!(window.confirmed().state_hashes(), reference.state_hashes());
    }

    #[test]
    fn host_checkpoint_uses_actor_zero_inventory_without_changing_hash() {
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * 160.0;
        let material = world.materials().require("regolith").unwrap();
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = Toolbelt::new();
        tools.backpack.insert(material, 4);
        let mut worker = SimWorker::new(world.simulation_snapshot(), sim, machines,
            tools.clone(), MeteorSystem::quiet(), 0).unwrap();
        let mut tick = request(focus, true);
        tick.controls = tools;
        tick.inventory_actions.push(crate::tools::InventoryAction::Analyze { material });
        let hash_reply = worker.submit_network_batch(vec![(0, tick), (1, request(focus, true))]).unwrap();
        let result = finish(&mut worker);
        assert_eq!(result.network_actors[0].actor, 0);
        assert_eq!(result.network_actors[0].tools.backpack[&material], 3);
        let _ = hash_reply.recv().unwrap();
        let before = worker.request_state_hashes().unwrap().recv().unwrap();
        let capture = worker.request_host_save(focus, Vec3::X).unwrap().recv().unwrap();
        let after = worker.request_state_hashes().unwrap().recv().unwrap();
        assert_eq!(before, after, "a host checkpoint changed the live simulation");
        assert_eq!(capture.saved_backpack_count(material), 3,
            "saved the stale base inventory instead of actor zero");
    }

    #[test]
    fn celestial_cycle_freezes_and_resumes_on_the_worker() {
        let world = small_world(96);
        let focus = world.center();
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut worker = SimWorker::new(world.simulation_snapshot(), sim, machines,
            Toolbelt::new(), MeteorSystem::quiet(), 0).unwrap();
        worker.submit(request(focus, false)).unwrap();
        let moving = finish(&mut worker).body;
        assert!(moving.spin().time() > 0.0);
        let mut frozen = request(focus, false);
        frozen.world_rules = Some(vi_core::config::WorldRules { day_night_cycle: false, ..Default::default() });
        worker.submit(frozen).unwrap();
        let stopped = finish(&mut worker).body;
        assert_eq!(stopped.spin().time(), moving.spin().time());
        assert_eq!(stopped.spin().orientation(), moving.spin().orientation());
        assert_eq!(stopped.sky_directions(), moving.sky_directions());
        worker.submit(request(focus, false)).unwrap();
        assert_eq!(finish(&mut worker).body.spin().time(), stopped.spin().time(), "no command must keep frozen rules");
        let mut resume = request(focus, false);
        resume.world_rules = Some(vi_core::config::WorldRules { day_length_s: Some(60), ..Default::default() });
        worker.submit(resume).unwrap();
        let resumed = finish(&mut worker).body;
        assert!(resumed.spin().time() > stopped.spin().time());
        assert_ne!(resumed.spin().orientation(), stopped.spin().orientation());
    }

    #[test]
    fn world_rules_apply_only_from_host_and_persist_across_network_ticks() {
        use vi_core::config::WorldRules;
        let world = small_world(96);
        let focus = world.center();
        let mut state = AuthoritativeSim::new(world.simulation_snapshot(), GranularSim::new(&world),
            MachineSystem::new(world.materials()).unwrap(), Toolbelt::new(), MeteorSystem::quiet(), 0);
        let mut actors = BTreeMap::new(); let mut positions = BTreeMap::new();
        let custom = WorldRules { day_night_cycle: false, day_length_s: Some(60), simulation_radius_m: 25 };
        let mut guest = request(focus, false); guest.world_rules = Some(custom);
        let guest_result = state.network_round(&[(0, request(focus, false)), (1, guest.clone())], &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(guest_result.confirmed_world_rules, WorldRules::default());
        let mut host = request(focus, false); host.world_rules = Some(custom);
        guest.world_rules = Some(WorldRules::default());
        let frozen = state.network_round(&[(0, host), (1, guest.clone())], &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(frozen.confirmed_world_rules, custom);
        assert_eq!(frozen.body.spin().time(), guest_result.body.spin().time());
        let after = state.network_round(&[(0, request(focus, false)), (1, guest)], &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(after.world_rules, custom);
        assert_eq!(after.body.spin().time(), frozen.body.spin().time());
        assert_eq!(state.fork_for_replay().world.rules(), custom);
    }

    #[test]
    fn dynamite_worker_returns_one_impulse_per_detonation() {
        let mut world = small_world(96);
        let charge = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor() + Vec3::splat(0.5);
        let center = charge + Vec3::Y * 10.0;
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = Toolbelt::new();
        tools.tool = crate::tools::Tool::Dynamite;
        tools.apply(&mut world, &mut machines, None, charge, Vec3::X,
            ToolInput { primary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
        for _ in 0..crate::tools::THROW_RELEASE_TICK {
            tools.apply(&mut world, &mut machines, None, charge, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
        }
        assert_eq!(tools.dynamites.len(), 1);
        tools.dynamites[0].position = charge;
        tools.dynamites[0].fuse = 1;
        let sim = GranularSim::new(&world);
        let mut worker = SimWorker::new(world.simulation_snapshot(), sim, machines, tools.clone(), MeteorSystem::quiet(), 0).unwrap();
        let mut tick = request(center, false);
        tick.controls = tools;
        tick.player_capsule = OrientedCapsule { center, axis: Vec3::Y, radius: 1.0, half_segment: 1.0 };
        worker.submit(tick).unwrap();
        let result = finish(&mut worker);
        let expected = crate::blast::player_impulse(&[(charge, 100_000.0)], center, Vec3::Y, 0.1, 100.0);
        assert!((result.player_impulse_m_s - expected).length() < 0.001);
        assert!(result.player_impulse_m_s.y > 4.0);
        worker.submit(request(center, false)).unwrap();
        assert_eq!(finish(&mut worker).player_impulse_m_s, Vec3::ZERO);
    }

    #[test]
    fn worker_updates_are_atomic_and_the_tick_queue_is_bounded() {
        let mut world = small_world(96);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let p = IVec3::new(100, 260, 148);
        world.set(p, sand);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut worker = SimWorker::new(
            world.simulation_snapshot(),
            sim,
            machines,
            Toolbelt::new(),
            MeteorSystem::quiet(),
            0,
        )
        .unwrap();
        worker.submit(request(p.as_vec3(), false)).unwrap();
        assert!(
            worker.submit(request(p.as_vec3(), false)).is_err(),
            "a second tick must not queue up"
        );
        assert_eq!(
            world.get(p),
            sand,
            "the render snapshot must stay unchanged during a worker tick"
        );
        let result = finish(&mut worker);
        assert!(!worker.busy());
        assert!(result.stats.moves > 0);
        world.apply_simulation_updates(result.updates);
        assert_eq!(world.get(p), AIR);
    }

    #[test]
    fn network_batch_is_one_shared_world_tick_independent_of_actor_count() {
        let mut world = small_world(96);
        let p = IVec3::new(100, 260, 148);
        world.set(p, world.materials().require("anorthosite_sand").unwrap());
        let make = || SimWorker::new(
            world.simulation_snapshot(), GranularSim::new(&world),
            MachineSystem::new(world.materials()).unwrap(), Toolbelt::new(),
            MeteorSystem::quiet(), 0,
        ).unwrap();
        let (mut four, mut solo) = (make(), make());
        let actor_request = || request(p.as_vec3(), false);
        assert!(four.submit_network_batch(Vec::new()).is_err());
        assert!(four.submit_network_batch(vec![(1, actor_request()), (0, actor_request())]).is_err());
        assert!(four.submit_network_batch(vec![(1, actor_request()), (1, actor_request())]).is_err());
        assert!(!four.busy());
        for round in 1..=4 {
            let receipt = four.submit_network_batch((0..4).map(|a| (a, actor_request())).collect()).unwrap();
            assert!(four.busy());
            assert!(four.submit_network_batch(vec![(0, actor_request())]).is_err());
            let single_receipt = solo.submit_network_batch(vec![(0, actor_request())]).unwrap();
            let result = finish(&mut four);
            let expected = finish(&mut solo);
            assert_eq!(result.network_actors.iter().map(|r| r.actor).collect::<Vec<_>>(), [0,1,2,3]);
            assert_eq!(result.tick, TickId(round));
            assert_eq!(expected.tick, result.tick);
            assert!(!four.busy());
            assert_eq!(result.machines.tick_count(), round);
            assert_eq!(result.meteors.tick_count(), round);
            assert_eq!(result.body.spin().time(), expected.body.spin().time());
            let hashes = receipt.recv_timeout(Duration::from_secs(5)).unwrap();
            let single = single_receipt.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(hashes.tick, TickId(round));
            assert_eq!(hashes.voxels, single.voxels);
            assert_eq!(hashes.granular, single.granular);
            assert_eq!(hashes.machines, single.machines);
            assert_eq!(hashes.meteors, single.meteors);
            assert_eq!(hashes, four.request_state_hashes().unwrap().recv_timeout(Duration::from_secs(5)).unwrap());
        }
    }

    #[test]
    fn shared_round_preserves_actor_inventories_cargo_and_one_flight_clock() {
        let mut world = small_world(96);
        let a = world.materials().require("regolith").unwrap();
        let b = world.materials().require("anorthosite_sand").unwrap();
        let p = world.center() + Vec3::Y * (world.radius() + 16.0);
        world.fly(p.floor().as_ivec3(), (p+Vec3::X).floor().as_ivec3(), a, 16);
        let mut first = Toolbelt::new();
        first.backpack.insert(a, 4);
        let mut second = Toolbelt::new();
        second.backpack.insert(b, 5);
        let cargo = first.backpack_mass_kg(&world) + second.backpack_mass_kg(&world);
        second.light_cubes.push(crate::tools::LightCube::new(p, Vec3::ZERO, 1));
        let base_mass = world.body().mass_kg();
        let mut actors = BTreeMap::from([(0, first), (1, second)]);
        let mut positions = BTreeMap::new();
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut state = AuthoritativeSim::new(world, sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0);
        let mut requests = vec![(0, request(p, false)), (1, request(p + Vec3::X*40.0, false))];
        let first = state.network_round(&requests, &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(first.tick, TickId(1));
        assert_eq!(state.sim.tick_count(), 1);
        assert_eq!(state.machines.tick_count(), 1);
        assert_eq!(state.meteors.tick_count(), 1);
        assert!((state.world.body().mass_kg() - base_mass - cargo).abs() < 0.01,
            "both actors' off-grid cargo must contribute once");
        assert_eq!(state.world.flights().iter().find(|f| f.duration == 16).unwrap().age, 1);
        let light_time = actors[&1].light_cubes[0].remaining_seconds();
        requests[0].1.inventory_actions.push(InventoryAction::Analyze { material: a });
        requests[1].1.inventory_actions.push(InventoryAction::Analyze { material: b });
        let result = state.network_round(&requests, &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(result.network_actors[0].tools.backpack[&a], 3);
        assert_eq!(result.network_actors[1].tools.backpack[&b], 4);
        assert!(!result.network_actors[1].tools.backpack.contains_key(&a));
        assert_eq!(state.world.flights().iter().find(|f| f.duration == 16).unwrap().age, 2);
        // The departed actor's cargo and previously launched light cube persist,
        // without applying another input or advancing global time twice.
        let retired_position = positions[&1];
        requests.truncate(1);
        requests[0].1.inventory_actions.clear();
        let result = state.network_round(&requests, &mut actors, &mut positions, 0.0).unwrap();
        assert_eq!(result.tick, TickId(3));
        assert_eq!(result.network_actors.len(), 1);
        assert_eq!(actors[&1].backpack[&b], 4);
        assert_eq!(positions[&1], retired_position);
        assert!((light_time - actors[&1].light_cubes[0].remaining_seconds() - 2.0/SIM_HZ).abs() < 0.001);
    }

    #[test]
    fn shared_round_reconciliation_restores_both_actor_inventories_and_world_time() {
        use vi_core::prediction::{PredictionWindow, Reconcile};

        // Network checkpoint includes the worker state AND inventories and focus
        // of every actor; restoring only the host's world would lose guest cargo.
        struct SharedCheckpoint {
            state: AuthoritativeSim,
            actors: BTreeMap<u32, Toolbelt>,
            positions: BTreeMap<u32, Vec3>,
        }
        impl SharedCheckpoint {
            fn fork(&self) -> Self {
                Self {
                    state: self.state.fork_for_replay(),
                    actors: self.actors.clone(),
                    positions: self.positions.clone(),
                }
            }
            fn hashes(&self) -> StateHashes {
                network_hashes(&self.state, &self.actors, &self.positions)
            }
        }

        let mut world = small_world(96);
        let a = world.materials().require("regolith").unwrap();
        let b = world.materials().require("anorthosite_sand").unwrap();
        let c = world.materials().require("olivine_ore").unwrap();
        let d = world.materials().require("kreep_ore").unwrap();
        let p = world.center() + Vec3::Y * (world.radius() + 16.0);
        world.fly(p.floor().as_ivec3(), (p+Vec3::X).floor().as_ivec3(), a, 16);
        let mut first = Toolbelt::new();
        first.backpack.insert(a, 4);
        first.backpack.insert(c, 4);
        let mut second = Toolbelt::new();
        second.backpack.insert(b, 5);
        second.backpack.insert(d, 5);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut checkpoint = SharedCheckpoint {
            state: AuthoritativeSim::new(world, sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0),
            actors: BTreeMap::from([(0, first), (1, second)]),
            positions: BTreeMap::new(),
        };
        // Represent canonical input in the test as a tiny comparable command.
        // Production uses encoded per-actor input bytes and valid host roster.
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct Command { local_analyze: Option<vi_core::MaterialId>, remote_analyze: Option<vi_core::MaterialId>, remote_active: bool }
        let neutral = Command { local_analyze: None, remote_analyze: None, remote_active: true };
        let apply = |s: &mut SharedCheckpoint, command: &Command| {
            let mut first = request(p, false);
            let mut second = request(p + Vec3::X*40.0, false);
            if let Some(material) = command.local_analyze { first.inventory_actions.push(InventoryAction::Analyze { material }); }
            if let Some(material) = command.remote_analyze { second.inventory_actions.push(InventoryAction::Analyze { material }); }
            let mut batch = vec![(0, first)];
            if command.remote_active { batch.push((1, second)); }
            s.state.network_round(&batch, &mut s.actors, &mut s.positions, 0.0).unwrap();
        };
        apply(&mut checkpoint, &neutral);
        let initial_hashes = checkpoint.hashes();
        let saved_guest_position = checkpoint.positions[&1];
        let mut reference = checkpoint.fork();
        let mut window = PredictionWindow::new(checkpoint, TickId(1), SharedCheckpoint::fork);
        assert_eq!(window.predicted().hashes(), initial_hashes);

        let predict = Command { local_analyze: Some(a), remote_analyze: Some(b), remote_active: true };
        window.predict(TickId(2), predict, apply).unwrap();
        window.predict(TickId(3), Command { local_analyze: Some(c), remote_analyze: Some(d), remote_active: true }, apply).unwrap();
        assert_eq!(window.predicted().actors[&0].backpack[&a], 3);
        assert_eq!(window.predicted().actors[&1].backpack[&b], 4);
        assert_eq!(window.predicted().actors[&0].backpack[&c], 3);
        assert_eq!(window.predicted().actors[&1].backpack[&d], 4);
        assert_eq!(window.confirmed().hashes(), initial_hashes);
        assert_eq!(window.confirmed().state.world.flights()[0].age, 1);

        // First proposal rejected; remote retired by host. Preserve still-pending
        // local action, but never invent another command for disconnected actor.
        let retired = Command { local_analyze: None, remote_analyze: None, remote_active: false };
        let rebased = Command { local_analyze: Some(c), remote_analyze: None, remote_active: false };
        assert_eq!(window.confirm(TickId(2), retired, SharedCheckpoint::fork, apply,
            |_, guess| {
                guess.remote_active = false;
                guess.remote_analyze = None;
            }).unwrap(), Reconcile::Corrected { replayed: 1 });
        assert_eq!(window.confirmed().actors[&0].backpack[&a], 4);
        assert_eq!(window.predicted().actors[&0].backpack[&a], 4);
        assert_eq!(window.predicted().actors[&0].backpack[&c], 3);
        assert_eq!(window.predicted().actors[&1].backpack[&b], 5);
        assert_eq!(window.predicted().actors[&1].backpack[&d], 5);
        assert_eq!(window.predicted().positions[&1], saved_guest_position);
        assert_eq!(window.predicted().state.world.flights()[0].age, 3);

        apply(&mut reference, &retired);
        assert_eq!(window.confirmed().hashes(), reference.hashes());
        apply(&mut reference, &rebased);
        assert_eq!(window.predicted().hashes(), reference.hashes());
        assert_eq!(window.confirm(TickId(3), rebased, SharedCheckpoint::fork, apply, |_, _| {}).unwrap(),
            Reconcile::Matched);
        assert_eq!(window.confirmed().hashes(), reference.hashes());
        assert_eq!(window.confirmed().hashes().tick, TickId(3));
        assert_eq!(window.confirmed().state.sim.tick_count(), 3);
        assert_eq!(window.confirmed().state.machines.tick_count(), 3);
        assert_eq!(window.confirmed().state.meteors.tick_count(), 3);
    }

    #[test]
    fn shared_round_blast_pushes_both_active_players_once() {
        let mut world = small_world(96);
        let charge = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor() + Vec3::splat(0.5);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut guest = Toolbelt::new();
        guest.tool = crate::tools::Tool::Dynamite;
        guest.apply(&mut world, &mut machines, None, charge, Vec3::X,
            ToolInput { primary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
        for _ in 0..crate::tools::THROW_RELEASE_TICK {
            guest.apply(&mut world, &mut machines, None, charge, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
        }
        assert_eq!(guest.dynamites.len(), 1);
        guest.dynamites[0].position = charge;
        guest.dynamites[0].fuse = 1;
        let mut actors = BTreeMap::from([(0, Toolbelt::new()), (1, guest)]);
        let mut positions = BTreeMap::new();
        let sim = GranularSim::new(&world);
        let mut state = AuthoritativeSim::new(world, sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0);
        let request_at = |center: Vec3| {
            let mut tick = request(center, false);
            tick.player_capsule = OrientedCapsule { center, axis: Vec3::Y, radius: 1.0, half_segment: 1.0 };
            tick
        };
        let left = charge - Vec3::X * 10.0;
        let right = charge + Vec3::X * 10.0;
        let requests = vec![(0, request_at(left)), (1, request_at(right))];
        let result = state.network_round(&requests, &mut actors, &mut positions, 0.0).unwrap();
        let expected = |center| crate::blast::player_impulse(&[(charge, 100_000.0)], center,
            state.world.up_at(center), state.world.body().voxel_m(), 100.0);
        assert!((result.network_actors[0].player_impulse_m_s - expected(left)).length() < 0.001);
        assert!((result.network_actors[1].player_impulse_m_s - expected(right)).length() < 0.001);
        assert!(result.network_actors[0].player_impulse_m_s.x < -4.0);
        assert!(result.network_actors[1].player_impulse_m_s.x > 4.0);
        let result = state.network_round(&requests, &mut actors, &mut positions, 0.0).unwrap();
        assert!(result.network_actors.iter().all(|actor| actor.player_impulse_m_s == Vec3::ZERO));
    }

    #[test]
    fn worker_freezes_distant_sand_and_resumes_when_the_player_returns() {
        for budget in [None, Some(SimBudget::default())] {
            let mut world = small_world(96);
            let sand = world.materials().require("anorthosite_sand").unwrap();
            let p = IVec3::new(100, 260, 148);
            world.set(p, sand);
            let sim = GranularSim::new(&world);
            let machines = MachineSystem::new(world.materials()).unwrap();
            let mut worker = SimWorker::new(
                world.simulation_snapshot(), sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0,
            ).unwrap();
            for _ in 0..vi_sim::SLEEP_TICKS * 3 {
                let mut far = request(p.as_vec3() + Vec3::X * 1024.0, false);
                far.budget = budget;
                worker.submit(far).unwrap();
                let result = finish(&mut worker);
                world.apply_simulation_updates(result.updates);
                assert_eq!(world.get(p), sand, "distant sand must stay frozen");
                assert_eq!(result.stats.processed_bricks, 0);
                assert!(result.active.is_empty(), "frozen regions are not active");
            }
            let mut near = request(p.as_vec3(), false);
            near.budget = budget;
            worker.submit(near).unwrap();
            let result = finish(&mut worker);
            world.apply_simulation_updates(result.updates);
            assert_eq!(world.get(p), AIR, "returning must resume the saved work");
            assert!(result.stats.moves > 0);
        }
    }

    #[test]
    fn player_gravity_area_is_fifty_metres_and_never_wakes_untouched_sand() {
        let mut world = small_world(640);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let machines = MachineSystem::new(world.materials()).unwrap();
        let p = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0))
            .floor().as_ivec3();
        world.set_quiet(p, sand);
        let mut sim = GranularSim::new(&world);
        configure_simulation_area(&mut sim, &world, &machines, p.as_vec3());
        sim.step(&mut world);
        assert_eq!(sim.stats.processed_bricks, 0);
        world.wake_around(p);
        configure_simulation_area(&mut sim, &world, &machines,
            p.as_vec3() + Vec3::X * (51.0 * vi_core::units::VOXELS_PER_METRE));
        sim.step(&mut world);
        assert_eq!(world.get(p), sand, "51 metres is outside the gravity area");
        configure_simulation_area(&mut sim, &world, &machines,
            p.as_vec3() + Vec3::X * (49.0 * vi_core::units::VOXELS_PER_METRE));
        sim.step(&mut world);
        assert_eq!(world.get(p), AIR, "saved activity at 49 metres must resume");
    }

    #[test]
    fn distant_collector_wakes_material_in_solo_and_multiplayer() {
        let mut world = small_world(320);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let sand = world.materials().require("regolith").unwrap();
        let origin = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 35.0)).floor();
        let id = machines.place(&mut world, Placement::new(MachineKind::Collector, origin, Quat::IDENTITY)).unwrap();
        let lower = origin.as_ivec3() + IVec3::Y * 60;
        let upper = lower + IVec3::Y;
        let unrelated = lower + IVec3::X * 150;
        assert!(world.set(lower, sand));
        assert!(world.set(upper, sand));
        assert!(world.set(unrelated, sand));
        let far = world.center() - Vec3::Y * (world.generator().surface_radius(Vec3::NEG_Y) + 35.0);
        assert!(far.distance(lower.as_vec3()) > world.rules().simulation_radius_m as f32 * vi_core::units::VOXELS_PER_METRE);
        let sim = GranularSim::new(&world);
        let mut solo = AuthoritativeSim::new(world, sim, machines, Toolbelt::new(), MeteorSystem::quiet(), 0);
        let mut multi = solo.fork_for_replay();
        let mut actors = BTreeMap::new();
        let mut positions = BTreeMap::new();
        let mut req = request(far, false);
        req.player_noclip = true;
        req.capsule_landed = false;
        req.budget = Some(SimBudget::default());
        let mut other = req.clone();
        other.focus += Vec3::X * 32.0;
        other.eye = other.focus;
        let batch = [(0, req.clone()), (1, other)];
        let mut moved = [0u64; 2];
        for _ in 0..24 {
            moved[0] += solo.tick(&req, 0.0).stats.moves;
            moved[1] += multi.network_round(&batch, &mut actors, &mut positions, 0.0).unwrap().stats.moves;
            assert_eq!(solo.world.get(unrelated), sand);
            assert_eq!(multi.world.get(unrelated), sand);
        }
        for (i, state) in [&mut solo, &mut multi].into_iter().enumerate() {
            assert!(moved[i] > 0, "machine-induced granular activity must run beyond all player spheres");
            assert_eq!(state.world.get(upper), AIR, "upper grain falls once the collector removes its support");
            assert!(state.machines.inventory_take(id, sand, 1) == 1, "remote collector must retain its gathered resource");
        }
    }

    #[test]
    fn a_diagonal_drill_does_not_activate_terrain_far_from_its_shaft() {
        let mut world = small_world(640);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let base = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0);
        let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        machines.place(&mut world, Placement::new(MachineKind::Drill, base, rotation)).unwrap();
        let unrelated = (base + Vec3::new(500.0, -40.0, 0.0)).floor().as_ivec3();
        let shaft = (base + rotation * Vec3::NEG_Y * 400.0).floor().as_ivec3();
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    world.set(shaft + IVec3::new(x, y, z), AIR);
                }
            }
        }
        world.set(shaft, sand);
        world.set(unrelated, sand);
        let mut sim = GranularSim::new(&world);
        configure_simulation_area(&mut sim, &world, &machines, Vec3::ZERO);
        sim.step(&mut world);
        assert_eq!(world.get(shaft), sand, "a diagonal shaft cannot bypass the player radius");
        assert_eq!(world.get(unrelated), sand, "the large enclosing box is not the production area");
    }

    #[test]
    #[ignore = "large factory throughput comparison; run after simulation or production changes"]
    #[cfg(any())] // Retained for adaptation after transport removal.
    fn remote_factory_preserves_every_delivery_tick() {
        let mut world = small_world(2560);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let block = BLOCK_M * vi_core::units::VOXELS_PER_METRE;
        let top = world.center().y + world.generator().surface_radius(Vec3::Y) + 100.0;
        let mut feeds = Vec::new();
        for line in 0..96 {
            let origin = Vec3::new(
                // Lanes far enough apart for the rockets at their ends.
                world.center().x + (line % 12) as f32 * 36.0 - 198.0,
                top,
                world.center().z + (line / 12) as f32 * 120.0 - 420.0,
            );
            for belt in 0..8 {
                let p = origin + Vec3::Z * (belt as f32 * block);
                machines.place(&mut world, Placement::new(MachineKind::Conveyor, p, Quat::IDENTITY)).unwrap();
            }
            // The rocket's back bay faces the end of the row.
            machines.place(&mut world, Placement::new(
                MachineKind::Rocket, origin + Vec3::Z * (9.0 * block), Quat::IDENTITY,
            )).unwrap();
            for z in -3..3 {
                for x in -3..3 {
                    feeds.push((origin + Vec3::new(x as f32, block + 4.5, z as f32)).floor().as_ivec3());
                }
            }
        }
        assert_eq!(machines.count(), 864, "all 96 lines must be built");
        let mut reference_world = world.simulation_snapshot();
        let mut reference_machines = machines.clone();
        let mut reference_sim = GranularSim::new(&reference_world);
        let mut sim = GranularSim::new(&world);
        let mut totals = [Vec::new(), Vec::new()];
        let mut granular = [Vec::new(), Vec::new()];
        let mut machine_times = [Vec::new(), Vec::new()];
        let mut delivered = 0;
        let mut loaded = 0;
        let mut moves = [0u64; 2];
        for tick in 0..240 {
            if tick < 90 && tick % 30 == 0 {
                for &p in &feeds {
                    assert_eq!(world.get(p), AIR, "input did not clear");
                    world.set(p, sand);
                    reference_world.set(p, sand);
                    loaded += 1;
                }
            }
            for (index, w, s, m) in [
                (0, &mut reference_world, &mut reference_sim, &mut reference_machines),
                (1, &mut world, &mut sim, &mut machines),
            ] {
                let started = Instant::now();
                w.advance_flights();
                if index == 1 {
                    configure_simulation_area(s, w, m, Vec3::ZERO);
                }
                s.step(w);
                m.tick(w);
                totals[index].push(started.elapsed().as_secs_f64() * 1000.0);
                granular[index].push(s.stats.tick_ms as f64);
                machine_times[index].push(m.stats.tick_ms as f64);
                moves[index] += s.stats.moves;
                assert_eq!(m.stats.deferred, 0);
                assert_eq!(s.stats.deferred_bricks, 0);
            }
            delivered = machines.rocket_contents().values().sum::<u32>();
            assert_eq!(machines.rocket_contents(), reference_machines.rocket_contents(),
                "production rate changed on tick {tick}");
        }
        assert!(delivered > 0, "the test must actually deliver material");
        assert_eq!(delivered, loaded, "all feed material must reach the rockets");
        assert!(moves[1] > 0, "the test must exercise falling material as well as transport");
        assert_eq!(moves[0], moves[1], "the factory must perform the same granular work");
        for index in 0..2 {
            let summary = |values: &mut Vec<f64>| {
                values.sort_by(f64::total_cmp);
                (values[values.len() / 2], values[(values.len() - 1) * 99 / 100], values[values.len() - 1])
            };
            eprintln!("factory scope={index}: 96/96 lines, 864 machines, 240 ticks, no budget or warmup; \
                tick p50/p99/max {:?} ms, granular {:?} ms, machines {:?} ms, {} ticks/s, \
                moves {}, loaded {loaded}, delivered {delivered} ({:.1} voxels/s), deferred 0",
                summary(&mut totals[index]), summary(&mut granular[index]), summary(&mut machine_times[index]),
                240_000.0 / totals[index].iter().sum::<f64>(), moves[index], delivered as f64 / 8.0);
        }
    }

    #[test]
    fn worker_and_synchronous_ticks_produce_identical_voxels() {
        let mut world = small_world(96);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let p = IVec3::new(100, 260, 148);
        for x in 0..4 {
            world.set(p + IVec3::X * x, sand);
        }
        let mut mirror = world.simulation_snapshot();
        let mut sim = GranularSim::new(&world);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut worker = SimWorker::new(
            world.simulation_snapshot(),
            GranularSim::new(&world),
            machines,
            Toolbelt::new(),
            MeteorSystem::quiet(),
            0,
        )
        .unwrap();
        for _ in 0..8 {
            sim.step(&mut world);
            worker.submit(request(p.as_vec3(), false)).unwrap();
            mirror.apply_simulation_updates(finish(&mut worker).updates);
        }
        for z in -12..=12 {
            for y in -12..=4 {
                for x in -12..=12 {
                    let cell = p + IVec3::new(x, y, z);
                    assert_eq!(
                        world.get(cell),
                        mirror.get(cell),
                        "worker snapshot differs at {cell}"
                    );
                }
            }
        }
    }
}
