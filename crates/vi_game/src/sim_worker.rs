//! One simulation tick in flight; rendering and player movement use the last complete snapshot.

use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{anyhow, Result};
use glam::Vec3;
use vi_core::{CollisionShape, OrientedBox};
use vi_machines::{MachineBudget, MachineSystem};
use vi_moon::MoonBody;
use vi_sim::{GranularSim, SimBudget, SimStats};
use vi_world::{Chunk, Flight, RayHit, World};

use crate::game::SIM_HZ;
use crate::moon_step::{sell_cargo, ship_fraction, step_body};
use crate::tools::{ToolInput, Toolbelt};

pub struct TickRequest {
    pub controls: Toolbelt,
    pub input: ToolInput,
    pub target: Option<RayHit>,
    pub eye: Vec3,
    pub look: Vec3,
    pub focus: Vec3,
    pub collision_shapes: [CollisionShape; 5],
    pub foot_shapes: [OrientedBox; 2],
    pub foot_pressure_g: f32,
    pub paused: bool,
    pub sell: bool,
    /// Fraction of the moon's mass to ship off (debug key).
    pub ship_fraction: Option<f64>,
    pub budget: Option<SimBudget>,
}

pub struct TickResult {
    pub updates: Vec<(u32, u64, Chunk, bool)>,
    pub machines: MachineSystem,
    pub tools: Toolbelt,
    pub stats: SimStats,
    pub active: Vec<u32>,
    /// Voxels in flight after this tick, for the renderer to animate.
    pub flights: Vec<Flight>,
    /// The moon's field after this tick (gravity, spin, sky), without its mass ledger.
    pub body: MoonBody,
    /// Grains of debris in flight.
    pub grains: usize,
    pub tick_ms: f32,
}

pub struct SimWorker {
    requests: Option<SyncSender<TickRequest>>,
    results: Receiver<TickResult>,
    thread: Option<JoinHandle<()>>,
    busy: bool,
}

impl SimWorker {
    pub fn new(
        mut world: World,
        mut sim: GranularSim,
        mut machines: MachineSystem,
        mut tools: Toolbelt,
        mut generator_revision: u64,
    ) -> Result<Self> {
        let (requests, receiver) = mpsc::sync_channel::<TickRequest>(1);
        let (sender, results) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("voxel-simulation".into())
            .spawn(move || {
                while let Ok(request) = receiver.recv() {
                    let started = Instant::now();
                    tools.copy_controls_from(&request.controls);
                    tools.message = None;
                    world.advance_flights();
                    tools.apply(
                        &mut world,
                        &mut machines,
                        request.target,
                        request.eye,
                        request.look,
                        request.input,
                        1.0 / SIM_HZ,
                    );
                    if let Some(fraction) = request.ship_fraction {
                        ship_fraction(&mut world, fraction);
                    }
                    if !request.paused {
                        if request.foot_pressure_g > 0.0 {
                            sim.apply_foot_pressure(
                                &mut world,
                                &request.foot_shapes,
                                &request.collision_shapes,
                                request.foot_pressure_g,
                            );
                        }
                        if let Some(budget) = request.budget {
                            sim.step_budgeted_with_obstacles(
                                &mut world,
                                request.focus,
                                budget,
                                &request.collision_shapes,
                            );
                            machines.tick_budgeted(
                                &mut world,
                                request.focus,
                                MachineBudget {
                                    max_machines: 1024,
                                    max_ms: (1000.0 / SIM_HZ - sim.stats.tick_ms - 4.0).max(0.5),
                                },
                            );
                        } else {
                            sim.step_with_obstacles(&mut world, &request.collision_shapes);
                            machines.tick(&mut world);
                        }
                        world.step_debris(1.0 / SIM_HZ);
                        step_body(
                            &mut world,
                            &machines,
                            &tools,
                            request.focus,
                            &mut generator_revision,
                            1.0 / SIM_HZ,
                        );
                    }
                    if request.sell {
                        let earned =
                            sell_cargo(&mut world, &mut machines, &mut tools, request.focus);
                        tools.message = Some(format!("Sold for {earned:.0} credits"));
                    }
                    world.protect_simulation(sim.active_chunks());
                    world.stream_visible(&[], request.focus);
                    let updates = world.drain_simulation_updates();
                    let result = TickResult {
                        updates,
                        machines: machines.clone(),
                        tools: tools.clone(),
                        stats: sim.stats,
                        active: sim.active_chunks().to_vec(),
                        flights: world.flights().to_vec(),
                        body: world.body_query_copy(),
                        grains: world.grain_count(),
                        tick_ms: started.elapsed().as_secs_f32() * 1000.0,
                    };
                    if sender.send(result).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            requests: Some(requests),
            results,
            thread: Some(thread),
            busy: false,
        })
    }

    pub fn busy(&self) -> bool {
        self.busy
    }

    pub fn submit(&mut self, request: TickRequest) -> Result<()> {
        if self.busy {
            return Err(anyhow!("simulation tick already in flight"));
        }
        self.requests
            .as_ref()
            .expect("live simulation worker")
            .send(request)
            .map_err(|_| anyhow!("simulation worker stopped"))?;
        self.busy = true;
        Ok(())
    }

    pub fn poll(&mut self) -> Result<Option<TickResult>> {
        match self.results.try_recv() {
            Ok(result) => {
                self.busy = false;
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
        // No queued catch-up ticks: closing the channel waits for at most the current tick.
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use glam::IVec3;
    use vi_core::AIR;
    use vi_world::test_util::small_world;

    use super::*;

    fn request(focus: Vec3, paused: bool) -> TickRequest {
        TickRequest {
            controls: Toolbelt::new(),
            input: ToolInput::default(),
            target: None,
            eye: focus,
            look: Vec3::Z,
            focus,
            collision_shapes: [CollisionShape::Box(OrientedBox {
                center: Vec3::ZERO,
                axes: [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z],
                half: Vec3::ONE,
            }); 5],
            foot_shapes: [
                OrientedBox {
                    center: Vec3::ZERO,
                    axes: [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z],
                    half: Vec3::ONE,
                },
                OrientedBox {
                    center: Vec3::ZERO,
                    axes: [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z],
                    half: Vec3::ONE,
                },
            ],
            foot_pressure_g: 0.0,
            paused,
            sell: false,
            ship_fraction: None,
            budget: None,
        }
    }

    fn finish(worker: &mut SimWorker) -> TickResult {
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
    fn selling_in_the_worker_credits_inventory_once() {
        let world = small_world(96);
        let sand = world.materials().require("regolith").unwrap();
        let price = world.materials().get(sand).price as f64;
        let sim = GranularSim::new(&world);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        machines.credits = 10.0;
        let mut tools = Toolbelt::new();
        tools.backpack.insert(sand, 7);
        let mut worker =
            SimWorker::new(world.simulation_snapshot(), sim, machines, tools, 0).unwrap();
        let mut sell = request(Vec3::ZERO, true);
        sell.sell = true;
        worker.submit(sell).unwrap();
        let first = finish(&mut worker);
        assert!(first.tools.backpack.is_empty());
        assert_eq!(first.machines.credits, 10.0 + 7.0 * price);
        let mut sell = request(Vec3::ZERO, true);
        sell.sell = true;
        worker.submit(sell).unwrap();
        assert_eq!(finish(&mut worker).machines.credits, first.machines.credits);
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
