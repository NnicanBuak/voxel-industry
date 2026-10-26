use std::sync::Arc;

use anyhow::Result;
use glam::{Vec2, Vec3};
use vi_core::config::WorldConfig;
use vi_core::MaterialRegistry;
use vi_machines::{MachineBudget, MachineSystem};
use vi_physics::{Player, PlayerConfig, PlayerInput};
use vi_render::{Camera, GraphicsBackend, ObjectInstance, PreviewBox, SceneParams};
use vi_sim::{GranularSim, SimBudget};
use vi_world::{raycast, RayHit, World};

use crate::moon_step::{sell_cargo, ship_fraction, step_body};
use crate::player_model::{ModelPose, PlayerModel};
use crate::scene::{SkyLayout, Spawn};
use crate::sim_worker::{SimWorker, TickRequest};
use crate::tool_model::{HeldTool, ToolPalette};
use crate::tools::{Tool, ToolInput, Toolbelt};

/// Granular simulation and machine rate, ticks per second.
pub const SIM_HZ: f32 = 30.0;
/// Player physics rate, steps per second.
pub const PHYSICS_HZ: f32 = 60.0;
/// Tool reach, metres.
pub const REACH_M: f32 = 20.0;
const MAX_SIM_TICKS_PER_FRAME: u32 = 3;
const MAX_PHYSICS_STEPS_PER_FRAME: u32 = 6;

/// Snapshot of the moon's physical state for the HUD and logs.
#[derive(Clone, Copy, Debug)]
pub struct MoonReport {
    /// Mass left, 1 = intact.
    pub mass_fraction: f64,
    /// Mass shipped off the moon so far, tonnes.
    pub shipped_tonnes: f64,
    /// Gravity at the player, m/s², and as a fraction of the intact moon's surface gravity.
    pub gravity: f32,
    pub gravity_fraction: f32,
    /// Angle between local up and the direction away from the moon's centre, degrees.
    pub tilt_deg: f32,
    /// Rotation period, days.
    pub spin_period_days: f64,
    /// Spin rate relative to the orbital rate; 1 = tidally locked (Earth stands still).
    pub spin_ratio: f64,
    pub generators: usize,
    /// Grains of debris in flight.
    pub grains: usize,
}

/// Input gathered over one rendered frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameInput {
    pub movement: PlayerInput,
    pub primary: bool,
    pub secondary: bool,
}

/// Window-independent game state shared by the interactive app and offscreen captures.
pub struct Game {
    pub graphics_backend: GraphicsBackend,
    /// World render resolution relative to the output (see `VoxelRenderer::render_scale`).
    pub render_scale: f32,
    pub materials: Arc<MaterialRegistry>,
    pub world: World,
    pub spawn: Spawn,
    pub sim: GranularSim,
    pub sim_budget: Option<SimBudget>,
    pub machines: MachineSystem,
    pub player: Player,
    /// Whether the player's visible body and first-person arms are rendered.
    pub player_model_visible: bool,
    player_model: PlayerModel,
    tool_palette: ToolPalette,
    /// 0..1 smoothed "tool in use" state that raises the first-person hands.
    arm_work: f32,
    pub tools: Toolbelt,
    /// Voxel under the crosshair.
    pub target: Option<RayHit>,
    pub paused: bool,
    /// Fixed camera for scripted captures; `None` follows the player.
    pub camera_override: Option<Camera>,
    /// Seconds since start.
    pub time: f32,
    /// Simulation ticks executed since start; the HUD derives TPS from its growth.
    pub tick_count: u64,
    physics_acc: f32,
    sim_acc: f32,
    /// Generator revision last pushed into the moon's gravity field.
    generator_revision: u64,
    /// Clicks waiting for the next simulation tick.
    primary_latched: bool,
    secondary_latched: bool,
    worker: Option<SimWorker>,
    background_active: Vec<u32>,
    /// Grains in flight in the simulated world, as of the last finished worker tick.
    background_grains: usize,
    /// Fraction of the moon's mass to ship off on the next worker tick (debug key).
    debug_ship_pending: Option<f64>,
    pub background_tick_ms: f32,
    pub background_ticks: u64,
    sell_pending: bool,
}

impl Game {
    pub fn new(config: WorldConfig, materials: Arc<MaterialRegistry>) -> Result<Self> {
        let (mut world, stats) = World::generate(&config, materials.clone())?;
        log::info!(
            "moon R={} generated in {:.2}s: {} surface / {} procedural / {} uniform regions, {} MiB",
            config.radius_voxels,
            stats.seconds,
            stats.surface_chunks,
            stats.procedural_chunks,
            stats.uniform_chunks,
            world.heap_bytes() / (1024 * 1024)
        );
        let spawn = Spawn::new(&world, Vec3::from_array(config.spawn_direction));
        world
            .body_mut()
            .set_initial_sky(spawn.sky.earth_dir, spawn.sky.sun_dir);
        let player_config = PlayerConfig::default();
        let player = Player::new(spawn.feet, spawn.frame.north, player_config);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(&materials)?;
        let tools = Toolbelt::new();
        let player_model = PlayerModel::new(&materials);
        let tool_palette = ToolPalette::new(&materials);
        Ok(Self {
            graphics_backend: GraphicsBackend::Auto,
            render_scale: 1.0,
            materials,
            world,
            spawn,
            sim,
            sim_budget: Some(SimBudget::default()),
            machines,
            player,
            player_model_visible: true,
            player_model,
            tool_palette,
            arm_work: 0.0,
            tools,
            target: None,
            paused: false,
            camera_override: None,
            time: 0.0,
            tick_count: 0,
            physics_acc: 0.0,
            sim_acc: 0.0,
            generator_revision: u64::MAX,
            primary_latched: false,
            secondary_latched: false,
            worker: None,
            background_active: Vec::new(),
            background_grains: 0,
            debug_ship_pending: None,
            background_tick_ms: 0.0,
            background_ticks: 0,
            sell_pending: false,
        })
    }

    /// Registers a primary click so it reaches the next simulation tick even if none runs
    /// this frame.
    pub fn press_primary(&mut self) {
        self.primary_latched = true;
    }

    pub fn press_secondary(&mut self) {
        self.secondary_latched = true;
    }

    /// Advances physics and simulation by a frame of `dt` seconds.
    pub fn update(&mut self, dt: f32, input: &FrameInput) -> Result<()> {
        self.poll_simulation()?;
        let dt = dt.min(0.1);
        if !self.player.noclip {
            let pad = Vec3::splat(vi_core::units::VOXELS_PER_METRE * 0.7);
            let top = self.player.feet
                + self.player.up(&self.world) * (1.8 * vi_core::units::VOXELS_PER_METRE);
            let sweep = self.player.velocity * dt;
            self.world.prepare_region(
                self.player.feet.min(top).min(self.player.feet + sweep) - pad,
                self.player.feet.max(top).max(top + sweep) + pad,
            );
        }
        let active = self.active_sim_chunks().to_vec();
        self.world.protect_simulation(&active);
        self.time += dt;
        let working = if input.primary || input.secondary { 1.0 } else { 0.0 };
        self.arm_work += (working - self.arm_work) * (dt * 10.0).min(1.0);

        let physics_dt = 1.0 / PHYSICS_HZ;
        self.physics_acc += dt;
        let mut movement = input.movement;
        let mut steps = 0;
        while self.physics_acc >= physics_dt && steps < MAX_PHYSICS_STEPS_PER_FRAME {
            self.player.update(&self.world, &movement, physics_dt);
            movement.look = Vec2::ZERO;
            self.physics_acc -= physics_dt;
            steps += 1;
        }
        if steps == MAX_PHYSICS_STEPS_PER_FRAME {
            self.physics_acc = 0.0;
        }
        if movement.look != Vec2::ZERO {
            // No physics step this frame: still turn the camera.
            self.player.update(
                &self.world,
                &PlayerInput {
                    look: movement.look,
                    ..Default::default()
                },
                0.0,
            );
        }

        self.refresh_target();

        let sim_dt = 1.0 / SIM_HZ;
        self.sim_acc += dt;
        if let Some(worker) = &mut self.worker {
            if self.sim_acc >= sim_dt && !worker.busy() {
                let collision_shapes = self.player.collision_shapes(&self.world);
                let foot_shapes = self.player.foot_colliders(&self.world);
                let request = TickRequest {
                    controls: self.tools.clone(),
                    input: ToolInput {
                        primary: input.primary,
                        secondary: input.secondary,
                        primary_pressed: self.primary_latched,
                        secondary_pressed: self.secondary_latched,
                    },
                    target: self.target,
                    eye: self.player.eye(&self.world),
                    look: self.player.view_dir(&self.world),
                    focus: self.player.feet,
                    collision_shapes,
                    foot_shapes,
                    foot_pressure_g: if self.paused {
                        0.0
                    } else {
                        self.player.pending_landing_pressure_g()
                    },
                    paused: self.paused,
                    sell: self.sell_pending,
                    ship_fraction: self.debug_ship_pending.take(),
                    budget: self.sim_budget,
                };
                worker.submit(request)?;
                if !self.paused {
                    self.player.take_landing_pressure_g();
                }
                self.primary_latched = false;
                self.secondary_latched = false;
                self.sell_pending = false;
                self.sim_acc -= sim_dt;
            }
            // Keep a single pending tick; a slow worker cannot create a catch-up queue.
            self.sim_acc = self.sim_acc.min(sim_dt);
            return Ok(());
        }
        let mut ticks = 0;
        while self.sim_acc >= sim_dt && ticks < MAX_SIM_TICKS_PER_FRAME {
            let tool_input = ToolInput {
                primary: input.primary,
                secondary: input.secondary,
                primary_pressed: self.primary_latched,
                secondary_pressed: self.secondary_latched,
            };
            self.primary_latched = false;
            self.secondary_latched = false;
            self.tick(tool_input);
            self.sim_acc -= sim_dt;
            ticks += 1;
        }
        if ticks == MAX_SIM_TICKS_PER_FRAME {
            // Running behind: drop time rather than spiral.
            self.sim_acc = 0.0;
        }
        Ok(())
    }

    pub fn start_background_simulation(&mut self) -> Result<()> {
        if self.worker.is_none() {
            self.background_active = self.sim.active_chunks().to_vec();
            let stats = self.sim.stats;
            let world = self.world.simulation_snapshot();
            let sim = std::mem::replace(&mut self.sim, GranularSim::new(&self.world));
            self.sim.stats = stats;
            self.worker = Some(SimWorker::new(
                world,
                sim,
                self.machines.clone(),
                self.tools.clone(),
                self.generator_revision,
            )?);
            self.world.drain_wake_bricks();
        }
        Ok(())
    }

    fn poll_simulation(&mut self) -> Result<()> {
        if let Some(result) = self
            .worker
            .as_mut()
            .map(SimWorker::poll)
            .transpose()?
            .flatten()
        {
            self.world.apply_simulation_updates(result.updates);
            self.world.set_flights(result.flights);
            self.world.set_body(result.body);
            self.background_grains = result.grains;
            self.machines = result.machines;
            let controls = self.tools.clone();
            self.tools = result.tools;
            self.tools.copy_controls_from(&controls);
            self.sim.stats = result.stats;
            self.background_active = result.active;
            self.background_tick_ms = result.tick_ms;
            self.background_ticks += 1;
        }
        Ok(())
    }

    /// Simulation ticks finished so far, whether run on the worker thread or inline.
    pub fn completed_ticks(&self) -> u64 {
        self.tick_count + self.background_ticks
    }

    pub fn active_sim_chunks(&self) -> &[u32] {
        if self.worker.is_some() {
            &self.background_active
        } else {
            self.sim.active_chunks()
        }
    }

    /// One simulation tick: tools, flying debris, granular automaton, machines, then the moon
    /// itself (gravity sources, cargo mass, rotation).
    pub fn tick(&mut self, tool_input: ToolInput) {
        self.tick_count += 1;
        let eye = self.player.eye(&self.world);
        let look = self.player.view_dir(&self.world);
        self.world.advance_flights();
        self.tools.apply(
            &mut self.world,
            &mut self.machines,
            self.target,
            eye,
            look,
            tool_input,
            1.0 / SIM_HZ,
        );
        if !self.paused {
            let dt = 1.0 / SIM_HZ;
            let collision_shapes = self.player.collision_shapes(&self.world);
            let foot_shapes = self.player.foot_colliders(&self.world);
            let pressure_g = self.player.take_landing_pressure_g();
            if pressure_g > 0.0 {
                self.sim.apply_foot_pressure(
                    &mut self.world,
                    &foot_shapes,
                    &collision_shapes,
                    pressure_g,
                );
            }
            if let Some(budget) = self.sim_budget {
                self.sim.step_budgeted_with_obstacles(
                    &mut self.world,
                    self.player.feet,
                    budget,
                    &collision_shapes,
                );
                self.machines.tick_budgeted(
                    &mut self.world,
                    self.player.feet,
                    MachineBudget {
                        max_machines: 1024,
                        max_ms: (1000.0 / SIM_HZ - self.sim.stats.tick_ms - 4.0).max(0.5),
                    },
                );
            } else {
                self.sim
                    .step_with_obstacles(&mut self.world, &collision_shapes);
                self.machines.tick(&mut self.world);
            }
            self.world.step_debris(dt);
            step_body(
                &mut self.world,
                &self.machines,
                &self.tools,
                self.player.feet,
                &mut self.generator_revision,
                dt,
            );
        }
    }

    /// Grains of debris in flight.
    pub fn grain_count(&self) -> usize {
        if self.worker.is_some() {
            self.background_grains
        } else {
            self.world.grain_count()
        }
    }

    /// Test aid: ships off `fraction` of the intact moon's mass without touching the voxels.
    pub fn debug_ship_mass(&mut self, fraction: f64) {
        if self.worker.is_some() {
            self.debug_ship_pending = Some(fraction);
        } else {
            ship_fraction(&mut self.world, fraction);
        }
    }

    /// Earth, the sun and their directions as the spinning moon sees them now.
    pub fn sky(&self) -> SkyLayout {
        let (earth_dir, sun_dir) = self.world.body().sky_directions();
        SkyLayout {
            sun_dir,
            earth_dir,
            earth_radius: self.spawn.sky.earth_radius,
        }
    }

    /// Physical state of the moon around the player.
    pub fn moon_report(&self) -> MoonReport {
        let body = self.world.body();
        let g = self.world.gravity_at(self.player.feet);
        let radial = (self.player.feet - self.world.center()).normalize_or(Vec3::Y);
        let up = self.world.up_at(self.player.feet);
        let spin = body.spin();
        MoonReport {
            mass_fraction: body.mass_fraction(),
            shipped_tonnes: body.shipped_kg() / 1000.0,
            gravity: g.length(),
            gravity_fraction: g.length() / body.reference_gravity(),
            tilt_deg: up.dot(radial).clamp(-1.0, 1.0).acos().to_degrees(),
            spin_period_days: spin.period() / 86_400.0,
            spin_ratio: spin.omega().length() / body.sky().orbit_rate,
            generators: body.generators().len(),
            grains: self.grain_count(),
        }
    }

    pub fn refresh_target(&mut self) {
        let camera = self.camera();
        self.target = raycast(
            &self.world,
            camera.position,
            camera.forward,
            REACH_M * vi_core::units::VOXELS_PER_METRE,
        );
    }

    /// Fraction of the current simulation tick that has elapsed, for animating moves between
    /// ticks. A paused simulation shows moves finished, matching the grid.
    pub fn tick_alpha(&self) -> f32 {
        if self.paused {
            1.0
        } else {
            (self.sim_acc * SIM_HZ).clamp(0.0, 1.0)
        }
    }

    pub fn camera(&self) -> Camera {
        if let Some(camera) = self.camera_override {
            return camera;
        }
        Camera {
            position: self.player.eye(&self.world),
            forward: self.player.view_dir(&self.world),
            up: self.player.up(&self.world),
            fov_y: 75f32.to_radians(),
        }
    }

    /// Placement ghost for the current build tool.
    pub fn preview(&self) -> Option<PreviewBox> {
        let spec = self.tools.build_line(
            &self.world,
            &self.machines,
            self.target.as_ref(),
            self.player.eye(&self.world),
            self.player.view_dir(&self.world),
        )?;
        let obb = self.machines.line_bounds(&spec);
        Some(PreviewBox {
            center: obb.center,
            half_extents: obb.half_extents,
            rotation: obb.rotation,
            valid: self.machines.check_line_quick(&self.world, &spec).is_ok(),
        })
    }

    /// Row the build tool would make now, for the HUD.
    pub fn build_line(&self) -> Option<vi_machines::LineSpec> {
        self.tools.build_line(
            &self.world,
            &self.machines,
            self.target.as_ref(),
            self.player.eye(&self.world),
            self.player.view_dir(&self.world),
        )
    }

    /// Boxes for the object pass: building blocks, belt marks, elevator buckets, the player's suit
    /// and tool, and thrown dynamite.
    pub fn object_instances(&self) -> Vec<ObjectInstance> {
        let mut objects: Vec<ObjectInstance> = self
            .machines
            .visuals(self.tick_alpha())
            .into_iter()
            .map(|v| ObjectInstance {
                center: v.obb.center.to_array(),
                block: v.block,
                half_extents: v.obb.half_extents.to_array(),
                material: v.material as u32,
                rotation: v.obb.rotation.to_array(),
            })
            .collect();
        // Scripted captures use their own camera, which is not inside the helmet.
        if self.player_model_visible && self.camera_override.is_none() {
            let held = HeldTool {
                tool: self.tools.tool,
                fill: self.tools.backpack_fill(),
                working: self.arm_work > 0.5,
                time: self.time,
            };
            let pose = ModelPose { time: self.time, work: self.arm_work, held: Some(held) };
            self.player_model.append(&mut objects, &self.player, &self.world, pose);
        }
        self.tool_palette.append_dynamite(&mut objects, &self.tools.dynamites);
        objects
    }

    /// Sells backpack and hopper contents; returns credits earned. The cargo leaves the moon
    /// with the angular momentum of the ground it was sold from.
    pub fn sell_all(&mut self) -> f64 {
        if self.worker.is_some() {
            self.sell_pending = true;
            return 0.0;
        }
        sell_cargo(
            &mut self.world,
            &mut self.machines,
            &mut self.tools,
            self.player.feet,
        )
    }

    /// Depth below the local surface in metres (negative above ground).
    pub fn depth_m(&self, p: Vec3) -> f32 {
        let v = p - self.world.center();
        let surface = self.world.generator().surface_radius(v);
        (surface - v.length()) * vi_core::units::WORLD_VOXEL_SIZE_M
    }

    /// Fraction of the sun disk visible from `eye`: a centre ray plus a ring of rays across the
    /// disk, so glare fades smoothly as the sun slips behind a ridge.
    pub fn sun_visibility(&self, eye: Vec3) -> f32 {
        let sun = self.sky().sun_dir;
        let size = self.world.size_voxels() as f32;
        // Distance to where the ray leaves the world box; nothing can block it beyond that.
        let inv = sun.recip();
        let ta = (Vec3::ZERO - eye) * inv;
        let tb = (Vec3::splat(size) - eye) * inv;
        let exit = ta.max(tb).min_element();
        if exit <= 0.0 {
            return 1.0;
        }
        let side = sun.any_orthonormal_vector();
        let side2 = sun.cross(side);
        let radius = vi_render::SUN_ANGULAR_RADIUS * 0.8;
        let mut visible = 0;
        let samples = 9;
        for i in 0..samples {
            let dir = if i == 0 {
                sun
            } else {
                let a = i as f32 / (samples - 1) as f32 * std::f32::consts::TAU;
                (sun + (side * a.cos() + side2 * a.sin()) * radius).normalize()
            };
            if raycast(&self.world, eye, dir, exit).is_none() {
                visible += 1;
            }
        }
        visible as f32 / samples as f32
    }

    pub fn scene_params(&self, show_active: bool) -> SceneParams {
        self.scene_params_for_camera(show_active, &self.camera())
    }

    pub fn scene_params_for_camera(&self, show_active: bool, camera: &Camera) -> SceneParams {
        let sky = self.sky();
        let build = matches!(self.tools.tool, Tool::Build(_));
        SceneParams {
            sun_dir: sky.sun_dir,
            sun_intensity: 1.2,
            sun_visibility: self.sun_visibility(camera.position),
            earth_dir: sky.earth_dir,
            earth_radius: sky.earth_radius,
            highlight: if build {
                None
            } else {
                self.target.map(|h| h.cell)
            },
            preview: if build { self.preview() } else { None },
            show_flagged_chunks: show_active,
            time: self.time,
            tick_alpha: self.tick_alpha(),
        }
    }
}
