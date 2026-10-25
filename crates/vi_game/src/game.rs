use std::sync::Arc;

use anyhow::Result;
use glam::{Vec2, Vec3};
use vi_core::config::WorldConfig;
use vi_core::MaterialRegistry;
use vi_machines::{MachineKind, MachineSystem};
use vi_moon::Cargo;
use vi_physics::{Player, PlayerConfig, PlayerInput};
use vi_render::{Camera, PreviewBox, SceneParams};
use vi_sim::GranularSim;
use vi_world::{raycast, DebrisCloud, RayHit, World};

use crate::scene::{SkyLayout, Spawn};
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
    pub config: WorldConfig,
    pub materials: Arc<MaterialRegistry>,
    pub world: World,
    pub spawn: Spawn,
    pub sim: GranularSim,
    pub machines: MachineSystem,
    /// Ejecta and other loose matter in free flight.
    pub debris: DebrisCloud,
    pub player: Player,
    pub tools: Toolbelt,
    /// Voxel under the crosshair.
    pub target: Option<RayHit>,
    pub paused: bool,
    /// Fixed camera for scripted captures; `None` follows the player.
    pub camera_override: Option<Camera>,
    /// Seconds since start.
    pub time: f32,
    physics_acc: f32,
    sim_acc: f32,
    /// Generator revision last pushed into the moon's gravity field.
    generator_revision: u64,
    /// Clicks waiting for the next simulation tick.
    primary_latched: bool,
    secondary_latched: bool,
}

impl Game {
    pub fn new(config: WorldConfig, materials: Arc<MaterialRegistry>) -> Result<Self> {
        let (mut world, stats) = World::generate(&config, materials.clone())?;
        log::info!(
            "moon R={} generated in {:.2}s: {} surface / {} procedural / {} uniform chunks, {} MiB",
            config.radius_voxels,
            stats.seconds,
            stats.surface_chunks,
            stats.procedural_chunks,
            stats.uniform_chunks,
            world.heap_bytes() / (1024 * 1024)
        );
        let spawn = Spawn::new(&world, Vec3::from_array(config.spawn_direction));
        world.body_mut().set_initial_sky(spawn.sky.earth_dir, spawn.sky.sun_dir);
        let player_config = PlayerConfig { voxel_size_m: config.voxel_size_m, ..Default::default() };
        let player = Player::new(spawn.feet, spawn.frame.north, player_config);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(&materials, config.voxel_size_m)?;
        let tools = Toolbelt::new(config.voxel_size_m);
        Ok(Self {
            config,
            materials,
            world,
            spawn,
            sim,
            machines,
            debris: DebrisCloud::new(),
            player,
            tools,
            target: None,
            paused: false,
            camera_override: None,
            time: 0.0,
            physics_acc: 0.0,
            sim_acc: 0.0,
            generator_revision: u64::MAX,
            primary_latched: false,
            secondary_latched: false,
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
    pub fn update(&mut self, dt: f32, input: &FrameInput) {
        let dt = dt.min(0.1);
        self.time += dt;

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
            self.player.update(&self.world, &PlayerInput { look: movement.look, ..Default::default() }, 0.0);
        }

        self.refresh_target();

        let sim_dt = 1.0 / SIM_HZ;
        self.sim_acc += dt;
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
    }

    /// One simulation tick: tools, flying debris, granular automaton, machines, then the moon
    /// itself (gravity sources, cargo mass, rotation).
    pub fn tick(&mut self, tool_input: ToolInput) {
        let look = self.player.view_dir(&self.world);
        self.tools.apply(&mut self.world, &mut self.machines, &mut self.debris, self.target, look, tool_input, 1.0 / SIM_HZ);
        if !self.paused {
            let dt = 1.0 / SIM_HZ;
            self.debris.step(&mut self.world, dt);
            self.sim.step(&mut self.world);
            self.machines.tick(&mut self.world);
            self.step_body(dt);
        }
    }

    /// Pushes machine-side facts into the moon's physics and advances its rotation.
    fn step_body(&mut self, dt: f32) {
        if self.generator_revision != self.machines.generator_revision() {
            self.generator_revision = self.machines.generator_revision();
            // Loose matter must notice that gravity changed where generators come and go.
            let old = self.world.body().generators().to_vec();
            let new = self.machines.gravity_sources();
            for g in old.iter().chain(&new) {
                self.world.wake_ball(g.center, g.radius + 8.0);
            }
            self.world.body_mut().set_generators(new);
        }
        self.refresh_cargo();
        self.world.body_mut().tick(dt);
    }

    /// Mass held outside the voxel grid still belongs to the moon: hoppers and buffers, the
    /// backpack, grains that are in flight but not currently drawn.
    fn refresh_cargo(&mut self) {
        let mut cargo = self.machines.cargo(&self.materials);
        let kg = self.tools.backpack_mass_kg(&self.world);
        if kg > 0.0 {
            cargo.push(Cargo { position: self.player.feet, mass_kg: kg });
        }
        cargo.extend(self.debris.hidden_cargo(&self.world));
        self.world.body_mut().set_cargo(cargo);
    }

    /// Earth, the sun and their directions as the spinning moon sees them now.
    pub fn sky(&self) -> SkyLayout {
        let (earth_dir, sun_dir) = self.world.body().sky_directions();
        SkyLayout { sun_dir, earth_dir, earth_radius: self.spawn.sky.earth_radius }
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
            grains: self.debris.len(),
        }
    }

    /// Test aid: ships off `fraction` of the intact moon's mass without touching the voxels,
    /// taken evenly from the eight octants so gravity stays symmetric.
    pub fn debug_ship_mass(&mut self, fraction: f64) {
        let body = self.world.body_mut();
        let kg = fraction * body.intact_mass_kg();
        let center = body.center();
        let reach = 0.3 * body.mean_radius();
        for i in 0..8 {
            let sign = Vec3::new(
                if i & 1 == 0 { 1.0 } else { -1.0 },
                if i & 2 == 0 { 1.0 } else { -1.0 },
                if i & 4 == 0 { 1.0 } else { -1.0 },
            );
            let at = center + sign * reach;
            body.add_mass(at, -kg / 8.0);
            body.ship(Cargo { position: at, mass_kg: kg / 8.0 }, Vec3::ZERO);
        }
        body.tick(0.0);
    }

    pub fn refresh_target(&mut self) {
        let eye = self.player.eye(&self.world);
        let dir = self.player.view_dir(&self.world);
        self.target = raycast(&self.world, eye, dir, REACH_M / self.config.voxel_size_m);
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
        let hit = self.target?;
        if self.tools.tool == Tool::Build(MachineKind::Conveyor) && self.tools.belt_start.is_none() {
            // Start marker; it shrinks onto the port when snapped.
            let end = self.tools.belt_end(&self.world, &self.machines, &hit, true);
            let half = if end.machine.is_some() { 1.0 } else { 1.6 };
            return Some(PreviewBox {
                center: end.position,
                half_extents: Vec3::splat(half),
                rotation: glam::Quat::IDENTITY,
                valid: true,
            });
        }
        let placement = self.tools.placement(&self.world, &self.machines, &hit, self.player.view_dir(&self.world))?;
        let obb = self.machines.bounds(&placement);
        Some(PreviewBox {
            center: obb.center,
            half_extents: obb.half_extents,
            rotation: obb.rotation,
            valid: self.machines.check(&self.world, &placement).is_ok(),
        })
    }

    /// Sells backpack and hopper contents; returns credits earned. The cargo leaves the moon
    /// with the angular momentum of the ground it was sold from.
    pub fn sell_all(&mut self) -> f64 {
        let backpack_kg = self.tools.backpack_mass_kg(&self.world);
        let backpack = self.tools.sell_backpack(&self.world);
        self.machines.credits += backpack;
        let (hoppers, shipped) = self.machines.take_hopper_cargo(&self.materials);
        let body = self.world.body_mut();
        for cargo in shipped {
            body.ship(cargo, Vec3::ZERO);
        }
        if backpack_kg > 0.0 {
            body.ship(Cargo { position: self.player.feet, mass_kg: backpack_kg }, Vec3::ZERO);
        }
        self.refresh_cargo();
        backpack + hoppers
    }

    /// Depth below the local surface in metres (negative above ground).
    pub fn depth_m(&self, p: Vec3) -> f32 {
        let v = p - self.world.center();
        let surface = self.world.generator().surface_radius(v);
        (surface - v.length()) * self.config.voxel_size_m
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
        let sky = self.sky();
        let build = matches!(self.tools.tool, Tool::Build(_));
        SceneParams {
            sun_dir: sky.sun_dir,
            sun_intensity: 1.2,
            sun_visibility: self.sun_visibility(self.camera().position),
            earth_dir: sky.earth_dir,
            earth_radius: sky.earth_radius,
            highlight: if build { None } else { self.target.map(|h| h.cell) },
            preview: if build { self.preview() } else { None },
            show_flagged_chunks: show_active,
            time: self.time,
        }
    }
}
