use std::collections::BTreeMap;

use glam::{IVec3, Quat, Vec3};
use vi_core::{Impact, MaterialId, OrientedCapsule, AIR};
use vi_machines::{
    blast_energy_j, explode, explode_energy, rotate_local, snap_right_angles, LineSpec, MachineKind, MachineSystem, Miner, PlaceError, RotateAxis, BLOCK_M,
    ELEVATOR_MIN_BLOCKS,
};
use vi_world::{RayHit, World};

use crate::build::{aim_block, line_aligned_to, line_to, BuildPlan, LineStart};

/// Hand drill power: cubic metres of hardness-1 rock per second.
const HAND_DRILL_POWER_M3: f32 = 1.25;
/// Hardest rock the hand drill can break; iron-nickel and cheese need a drill rig.
pub const HAND_DRILL_MAX_HARDNESS: f32 = 7.0;
const HAND_DRILL_RADIUS_M: f32 = 0.5;
/// Vacuum beam: radius at the nozzle, growth per metre of range, and reach.
const VACUUM_NOZZLE_M: f32 = 0.25;
const VACUUM_SPREAD: f32 = 0.1;
const VACUUM_REACH_M: f32 = 3.0;
/// The nozzle sits this far in front of the eye.
const VACUUM_NOZZLE_OFFSET_M: f32 = 0.2;
/// Depth of a pile the beam reaches into, from the first grain it touches.
const VACUUM_PILE_DEPTH_M: f32 = 0.5;
/// Speed of grains streaming into the nozzle, m/s.
const VACUUM_GRAIN_SPEED_M_S: f32 = 5.0;
/// Cosmetic intake flights per tick, independent of the amount of material collected.
const VACUUM_PARTICLES_PER_TICK: usize = 4;
/// Vacuum intake and outflow, m³/s.
const VACUUM_M3: f32 = 0.3;
/// Speed of grains blown out of the nozzle, m/s; a few metres of throw in lunar gravity.
const VACUUM_EJECT_SPEED_M_S: f32 = 4.0;
/// Half-angle of the blown stream, radians.
const VACUUM_EJECT_SPREAD: f32 = 0.06;
/// Blown grains leave this far in front of the eye, past the held tool, metres.
const VACUUM_EJECT_OFFSET_M: f32 = 0.7;
/// Backpack volume, m³.
const BACKPACK_M3: f32 = 75.0;
/// Debris count scales with the cube of this radius.
const EXPLOSION_RADIUS_M: f32 = 1.0;
const EXPLOSIVE_MAX_HARDNESS: f32 = 6.0;
/// Dynamite throw speed relative to the player, m/s.
const DYNAMITE_THROW_M_S: f32 = 7.0;
const DYNAMITE_FUSE_S: f32 = 2.5;
/// Sticks in the air or on the ground at once.
const DYNAMITE_MAX: usize = 4;
/// The stick leaves the hand this far in front of the eye, metres.
const DYNAMITE_HAND_M: f32 = 0.5;
const COOLDOWN_TICKS: u32 = 12;
/// Reproducible test impact: ten times the dynamite charge energy.
const ASTEROID_ENERGY_MULTIPLIER: f32 = 10.0;
const ASTEROID_MASS_KG: f32 = 1000.0;
pub const ASTEROID_RADIUS_M: f32 = 0.3;
const ASTEROID_MAX: usize = 4;
const ASTEROID_LIFETIME_S: f32 = 10.0;
/// Rotation steps for building, degrees.
pub const ROTATE_STEP_DEG: f32 = 15.0;
pub const ROTATE_FINE_STEP_DEG: f32 = 5.0;
const SIM_HZ: f32 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    /// Nothing in the hands; selected by X or by pressing the active slot key again.
    Empty,
    /// LMB breaks rock into rubble.
    HandDrill,
    /// Hold LMB: pulls loose matter along the view direction into the backpack.
    /// Hold RMB: blows the backpack contents back out as a stream of grains.
    Vacuum,
    /// LMB throws a stick of dynamite that blows up when its fuse burns out.
    Dynamite,
    /// LMB launches a test asteroid along the sight line; it impacts on contact.
    Asteroid,
    Build(MachineKind),
}

impl Tool {
    /// Every selectable tool: [`Self::TOOLS`] then [`Self::BUILDINGS`]; tests sweep it.
    #[cfg(test)]
    pub const HOTBAR: [Tool; 10] = [
        Tool::HandDrill,
        Tool::Vacuum,
        Tool::Dynamite,
        Tool::Asteroid,
        Tool::Build(MachineKind::Drill),
        Tool::Build(MachineKind::Conveyor),
        Tool::Build(MachineKind::Elevator),
        Tool::Build(MachineKind::Hopper),
        Tool::Build(MachineKind::FlyingDrill),
        Tool::Build(MachineKind::GravityGenerator),
    ];

    pub fn label(self) -> &'static str {
        match self {
            Tool::Empty => "Empty hands",
            Tool::HandDrill => "Hand drill",
            Tool::Vacuum => "Vacuum",
            Tool::Dynamite => "Dynamite",
            Tool::Asteroid => "Астероид",
            Tool::Build(kind) => kind.display_name(),
        }
    }

    /// Hand tools: the hotbar while the build menu is closed.
    pub const TOOLS: [Tool; 4] = [Tool::HandDrill, Tool::Vacuum, Tool::Dynamite, Tool::Asteroid];

    /// Buildings: the hotbar while the build menu (Tab) is open.
    pub const BUILDINGS: [Tool; 6] = [
        Tool::Build(MachineKind::Drill),
        Tool::Build(MachineKind::Conveyor),
        Tool::Build(MachineKind::Elevator),
        Tool::Build(MachineKind::Hopper),
        Tool::Build(MachineKind::FlyingDrill),
        Tool::Build(MachineKind::GravityGenerator),
    ];

    /// Slots of the tool bar or the build menu.
    pub fn bar(build_menu: bool) -> &'static [Tool] {
        if build_menu { &Self::BUILDINGS } else { &Self::TOOLS }
    }
}

/// A thrown stick of dynamite: flies under the local gravity, stops where it hits the ground
/// and blows up when its fuse burns out, wherever it is by then.
#[derive(Clone, Copy, Debug)]
pub struct Dynamite {
    /// World voxel coordinates.
    pub position: Vec3,
    /// Voxels per second.
    velocity: Vec3,
    pub rotation: Quat,
    /// Tumble while flying, axis times rad/s.
    spin: Vec3,
    /// Ticks left.
    pub fuse: u32,
    /// Resting on a surface.
    pub stuck: bool,
}

/// Kinematic test projectile. Fixed speed keeps delivered energy reproducible regardless
/// of target distance or local gravity. It is not a persistent voxel mass source.
#[derive(Clone, Copy, Debug)]
pub struct Asteroid {
    pub position: Vec3,
    /// Metres per second, unlike voxel positions.
    velocity_m_s: Vec3,
    remaining_s: f32,
}

/// Mouse state relevant to tools for one simulation tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct ToolInput {
    /// Inclusive cell box (min, max) selected with F, independent of the selected tool.
    pub remove: Option<(IVec3, IVec3)>,
    pub primary: bool,
    pub secondary: bool,
    /// Primary went down since the last tick.
    pub primary_pressed: bool,
    pub secondary_pressed: bool,
}

/// Tool sizes converted to voxels for the current voxel size.
#[derive(Clone)]
struct Sizes {
    drill_radius: i32,
    /// Beam radius at the nozzle, voxels.
    vacuum_nozzle: f32,
    vacuum_reach: f32,
    vacuum_nozzle_offset: f32,
    vacuum_pile_depth: f32,
    /// Voxels a streaming grain covers per tick.
    vacuum_grain_speed: f32,
    /// Voxels pulled or blown per tick; fractions carry over.
    vacuum_per_tick: f32,
    vacuum_eject_offset: f32,
    backpack: u32,
    explosion_radius: f32,
    dynamite_hand: f32,
    dynamite_fuse_ticks: u32,
}

/// Player inventory, active tool and build settings.
#[derive(Clone)]
pub struct Toolbelt {
    pub tool: Tool,
    pub backpack: BTreeMap<MaterialId, u32>,
    /// Player rotation applied on top of the gravity-aligned default, machine-local.
    pub adjust: Quat,
    /// First block of the row being dragged out, set when the build button goes down.
    pub line_start: Option<LineStart>,
    pub elevator_height_m: f32,
    /// Hotbar shows buildings instead of hand tools (Tab).
    pub build_menu: bool,
    /// What each bar had selected when it was last left, restored when it comes back.
    last_tool: Tool,
    last_build: Tool,
    hand_drill: Miner,
    sizes: Sizes,
    /// Voxel edge, metres.
    voxel_m: f32,
    vacuum_carry: f32,
    /// Grains blown so far; seeds the spread of the stream.
    blown: u32,
    /// Sticks thrown and not yet blown up.
    pub dynamites: Vec<Dynamite>,
    pub asteroids: Vec<Asteroid>,
    cooldown: u32,
    voxel_size_m: f32,
    /// Latest notable event for the HUD.
    pub message: Option<String>,
}

impl Toolbelt {
    /// Copy current player choices without overwriting inventory or in-flight tool state.
    pub fn copy_controls_from(&mut self, source: &Self) {
        self.tool = source.tool;
        self.adjust = source.adjust;
        self.elevator_height_m = source.elevator_height_m;
        self.build_menu = source.build_menu;
    }

    pub fn new() -> Self {
        let voxel_size_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let vox = |m: f32| (m / voxel_size_m).round().max(1.0) as i32;
        let per_voxel = |m3: f32| m3 / voxel_size_m.powi(3);
        Self {
            tool: Tool::HandDrill,
            backpack: BTreeMap::new(),
            adjust: Quat::IDENTITY,
            line_start: None,
            elevator_height_m: MachineKind::Elevator.default_length_m(),
            build_menu: false,
            last_tool: Tool::HandDrill,
            last_build: Tool::BUILDINGS[0],
            hand_drill: Miner::new(per_voxel(HAND_DRILL_POWER_M3), HAND_DRILL_MAX_HARDNESS),
            sizes: Sizes {
                drill_radius: vox(HAND_DRILL_RADIUS_M),
                vacuum_nozzle: VACUUM_NOZZLE_M / voxel_size_m,
                vacuum_reach: VACUUM_REACH_M / voxel_size_m,
                vacuum_nozzle_offset: VACUUM_NOZZLE_OFFSET_M / voxel_size_m,
                vacuum_pile_depth: VACUUM_PILE_DEPTH_M / voxel_size_m,
                vacuum_grain_speed: VACUUM_GRAIN_SPEED_M_S / voxel_size_m / SIM_HZ,
                vacuum_per_tick: per_voxel(VACUUM_M3) / SIM_HZ,
                vacuum_eject_offset: VACUUM_EJECT_OFFSET_M / voxel_size_m,
                backpack: per_voxel(BACKPACK_M3) as u32,
                explosion_radius: EXPLOSION_RADIUS_M / voxel_size_m,
                dynamite_hand: DYNAMITE_HAND_M / voxel_size_m,
                dynamite_fuse_ticks: (DYNAMITE_FUSE_S * SIM_HZ) as u32,
            },
            voxel_m: voxel_size_m,
            vacuum_carry: 0.0,
            blown: 0,
            dynamites: Vec::new(),
            asteroids: Vec::new(),
            cooldown: 0,
            voxel_size_m,
            message: None,
        }
    }

    pub fn backpack_total(&self) -> u32 {
        self.backpack.values().sum()
    }

    pub fn backpack_capacity(&self) -> u32 {
        self.sizes.backpack
    }

    /// Selects the neighbour `steps` slots away on the current bar (mouse wheel).
    pub fn cycle(&mut self, steps: i32) {
        let bar = Tool::bar(self.build_menu);
        let n = bar.len() as i32;
        self.tool = match bar.iter().position(|&t| t == self.tool) {
            Some(i) => bar[(i as i32 + steps).rem_euclid(n) as usize],
            None => bar[if steps >= 0 { 0 } else { bar.len() - 1 }],
        };
    }

    /// Number key `slot` (0-based) of the current bar; pressing the held slot again empties
    /// the hands.
    pub fn select_slot(&mut self, slot: usize) {
        let Some(&tool) = Tool::bar(self.build_menu).get(slot) else { return };
        self.tool = if self.tool == tool { Tool::Empty } else { tool };
    }

    /// Takes `tool` and shows the bar it belongs to.
    pub fn select(&mut self, tool: Tool) {
        if tool != Tool::Empty {
            self.build_menu = matches!(tool, Tool::Build(_));
        }
        self.tool = tool;
    }

    /// Tab: switches the hotbar between hand tools and buildings, taking what that bar held last.
    pub fn toggle_build_menu(&mut self) {
        if self.tool != Tool::Empty {
            if self.build_menu { self.last_build = self.tool } else { self.last_tool = self.tool }
        }
        self.build_menu = !self.build_menu;
        self.tool = if self.build_menu { self.last_build } else { self.last_tool };
    }

    /// Ctrl + wheel while building: elevator height in half-metre steps, otherwise a roll
    /// about the Q/E axis. `tilt_sign` (+1/-1) makes wheel-up tip the block away from the player.
    pub fn adjust_build(&mut self, delta: i32, fine: bool, tilt_sign: f32, on_grid: bool) {
        match self.tool {
            Tool::Build(MachineKind::Elevator) => {
                let d = delta as f32 * 0.5;
                let lowest = ELEVATOR_MIN_BLOCKS as f32 * BLOCK_M;
                self.elevator_height_m = (self.elevator_height_m + d).clamp(lowest, 32.0);
            }
            Tool::Build(_) => self.rotate(RotateAxis::Roll, delta as f32 * tilt_sign, fine, on_grid),
            _ => {}
        }
    }

    /// Fraction of the backpack in use, 0..1.
    pub fn backpack_fill(&self) -> f32 {
        self.backpack_total() as f32 / self.sizes.backpack.max(1) as f32
    }

    /// Rotates the build ghost about one of its own axes by one step. Aimed at a building's
    /// grid (`on_grid`), the step is a right angle from the nearest right-angle pose, so the
    /// block keeps lining up with its neighbours.
    pub fn rotate(&mut self, axis: RotateAxis, direction: f32, fine: bool, on_grid: bool) {
        if on_grid {
            let turned = rotate_local(snap_right_angles(self.adjust), axis, direction * 90f32.to_radians());
            self.adjust = snap_right_angles(turned);
            return;
        }
        let step = if fine { ROTATE_FINE_STEP_DEG } else { ROTATE_STEP_DEG };
        self.adjust = rotate_local(self.adjust, axis, direction * step.to_radians());
    }

    /// Back to the gravity-aligned default orientation.
    pub fn reset_rotation(&mut self) {
        self.adjust = Quat::IDENTITY;
    }

    /// Player rotation as (yaw, pitch, roll) degrees, for the HUD.
    pub fn adjust_degrees(&self) -> Vec3 {
        let (yaw, pitch, roll) = self.adjust.to_euler(glam::EulerRot::YXZ);
        Vec3::new(yaw, pitch, roll) * (180.0 / std::f32::consts::PI)
    }

    /// Row the build tool would make now: from the dragged-out first block towards the
    /// crosshair, or the single block under the crosshair.
    pub fn build_line(&self, world: &World, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<LineSpec> {
        self.build_plan(world, machines, hit, eye, look).map(|plan| plan.line)
    }

    /// A grid under the current aim can align the whole row after the drag has started.
    /// This is a preview calculation: the original free anchor remains available on aim-away.
    pub fn build_plan(&self, world: &World, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<BuildPlan> {
        let Tool::Build(kind) = self.tool else { return None };
        let aim = aim_block(world, machines, hit, eye, look, self.adjust);
        let line = match self.line_start.filter(|start| start.kind == kind) {
            Some(start) if aim.grid_aligned => line_aligned_to(start, self.elevator_height_m, aim),
            Some(start) => line_to(start, self.elevator_height_m, eye, look),
            None => LineSpec {
                kind,
                origin: aim.origin,
                rotation: aim.rotation,
                step: IVec3::ZERO,
                count: 1,
                height_m: self.elevator_height_m,
            },
        };
        Some(BuildPlan { line, grid_aligned: aim.grid_aligned })
    }

    /// Build tool for one tick: the button going down picks the first block, releasing it
    /// builds the row; RMB cancels the drag.
    #[allow(clippy::too_many_arguments)]
    fn build(&mut self, world: &mut World, machines: &mut MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, input: ToolInput, kind: MachineKind) {
        if self.line_start.is_some_and(|start| start.kind != kind) {
            self.line_start = None;
        }
        if input.secondary_pressed && self.line_start.take().is_some() {
            self.message = Some("Row cancelled".into());
            return;
        }
        if input.secondary_pressed && kind == MachineKind::Conveyor {
            if let Some((left, open)) = hit.and_then(|h| machines.toggle_wall(world, h.cell, h.point)) {
                let side = if left { "Left" } else { "Right" };
                self.message = Some(format!("{side} wall {}", if open { "opened" } else { "closed" }));
            }
            return;
        }
        if input.primary_pressed && self.line_start.is_none() {
            let aim = aim_block(world, machines, hit, eye, look, self.adjust);
            self.line_start = Some(LineStart { kind, origin: aim.origin, rotation: aim.rotation });
        }
        if input.primary || self.line_start.is_none() {
            return;
        }
        let Some(spec) = self.build_line(world, machines, hit, eye, look) else { return };
        self.line_start = None;
        let (built, refused) = machines.place_line(world, &spec);
        let why = |e: PlaceError| match e {
            PlaceError::OutOfWorld => "outside the build limit",
            PlaceError::Overlap => "overlaps a building",
        };
        let name = kind.display_name();
        self.message = Some(match (built.len(), refused) {
            (0, Some(e)) => format!("Cannot build here: {}", why(e)),
            (1, None) => format!("Built {name}"),
            (n, None) => format!("Built {n} x {name}"),
            (n, Some(e)) => format!("Built {n} x {name}; the rest {}", why(e)),
        });
    }

    /// Applies the active tool for one simulation tick (`dt` seconds).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        world: &mut World,
        machines: &mut MachineSystem,
        hit: Option<RayHit>,
        eye: Vec3,
        look: Vec3,
        input: ToolInput,
        dt: f32,
    ) {
        self.cooldown = self.cooldown.saturating_sub(1);
        // Thrown sticks burn down whatever the player holds now.
        self.step_dynamite(world, machines, dt);
        self.step_asteroids(world, dt);
        if let Some((min, max)) = input.remove {
            self.line_start = None;
            match machines.remove_in_box(world, min, max) {
                0 => {}
                1 => self.message = Some("Machine removed".into()),
                n => self.message = Some(format!("Removed {n} machines")),
            }
            return;
        }
        if !matches!(self.tool, Tool::Build(_)) {
            self.line_start = None;
        }
        match self.tool {
            Tool::Vacuum => {
                if input.primary {
                    self.vacuum(world, eye, look);
                } else if input.secondary {
                    self.blow(world, eye, look);
                } else {
                    self.vacuum_carry = 0.0;
                }
                return;
            }
            Tool::Asteroid => {
                if input.primary_pressed && self.cooldown == 0 {
                    self.launch_asteroid(world, eye, look);
                }
                return;
            }
            Tool::Dynamite => {
                if input.primary_pressed && self.cooldown == 0 {
                    self.throw_dynamite(world, eye, look);
                }
                return;
            }
            // Building needs no hit: blocks can go up in the air.
            Tool::Build(kind) => {
                self.build(world, machines, hit.as_ref(), eye, look, input, kind);
                return;
            }
            _ => {}
        }
        let Some(hit) = hit else { return };
        match self.tool {
            Tool::HandDrill => {
                if input.primary {
                    let out = self.hand_drill.mine(world, hit.cell, self.sizes.drill_radius, dt);
                    if out.too_hard && out.broken == 0 {
                        self.message = Some("Too hard for the hand drill: build a Drill rig".into());
                    }
                }
            }
            Tool::Empty | Tool::Vacuum | Tool::Dynamite | Tool::Asteroid | Tool::Build(_) => {}
        }
    }

    /// Pulls loose matter through a narrow cone along `look`, best-aligned and nearest grains
    /// first, a few per tick so the pile is eaten gradually along the gaze. Rock in the beam's
    /// path blocks it. A sample of the collected grains streams into the nozzle as flying cubes.
    fn vacuum(&mut self, world: &mut World, eye: Vec3, look: Vec3) {
        let look = look.normalize_or_zero();
        if look == Vec3::ZERO {
            return;
        }
        self.vacuum_carry += self.sizes.vacuum_per_tick;
        let budget = self.vacuum_carry as usize;
        if budget == 0 {
            return;
        }

        // The cone is swept slice by slice along the dominant look axis, so the work follows
        // the cone's volume rather than the cube around it (the beam is ~100 voxels long).
        let axis = if look.x.abs() >= look.y.abs() && look.x.abs() >= look.z.abs() {
            0
        } else if look.y.abs() >= look.z.abs() {
            1
        } else {
            2
        };
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let forward = if look[axis] > 0.0 { 1 } else { -1 };
        let first = eye[axis].floor() as i32;
        let slices = (self.sizes.vacuum_reach * look[axis].abs()).ceil() as i32 + 1;
        let pile_depth = self.sizes.vacuum_pile_depth;

        // (score, cell, material): lower scores are taken first.
        let mut candidates: Vec<(f32, IVec3, MaterialId)> = Vec::new();
        let mut contact: Option<f32> = None;
        for k in 0..slices {
            let coord = first + forward * k;
            let s = ((coord as f32 + 0.5) - eye[axis]) / look[axis];
            if s < 0.0 || s > self.sizes.vacuum_reach {
                continue;
            }
            let centre = eye + look * s;
            let rho = self.sizes.vacuum_nozzle + VACUUM_SPREAD * s;
            // A slice cuts the cone at up to 1/cos(angle to the axis) of its radius.
            let w = (rho * 1.8 + 1.0).ceil() as i32;
            let (ca, cb) = (centre[a].floor() as i32, centre[b].floor() as i32);
            for ia in ca - w..=ca + w {
                for ib in cb - w..=cb + w {
                    let mut cell = IVec3::ZERO;
                    cell[axis] = coord;
                    cell[a] = ia;
                    cell[b] = ib;
                    let to_cell = cell.as_vec3() + Vec3::splat(0.5) - eye;
                    let along = to_cell.dot(look);
                    let perp = (to_cell - look * along).length();
                    if perp > self.sizes.vacuum_nozzle + VACUUM_SPREAD * along.max(0.0) + 0.5 {
                        continue;
                    }
                    let m = world.get(cell);
                    if world.materials().is_granular(m) {
                        candidates.push((along + 1.5 * perp, cell, m));
                        contact.get_or_insert(s);
                    }
                }
            }
            let ahead = world.get(centre.floor().as_ivec3());
            if ahead != AIR && !world.materials().is_granular(ahead) {
                break;
            }
            // Only the first part of a pile: the beam does not reach through it.
            if contact.is_some_and(|c| s > c + pile_depth) {
                break;
            }
        }
        let by_score = |x: &(f32, IVec3, MaterialId), y: &(f32, IVec3, MaterialId)| {
            x.0.total_cmp(&y.0).then_with(|| (x.1.x, x.1.y, x.1.z).cmp(&(y.1.x, y.1.y, y.1.z)))
        };
        // A slice edge can list a cell twice only through float noise; sort by cell to drop repeats.
        candidates.sort_by_key(|c| (c.1.x, c.1.y, c.1.z));
        candidates.dedup_by_key(|c| c.1);
        if candidates.len() > budget {
            candidates.select_nth_unstable_by(budget, by_score);
            candidates.truncate(budget);
        }
        candidates.sort_by(by_score);

        let nozzle = (eye + look * self.sizes.vacuum_nozzle_offset).floor().as_ivec3();
        let flight_stride = candidates.len().div_ceil(VACUUM_PARTICLES_PER_TICK).max(1);
        let mut taken = 0;
        for (i, (_, cell, m)) in candidates.into_iter().enumerate() {
            if self.backpack_total() >= self.sizes.backpack {
                self.message = Some("Backpack full: sell [V] or blow it out [RMB]".into());
                break;
            }
            world.set(cell, AIR);
            *self.backpack.entry(m).or_insert(0) += 1;
            if i % flight_stride == 0 {
                let ticks = ((cell - nozzle).as_vec3().length() / self.sizes.vacuum_grain_speed).ceil().clamp(2.0, 24.0) as u16;
                world.fly(cell, nozzle, m, ticks);
            }
            taken += 1;
        }
        // Don't bank suction while nothing is in the beam.
        self.vacuum_carry = (self.vacuum_carry - taken as f32).min(1.0);
    }

    /// Blows backpack contents out of the nozzle along `look` as flying grains, at the intake
    /// rate. Nothing is created: every grain leaves the backpack, and it lands as rubble where
    /// the debris flight ends. A nozzle pressed into rock blows nothing.
    fn blow(&mut self, world: &mut World, eye: Vec3, look: Vec3) {
        let look = look.normalize_or_zero();
        let nozzle = (eye + look * self.sizes.vacuum_eject_offset).floor().as_ivec3();
        if look == Vec3::ZERO || world.get(nozzle) != AIR || self.backpack.is_empty() {
            self.vacuum_carry = 0.0;
            return;
        }
        self.vacuum_carry += self.sizes.vacuum_per_tick;
        let side = look.any_orthonormal_vector();
        let side2 = look.cross(side);
        let mut blown = 0;
        while blown < self.vacuum_carry as usize {
            let Some((&m, count)) = self.backpack.iter_mut().next() else { break };
            *count -= 1;
            if *count == 0 {
                self.backpack.remove(&m);
            }
            // Golden-angle disc: an even, deterministic spread without a random generator. Grains
            // leave across the nozzle mouth, not from one cell, so the stream does not land on one spot.
            let k = self.blown as f32;
            let angle = k * 2.399_963;
            let r = ((k * 0.618_034).fract()).sqrt();
            let radial = side * angle.cos() + side2 * angle.sin();
            let dir = (look + radial * (r * VACUUM_EJECT_SPREAD)).normalize();
            let mouth = (nozzle.as_vec3() + Vec3::splat(0.5) + radial * (r * self.sizes.vacuum_nozzle * 0.5)).floor().as_ivec3();
            let from = if world.get(mouth) == AIR { mouth } else { nozzle };
            world.launch_grain(from, m, dir * VACUUM_EJECT_SPEED_M_S);
            self.blown = self.blown.wrapping_add(1);
            blown += 1;
        }
        self.vacuum_carry -= blown as f32;
    }

    /// Throws a stick from the hand along `look`. Facing a wall at point-blank range drops it at
    /// the eye instead, so it never starts inside rock.
    fn throw_dynamite(&mut self, world: &World, eye: Vec3, look: Vec3) {
        if self.dynamites.len() >= DYNAMITE_MAX {
            self.message = Some(format!("{DYNAMITE_MAX} sticks are already burning"));
            return;
        }
        let look = look.normalize_or(world.up_at(eye));
        let hand = eye + look * self.sizes.dynamite_hand;
        let position = if world.get(hand.floor().as_ivec3()) == AIR { hand } else { eye };
        // A slight upward lob, like an underarm throw.
        let up = world.up_at(eye);
        let velocity = (look + up * 0.25).normalize() * (DYNAMITE_THROW_M_S / self.voxel_m);
        self.dynamites.push(Dynamite {
            position,
            velocity,
            rotation: Quat::from_rotation_arc(Vec3::Y, look),
            spin: look.cross(up).normalize_or(Vec3::X) * 9.0,
            fuse: self.sizes.dynamite_fuse_ticks,
            stuck: false,
        });
        self.cooldown = COOLDOWN_TICKS;
    }

    /// Moves thrown sticks one tick and blows up those whose fuse ran out.
    fn step_dynamite(&mut self, world: &mut World, machines: &MachineSystem, dt: f32) {
        if self.dynamites.is_empty() {
            return;
        }
        let voxel_m = self.voxel_m;
        let mut blasts = Vec::new();
        self.dynamites.retain_mut(|d| {
            d.fuse = d.fuse.saturating_sub(1);
            if d.fuse == 0 {
                blasts.push(d.position.floor().as_ivec3());
                return false;
            }
            let g = world.gravity_at(d.position);
            if d.stuck {
                // A belt carries a resting stick like the sand around it, until it runs into
                // something or off the end.
                if let Some(drift) = machines.belt_drift(d.position) {
                    let next = d.position + drift * dt;
                    if world.get(next.floor().as_ivec3()) == AIR {
                        d.position = next;
                    }
                }
                // Resting on something; falls again once the ground below is dug or blasted away.
                let below = (d.position + g.normalize_or_zero()).floor().as_ivec3();
                if world.get(below) != AIR {
                    return true;
                }
                d.stuck = false;
            }
            d.velocity += g / voxel_m * dt;
            let travel = d.velocity * dt;
            let steps = (travel.length() / 0.5).ceil().max(1.0) as u32;
            let sub = travel / steps as f32;
            for _ in 0..steps {
                let next = d.position + sub;
                let cell = next.floor().as_ivec3();
                if !world.in_bounds(cell) {
                    return false;
                }
                if world.get(cell) != AIR {
                    d.stuck = true;
                    d.velocity = Vec3::ZERO;
                    break;
                }
                d.position = next;
            }
            if !d.stuck {
                d.rotation = (Quat::from_scaled_axis(d.spin * dt) * d.rotation).normalize();
            }
            true
        });
        for cell in blasts {
            let n = explode(world, cell, self.sizes.explosion_radius, EXPLOSIVE_MAX_HARDNESS);
            self.message = Some(format!("Dynamite shattered {n} voxels"));
        }
    }

    fn asteroid_energy_j() -> f32 {
        blast_energy_j(EXPLOSION_RADIUS_M) * ASTEROID_ENERGY_MULTIPLIER
    }

    /// Starts an asteroid at the fixed ×10 dynamite impact energy; also used by scenarios.
    pub fn spawn_asteroid(&mut self, position: Vec3, direction: Vec3) {
        let speed = (2.0 * Self::asteroid_energy_j() / ASTEROID_MASS_KG).sqrt();
        // The swept nose catches even a wall directly in front of the player.
        self.asteroids.push(Asteroid {
            position,
            velocity_m_s: direction.normalize_or_zero() * speed,
            remaining_s: ASTEROID_LIFETIME_S,
        });
    }

    fn launch_asteroid(&mut self, world: &World, eye: Vec3, look: Vec3) {
        if self.asteroids.len() >= ASTEROID_MAX {
            self.message = Some("Уже запущено 4 астероида".into());
            return;
        }
        let look = look.normalize_or(world.up_at(eye));
        self.spawn_asteroid(eye, look);
        self.cooldown = COOLDOWN_TICKS;
        self.message = Some("Запущен астероид: энергия удара ×10 динамита".into());
    }

    fn step_asteroids(&mut self, world: &mut World, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() { return; }
        let voxel_m = self.voxel_m;
        let mut impacts = Vec::new();
        self.asteroids.retain_mut(|asteroid| {
            let travel = asteroid.velocity_m_s * (dt / voxel_m);
            if let Some(cell) = sweep_asteroid(world, asteroid.position, travel, ASTEROID_RADIUS_M / voxel_m) {
                let impact = Impact { mass_kg: ASTEROID_MASS_KG, speed_m_s: asteroid.velocity_m_s.length() };
                impacts.push((cell, impact.energy_j()));
                return false;
            }
            asteroid.position += travel;
            asteroid.remaining_s -= dt;
            asteroid.remaining_s > 0.0 && world.in_bounds(asteroid.position.floor().as_ivec3())
        });
        for (cell, energy_j) in impacts {
            let n = explode_energy(world, cell, energy_j, EXPLOSIVE_MAX_HARDNESS);
            self.message = Some(format!("Астероид: разрушено {n} вокселей, энергия удара ×10 динамита"));
        }
    }

    /// Mass of the backpack contents, kg.
    pub fn backpack_mass_kg(&self, world: &World) -> f64 {
        let voxel = (self.voxel_size_m as f64).powi(3);
        self.backpack
            .iter()
            .map(|(&m, &n)| vi_moon::MassProfile::kg(voxel * n as f64, world.materials().get(m).density))
            .sum()
    }

    /// Sells the backpack; returns credits earned.
    pub fn sell_backpack(&mut self, world: &World) -> f64 {
        let earned: f64 = self.backpack.iter().map(|(&m, &n)| world.materials().get(m).price as f64 * n as f64).sum();
        self.backpack.clear();
        earned
    }
}

/// Fills empty cells in a ball with `material`.
pub fn spawn_blob(world: &mut World, center: IVec3, radius: i32, material: MaterialId) {
    for z in -radius..=radius {
        for y in -radius..=radius {
            for x in -radius..=radius {
                let o = IVec3::new(x, y, z);
                if o.length_squared() <= radius * radius && world.get(center + o) == AIR {
                    world.set(center + o, material);
                }
            }
        }
    }
}

/// Sweep a sphere through the voxel grid. A capsule gives exact segment/AABB distance,
/// then prefix bisection selects the first contact, including corner and edge grazes.
fn sweep_asteroid(world: &World, origin: Vec3, travel: Vec3, radius: f32) -> Option<IVec3> {
    let length = travel.length();
    let direction = travel.normalize_or(Vec3::Y);
    let capsule = |fraction: f32| OrientedCapsule {
        center: origin + travel * (fraction * 0.5),
        axis: direction,
        radius,
        half_segment: length * fraction * 0.5,
    };
    let bounds = capsule(1.0);
    let lo = (bounds.center - bounds.aabb_half()).floor().as_ivec3();
    let hi = (bounds.center + bounds.aabb_half()).floor().as_ivec3();
    let mut first = None;
    let mut first_t = 1.0;
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let cell = IVec3::new(x, y, z);
                if !world.in_bounds(cell) || world.get(cell) == AIR
                    || capsule(first_t).separation_from_block(cell, 1).is_none()
                { continue; }
                let mut low = 0.0;
                let mut high = first_t;
                for _ in 0..12 {
                    let mid = (low + high) * 0.5;
                    if capsule(mid).separation_from_block(cell, 1).is_some() { high = mid; } else { low = mid; }
                }
                first = Some(cell);
                first_t = high;
            }
        }
    }
    first
}

#[cfg(test)]
mod tests {
    use vi_world::test_util::moon_world;

    use super::*;

    /// Eye a metre above the surface along +Y, and the down direction there.
    fn stand(world: &World) -> (Vec3, Vec3) {
        let r = world.generator().surface_radius(Vec3::Y) + 1.0 / vi_core::units::WORLD_VOXEL_SIZE_M;
        let eye = world.center() + Vec3::Y * r;
        (eye, -world.up_at(eye))
    }

    fn blow(primary: bool, secondary: bool) -> ToolInput {
        ToolInput { primary, secondary, ..Default::default() }
    }

    #[test]
    fn vacuum_limits_visual_particles_without_reducing_intake() {
        check_vacuum_stream(120);
    }

    /// Sustained intake from a replenished pile; no renderer or granular simulation.
    /// `cargo test -p vi_game --bin voxel-industry vacuum_intake_load -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn vacuum_intake_load() {
        check_vacuum_stream(1800);
    }

    fn check_vacuum_stream(ticks: u32) {
        let mut world = moon_world(1200);
        let regolith = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let look = Vec3::X;
        let origin = eye.floor().as_ivec3() + IVec3::X * 15;
        let mut cells = Vec::new();
        for x in 0..8 {
            for y in -3..=3 {
                for z in -3..=3 {
                    let cell = origin + IVec3::new(x, y, z);
                    assert_eq!(world.get(cell), AIR);
                    cells.push(cell);
                }
            }
        }
        let mut tools = Toolbelt::new();
        let per_tick = tools.sizes.vacuum_per_tick as u32;
        assert!(per_tick > 4);
        let mut peak = 0;
        let mut times = Vec::new();
        for tick in 0..ticks {
            // Keep a full pile in the beam to exercise sustained maximum intake.
            for &cell in &cells {
                world.set(cell, regolith);
            }
            let started = std::time::Instant::now();
            world.advance_flights();
            let before = world.flights().len();
            tools.vacuum(&mut world, eye, look);
            times.push(started.elapsed().as_secs_f64() * 1000.0);
            let spawned = world.flights().len() - before;
            assert!((1..=4).contains(&spawned), "tick {tick}: {spawned} particles");
            assert_eq!(tools.backpack_total(), (tick + 1) * per_tick);
            let removed = cells.iter().filter(|&&cell| world.get(cell) == AIR).count();
            assert_eq!(removed, per_tick as usize, "material accounting changed");
            peak = peak.max(world.flights().len());
        }
        assert!(peak <= 4 * 24, "particles accumulated: {peak}");
        times.sort_by(f64::total_cmp);
        eprintln!("vacuum {ticks} ticks (tool only, no renderer): collected {}, peak visual particles {peak}; p50 {:.3} ms, p99 {:.3} ms, max {:.3} ms",
            tools.backpack_total(), times[times.len() / 2], times[times.len() * 99 / 100], times[times.len() - 1]);

        for &cell in &cells {
            world.set(cell, AIR);
        }
        world.set(origin, regolith);
        world.set_flights(Vec::new());
        let before = tools.backpack_total();
        tools.vacuum(&mut world, eye, look);
        assert_eq!(tools.backpack_total(), before + 1);
        assert_eq!(world.flights().len(), 1, "a sparse stream must stay visible");

        tools.backpack.insert(regolith, tools.backpack_capacity());
        world.set(origin, regolith);
        world.set_flights(Vec::new());
        tools.vacuum(&mut world, eye, look);
        assert_eq!(world.get(origin), regolith);
        assert!(world.flights().is_empty(), "full backpack must not create particles");
    }

    #[test]
    fn blowing_moves_backpack_into_flying_grains_without_creating_matter() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let regolith = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let level = world.up_at(eye).any_orthonormal_vector();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Vacuum;
        tools.backpack.insert(regolith, 1000);
        for _ in 0..3 {
            tools.apply(&mut world, &mut machines, None, eye, level, blow(false, true), 1.0 / SIM_HZ);
        }
        let left = tools.backpack_total() as usize;
        assert!(left < 1000, "nothing was blown");
        assert_eq!(left + world.grain_count(), 1000);
        // Empty backpack: holding RMB does nothing.
        tools.backpack.clear();
        let flying = world.grain_count();
        tools.apply(&mut world, &mut machines, None, eye, level, blow(false, true), 1.0 / SIM_HZ);
        assert_eq!(world.grain_count(), flying);
    }

    #[test]
    fn thrown_dynamite_lands_and_blows_up_after_its_fuse() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let (eye, down) = stand(&world);
        let look = (down + down.any_orthonormal_vector()).normalize();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Dynamite;
        let throw = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, look, throw, 1.0 / SIM_HZ);
        assert_eq!(tools.dynamites.len(), 1);
        let fuse = tools.sizes.dynamite_fuse_ticks;
        let mut landed = false;
        for _ in 0..fuse {
            tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / SIM_HZ);
            landed |= tools.dynamites.first().is_some_and(|d| d.stuck);
        }
        assert!(landed, "stick never came to rest");
        assert!(tools.dynamites.is_empty(), "stick did not blow up");
        let message = tools.message.clone().unwrap_or_default();
        assert!(message.starts_with("Dynamite shattered") && !message.contains(" 0 "), "{message}");
    }

    #[test]
    fn a_belt_carries_a_resting_stick_like_sand() {
        let mut world = vi_world::test_util::small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let column = world.center().as_ivec3();
        let mut y = world.size_voxels() - 1;
        while world.get(IVec3::new(column.x, y, column.z)) == AIR {
            y -= 1;
        }
        let origin = Vec3::new(column.x as f32 + 0.5, (y + 1) as f32, column.z as f32 + 0.5) + Vec3::Y * 20.0;
        let row = LineSpec { kind: MachineKind::Conveyor, origin, rotation: Quat::IDENTITY, step: IVec3::Z, count: 4, height_m: BLOCK_M };
        assert_eq!(machines.place_line(&mut world, &row).1, None);
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Empty;
        let start = origin + Vec3::new(0.0, 1.5, -3.0);
        tools.dynamites.push(Dynamite {
            position: start,
            velocity: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            spin: Vec3::ZERO,
            fuse: 1000,
            stuck: true,
        });
        let ticks = 30;
        for _ in 0..ticks {
            tools.apply(&mut world, &mut machines, None, start, Vec3::Z, ToolInput::default(), 1.0 / SIM_HZ);
        }
        let carried = tools.dynamites[0].position - start;
        let expected = vi_machines::BELT_SPEED / tools.voxel_m * ticks as f32 / SIM_HZ;
        assert!((carried.z - expected).abs() < 1.0 && carried.x.abs() < 0.1, "carried {carried} instead of {expected} along the belt");
    }

    #[test]
    fn asteroid_has_ten_times_dynamite_energy_and_impacts_after_switching_tools() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let (eye, down) = stand(&world);
        let mut tools = Toolbelt::new();
        assert_eq!(Tool::HOTBAR[3], Tool::Asteroid);
        assert_eq!(Tool::HOTBAR[9], Tool::Build(MachineKind::GravityGenerator));
        tools.tool = Tool::Asteroid;
        tools.apply(&mut world, &mut machines, None, eye, down,
            ToolInput { primary: true, primary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
        assert_eq!(tools.asteroids.len(), 1);
        let energy = Impact { mass_kg: ASTEROID_MASS_KG, speed_m_s: tools.asteroids[0].velocity_m_s.length() }.energy_j();
        assert!((energy / blast_energy_j(EXPLOSION_RADIUS_M) - 10.0).abs() < 1e-4);
        tools.tool = Tool::Empty;
        for _ in 0..10 {
            tools.apply(&mut world, &mut machines, None, eye, down, ToolInput::default(), 1.0 / SIM_HZ);
        }
        assert!(tools.asteroids.is_empty(), "the projectile tunnelled through the ground");
        assert!(world.grain_count() > 0);
        let (_, kinetic, _) = world.debris_kinetics();
        assert!((kinetic / (energy as f64 * 0.08) - 1.0).abs() < 1e-4);
        let message = tools.message.as_deref().unwrap_or("");
        assert!(message.starts_with("Астероид: разрушено ") && !message.contains(" 0 "), "{message}");
        assert_eq!(world.debris_stats().lost, 0);
    }

    #[test]
    fn asteroid_sweep_catches_a_single_voxel_at_its_corner() {
        let mut world = vi_world::test_util::small_world(96);
        let origin = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0);
        let cell = origin.floor().as_ivec3() + IVec3::new(15, 3, 3);
        let rock = world.materials().require("anorthosite").unwrap();
        world.set(cell, rock);
        assert_eq!(sweep_asteroid(&world, origin, Vec3::X * 40.0, 5.0), Some(cell));
        assert_eq!(sweep_asteroid(&world, origin, Vec3::X * 40.0, 2.0), None);
    }

    #[test]
    fn wheel_and_keys_stay_on_the_open_bar_and_b_switches_bars() {
        let mut tools = Toolbelt::new();
        tools.tool = Tool::HandDrill;
        tools.cycle(1);
        assert_eq!(tools.tool, Tool::Vacuum);
        tools.cycle(-2);
        assert_eq!(tools.tool, Tool::Asteroid, "the tool bar wraps without reaching buildings");
        tools.toggle_build_menu();
        assert_eq!(tools.tool, Tool::Build(MachineKind::Drill));
        tools.select_slot(2);
        assert_eq!(tools.tool, Tool::Build(MachineKind::Elevator));
        tools.cycle(Tool::BUILDINGS.len() as i32);
        assert_eq!(tools.tool, Tool::Build(MachineKind::Elevator));
        tools.toggle_build_menu();
        assert_eq!(tools.tool, Tool::Asteroid, "each bar keeps its last pick");
        tools.toggle_build_menu();
        assert_eq!(tools.tool, Tool::Build(MachineKind::Elevator));
        tools.select_slot(2);
        assert_eq!(tools.tool, Tool::Empty);
    }
}

#[cfg(test)]
mod bench {
    use vi_world::test_util::moon_world;

    use super::*;

    /// Continuous vacuum stream into one pile, including dynamic gravity and material accounting.
    /// VI_BLOW_TICKS overrides the default 1,800 ticks (60 simulated seconds).
    /// `cargo test --release -p vi_game --bin voxel-industry blow_load -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn blow_load() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let regolith = world.materials().require("anorthosite_sand").unwrap();
        let r = world.generator().surface_radius(Vec3::Y) + 60.0;
        let eye = world.center() + Vec3::Y * r;
        let look = (world.up_at(eye).any_orthonormal_vector() + world.up_at(eye) * 0.3).normalize();
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Vacuum;
        tools.backpack.insert(regolith, tools.backpack_capacity());
        let input = ToolInput { secondary: true, ..Default::default() };
        let mut times = Vec::new();
        let mut peak = 0;
        let start = tools.backpack_total();
        let mut sim = vi_sim::GranularSim::new(&world);
        let mut sim_ms = Vec::new();
        let mut total_ms = Vec::new();
        let mut debris_ms = Vec::new();
        let mut body_ms = Vec::new();
        let mut processed = 0usize;
        let mut deferred = 0usize;
        let mut moves = 0u64;
        let ticks: usize = std::env::var("VI_BLOW_TICKS").map_or(1800, |v| v.parse().unwrap());
        assert!(ticks > 0);
        let started = std::time::Instant::now();
        for tick in 0..ticks {
            let t = std::time::Instant::now();
            world.advance_flights();
            tools.apply(&mut world, &mut machines, None, eye, look, input, 1.0 / SIM_HZ);
            times.push(t.elapsed().as_secs_f32() * 1000.0);
            let phase = std::time::Instant::now();
            sim.step_budgeted_with_obstacles(&mut world, eye, vi_sim::SimBudget::default(), &[]);
            sim_ms.push(phase.elapsed().as_secs_f32() * 1000.0);
            processed += sim.stats.processed_bricks;
            deferred += sim.stats.deferred_bricks;
            moves += sim.stats.moves;
            let phase = std::time::Instant::now();
            world.step_debris(1.0 / SIM_HZ);
            debris_ms.push(phase.elapsed().as_secs_f32() * 1000.0);
            let phase = std::time::Instant::now();
            let mut cargo = world.debris_cargo();
            cargo.push(vi_moon::Cargo { position: eye, mass_kg: tools.backpack_mass_kg(&world) });
            world.body_mut().set_cargo(cargo);
            world.body_mut().tick(1.0 / SIM_HZ);
            body_ms.push(phase.elapsed().as_secs_f32() * 1000.0);
            total_ms.push(t.elapsed().as_secs_f32() * 1000.0);
            peak = peak.max(world.grain_count());
            world.drain_dirty();
            if (tick + 1) % 300 == 0 {
                let s = world.debris_stats();
                eprintln!("blow tick={} last_ms={:.3} active_chunks={} deferred_chunks={} flying={} landed={} lost={} backpack={}", tick + 1, total_ms[tick], sim.stats.active_bricks, sim.stats.deferred_bricks, s.flying, s.landed, s.lost, tools.backpack_total());
            }
        }
        let elapsed = started.elapsed().as_secs_f64();
        times.sort_by(f32::total_cmp);
        sim_ms.sort_by(f32::total_cmp);
        total_ms.sort_by(f32::total_cmp);
        debris_ms.sort_by(f32::total_cmp);
        body_ms.sort_by(f32::total_cmp);
        let p = |values: &[f32], q: f32| values[((values.len() - 1) as f32 * q).round() as usize];
        let s = world.debris_stats();
        let blown = start - tools.backpack_total();
        let cubic_metres = blown as f32 * vi_core::units::WORLD_VOXEL_SIZE_M.powi(3);
        eprintln!("blow ticks={ticks} simulated_s={:.1} voxel_m={} radius_m=60 threads={} warmup=0 budget_chunks=4096 budget_ms=12 machines=0 render=none | total p50 {:.3} p99 {:.3} max {:.3} ms | granular p50 {:.3} p99 {:.3} max {:.3} | debris p50 {:.3} p99 {:.3} max {:.3} | body p50 {:.3} p99 {:.3} | tool p50 {:.3} p99 {:.3} | wall_s={elapsed:.3} throughput_tps={:.2} processed_chunks={processed} deferred_chunk_ticks={deferred} moves={moves} blown={blown} volume_m3={cubic_metres:.3} flow_m3_per_sim_s={:.3} peak_flying={peak} flying={} landed={} lost={} escaped={}",
            ticks as f32 / SIM_HZ, vi_core::units::WORLD_VOXEL_SIZE_M, rayon::current_num_threads(),
            p(&total_ms, 0.5), p(&total_ms, 0.99), p(&total_ms, 1.0),
            p(&sim_ms, 0.5), p(&sim_ms, 0.99), p(&sim_ms, 1.0),
            p(&debris_ms, 0.5), p(&debris_ms, 0.99), p(&debris_ms, 1.0),
            p(&body_ms, 0.5), p(&body_ms, 0.99), p(&times, 0.5), p(&times, 0.99),
            ticks as f64 / elapsed, cubic_metres / (ticks as f32 / SIM_HZ), s.flying, s.landed, s.lost, s.escaped);
        assert_eq!(blown as u64, s.landed + s.flying as u64 + s.escaped + s.lost,
            "every grain leaving the backpack must remain accounted for");
        assert_eq!(s.lost, 0, "congestion must not delete material");
    }
}
