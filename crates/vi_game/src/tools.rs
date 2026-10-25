use std::collections::BTreeMap;

use glam::{IVec3, Quat, Vec3};
use vi_core::{MaterialId, AIR};
use vi_machines::{
    explode, gravity_rotation, rotate_local, BeltSpec, MachineKind, MachineSystem, Miner, PlaceError, Placement, RotateAxis,
    BELT_FLOOR_HEIGHT_M,
};
use vi_world::{RayHit, World};

/// Hand drill power: cubic metres of hardness-1 rock per second.
const HAND_DRILL_POWER_M3: f32 = 1.25;
/// Hardest rock the hand drill can break; iron-nickel and cheese need a drill rig.
pub const HAND_DRILL_MAX_HARDNESS: f32 = 7.0;
const HAND_DRILL_RADIUS_M: f32 = 0.5;
const VACUUM_RADIUS_M: f32 = 1.0;
/// Vacuum intake, m³/s.
const VACUUM_M3: f32 = 3.0;
/// Backpack volume, m³.
const BACKPACK_M3: f32 = 75.0;
const EXPLOSION_RADIUS_M: f32 = 2.75;
const EXPLOSIVE_MAX_HARDNESS: f32 = 6.0;
const COOLDOWN_TICKS: u32 = 12;
const DUMP_RADIUS_M: f32 = 0.4;
/// Dump outflow, m³/s.
const DUMP_M3: f32 = 1.5;
const BLOB_RADIUS_M: f32 = 1.5;
/// Rotation steps for building, degrees.
pub const ROTATE_STEP_DEG: f32 = 15.0;
pub const ROTATE_FINE_STEP_DEG: f32 = 5.0;
const SIM_HZ: f32 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    /// LMB breaks rock into rubble, RMB vacuums loose matter into the backpack.
    HandDrill,
    /// LMB shatters a sphere of rock.
    Explosive,
    /// LMB pours backpack contents, RMB spawns a regolith blob (testing).
    Dump,
    Build(MachineKind),
    /// LMB removes the machine under the crosshair.
    Remove,
}

impl Tool {
    pub const HOTBAR: [Tool; 8] = [
        Tool::HandDrill,
        Tool::Explosive,
        Tool::Dump,
        Tool::Build(MachineKind::Drill),
        Tool::Build(MachineKind::Conveyor),
        Tool::Build(MachineKind::Elevator),
        Tool::Build(MachineKind::Hopper),
        Tool::Remove,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Tool::HandDrill => "Hand drill",
            Tool::Explosive => "Explosive",
            Tool::Dump => "Dump",
            Tool::Build(kind) => kind.display_name(),
            Tool::Remove => "Remove",
        }
    }
}

/// Mouse state relevant to tools for one simulation tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct ToolInput {
    pub primary: bool,
    pub secondary: bool,
    /// Primary went down since the last tick.
    pub primary_pressed: bool,
    pub secondary_pressed: bool,
}

/// One end of a belt being laid: a free point or a snapped machine port.
#[derive(Clone, Copy, Debug)]
pub struct BeltEnd {
    /// Ride-line point, world voxel coordinates.
    pub position: Vec3,
    pub machine: Option<u32>,
}

/// Tool sizes converted to voxels for the current voxel size.
#[derive(Clone)]
struct Sizes {
    drill_radius: i32,
    vacuum_radius: i32,
    vacuum_per_tick: usize,
    backpack: u32,
    explosion_radius: f32,
    dump_radius: i32,
    dump_per_tick: usize,
    blob_radius: i32,
}

/// Player inventory, active tool and build settings.
#[derive(Clone)]
pub struct Toolbelt {
    pub tool: Tool,
    pub backpack: BTreeMap<MaterialId, u32>,
    /// Player rotation applied on top of the gravity-aligned default, machine-local.
    pub adjust: Quat,
    /// First end of the belt being laid, set by the first click.
    pub belt_start: Option<BeltEnd>,
    pub elevator_height_m: f32,
    hand_drill: Miner,
    sizes: Sizes,
    /// Voxel edge, metres.
    voxel_m: f32,
    cooldown: u32,
    /// Latest notable event for the HUD.
    pub message: Option<String>,
}

impl Toolbelt {
    /// Copy current player choices without overwriting inventory or in-flight tool state.
    pub fn copy_controls_from(&mut self, source: &Self) {
        self.tool = source.tool;
        self.adjust = source.adjust;
        self.elevator_height_m = source.elevator_height_m;
    }

    pub fn new() -> Self {
        let voxel_size_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let vox = |m: f32| (m / voxel_size_m).round().max(1.0) as i32;
        let per_voxel = |m3: f32| m3 / voxel_size_m.powi(3);
        Self {
            tool: Tool::HandDrill,
            backpack: BTreeMap::new(),
            adjust: Quat::IDENTITY,
            belt_start: None,
            elevator_height_m: MachineKind::Elevator.default_length_m(),
            hand_drill: Miner::new(per_voxel(HAND_DRILL_POWER_M3), HAND_DRILL_MAX_HARDNESS),
            sizes: Sizes {
                drill_radius: vox(HAND_DRILL_RADIUS_M),
                vacuum_radius: vox(VACUUM_RADIUS_M),
                vacuum_per_tick: (per_voxel(VACUUM_M3) / SIM_HZ).max(1.0) as usize,
                backpack: per_voxel(BACKPACK_M3) as u32,
                explosion_radius: EXPLOSION_RADIUS_M / voxel_size_m,
                dump_radius: vox(DUMP_RADIUS_M),
                dump_per_tick: (per_voxel(DUMP_M3) / SIM_HZ).max(1.0) as usize,
                blob_radius: vox(BLOB_RADIUS_M),
            },
            voxel_m: voxel_size_m,
            cooldown: 0,
            message: None,
        }
    }

    pub fn backpack_total(&self) -> u32 {
        self.backpack.values().sum()
    }

    pub fn backpack_capacity(&self) -> u32 {
        self.sizes.backpack
    }

    /// Mouse-wheel adjustment of the current build size, in half-metre steps.
    pub fn adjust_length(&mut self, delta: i32) {
        let d = delta as f32 * 0.5;
        if self.tool == Tool::Build(MachineKind::Elevator) {
            self.elevator_height_m = (self.elevator_height_m + d).clamp(1.0, 32.0);
        }
    }

    /// Rotates the build ghost about one of its own axes by one step.
    pub fn rotate(&mut self, axis: RotateAxis, direction: f32, fine: bool) {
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

    /// Belt end under the crosshair: a free machine port within snap range (outputs for the
    /// start, inputs for the end), otherwise the ride point above the aimed ground voxel.
    pub fn belt_end(&self, world: &World, machines: &MachineSystem, hit: &RayHit, start: bool) -> BeltEnd {
        if let Some(port) = machines.snap_port(hit.point, start) {
            return BeltEnd { position: port.position, machine: Some(port.machine) };
        }
        let ride = world.up_at(hit.point) * (BELT_FLOOR_HEIGHT_M / self.voxel_m);
        BeltEnd { position: hit.point + ride, machine: None }
    }

    /// Placement the current build tool would make at a ray hit. Buildings stand at the exact
    /// aimed point, up along local gravity, then the player's rotation; aiming at an existing
    /// building snaps to its block grid and orientation instead. Belts run from the first click
    /// to the crosshair.
    pub fn placement(&self, world: &World, machines: &MachineSystem, hit: &RayHit, look: Vec3) -> Option<Placement> {
        let Tool::Build(kind) = self.tool else { return None };
        if kind == MachineKind::Conveyor {
            let start = self.belt_start?;
            let end = self.belt_end(world, machines, hit, false);
            return Some(Placement::belt(BeltSpec {
                start: start.position,
                end: end.position,
                source: start.machine,
                sink: end.machine,
            }));
        }
        let (origin, base) = match machines.snap_to_building(hit.cell, hit.point) {
            Some(snapped) => snapped,
            None => (hit.point, gravity_rotation(world.up_at(hit.point), look, ROTATE_STEP_DEG.to_radians())),
        };
        let mut placement = Placement::new(kind, origin, base * self.adjust);
        if kind == MachineKind::Elevator {
            placement.length_m = self.elevator_height_m;
        }
        Some(placement)
    }

    /// Applies the active tool for one simulation tick (`dt` seconds).
    pub fn apply(
        &mut self,
        world: &mut World,
        machines: &mut MachineSystem,
        hit: Option<RayHit>,
        look: Vec3,
        input: ToolInput,
        dt: f32,
    ) {
        self.cooldown = self.cooldown.saturating_sub(1);
        let Some(hit) = hit else { return };
        match self.tool {
            Tool::HandDrill => {
                if input.primary {
                    let out = self.hand_drill.mine(world, hit.cell, self.sizes.drill_radius, dt);
                    if out.too_hard && out.broken == 0 {
                        self.message = Some("Too hard for the hand drill: build a Drill rig".into());
                    }
                }
                if input.secondary {
                    self.vacuum(world, hit.cell);
                }
            }
            Tool::Explosive => {
                if input.primary_pressed && self.cooldown == 0 {
                    let n = explode(world, hit.cell, self.sizes.explosion_radius, EXPLOSIVE_MAX_HARDNESS);
                    self.message = Some(format!("Blast shattered {n} voxels"));
                    self.cooldown = COOLDOWN_TICKS;
                }
            }
            Tool::Dump => {
                if input.primary {
                    self.dump(world, hit.cell + hit.normal);
                }
                if input.secondary && self.cooldown == 0 {
                    if let Some(regolith) = world.materials().id("regolith") {
                        let r = self.sizes.blob_radius;
                        spawn_blob(world, hit.cell + hit.normal * (r + 2), r, regolith);
                    }
                    self.cooldown = COOLDOWN_TICKS;
                }
            }
            Tool::Build(kind) => {
                if kind == MachineKind::Conveyor && input.secondary_pressed && self.belt_start.take().is_some() {
                    self.message = Some("Belt cancelled".into());
                }
                if !input.primary_pressed {
                    return;
                }
                if kind == MachineKind::Conveyor && self.belt_start.is_none() {
                    let start = self.belt_end(world, machines, &hit, true);
                    self.message = Some(if start.machine.is_some() { "Belt start snapped to output port" } else { "Belt start set" }.into());
                    self.belt_start = Some(start);
                    return;
                }
                if let Some(placement) = self.placement(world, machines, &hit, look) {
                    let result = machines.place(world, placement);
                    if result.is_ok() && kind == MachineKind::Conveyor {
                        self.belt_start = None;
                    }
                    self.message = Some(match result {
                        Ok(_) if placement.belt.is_some_and(|b| b.sink.is_none()) => {
                            "Belt built; its end is open, items will spill off it".to_string()
                        }
                        Ok(_) => format!("Built {}", placement.kind.display_name()),
                        Err(PlaceError::OutOfWorld) => "Outside the build limit".to_string(),
                        Err(PlaceError::Overlap) => "Overlaps another machine".to_string(),
                        Err(PlaceError::Length) => "Belt must be 0.5-40 m long".to_string(),
                    });
                }
            }
            Tool::Remove => {
                if input.primary_pressed && machines.remove_at(world, hit.cell) {
                    self.message = Some("Machine removed".into());
                }
            }
        }
    }

    fn vacuum(&mut self, world: &mut World, target: IVec3) {
        let mut taken = 0;
        let r = self.sizes.vacuum_radius;
        'scan: for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    if self.backpack_total() >= self.sizes.backpack {
                        self.message = Some("Backpack full: sell [V] or dump it".into());
                        break 'scan;
                    }
                    let o = IVec3::new(x, y, z);
                    if o.length_squared() > r * r {
                        continue;
                    }
                    let m = world.get(target + o);
                    if world.materials().is_granular(m) {
                        world.set(target + o, AIR);
                        *self.backpack.entry(m).or_insert(0) += 1;
                        taken += 1;
                        if taken >= self.sizes.vacuum_per_tick {
                            break 'scan;
                        }
                    }
                }
            }
        }
    }

    /// Pours backpack contents into empty cells around `at`; the automaton spreads them.
    fn dump(&mut self, world: &mut World, at: IVec3) {
        let r = self.sizes.dump_radius;
        let mut poured = 0;
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    let o = IVec3::new(x, y, z);
                    if o.length_squared() > r * r || world.get(at + o) != AIR {
                        continue;
                    }
                    let Some((&m, count)) = self.backpack.iter_mut().next() else { return };
                    *count -= 1;
                    if *count == 0 {
                        self.backpack.remove(&m);
                    }
                    world.set(at + o, m);
                    poured += 1;
                    if poured >= self.sizes.dump_per_tick {
                        return;
                    }
                }
            }
        }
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
