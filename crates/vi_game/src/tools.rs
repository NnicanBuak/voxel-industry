use std::collections::BTreeMap;

use glam::{IVec3, Quat, Vec3};
use vi_core::{MaterialId, AIR};
use vi_machines::{
    explode, gravity_rotation, rotate_local, BeltSpec, MachineKind, MachineSystem, Miner, PlaceError, Placement, RotateAxis,
};
use vi_world::{RayHit, World};

/// Hand drill power: cubic metres of hardness-1 rock per second.
const HAND_DRILL_POWER_M3: f32 = 1.25;
/// Hardest rock the hand drill can break; iron-nickel and cheese need a drill rig.
pub const HAND_DRILL_MAX_HARDNESS: f32 = 7.0;
const HAND_DRILL_RADIUS_M: f32 = 0.5;
/// Vacuum beam: radius at the nozzle, growth per metre of range, and reach.
const VACUUM_NOZZLE_M: f32 = 0.25;
const VACUUM_SPREAD: f32 = 0.1;
const VACUUM_REACH_M: f32 = 3.0;
/// Vacuum intake, m³/s.
const VACUUM_M3: f32 = 0.3;
/// Backpack volume, m³.
const BACKPACK_M3: f32 = 75.0;
/// Debris count scales with the cube of this radius.
const EXPLOSION_RADIUS_M: f32 = 1.0;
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
    /// LMB breaks rock into rubble.
    HandDrill,
    /// Hold LMB: pulls loose matter along the view direction into the backpack.
    Vacuum,
    /// LMB shatters a sphere of rock.
    Explosive,
    /// LMB pours backpack contents, RMB spawns a regolith blob (testing).
    Dump,
    Build(MachineKind),
    /// LMB removes the machine under the crosshair.
    Remove,
}

impl Tool {
    pub const HOTBAR: [Tool; 9] = [
        Tool::HandDrill,
        Tool::Vacuum,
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
            Tool::Vacuum => "Vacuum",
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
    /// Port travel direction, if snapped.
    pub direction: Option<Vec3>,
    pub machine: Option<u32>,
}

/// Tool sizes converted to voxels for the current voxel size.
struct Sizes {
    drill_radius: i32,
    /// Beam radius at the nozzle, voxels.
    vacuum_nozzle: f32,
    vacuum_reach: f32,
    /// Voxels pulled per tick; fractions carry over.
    vacuum_per_tick: f32,
    backpack: u32,
    explosion_radius: f32,
    dump_radius: i32,
    dump_per_tick: usize,
    blob_radius: i32,
}

/// Player inventory, active tool and build settings.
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
    vacuum_carry: f32,
    cooldown: u32,
    /// Latest notable event for the HUD.
    pub message: Option<String>,
}

impl Toolbelt {
    pub fn new(voxel_size_m: f32) -> Self {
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
                vacuum_nozzle: VACUUM_NOZZLE_M / voxel_size_m,
                vacuum_reach: VACUUM_REACH_M / voxel_size_m,
                vacuum_per_tick: per_voxel(VACUUM_M3) / SIM_HZ,
                backpack: per_voxel(BACKPACK_M3) as u32,
                explosion_radius: EXPLOSION_RADIUS_M / voxel_size_m,
                dump_radius: vox(DUMP_RADIUS_M),
                dump_per_tick: (per_voxel(DUMP_M3) / SIM_HZ).max(1.0) as usize,
                blob_radius: vox(BLOB_RADIUS_M),
            },
            vacuum_carry: 0.0,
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
        let aimed = hit.cell.as_vec3() + Vec3::splat(0.5) + hit.normal.as_vec3() * 0.5;
        if let Some(port) = machines.snap_port(aimed, start) {
            return BeltEnd { position: port.position, direction: Some(port.direction), machine: Some(port.machine) };
        }
        let anchor = (hit.cell + hit.normal).as_vec3() + Vec3::splat(0.5);
        BeltEnd { position: anchor + world.up_at(anchor), direction: None, machine: None }
    }

    /// Placement the current build tool would make at a ray hit. Machines anchor to the air
    /// voxel in front of the hit face, up along local gravity, then the player's rotation.
    /// Belts run from the first click to the crosshair.
    pub fn placement(&self, world: &World, machines: &MachineSystem, hit: &RayHit, look: Vec3) -> Option<Placement> {
        let Tool::Build(kind) = self.tool else { return None };
        if kind == MachineKind::Conveyor {
            let start = self.belt_start?;
            let end = self.belt_end(world, machines, hit, false);
            let chord = (end.position - start.position).normalize_or(look);
            return Some(Placement::belt(BeltSpec {
                start: start.position,
                start_dir: start.direction.unwrap_or(chord),
                end: end.position,
                end_dir: end.direction.unwrap_or(chord),
                source: start.machine,
                sink: end.machine,
            }));
        }
        let anchor = hit.cell + hit.normal;
        let up = world.up_at(anchor.as_vec3() + Vec3::splat(0.5));
        let rotation = gravity_rotation(up, look, ROTATE_STEP_DEG.to_radians()) * self.adjust;
        let mut placement = Placement::new(kind, anchor, rotation);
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
        eye: Vec3,
        look: Vec3,
        input: ToolInput,
        dt: f32,
    ) {
        self.cooldown = self.cooldown.saturating_sub(1);
        if self.tool == Tool::Vacuum {
            if input.primary {
                self.vacuum(world, eye, look);
            } else {
                self.vacuum_carry = 0.0;
            }
            return;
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
            Tool::Vacuum => {}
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

    /// Pulls loose matter through a narrow cone along `look`, best-aligned and nearest grains
    /// first, a few per tick so the pile is eaten gradually along the gaze. Rock in the beam's
    /// path blocks it. Each grain streams into the nozzle as a flying cube.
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

        // (score, cell, material): lower scores are taken first.
        let mut candidates: Vec<(f32, IVec3, MaterialId)> = Vec::new();
        let mut contact: Option<f32> = None;
        let mut t = 0.0;
        while t <= self.sizes.vacuum_reach {
            let centre = eye + look * t;
            let rho = self.sizes.vacuum_nozzle + VACUUM_SPREAD * t;
            let r = rho.ceil() as i32;
            let base = centre.floor().as_ivec3();
            for z in -r..=r {
                for y in -r..=r {
                    for x in -r..=r {
                        let cell = base + IVec3::new(x, y, z);
                        let to_cell = cell.as_vec3() + Vec3::splat(0.5) - eye;
                        let along = to_cell.dot(look);
                        let perp = (to_cell - look * along).length();
                        if perp > self.sizes.vacuum_nozzle + VACUUM_SPREAD * along.max(0.0) + 0.5 {
                            continue;
                        }
                        let m = world.get(cell);
                        if world.materials().is_granular(m) {
                            candidates.push((along + 1.5 * perp, cell, m));
                            contact.get_or_insert(t);
                        }
                    }
                }
            }
            let ahead = world.get(base);
            if ahead != AIR && !world.materials().is_granular(ahead) {
                break;
            }
            // Only the first few voxels of a pile: the beam does not reach through it.
            if contact.is_some_and(|c| t > c + 3.0) {
                break;
            }
            t += 1.0;
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| (a.1.x, a.1.y, a.1.z).cmp(&(b.1.x, b.1.y, b.1.z))));
        candidates.dedup_by_key(|c| c.1);

        let nozzle = (eye + look * 1.2).floor().as_ivec3();
        let mut taken = 0;
        for (_, cell, m) in candidates.into_iter().take(budget) {
            if self.backpack_total() >= self.sizes.backpack {
                self.message = Some("Backpack full: sell [V] or dump it".into());
                break;
            }
            world.set(cell, AIR);
            *self.backpack.entry(m).or_insert(0) += 1;
            let ticks = ((cell - nozzle).as_vec3().length() / 1.0).ceil().clamp(2.0, 24.0) as u16;
            world.fly(cell, nozzle, m, ticks);
            taken += 1;
        }
        // Don't bank suction while nothing is in the beam.
        self.vacuum_carry = (self.vacuum_carry - taken as f32).min(1.0);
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
