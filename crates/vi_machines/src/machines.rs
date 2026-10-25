use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::{IVec3, Quat, Vec3};
use vi_core::{MaterialId, MaterialRegistry, MaterialState, AIR};
use vi_moon::{Cargo, GravityGenerator, MassProfile};
use vi_world::World;

use crate::mining::fracture;
use crate::placement::basis_rotation;

/// Edge of one building block, metres. Buildings are assembled from these blocks in their own
/// grid, independent of the planet's voxel grid.
pub const BLOCK_M: f32 = vi_core::units::BUILDING_BLOCK_SIZE_M;
/// Default elevator lift height, metres.
pub const ELEVATOR_HEIGHT_M: f32 = 6.0;
/// Deepest a drill rig bores below its base, metres.
pub const DRILL_MAX_DEPTH_M: f32 = 48.0;
/// Rig limit; cheese (14) is reachable but slow.
pub const DRILL_MAX_HARDNESS: f32 = 20.0;
/// Belt length limits, metres.
pub const BELT_MIN_M: f32 = 0.5;
pub const BELT_MAX_M: f32 = 40.0;
/// Distance within which belt ends snap to machine ports, metres.
pub const PORT_SNAP_M: f32 = 1.5;
/// Height of a belt's channel floor above the ground under a free belt end, metres: the belt
/// stands on its base block.
pub const BELT_FLOOR_HEIGHT_M: f32 = BLOCK_M;
/// Drill grinding power: cubic metres of hardness-1 rock per second.
const DRILL_POWER_M3: f32 = 1.2;
const DRILL_BORE_RADIUS_M: f32 = 0.6;
/// Loose matter the drill can suck up and the elevator can take in, m³/s.
const SUCTION_M3: f32 = 1.5;
/// Drill buffer, m³.
const DRILL_BUFFER_M3: f32 = 2.0;
/// Belt cross-section, metres: the channel is one block wide and tall, between half-block
/// walls, on a base block, under a half-block roof.
const BELT_CHANNEL_HALF_M: f32 = BLOCK_M * 0.5;
const BELT_WALL_M: f32 = BLOCK_M * 0.5;
const BELT_ROOF_M: f32 = BLOCK_M * 0.5;
/// Belt surface speed, m/s.
const BELT_SPEED: f32 = 1.5;
/// Elevator bucket speed, m/s.
const ELEVATOR_SPEED: f32 = 3.0;
/// Elevator load per metre of height, m³.
const ELEVATOR_LOAD_M3_PER_M: f32 = 0.05;
/// Hopper capacity, m³.
const HOPPER_CAPACITY_M3: f32 = 500.0;
/// Simulation rate the machines are ticked at, Hz.
const TICK_HZ: f32 = 30.0;
/// Hover drill output relative to a ground rig with full grip. Thrusters hold it against the
/// reaction of the bit, so it does not care about gravity, but it pays for the lift.
pub const HOVER_DRILL_EFFICIENCY: f32 = 0.55;
/// Reach of a gravity generator, metres.
pub const GENERATOR_RADIUS_M: f32 = 24.0;
/// Pull at the heart of a generator's field, m/s²: the moon's original surface gravity.
pub const GENERATOR_STRENGTH: f32 = 1.62;
/// Height of the field centre above the generator's base, metres.
const GENERATOR_FIELD_HEIGHT_M: f32 = 1.9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MachineKind {
    /// Bores a round shaft along its down axis, shattering rock and sucking up the loose matter.
    Drill,
    /// Covered belt of blocks; loose voxels inside its channel are pushed along and fall out
    /// of the far end.
    Conveyor,
    /// Lifts loose matter from its intake skirt to an output port at the top.
    Elevator,
    /// Stores loose matter landing on its pad, for sale.
    Hopper,
    /// Drill rig on thrusters: bores like [`MachineKind::Drill`] but needs no grip on the ground,
    /// so it keeps its pace as the moon's gravity fades.
    FlyingDrill,
    /// Local artificial gravity: pulls loose rock, machines and cargo towards its base inside
    /// its reach, whatever the moon itself does.
    GravityGenerator,
}

impl MachineKind {
    pub const ALL: [MachineKind; 6] = [
        MachineKind::Drill,
        MachineKind::Conveyor,
        MachineKind::Elevator,
        MachineKind::Hopper,
        MachineKind::FlyingDrill,
        MachineKind::GravityGenerator,
    ];

    /// Whether this kind bores down like a drill rig.
    pub fn is_drill(self) -> bool {
        matches!(self, MachineKind::Drill | MachineKind::FlyingDrill)
    }

    pub fn display_name(self) -> &'static str {
        match self {
            MachineKind::Drill => "Drill rig",
            MachineKind::Conveyor => "Conveyor belt",
            MachineKind::Elevator => "Elevator",
            MachineKind::Hopper => "Hopper",
            MachineKind::FlyingDrill => "Hover drill rig",
            MachineKind::GravityGenerator => "Gravity generator",
        }
    }

    /// Default `length_m` for [`Placement`].
    pub fn default_length_m(self) -> f32 {
        match self {
            MachineKind::Elevator => ELEVATOR_HEIGHT_M,
            _ => 0.0,
        }
    }
}

/// A straight belt between two points on its channel floor centre line, world voxel
/// coordinates. `source` and `sink` are the machines whose ports the ends were snapped to; the
/// belt may touch them.
#[derive(Clone, Copy, Debug)]
pub struct BeltSpec {
    pub start: Vec3,
    pub end: Vec3,
    pub source: Option<u32>,
    pub sink: Option<u32>,
}

/// Where and how a machine is built.
///
/// Position and orientation are free: buildings are not aligned to the planet's voxel grid.
/// Shapes are made of [`BLOCK_M`] blocks in machine-local metres (x right, y up, z forward;
/// block centres at multiples of the block size in x and z, y = 0 on the ground at `origin`).
/// The planet only receives an invisible hull of the shape, for physics and shadows.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub kind: MachineKind,
    /// Ground point under the building's central block, world voxel coordinates.
    pub origin: Vec3,
    /// Local-to-world orientation.
    pub rotation: Quat,
    /// Elevator height, metres; ignored by other kinds.
    pub length_m: f32,
    /// Required for conveyors.
    pub belt: Option<BeltSpec>,
}

impl Placement {
    pub fn new(kind: MachineKind, origin: Vec3, rotation: Quat) -> Self {
        Self { kind, origin, rotation, length_m: kind.default_length_m(), belt: None }
    }

    pub fn belt(spec: BeltSpec) -> Self {
        Self { kind: MachineKind::Conveyor, origin: spec.start, rotation: Quat::IDENTITY, length_m: 0.0, belt: Some(spec) }
    }
}

/// Where a belt end should go to take matter from or deliver it to a machine, world voxel
/// coordinates: a point on the belt channel floor centre line.
#[derive(Clone, Copy, Debug)]
pub struct Port {
    pub machine: u32,
    pub position: Vec3,
    /// Unit direction matter flows through the port.
    pub direction: Vec3,
}

/// Oriented box in world voxel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Obb {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
}

/// A box to draw: building blocks and belt structure.
#[derive(Clone, Copy, Debug)]
pub struct Visual {
    pub obb: Obb,
    pub material: MaterialId,
    /// Edge of the block grid drawn on its faces, voxels; 0 for plain boxes.
    pub block: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paint {
    Frame,
    Dark,
    Light,
    Rail,
    Glow,
    /// Kept empty but not owned.
    Clear,
}

/// Box in machine-local metres. Later parts override earlier ones.
#[derive(Clone, Copy, Debug)]
struct Part {
    min: Vec3,
    max: Vec3,
    paint: Paint,
}

/// Blocks `lo..=hi` (block indices) as one part.
fn blocks(lo: [i32; 3], hi: [i32; 3], paint: Paint) -> Part {
    let h = BLOCK_M * 0.5;
    let lo = IVec3::from_array(lo).as_vec3() * BLOCK_M;
    let hi = IVec3::from_array(hi).as_vec3() * BLOCK_M;
    Part { min: Vec3::new(lo.x - h, lo.y, lo.z - h), max: Vec3::new(hi.x + h, hi.y + BLOCK_M, hi.z + h), paint }
}

/// Free-form box in metres.
fn boxed(min: [f32; 3], max: [f32; 3], paint: Paint) -> Part {
    Part { min: Vec3::from_array(min), max: Vec3::from_array(max), paint }
}

/// Port as (position, flow direction) in machine-local metres.
type LocalPort = (Vec3, Vec3);

/// Machine-local metres to world voxel coordinates.
#[derive(Clone, Copy, Debug)]
struct Xform {
    origin: Vec3,
    rotation: Quat,
    /// Voxels per metre.
    scale: f32,
}

impl Xform {
    fn new(p: &Placement, voxel_size_m: f32) -> Self {
        Self { origin: p.origin, rotation: p.rotation, scale: 1.0 / voxel_size_m }
    }

    fn to_world(self, local_m: Vec3) -> Vec3 {
        self.origin + self.rotation * (local_m * self.scale)
    }

    fn to_local(self, world: Vec3) -> Vec3 {
        self.rotation.inverse() * (world - self.origin) / self.scale
    }

    fn cell(self, local_m: Vec3) -> IVec3 {
        self.to_world(local_m).floor().as_ivec3()
    }

    /// Voxels whose centres lie inside a local box.
    fn region(self, min: Vec3, max: Vec3) -> Vec<IVec3> {
        obb_cells(&self.obb(min, max), 0.0)
    }

    fn obb(self, min: Vec3, max: Vec3) -> Obb {
        Obb { center: self.to_world((min + max) * 0.5), half_extents: (max - min) * 0.5 * self.scale, rotation: self.rotation }
    }
}

/// Voxels whose centres lie inside an oriented box shrunk by `inset` voxels on every side.
fn obb_cells(obb: &Obb, inset: f32) -> Vec<IVec3> {
    let half = (obb.half_extents - Vec3::splat(inset)).max(Vec3::ZERO);
    let reach = (obb.rotation * Vec3::new(half.x, 0.0, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, half.y, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, 0.0, half.z)).abs();
    let lo = (obb.center - reach).floor().as_ivec3();
    let hi = (obb.center + reach).floor().as_ivec3();
    let inv = obb.rotation.inverse();
    let mut out = Vec::new();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let c = IVec3::new(x, y, z);
                let l = inv * (c.as_vec3() + Vec3::splat(0.5) - obb.center);
                if l.abs().cmple(half).all() {
                    out.push(c);
                }
            }
        }
    }
    out
}

#[derive(Clone)]
struct Palette {
    frame: MaterialId,
    dark: MaterialId,
    light: MaterialId,
    belt: MaterialId,
    rail: MaterialId,
    glow: MaterialId,
    hull: MaterialId,
}

impl Palette {
    fn material(&self, paint: Paint) -> MaterialId {
        match paint {
            Paint::Frame => self.frame,
            Paint::Dark => self.dark,
            Paint::Light => self.light,
            Paint::Rail => self.rail,
            Paint::Glow => self.glow,
            Paint::Clear => AIR,
        }
    }
}

/// Geometry and functional cells of a placement.
struct Layout {
    /// Invisible hull cells written into the planet.
    hull: Vec<IVec3>,
    /// Visible machine voxels written into the planet (the belt surface).
    surface: Vec<(IVec3, MaterialId)>,
    /// Cells excavated at construction.
    clear: Vec<IVec3>,
    visuals: Vec<Visual>,
    function: Function,
}

enum Function {
    Drill {
        bore: DrillBore,
        port: Vec<IVec3>,
    },
    /// Channel cells with the cell each one pushes into, ordered from the far end back, so one
    /// pass moves a whole column of sand forward together.
    Conveyor {
        moves: Vec<(IVec3, IVec3)>,
    },
    Elevator {
        intake: Vec<IVec3>,
        port: Vec<IVec3>,
        travel_ticks: u64,
        capacity: usize,
    },
    Hopper {
        intake: Vec<IVec3>,
    },
    Generator,
}

#[derive(Clone)]
enum State {
    Drill { work: f32, buffer: VecDeque<MaterialId>, depth: usize, front: usize, layer: Vec<IVec3>, status: DrillStatus },
    /// Fractional belt steps carried over between ticks.
    Conveyor { progress: f32 },
    /// Voxels in transit with the tick they reach the top.
    Elevator { queue: VecDeque<(MaterialId, u64)> },
    Hopper { contents: BTreeMap<MaterialId, u32>, total: u32 },
    Generator,
}

/// What a drill rig is doing, for the HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrillStatus {
    Drilling,
    /// Output port blocked and buffer full.
    Backed,
    TooHard,
    Bottom,
    /// Not enough gravity for a ground rig to push against the rock.
    NoGrip,
}

#[derive(Clone)]
struct Machine {
    id: u32,
    placement: Placement,
    bricks: Arc<[IVec3]>,
    visuals: Arc<[Visual]>,
    function: Arc<Function>,
    state: State,
    last_served: u64,
}

/// Ownership follows the world's 8³ bricks. Solid interiors use one owner id per brick;
/// only boundary bricks need per-voxel ids. Snapshots share those boundary arrays.
#[derive(Clone, Default)]
struct Occupancy {
    bricks: HashMap<IVec3, Owners>,
}

#[derive(Clone)]
enum Owners {
    Uniform(u32),
    Dense(Arc<[u32; 512]>),
}

impl Occupancy {
    fn address(cell: IVec3) -> (IVec3, usize) {
        let local = cell & IVec3::splat(7);
        (cell.div_euclid(IVec3::splat(8)), (local.x + 8 * local.y + 64 * local.z) as usize)
    }

    fn get(&self, cell: &IVec3) -> Option<&u32> {
        let (brick, voxel) = Self::address(*cell);
        let owner = match self.bricks.get(&brick)? {
            Owners::Uniform(owner) => owner,
            Owners::Dense(owners) => &owners[voxel],
        };
        (*owner != 0).then_some(owner)
    }

    fn contains_key(&self, cell: &IVec3) -> bool {
        self.get(cell).is_some()
    }

    fn insert(&mut self, cell: IVec3, value: u32) {
        let (brick, voxel) = Self::address(cell);
        let owners = self.bricks.entry(brick).or_insert(Owners::Uniform(0));
        if let Owners::Uniform(owner) = owners {
            if *owner == value { return; }
            *owners = Owners::Dense(Arc::new([*owner; 512]));
        }
        if let Owners::Dense(owners) = owners {
            Arc::make_mut(owners)[voxel] = value;
        }
    }

    fn remove(&mut self, cell: &IVec3) {
        if self.contains_key(cell) {
            self.insert(*cell, 0);
        }
    }

    fn compact(&mut self, brick: IVec3) {
        if let Some(Owners::Dense(owners)) = self.bricks.get(&brick) {
            let first = owners[0];
            if owners.iter().all(|&owner| owner == first) {
                if first == 0 {
                    self.bricks.remove(&brick);
                } else {
                    self.bricks.insert(brick, Owners::Uniform(first));
                }
            }
        }
    }
}

/// The bore is implicit: retain only its cross-section and generate the current digging
/// layer. Precomputing every voxel down to 48 m scales cubically with voxel resolution.
struct DrillBore {
    transform: Xform,
    samples: Vec<Vec3>,
    layers: usize,
}

impl DrillBore {
    fn layer(&self, depth: usize, voxel_m: f32) -> Vec<IVec3> {
        let mut seen = HashSet::new();
        let y = -(depth as f32 + 0.5) * voxel_m;
        self.samples.iter().filter_map(|sample| {
            let cell = self.transform.cell(*sample + Vec3::Y * y);
            seen.insert(cell).then_some(cell)
        }).collect()
    }
}

/// Why a placement was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceError {
    OutOfWorld,
    Overlap,
    /// Belt shorter or longer than allowed.
    Length,
}

/// Per-voxel rates derived from the metric constants and the voxel size.
#[derive(Clone)]
struct Rates {
    voxel_m: f32,
    drill_work_per_tick: f32,
    suction_per_tick: usize,
    drill_buffer: usize,
    hopper_capacity: u32,
    /// Voxel steps a belt makes per tick.
    belt_steps: f32,
}

/// All player-built machines and the money they earned.
#[derive(Clone)]
pub struct MachineSystem {
    palette: Palette,
    rates: Rates,
    machines: Vec<Machine>,
    occupied: Arc<Occupancy>,
    next_id: u32,
    tick: u64,
    /// Bumped whenever a gravity generator is built or removed.
    generator_revision: u64,
    /// Credits from sold material.
    pub credits: f64,
    pub stats: MachineStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MachineStats {
    pub processed: usize,
    pub deferred: usize,
    pub tick_ms: f32,
}

/// A running machine update completes before the deadline is checked again.
#[derive(Clone, Copy, Debug)]
pub struct MachineBudget {
    pub max_machines: usize,
    pub max_ms: f32,
}

impl MachineSystem {
    pub fn new(materials: &MaterialRegistry) -> Result<Self> {
        let voxel_size_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let voxel_volume = voxel_size_m.powi(3);
        Ok(Self {
            palette: Palette {
                frame: materials.require("machine_frame")?,
                dark: materials.require("machine_dark")?,
                light: materials.require("machine_light")?,
                belt: materials.require("belt")?,
                rail: materials.require("rail")?,
                glow: materials.require("glow")?,
                hull: materials.require("machine_hull")?,
            },
            rates: Rates {
                voxel_m: voxel_size_m,
                drill_work_per_tick: DRILL_POWER_M3 / TICK_HZ / voxel_volume,
                suction_per_tick: ((SUCTION_M3 / TICK_HZ / voxel_volume) as usize).max(1),
                drill_buffer: ((DRILL_BUFFER_M3 / voxel_volume) as usize).max(8),
                hopper_capacity: (HOPPER_CAPACITY_M3 / voxel_volume) as u32,
                belt_steps: BELT_SPEED / TICK_HZ / voxel_size_m,
            },
            machines: Vec::new(),
            occupied: Arc::new(Occupancy::default()),
            next_id: 1,
            tick: 0,
            generator_revision: 0,
            credits: 0.0,
            stats: MachineStats::default(),
        })
    }

    pub fn count(&self) -> usize {
        self.machines.len()
    }

    /// Shape of a block machine in local metres.
    fn parts(kind: MachineKind, length_m: f32) -> Vec<Part> {
        use Paint::*;
        match kind {
            MachineKind::Drill => vec![
                blocks([-1, 0, -1], [1, 0, 1], Frame),
                blocks([-1, 1, -1], [1, 1, 1], Dark),
                blocks([-1, 2, -1], [1, 2, 1], Frame),
                blocks([0, 3, 0], [0, 4, 0], Light),
                blocks([0, 5, 0], [0, 5, 0], Glow),
                // Output port in front of the body; a belt starts here.
                boxed([-0.25, 0.5, 0.75], [0.25, 1.0, 1.25], Clear),
            ],
            MachineKind::Conveyor => Vec::new(),
            MachineKind::FlyingDrill => {
                let mut parts = vec![
                    // Drill head under the fuselage, the fuselage, a mast and rotor arms with a
                    // disc at each end.
                    blocks([0, 0, 0], [0, 0, 0], Frame),
                    blocks([-1, 1, -1], [1, 1, 1], Dark),
                    blocks([0, 2, 0], [0, 3, 0], Light),
                    blocks([-2, 4, 0], [2, 4, 0], Frame),
                    blocks([0, 4, -2], [0, 4, 2], Frame),
                    blocks([0, 5, 0], [0, 5, 0], Glow),
                    // Output port in front of the body; a belt starts here.
                    boxed([-0.25, 0.5, 0.75], [0.25, 1.0, 1.25], Clear),
                ];
                for (x, z) in [(-2, 0), (2, 0), (0, -2), (0, 2)] {
                    parts.push(blocks([x, 5, z], [x, 5, z], Light));
                }
                parts
            }
            MachineKind::GravityGenerator => vec![
                blocks([-1, 0, -1], [1, 0, 1], Frame),
                blocks([0, 1, 0], [0, 1, 0], Dark),
                blocks([0, 2, 0], [0, 5, 0], Light),
                blocks([0, 3, 0], [0, 3, 0], Glow),
                blocks([0, 6, 0], [0, 6, 0], Frame),
                blocks([0, 7, 0], [0, 7, 0], Glow),
            ],
            MachineKind::Elevator => {
                let n = elevator_blocks(length_m);
                let h = n as f32 * BLOCK_M;
                let mut parts = vec![
                    // Intake skirt kept clear; the shaft overrides its centre.
                    boxed([-0.75, 0.0, -0.75], [0.75, 0.5, 0.75], Clear),
                    blocks([0, 0, 0], [0, n - 1, 0], Frame),
                ];
                for j in (2..n).step_by(3) {
                    parts.push(blocks([0, j, 0], [0, j, 0], Dark));
                }
                parts.push(blocks([0, n, 0], [0, n, 0], Dark));
                parts.push(blocks([0, n + 1, 0], [0, n + 1, 0], Glow));
                parts.push(boxed([-0.25, h, 0.25], [0.25, h + 0.5, 0.75], Clear));
                parts
            }
            MachineKind::Hopper => {
                let mut parts = vec![
                    boxed([-1.25, 0.5, -1.25], [1.25, 1.75, 1.25], Clear),
                    blocks([-2, 0, -2], [2, 0, 2], Light),
                    blocks([0, 0, 0], [0, 0, 0], Glow),
                ];
                for (x, z) in [(-2, -2), (-2, 2), (2, -2), (2, 2)] {
                    parts.push(blocks([x, 1, z], [x, 1, z], Frame));
                }
                parts
            }
        }
    }

    /// Belt connection points of a block machine in local metres: (outputs, inputs). A belt
    /// starts or ends with its channel floor centre on the point.
    fn local_ports(kind: MachineKind, length_m: f32) -> (Vec<LocalPort>, Vec<LocalPort>) {
        match kind {
            MachineKind::Drill | MachineKind::FlyingDrill => (vec![(Vec3::new(0.0, 0.5, 0.75), Vec3::Z)], vec![]),
            MachineKind::GravityGenerator => (vec![], vec![]),
            MachineKind::Elevator => {
                let h = elevator_blocks(length_m) as f32 * BLOCK_M;
                (vec![(Vec3::new(0.0, h, 0.25), Vec3::Z)], vec![(Vec3::new(0.0, 0.5, -0.75), Vec3::Z)])
            }
            MachineKind::Hopper => (
                vec![],
                vec![
                    (Vec3::new(0.0, 0.5, -1.25), Vec3::Z),
                    (Vec3::new(0.0, 0.5, 1.25), Vec3::NEG_Z),
                    (Vec3::new(-1.25, 0.5, 0.0), Vec3::X),
                    (Vec3::new(1.25, 0.5, 0.0), Vec3::NEG_X),
                ],
            ),
            MachineKind::Conveyor => (vec![], vec![]),
        }
    }

    /// Free ports: outputs (`outputs = true`) not yet feeding a belt, or inputs. Belt ends count
    /// as ports too, so belts can be chained.
    pub fn ports(&self, outputs: bool) -> Vec<Port> {
        let mut used_outputs = HashSet::new();
        let mut fed_belts = HashSet::new();
        for m in &self.machines {
            if let Some(spec) = m.placement.belt {
                used_outputs.extend(spec.source);
                fed_belts.extend(spec.sink);
            }
        }
        let mut out = Vec::new();
        for m in &self.machines {
            if let Some(spec) = m.placement.belt {
                let dir = (spec.end - spec.start).normalize_or(Vec3::Z);
                if outputs && !used_outputs.contains(&m.id) {
                    out.push(Port { machine: m.id, position: spec.end, direction: dir });
                }
                if !outputs && !fed_belts.contains(&m.id) {
                    out.push(Port { machine: m.id, position: spec.start, direction: dir });
                }
                continue;
            }
            if outputs && used_outputs.contains(&m.id) {
                continue;
            }
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            let (o, i) = Self::local_ports(m.placement.kind, m.placement.length_m);
            for (p, d) in if outputs { o } else { i } {
                out.push(Port { machine: m.id, position: x.to_world(p), direction: (m.placement.rotation * d).normalize() });
            }
        }
        out
    }

    /// Nearest free port within [`PORT_SNAP_M`] of `near`.
    pub fn snap_port(&self, near: Vec3, outputs: bool) -> Option<Port> {
        let radius = PORT_SNAP_M / self.rates.voxel_m;
        self.ports(outputs)
            .into_iter()
            .filter(|p| p.position.distance(near) <= radius)
            .min_by(|a, b| a.position.distance(near).total_cmp(&b.position.distance(near)))
    }

    /// If `cell` belongs to a block building, the origin on that building's block grid nearest
    /// to `point` (world voxels) together with its rotation, so a new building lines up with it.
    pub fn snap_to_building(&self, cell: IVec3, point: Vec3) -> Option<(Vec3, Quat)> {
        let id = *self.occupied.get(&cell)?;
        let m = self.machines.iter().find(|m| m.id == id)?;
        if m.placement.belt.is_some() {
            return None;
        }
        let x = Xform::new(&m.placement, self.rates.voxel_m);
        let local = x.to_local(point);
        let snapped = Vec3::new(
            (local.x / BLOCK_M).round() * BLOCK_M,
            (local.y / BLOCK_M).round() * BLOCK_M,
            (local.z / BLOCK_M).round() * BLOCK_M,
        );
        Some((x.to_world(snapped), m.placement.rotation))
    }

    fn layout(&self, world: &World, p: &Placement) -> Layout {
        if let Some(spec) = &p.belt {
            return self.belt_layout(world, spec);
        }
        let x = Xform::new(p, self.rates.voxel_m);
        let parts = Self::parts(p.kind, p.length_m);
        let mut hull: HashSet<IVec3> = HashSet::new();
        let mut clear = Vec::new();
        let mut visuals = Vec::new();
        for part in &parts {
            let obb = x.obb(part.min, part.max);
            if part.paint == Paint::Clear {
                clear.extend(obb_cells(&obb, 0.0));
            } else {
                // Inset so buildings placed flush against each other don't claim the same voxels.
                hull.extend(obb_cells(&obb, 0.3));
                visuals.push(Visual { obb, material: self.palette.material(part.paint), block: BLOCK_M * x.scale });
            }
        }
        clear.retain(|c| !hull.contains(c));

        let free = |cells: Vec<IVec3>| -> Vec<IVec3> { cells.into_iter().filter(|c| !hull.contains(c)).collect() };
        let v = self.rates.voxel_m;
        let function = match p.kind {
            MachineKind::Drill | MachineKind::FlyingDrill => {
                let mut samples = Vec::new();
                let layers = (DRILL_MAX_DEPTH_M / v) as usize;
                let r = DRILL_BORE_RADIUS_M;
                let step = v * 0.5;
                let n = (r / step).ceil() as i32;
                for iz in -n..=n {
                    for ix in -n..=n {
                        let (lx, lz) = (ix as f32 * step, iz as f32 * step);
                        if lx * lx + lz * lz <= r * r {
                            samples.push(Vec3::new(lx, 0.0, lz));
                        }
                    }
                }
                let bore = DrillBore { transform: x, samples, layers };
                Function::Drill { bore, port: free(x.region(Vec3::new(-0.25, 0.5, 0.75), Vec3::new(0.25, 1.0, 1.25))) }
            }
            MachineKind::Elevator => {
                let h = elevator_blocks(p.length_m) as f32 * BLOCK_M;
                let intake = free(x.region(Vec3::new(-0.75, 0.0, -0.75), Vec3::new(0.75, 0.5, 0.75)));
                let port = free(x.region(Vec3::new(-0.25, h, 0.25), Vec3::new(0.25, h + 0.5, 0.75)));
                let travel_ticks = ((h / ELEVATOR_SPEED) * TICK_HZ).ceil().max(1.0) as u64;
                let capacity = ((ELEVATOR_LOAD_M3_PER_M * h) / v.powi(3)) as usize;
                Function::Elevator { intake, port, travel_ticks, capacity: capacity.max(16) }
            }
            MachineKind::Hopper => {
                Function::Hopper { intake: free(x.region(Vec3::new(-1.25, 0.5, -1.25), Vec3::new(1.25, 1.75, 1.25))) }
            }
            MachineKind::GravityGenerator => Function::Generator,
            MachineKind::Conveyor => unreachable!("belts use belt_layout"),
        };
        Layout { hull: hull.into_iter().collect(), surface: Vec::new(), clear, visuals, function }
    }

    /// Straight covered belt built of blocks: a base block under a one-block channel, half-block
    /// walls on both sides and a half-block roof (the first block is left open for loading).
    /// The top voxel layer of the base is real belt voxels in the planet grid, so loose matter
    /// rests on it exactly; the channel contents move as ordinary voxels.
    fn belt_layout(&self, world: &World, spec: &BeltSpec) -> Layout {
        let v = self.rates.voxel_m;
        let chord = spec.end - spec.start;
        let forward = chord.normalize_or(Vec3::Z);
        let up_g = world.up_at((spec.start + spec.end) * 0.5);
        let mut up = up_g - forward * up_g.dot(forward);
        if up.length_squared() < 1e-6 {
            up = forward.any_orthonormal_vector();
        }
        let rotation = basis_rotation(up.normalize(), forward);
        let x = Xform { origin: spec.start, rotation, scale: 1.0 / v };
        let len = chord.length() * v;
        let block_len = len / (len / BLOCK_M).round().max(1.0);
        let (c, w, r) = (BELT_CHANNEL_HALF_M, BELT_WALL_M, BELT_ROOF_M);
        let surface_t = (v * 1.2).min(BLOCK_M * 0.5);
        let roof_start = block_len.min(len);

        let structure = [
            (boxed([-c, -BLOCK_M, 0.0], [c, -surface_t, len], Paint::Dark), true),
            (boxed([-c - w, -BLOCK_M, 0.0], [-c, BLOCK_M, len], Paint::Rail), true),
            (boxed([c, -BLOCK_M, 0.0], [c + w, BLOCK_M, len], Paint::Rail), true),
            (boxed([-c - w, BLOCK_M, roof_start], [c + w, BLOCK_M + r, len], Paint::Rail), roof_start < len),
        ];
        let mut hull: HashSet<IVec3> = HashSet::new();
        let mut visuals = Vec::new();
        for (part, present) in structure {
            if !present {
                continue;
            }
            let obb = x.obb(part.min, part.max);
            hull.extend(obb_cells(&obb, 0.0));
            visuals.push(Visual { obb, material: self.palette.material(part.paint), block: block_len / v });
        }
        let surface_cells = x.region(Vec3::new(-c, -surface_t, 0.0), Vec3::new(c, 0.0, len));
        for cell in &surface_cells {
            hull.remove(cell);
        }
        let surface: Vec<(IVec3, MaterialId)> = surface_cells.iter().map(|&cell| (cell, self.palette.belt)).collect();
        let surface_set: HashSet<IVec3> = surface_cells.into_iter().collect();

        let channel: Vec<IVec3> = x
            .region(Vec3::new(-c, 0.0, 0.0), Vec3::new(c, BLOCK_M, len))
            .into_iter()
            .filter(|cell| !hull.contains(cell) && !surface_set.contains(cell))
            .collect();
        let step = forward;
        let mut moves: Vec<(f32, IVec3, IVec3)> = channel
            .iter()
            .map(|&cell| {
                let centre = cell.as_vec3() + Vec3::splat(0.5);
                let along = (centre - spec.start).dot(forward);
                (along, cell, (centre + step).floor().as_ivec3())
            })
            .collect();
        moves.sort_by(|a, b| b.0.total_cmp(&a.0));
        let clear = channel;
        Layout {
            hull: hull.into_iter().collect(),
            surface,
            clear,
            visuals,
            function: Function::Conveyor { moves: moves.into_iter().map(|(_, a, b)| (a, b)).collect() },
        }
    }

    /// Oriented bounds of a placement, for the preview ghost.
    pub fn bounds(&self, p: &Placement) -> Obb {
        if let Some(spec) = &p.belt {
            let chord = spec.end - spec.start;
            let forward = chord.normalize_or(Vec3::Z);
            let up = forward.any_orthonormal_vector();
            let s = 1.0 / self.rates.voxel_m;
            let half = (BELT_CHANNEL_HALF_M + BELT_WALL_M) * s;
            return Obb {
                center: (spec.start + spec.end) * 0.5,
                half_extents: Vec3::new(half, half, chord.length() * 0.5),
                rotation: basis_rotation(up, forward),
            };
        }
        let parts = Self::parts(p.kind, p.length_m);
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for part in parts.iter().filter(|part| part.paint != Paint::Clear) {
            lo = lo.min(part.min);
            hi = hi.max(part.max);
        }
        Xform::new(p, self.rates.voxel_m).obb(lo, hi)
    }

    /// Machines a placement may overlap: a belt may touch the machines it connects.
    fn allowed_overlap(p: &Placement) -> [Option<u32>; 2] {
        p.belt.map(|b| [b.source, b.sink]).unwrap_or([None, None])
    }

    pub fn check(&self, world: &World, p: &Placement) -> Result<(), PlaceError> {
        self.check_belt_length(p)?;
        self.check_layout(world, p, &self.layout(world, p))
    }

    fn check_belt_length(&self, p: &Placement) -> Result<(), PlaceError> {
        if let Some(spec) = &p.belt {
            let len_m = spec.start.distance(spec.end) * self.rates.voxel_m;
            if !(BELT_MIN_M..=BELT_MAX_M).contains(&len_m) {
                return Err(PlaceError::Length);
            }
        }
        Ok(())
    }

    fn check_layout(&self, world: &World, p: &Placement, layout: &Layout) -> Result<(), PlaceError> {
        let allowed = Self::allowed_overlap(p);
        for c in layout.hull.iter().copied().chain(layout.surface.iter().map(|(c, _)| *c)) {
            if !world.in_bounds(c) {
                return Err(PlaceError::OutOfWorld);
            }
            if let Some(owner) = self.occupied.get(&c) {
                if !allowed.contains(&Some(*owner)) {
                    return Err(PlaceError::Overlap);
                }
            }
        }
        Ok(())
    }

    /// Builds a machine. Terrain inside its clearance is excavated; its hull and visible
    /// surface replace whatever voxels they cover. Cells already owned by other machines are
    /// left alone.
    pub fn place(&mut self, world: &mut World, placement: Placement) -> Result<u32, PlaceError> {
        self.check_belt_length(&placement)?;
        let layout = self.layout(world, &placement);
        self.check_layout(world, &placement, &layout)?;
        let id = self.next_id;
        self.next_id += 1;
        for &c in &layout.clear {
            if !self.occupied.contains_key(&c) && !world.materials().is_granular(world.get(c)) {
                world.set(c, AIR);
            }
        }
        let mut bricks = HashSet::new();
        let hull = layout.hull.iter().map(|&c| (c, self.palette.hull));
        for (c, m) in hull.chain(layout.surface.iter().copied()) {
            if self.occupied.contains_key(&c) {
                continue;
            }
            world.set(c, m);
            Arc::make_mut(&mut self.occupied).insert(c, id);
            bricks.insert(Occupancy::address(c).0);
        }
        for &brick in &bricks { Arc::make_mut(&mut self.occupied).compact(brick); }
        let state = match &layout.function {
            Function::Drill { .. } => {
                State::Drill { work: 0.0, buffer: VecDeque::new(), depth: 0, front: 0, layer: Vec::new(), status: DrillStatus::Drilling }
            }
            Function::Conveyor { .. } => State::Conveyor { progress: 0.0 },
            Function::Elevator { .. } => State::Elevator { queue: VecDeque::new() },
            Function::Hopper { .. } => State::Hopper { contents: BTreeMap::new(), total: 0 },
            Function::Generator => State::Generator,
        };
        if placement.kind == MachineKind::GravityGenerator {
            self.generator_revision += 1;
        }
        self.machines.push(Machine {
            id, placement, bricks: Arc::from(bricks.into_iter().collect::<Vec<_>>()), visuals: Arc::from(layout.visuals), function: Arc::new(layout.function), state,
            last_served: self.tick,
        });
        Ok(id)
    }

    /// Removes the machine owning `cell`. Buffered material is lost; sand inside a belt
    /// channel stays and falls.
    pub fn remove_at(&mut self, world: &mut World, cell: IVec3) -> bool {
        let Some(&id) = self.occupied.get(&cell) else { return false };
        let Some(index) = self.machines.iter().position(|m| m.id == id) else { return false };
        let machine = self.machines.remove(index);
        if machine.placement.kind == MachineKind::GravityGenerator {
            self.generator_revision += 1;
        }
        for &brick in machine.bricks.iter() {
            let origin = brick * 8;
            for z in 0..8 { for y in 0..8 { for x in 0..8 {
                let p = origin + IVec3::new(x, y, z);
                if self.occupied.get(&p) == Some(&id) {
                    Arc::make_mut(&mut self.occupied).remove(&p);
                    world.set(p, AIR);
                }
            }}}
            Arc::make_mut(&mut self.occupied).compact(brick);
        }
        true
    }

    /// Everything to draw: building blocks and belt structures.
    pub fn visuals(&self) -> Vec<Visual> {
        self.machines.iter().flat_map(|m| m.visuals.iter().copied()).collect()
    }

    /// One-line status of the machine owning `cell`.
    pub fn describe(&self, world: &World, cell: IVec3) -> Option<String> {
        let id = *self.occupied.get(&cell)?;
        let m = self.machines.iter().find(|m| m.id == id)?;
        let name = m.placement.kind.display_name();
        let v = self.rates.voxel_m;
        Some(match (&m.state, m.function.as_ref()) {
            (State::Drill { buffer, depth, status, .. }, _) => format!(
                "{name}: depth {:.1} m, buffer {}/{}, {status:?}, power {:.0}%",
                *depth as f32 * v,
                buffer.len(),
                self.rates.drill_buffer,
                drill_efficiency(world, m.placement.kind, m.placement.origin) * 100.0
            ),
            (State::Generator, _) => format!("{name}: {GENERATOR_STRENGTH:.2} m/s² within {GENERATOR_RADIUS_M:.0} m"),
            (State::Conveyor { .. }, Function::Conveyor { moves }) => {
                let loaded = moves.iter().filter(|(c, _)| world.materials().is_granular(world.get(*c))).count();
                let len = m.placement.belt.map(|b| b.start.distance(b.end) * v).unwrap_or(0.0);
                format!("{name}: {len:.1} m, {:.0}% loaded", loaded as f32 * 100.0 / moves.len().max(1) as f32)
            }
            (State::Elevator { queue }, Function::Elevator { capacity, .. }) => {
                format!("{name}: {:.1} m, carrying {}/{capacity}", m.placement.length_m, queue.len())
            }
            (State::Hopper { contents, total }, _) => {
                let value: f32 = contents.iter().map(|(&mat, &n)| world.materials().get(mat).price * n as f32).sum();
                format!("{name}: {total} voxels, worth {value:.0}")
            }
            _ => name.to_string(),
        })
    }

    /// Combined hopper contents.
    pub fn hopper_contents(&self) -> BTreeMap<MaterialId, u32> {
        let mut out = BTreeMap::new();
        for m in &self.machines {
            if let State::Hopper { contents, .. } = &m.state {
                for (&mat, &n) in contents {
                    *out.entry(mat).or_insert(0) += n;
                }
            }
        }
        out
    }

    /// Sells everything stored in hoppers; returns the credits earned.
    pub fn sell_hoppers(&mut self, materials: &MaterialRegistry) -> f64 {
        self.take_hopper_cargo(materials).0
    }

    /// Like [`Self::sell_hoppers`], but also reports the mass that leaves the moon and where
    /// from, so the caller can book the angular momentum it takes along.
    pub fn take_hopper_cargo(&mut self, materials: &MaterialRegistry) -> (f64, Vec<Cargo>) {
        let voxel = (self.rates.voxel_m as f64).powi(3);
        let mut earned = 0.0;
        let mut shipped = Vec::new();
        for m in &mut self.machines {
            if let State::Hopper { contents, total } = &mut m.state {
                let mut kg = 0.0;
                for (&mat, &n) in contents.iter() {
                    earned += materials.get(mat).price as f64 * n as f64;
                    kg += MassProfile::kg(voxel * n as f64, materials.get(mat).density);
                }
                if kg > 0.0 {
                    shipped.push(Cargo { position: m.placement.origin + Vec3::splat(0.5), mass_kg: kg });
                }
                contents.clear();
                *total = 0;
            }
        }
        self.credits += earned;
        (earned, shipped)
    }

    /// Mass held inside machines (drill buffers, elevator buckets, hoppers), one entry per
    /// machine. It still belongs to the moon until sold; matter on belts is in the voxel grid.
    pub fn cargo(&self, materials: &MaterialRegistry) -> Vec<Cargo> {
        let voxel = (self.rates.voxel_m as f64).powi(3);
        let kg = |material: MaterialId, voxels: f64| MassProfile::kg(voxel * voxels, materials.get(material).density);
        let mut out = Vec::new();
        for m in &self.machines {
            let mass: f64 = match &m.state {
                State::Drill { buffer, .. } => buffer.iter().map(|&mat| kg(mat, 1.0)).sum(),
                State::Elevator { queue } => queue.iter().map(|&(mat, _)| kg(mat, 1.0)).sum(),
                State::Hopper { contents, .. } => contents.iter().map(|(&mat, &n)| kg(mat, n as f64)).sum(),
                State::Conveyor { .. } | State::Generator => 0.0,
            };
            if mass > 0.0 {
                out.push(Cargo { position: m.placement.origin + Vec3::splat(0.5), mass_kg: mass });
            }
        }
        out
    }

    /// Artificial gravity fields of all built generators.
    pub fn gravity_sources(&self) -> Vec<GravityGenerator> {
        self.machines
            .iter()
            .filter(|m| m.placement.kind == MachineKind::GravityGenerator)
            .map(|m| {
                let x = Xform::new(&m.placement, self.rates.voxel_m);
                GravityGenerator {
                    center: x.to_world(Vec3::new(0.0, GENERATOR_FIELD_HEIGHT_M, 0.0)),
                    down: (m.placement.rotation * Vec3::NEG_Y).normalize(),
                    radius: GENERATOR_RADIUS_M / self.rates.voxel_m,
                    strength: GENERATOR_STRENGTH,
                }
            })
            .collect()
    }

    /// Changes whenever a gravity generator is built or removed.
    pub fn generator_revision(&self) -> u64 {
        self.generator_revision
    }

    /// How much of its nominal grinding power a drill rig delivers where it stands.
    ///
    /// A ground rig leans on the rock with its own weight, so its output follows local gravity
    /// (artificial included); a hover rig is held up by thrusters and pays a fixed price.
    pub fn drill_efficiency(&self, world: &World, kind: MachineKind, origin: Vec3) -> f32 {
        drill_efficiency(world, kind, origin)
    }

    /// Advances all machines by one simulation tick.
    pub fn tick(&mut self, world: &mut World) {
        self.advance(world, None);
    }

    pub fn tick_budgeted(&mut self, world: &mut World, focus: Vec3, budget: MachineBudget) {
        self.advance(world, Some((focus, budget)));
    }

    fn advance(&mut self, world: &mut World, budget: Option<(Vec3, MachineBudget)>) {
        let started = Instant::now();
        self.tick += 1;
        let tick = self.tick;
        let rates = &self.rates;
        let mut order: Vec<usize> = (0..self.machines.len()).collect();
        if let Some((focus, _)) = budget {
            let priority = |index: usize| {
                let machine = &self.machines[index];
                let distance = machine.placement.origin.distance_squared(focus) as f64 * (rates.voxel_m * rates.voxel_m / 16.0) as f64;
                let age = tick.saturating_sub(machine.last_served) as f64;
                distance - age * age
            };
            order.sort_by(|&a, &b| priority(a).total_cmp(&priority(b)).then_with(|| a.cmp(&b)));
        }
        let mut processed = 0;
        for index in order {
            if let Some((_, budget)) = budget {
                if processed >= budget.max_machines || budget.max_ms <= 0.0 ||
                    (processed > 0 && started.elapsed().as_secs_f32() * 1000.0 >= budget.max_ms) {
                    break;
                }
            }
            let machine = &mut self.machines[index];
            machine.last_served = tick;
            processed += 1;
            match (&mut machine.state, machine.function.as_ref()) {
                (State::Drill { work, buffer, depth, front, layer, status }, Function::Drill { bore, port }) => {
                    let gain = rates.drill_work_per_tick * drill_efficiency(world, machine.placement.kind, machine.placement.origin);
                    drill_dig(world, &self.occupied, machine.id, rates, gain, bore, work, buffer, depth, front, layer, status);
                    emit(world, port, buffer.len(), |_| buffer.pop_front());
                }
                (State::Conveyor { progress }, Function::Conveyor { moves }) => {
                    *progress += rates.belt_steps;
                    while *progress >= 1.0 {
                        *progress -= 1.0;
                        for &(from, to) in moves {
                            let m = world.get(from);
                            if world.materials().is_granular(m) && world.get(to) == AIR {
                                world.set(to, m);
                                world.set(from, AIR);
                            }
                        }
                    }
                }
                (State::Elevator { queue }, Function::Elevator { intake, port, travel_ticks, capacity }) => {
                    let ready = queue.iter().take_while(|&&(_, at)| at <= tick).count();
                    emit(world, port, ready, |_| queue.pop_front().map(|(m, _)| m));
                    let mut taken = 0;
                    for &c in intake {
                        if queue.len() >= *capacity || taken >= rates.suction_per_tick {
                            break;
                        }
                        let mat = world.get(c);
                        if world.materials().is_granular(mat) {
                            world.set(c, AIR);
                            queue.push_back((mat, tick + travel_ticks));
                            taken += 1;
                        }
                    }
                }
                (State::Hopper { contents, total }, Function::Hopper { intake }) => {
                    for &c in intake {
                        if *total >= rates.hopper_capacity {
                            break;
                        }
                        let mat = world.get(c);
                        if world.materials().is_granular(mat) {
                            world.set(c, AIR);
                            *contents.entry(mat).or_insert(0) += 1;
                            *total += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        self.stats = MachineStats { processed, deferred: self.machines.len() - processed, tick_ms: started.elapsed().as_secs_f32() * 1000.0 };
    }
}

/// How much of its nominal grinding power a drill rig delivers at `origin` (world voxels).
fn drill_efficiency(world: &World, kind: MachineKind, origin: Vec3) -> f32 {
    match kind {
        MachineKind::FlyingDrill => HOVER_DRILL_EFFICIENCY,
        _ => {
            let g = world.gravity_at(origin + Vec3::splat(0.5)).length();
            world.body().traction(g)
        }
    }
}

/// Drops up to `available` voxels from `next` into empty port cells.
fn emit(world: &mut World, port: &[IVec3], available: usize, mut next: impl FnMut(usize) -> Option<MaterialId>) {
    let mut left = available;
    for &c in port {
        if left == 0 {
            break;
        }
        if world.get(c) != AIR {
            continue;
        }
        let Some(m) = next(left) else { break };
        world.set(c, m);
        left -= 1;
    }
}

/// Elevator shaft height in whole blocks.
fn elevator_blocks(length_m: f32) -> i32 {
    ((length_m / BLOCK_M).round() as i32).max(2)
}

/// Drill rig dig step: suck loose matter or grind rock at the current digging front.
/// Matter falling into the cleared shaft reaches this front through ordinary gravity.
#[allow(clippy::too_many_arguments)]
fn drill_dig(
    world: &mut World,
    occupied: &Occupancy,
    owner: u32,
    rates: &Rates,
    work_gain: f32,
    bore: &DrillBore,
    work: &mut f32,
    buffer: &mut VecDeque<MaterialId>,
    depth: &mut usize,
    front: &mut usize,
    layer: &mut Vec<IVec3>,
    status: &mut DrillStatus,
) {
    *status = DrillStatus::Bottom;
    'layers: while *front < bore.layers {
        if layer.is_empty() {
            *layer = bore.layer(*front, rates.voxel_m);
        }
        let mut any = false;
        let mut sucked = 0;
        let mut rock: Vec<IVec3> = Vec::new();
        for &c in layer.iter() {
            if let Some(&id) = occupied.get(&c) {
                if id == owner {
                    continue;
                }
                break 'layers;
            }
            let m = world.get(c);
            if m == AIR {
                continue;
            }
            any = true;
            match world.materials().get(m).state {
                MaterialState::Granular => {
                    if buffer.len() < rates.drill_buffer && sucked < rates.suction_per_tick {
                        world.set(c, AIR);
                        buffer.push_back(m);
                        sucked += 1;
                    }
                }
                MaterialState::Solid => rock.push(c),
                _ => {}
            }
        }
        if !any {
            *front += 1;
            layer.clear();
            continue;
        }
        *depth = *front + 1;
        *status = if buffer.len() >= rates.drill_buffer { DrillStatus::Backed } else { DrillStatus::Drilling };
        if !rock.is_empty() && work_gain <= 1e-4 {
            *status = DrillStatus::NoGrip;
        } else if !rock.is_empty() {
            *work += work_gain;
            for c in rock {
                let hardness = world.materials().get(world.get(c)).hardness;
                if hardness > DRILL_MAX_HARDNESS {
                    *status = DrillStatus::TooHard;
                    continue;
                }
                if *work < hardness {
                    break;
                }
                *work -= hardness;
                fracture(world, c);
            }
            *work = work.min(work_gain + DRILL_MAX_HARDNESS);
        }
        break;
    }
}
