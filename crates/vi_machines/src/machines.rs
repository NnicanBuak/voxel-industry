use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use anyhow::Result;
use glam::{IVec3, Quat, Vec3};
use vi_core::{MaterialId, MaterialRegistry, MaterialState, AIR};
use vi_moon::{Cargo, GravityGenerator, MassProfile};
use vi_world::World;

use crate::mining::fracture;
use crate::placement::basis_rotation;

/// Default elevator lift height, metres.
pub const ELEVATOR_HEIGHT_M: f32 = 6.0;
/// Deepest a drill rig bores below its base, metres.
pub const DRILL_MAX_DEPTH_M: f32 = 48.0;
/// Rig limit; cheese (14) is reachable but slow.
pub const DRILL_MAX_HARDNESS: f32 = 20.0;
/// Belt length limits (chord between the two ends), metres.
pub const BELT_MIN_M: f32 = 0.5;
pub const BELT_MAX_M: f32 = 40.0;
/// Distance within which belt ends snap to machine ports, metres.
pub const PORT_SNAP_M: f32 = 1.5;
/// Drill grinding power: cubic metres of hardness-1 rock per second.
const DRILL_POWER_M3: f32 = 1.2;
const DRILL_BORE_RADIUS_M: f32 = 0.6;
/// Loose matter the drill can suck up and the elevator can take in, m³/s.
const SUCTION_M3: f32 = 1.5;
/// Drill buffer, m³.
const DRILL_BUFFER_M3: f32 = 2.0;
/// Volume of one belt item, m³: loose matter rides belts in 0.5 m "ore chunks".
const ITEM_M3: f32 = 0.125;
/// Ticks between belt steps; each step advances every item by one voxel.
const BELT_PERIOD: u64 = 2;
const BELT_HALF_WIDTH_M: f32 = 0.3;
/// Elevator bucket speed, m/s.
const ELEVATOR_SPEED: f32 = 3.0;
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
    /// Belt between two points that carries items from a source port to a sink port; an open
    /// end throws its items off as loose matter.
    Conveyor,
    /// Lifts loose matter from its intake skirt (or a feeding belt) to an output port at the top.
    Elevator,
    /// Stores loose matter landing on its pad or delivered by belts, for sale.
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

    /// Whether this kind bores down like a drill rig.
    pub fn is_drill(self) -> bool {
        matches!(self, MachineKind::Drill | MachineKind::FlyingDrill)
    }

    /// Default `length_m` for [`Placement`].
    pub fn default_length_m(self) -> f32 {
        match self {
            MachineKind::Elevator => ELEVATOR_HEIGHT_M,
            _ => 0.0,
        }
    }
}

/// End points of a belt, world voxel coordinates. Points are the item ride line; the belt bed
/// runs one voxel below.
#[derive(Clone, Copy, Debug)]
pub struct BeltSpec {
    pub start: Vec3,
    /// Unit travel direction at the start.
    pub start_dir: Vec3,
    pub end: Vec3,
    pub end_dir: Vec3,
    /// Machine whose output port feeds the start.
    pub source: Option<u32>,
    /// Machine whose input port receives items at the end.
    pub sink: Option<u32>,
}

/// Where and how a machine is built.
///
/// The anchor snaps to the voxel grid; the orientation is free. Machine geometry is defined in
/// local metres (x right, y up, z forward, y = 0 on the ground under the anchor) and voxelized
/// into the world at placement. Belts are defined by [`BeltSpec`] instead.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub kind: MachineKind,
    /// Air voxel the machine stands in.
    pub anchor: IVec3,
    /// Local-to-world orientation.
    pub rotation: Quat,
    /// Elevator height, metres; ignored by other kinds.
    pub length_m: f32,
    /// Required for conveyors.
    pub belt: Option<BeltSpec>,
}

impl Placement {
    pub fn new(kind: MachineKind, anchor: IVec3, rotation: Quat) -> Self {
        Self { kind, anchor, rotation, length_m: kind.default_length_m(), belt: None }
    }

    pub fn belt(spec: BeltSpec) -> Self {
        Self {
            kind: MachineKind::Conveyor,
            anchor: spec.start.floor().as_ivec3(),
            rotation: Quat::IDENTITY,
            length_m: 0.0,
            belt: Some(spec),
        }
    }
}

/// A belt connection point, world voxel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Port {
    pub machine: u32,
    pub position: Vec3,
    /// Unit direction items travel through the port.
    pub direction: Vec3,
}

/// Oriented bounding box in world voxel coordinates, for the placement ghost.
#[derive(Clone, Copy, Debug)]
pub struct Obb {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paint {
    Frame,
    Dark,
    Light,
    Glow,
    /// Kept empty but not owned.
    Clear,
}

/// Axis-aligned box in machine-local metres. Later parts override earlier ones.
#[derive(Clone, Copy, Debug)]
struct Part {
    min: Vec3,
    max: Vec3,
    paint: Paint,
}

fn part(min: [f32; 3], max: [f32; 3], paint: Paint) -> Part {
    Part { min: Vec3::from_array(min), max: Vec3::from_array(max), paint }
}

/// Port as (position, travel direction) in machine-local metres.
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
        let up = p.rotation * Vec3::Y;
        // Ground plane under the anchor voxel's centre.
        let origin = p.anchor.as_vec3() + Vec3::splat(0.5) - up * 0.5;
        Self { origin, rotation: p.rotation, scale: 1.0 / voxel_size_m }
    }

    fn to_world(self, local_m: Vec3) -> Vec3 {
        self.origin + self.rotation * (local_m * self.scale)
    }

    fn to_local(self, world: Vec3) -> Vec3 {
        self.rotation.inverse() * (world - self.origin) / self.scale
    }

    fn cell(&self, local_m: Vec3) -> IVec3 {
        self.to_world(local_m).floor().as_ivec3()
    }

    /// Voxels whose centres lie inside a local box.
    fn region(&self, min: Vec3, max: Vec3) -> Vec<IVec3> {
        let mut out = Vec::new();
        let (lo, hi) = self.world_aabb(min, max);
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let c = IVec3::new(x, y, z);
                    let l = self.to_local(c.as_vec3() + Vec3::splat(0.5));
                    if l.cmpge(min).all() && l.cmple(max).all() {
                        out.push(c);
                    }
                }
            }
        }
        out
    }

    fn world_aabb(&self, min: Vec3, max: Vec3) -> (IVec3, IVec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for i in 0..8 {
            let corner = Vec3::new(
                if i & 1 == 0 { min.x } else { max.x },
                if i & 2 == 0 { min.y } else { max.y },
                if i & 4 == 0 { min.z } else { max.z },
            );
            let w = self.to_world(corner);
            lo = lo.min(w);
            hi = hi.max(w);
        }
        (lo.floor().as_ivec3(), hi.floor().as_ivec3())
    }
}

struct Palette {
    frame: MaterialId,
    dark: MaterialId,
    light: MaterialId,
    belt: MaterialId,
    rail: MaterialId,
    glow: MaterialId,
}

impl Palette {
    fn material(&self, paint: Paint) -> MaterialId {
        match paint {
            Paint::Frame => self.frame,
            Paint::Dark => self.dark,
            Paint::Light => self.light,
            Paint::Glow => self.glow,
            Paint::Clear => AIR,
        }
    }
}

/// A belt item: a stack of one loose material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Item {
    material: MaterialId,
    count: u32,
}

/// Geometry and functional cells of a placement, resolved to world voxels.
struct Layout {
    solid: Vec<(IVec3, MaterialId)>,
    clear: Vec<IVec3>,
    function: Function,
}

enum Function {
    Drill { bore: Vec<Vec<IVec3>>, port: Vec<IVec3> },
    /// Item ride cells from start to end.
    Conveyor { path: Vec<IVec3> },
    Elevator { intake: Vec<IVec3>, port: Vec<IVec3>, travel_ticks: u64, capacity: usize },
    Hopper { intake: Vec<IVec3> },
    Generator,
}

enum State {
    Drill { work: f32, buffer: VecDeque<MaterialId>, depth: usize, status: DrillStatus },
    Conveyor { items: Vec<Option<Item>> },
    /// Voxels in transit with the tick they reach the top.
    Elevator { queue: VecDeque<(MaterialId, u64)> },
    Hopper { contents: BTreeMap<MaterialId, u32>, total: u32 },
    Generator,
}

/// What a drill rig is doing, for the HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrillStatus {
    Drilling,
    /// Output blocked and buffer full.
    Backed,
    TooHard,
    Bottom,
    /// Not enough gravity for a ground rig to push against the rock.
    NoGrip,
}

struct Machine {
    id: u32,
    placement: Placement,
    cells: Vec<IVec3>,
    function: Function,
    state: State,
    /// Machine receiving this one's output (belt, or a belt's sink).
    output: Option<u32>,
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
struct Rates {
    voxel_m: f32,
    drill_work_per_tick: f32,
    suction_per_tick: usize,
    drill_buffer: usize,
    hopper_capacity: u32,
    /// Voxels per belt item.
    stack: u32,
}

/// All player-built machines and the money they earned.
pub struct MachineSystem {
    palette: Palette,
    rates: Rates,
    machines: Vec<Machine>,
    occupied: HashMap<IVec3, u32>,
    next_id: u32,
    tick: u64,
    /// Bumped whenever a gravity generator is built or removed.
    generator_revision: u64,
    /// Credits from sold material.
    pub credits: f64,
}

fn index_of(machines: &[Machine], id: u32) -> Option<usize> {
    machines.iter().position(|m| m.id == id)
}

impl Machine {
    /// Accepts a whole item into this machine's input. Returns `false` if it doesn't fit.
    fn accept(&mut self, item: Item, rates: &Rates, tick: u64) -> bool {
        match (&mut self.state, &self.function) {
            (State::Conveyor { items }, _) => match &mut items[0] {
                slot @ None => {
                    *slot = Some(item);
                    true
                }
                Some(head) if head.material == item.material && head.count + item.count <= rates.stack => {
                    head.count += item.count;
                    true
                }
                _ => false,
            },
            (State::Hopper { contents, total }, _) => {
                if *total + item.count > rates.hopper_capacity {
                    return false;
                }
                *contents.entry(item.material).or_insert(0) += item.count;
                *total += item.count;
                true
            }
            (State::Elevator { queue }, Function::Elevator { travel_ticks, capacity, .. }) => {
                if queue.len() + item.count as usize > *capacity {
                    return false;
                }
                for _ in 0..item.count {
                    queue.push_back((item.material, tick + travel_ticks));
                }
                true
            }
            _ => false,
        }
    }
}

/// Packs up to `stack` equal voxels from the front of a queue into an item without removing them.
fn peek_item<T>(queue: &VecDeque<T>, stack: u32, material: impl Fn(&T) -> Option<MaterialId>) -> Option<Item> {
    let first = material(queue.front()?)?;
    let count = queue.iter().take(stack as usize).take_while(|e| material(e) == Some(first)).count() as u32;
    Some(Item { material: first, count })
}

impl MachineSystem {
    pub fn new(materials: &MaterialRegistry, voxel_size_m: f32) -> Result<Self> {
        let voxel_volume = voxel_size_m.powi(3);
        Ok(Self {
            palette: Palette {
                frame: materials.require("machine_frame")?,
                dark: materials.require("machine_dark")?,
                light: materials.require("machine_light")?,
                belt: materials.require("belt")?,
                rail: materials.require("rail")?,
                glow: materials.require("glow")?,
            },
            rates: Rates {
                voxel_m: voxel_size_m,
                drill_work_per_tick: DRILL_POWER_M3 / TICK_HZ / voxel_volume,
                suction_per_tick: ((SUCTION_M3 / TICK_HZ / voxel_volume) as usize).max(1),
                drill_buffer: ((DRILL_BUFFER_M3 / voxel_volume) as usize).max(8),
                hopper_capacity: (HOPPER_CAPACITY_M3 / voxel_volume) as u32,
                stack: ((ITEM_M3 / voxel_volume).round() as u32).max(1),
            },
            machines: Vec::new(),
            occupied: HashMap::new(),
            next_id: 1,
            tick: 0,
            generator_revision: 0,
            credits: 0.0,
        })
    }

    pub fn count(&self) -> usize {
        self.machines.len()
    }

    /// Voxels carried per belt item.
    pub fn item_voxels(&self) -> u32 {
        self.rates.stack
    }

    /// Shape of a machine kind in local metres (not used for belts).
    fn parts(kind: MachineKind, length_m: f32) -> Vec<Part> {
        use Paint::*;
        match kind {
            MachineKind::Drill => vec![
                part([-0.75, 0.0, -0.75], [0.75, 0.34, 0.75], Frame),
                part([-0.6, 0.34, -0.6], [0.6, 1.2, 0.6], Dark),
                part([-0.75, 1.2, -0.75], [0.75, 1.45, 0.75], Frame),
                part([-0.2, 1.45, -0.2], [0.2, 2.3, 0.2], Light),
                part([-0.2, 2.3, -0.2], [0.2, 2.6, 0.2], Glow),
                part([-0.25, 0.34, 0.6], [0.25, 0.7, 0.85], Dark),
                // Output port in front of the chute.
                part([-0.2, 0.34, 0.85], [0.2, 0.7, 1.15], Clear),
            ],
            MachineKind::Conveyor => Vec::new(),
            MachineKind::FlyingDrill => {
                let mut parts = vec![
                    // Drill head housing under the fuselage, then the fuselage itself.
                    part([-0.45, 0.3, -0.45], [0.45, 0.46, 0.45], Frame),
                    part([-0.55, 0.45, -0.55], [0.55, 1.05, 0.55], Dark),
                    // Rotor arms with a disc at each end.
                    part([-1.35, 0.95, -0.12], [1.35, 1.1, 0.12], Frame),
                    part([-0.12, 0.95, -1.35], [0.12, 1.1, 1.35], Frame),
                    part([-0.15, 1.05, -0.15], [0.15, 1.5, 0.15], Light),
                    part([-0.15, 1.5, -0.15], [0.15, 1.7, 0.15], Glow),
                    part([-0.25, 0.45, 0.55], [0.25, 0.8, 0.8], Dark),
                    part([-0.2, 0.45, 0.8], [0.2, 0.8, 1.1], Clear),
                ];
                for (cx, cz) in [(-1.2, 0.0), (1.2, 0.0), (0.0, -1.2), (0.0, 1.2)] {
                    parts.push(part([cx - 0.45, 1.1, cz - 0.45], [cx + 0.45, 1.16, cz + 0.45], Light));
                }
                parts
            }
            MachineKind::GravityGenerator => vec![
                part([-0.9, 0.0, -0.9], [0.9, 0.3, 0.9], Frame),
                part([-0.6, 0.3, -0.6], [0.6, 1.0, 0.6], Dark),
                part([-0.18, 1.0, -0.18], [0.18, 3.2, 0.18], Light),
                part([-0.4, 1.55, -0.4], [0.4, 1.7, 0.4], Glow),
                part([-0.5, 3.2, -0.5], [0.5, 3.5, 0.5], Frame),
                part([-0.3, 3.5, -0.3], [0.3, 3.8, 0.3], Glow),
            ],
            MachineKind::Elevator => {
                let h = length_m.max(1.0);
                let mut parts = vec![
                    // Intake skirt kept clear; the shaft overrides its centre.
                    part([-0.9, 0.0, -0.9], [0.9, 0.6, 0.9], Clear),
                    part([-0.26, 0.0, -0.26], [0.26, h, 0.26], Frame),
                ];
                let mut y = 0.75;
                while y + 0.2 < h {
                    parts.push(part([-0.27, y, -0.27], [0.27, y + 0.2, 0.27], Dark));
                    y += 1.0;
                }
                parts.push(part([-0.36, h, -0.36], [0.36, h + 0.5, 0.36], Dark));
                parts.push(part([-0.15, h + 0.5, -0.15], [0.15, h + 0.8, 0.15], Glow));
                parts.push(part([-0.2, h, 0.36], [0.2, h + 0.36, 0.62], Dark));
                parts.push(part([-0.25, h - 0.1, 0.62], [0.25, h + 0.4, 0.95], Clear));
                parts
            }
            MachineKind::Hopper => {
                let mut parts = vec![
                    part([-1.25, 0.25, -1.25], [1.25, 1.5, 1.25], Clear),
                    part([-1.25, 0.0, -1.25], [1.25, 0.26, 1.25], Light),
                    part([-0.26, 0.0, -0.26], [0.26, 0.26, 0.26], Glow),
                ];
                for (sx, sz) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                    let x0 = if sx < 0.0 { -1.25 } else { 1.0 };
                    let z0 = if sz < 0.0 { -1.25 } else { 1.0 };
                    parts.push(part([x0, 0.26, z0], [x0 + 0.25, 1.0, z0 + 0.25], Frame));
                }
                parts
            }
        }
    }

    /// Belt connection points of a non-belt machine in local metres: (outputs, inputs).
    fn local_ports(kind: MachineKind, length_m: f32) -> (Vec<LocalPort>, Vec<LocalPort>) {
        match kind {
            MachineKind::Drill => (vec![(Vec3::new(0.0, 0.5, 1.0), Vec3::Z)], vec![]),
            MachineKind::FlyingDrill => (vec![(Vec3::new(0.0, 0.62, 1.0), Vec3::Z)], vec![]),
            MachineKind::GravityGenerator => (vec![], vec![]),
            MachineKind::Elevator => {
                let h = length_m.max(1.0);
                (vec![(Vec3::new(0.0, h + 0.15, 0.8), Vec3::Z)], vec![(Vec3::new(0.0, 0.35, -1.0), Vec3::Z)])
            }
            MachineKind::Hopper => (
                vec![],
                vec![
                    (Vec3::new(0.0, 0.45, -1.45), Vec3::Z),
                    (Vec3::new(0.0, 0.45, 1.45), Vec3::NEG_Z),
                    (Vec3::new(-1.45, 0.45, 0.0), Vec3::X),
                    (Vec3::new(1.45, 0.45, 0.0), Vec3::NEG_X),
                ],
            ),
            MachineKind::Conveyor => (vec![], vec![]),
        }
    }

    /// Free ports of all machines: outputs not yet linked (`outputs = true`) or inputs.
    pub fn ports(&self, outputs: bool) -> Vec<Port> {
        let fed: HashSet<u32> = self.machines.iter().filter_map(|m| m.output).collect();
        let mut out = Vec::new();
        for m in &self.machines {
            if let Some(spec) = m.placement.belt {
                if outputs && m.output.is_none() {
                    out.push(Port { machine: m.id, position: spec.end, direction: spec.end_dir });
                }
                if !outputs && !fed.contains(&m.id) {
                    out.push(Port { machine: m.id, position: spec.start, direction: spec.start_dir });
                }
                continue;
            }
            if outputs && m.output.is_some() {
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

    fn layout(&self, world: &World, p: &Placement) -> Layout {
        if let Some(spec) = &p.belt {
            return self.belt_layout(world, spec);
        }
        let x = Xform::new(p, self.rates.voxel_m);
        let parts = Self::parts(p.kind, p.length_m);
        let mut lo = IVec3::splat(i32::MAX);
        let mut hi = IVec3::splat(i32::MIN);
        for part in &parts {
            let (a, b) = x.world_aabb(part.min, part.max);
            lo = lo.min(a);
            hi = hi.max(b);
        }
        let mut solid = Vec::new();
        let mut clear = Vec::new();
        for zc in lo.z..=hi.z {
            for yc in lo.y..=hi.y {
                for xc in lo.x..=hi.x {
                    let c = IVec3::new(xc, yc, zc);
                    let l = x.to_local(c.as_vec3() + Vec3::splat(0.5));
                    let mut paint = None;
                    for part in &parts {
                        if l.cmpge(part.min).all() && l.cmple(part.max).all() {
                            paint = Some(part.paint);
                        }
                    }
                    match paint {
                        Some(Paint::Clear) => clear.push(c),
                        Some(paint) => solid.push((c, self.palette.material(paint))),
                        None => {}
                    }
                }
            }
        }

        let owned: HashSet<IVec3> = solid.iter().map(|(c, _)| *c).collect();
        let free = |cells: Vec<IVec3>| -> Vec<IVec3> { cells.into_iter().filter(|c| !owned.contains(c)).collect() };
        let v = self.rates.voxel_m;
        let function = match p.kind {
            MachineKind::Drill | MachineKind::FlyingDrill => {
                let mut seen = HashSet::new();
                let mut bore = Vec::new();
                let layers = (DRILL_MAX_DEPTH_M / v) as usize;
                let r = DRILL_BORE_RADIUS_M;
                let step = v * 0.5;
                let n = (r / step).ceil() as i32;
                for k in 0..layers {
                    let y = -(k as f32 + 0.5) * v;
                    let mut layer = Vec::new();
                    for iz in -n..=n {
                        for ix in -n..=n {
                            let (lx, lz) = (ix as f32 * step, iz as f32 * step);
                            if lx * lx + lz * lz > r * r {
                                continue;
                            }
                            let c = x.cell(Vec3::new(lx, y, lz));
                            if seen.insert(c) && !owned.contains(&c) {
                                layer.push(c);
                            }
                        }
                    }
                    if !layer.is_empty() {
                        bore.push(layer);
                    }
                }
                let (port_lo, port_hi) = if p.kind == MachineKind::FlyingDrill {
                    (Vec3::new(-0.2, 0.45, 0.8), Vec3::new(0.2, 0.8, 1.1))
                } else {
                    (Vec3::new(-0.2, 0.34, 0.85), Vec3::new(0.2, 0.7, 1.15))
                };
                Function::Drill { bore, port: free(x.region(port_lo, port_hi)) }
            }
            MachineKind::GravityGenerator => Function::Generator,
            MachineKind::Elevator => {
                let h = p.length_m.max(1.0);
                let intake = free(x.region(Vec3::new(-0.9, 0.0, -0.9), Vec3::new(0.9, 0.6, 0.9)));
                let port = free(x.region(Vec3::new(-0.25, h - 0.1, 0.62), Vec3::new(0.25, h + 0.4, 0.95)));
                let travel_ticks = ((h / ELEVATOR_SPEED) * TICK_HZ).ceil().max(1.0) as u64;
                let capacity = ((h / v) as usize * self.rates.stack as usize).max(16);
                Function::Elevator { intake, port, travel_ticks, capacity }
            }
            MachineKind::Hopper => {
                Function::Hopper { intake: free(x.region(Vec3::new(-1.25, 0.25, -1.25), Vec3::new(1.25, 1.5, 1.25))) }
            }
            MachineKind::Conveyor => unreachable!("belts use belt_layout"),
        };
        Layout { solid, clear, function }
    }

    /// Belt along a cubic Hermite curve between the two ends, so it leaves and enters ports
    /// along their directions. Each sample gets a frame from the curve tangent and local
    /// gravity: ride cell on the centre line, bed one voxel below, rails at the edges.
    fn belt_layout(&self, world: &World, spec: &BeltSpec) -> Layout {
        let chord = spec.end - spec.start;
        let len = chord.length().max(1.0);
        let m0 = spec.start_dir * len;
        let m1 = spec.end_dir * len;
        let at = |t: f32| {
            let (t2, t3) = (t * t, t * t * t);
            spec.start * (2.0 * t3 - 3.0 * t2 + 1.0)
                + m0 * (t3 - 2.0 * t2 + t)
                + spec.end * (-2.0 * t3 + 3.0 * t2)
                + m1 * (t3 - t2)
        };
        let tangent = |t: f32| {
            let t2 = t * t;
            spec.start * (6.0 * t2 - 6.0 * t) + m0 * (3.0 * t2 - 4.0 * t + 1.0) + spec.end * (-6.0 * t2 + 6.0 * t) + m1 * (3.0 * t2 - 2.0 * t)
        };
        let half = (BELT_HALF_WIDTH_M / self.rates.voxel_m).round().max(1.0) as i32;
        let samples = ((len * 1.4) / 0.35).ceil() as usize + 2;

        let mut solid: HashMap<IVec3, MaterialId> = HashMap::new();
        let mut clear: HashSet<IVec3> = HashSet::new();
        let mut path: Vec<IVec3> = Vec::new();
        let mut on_path: HashSet<IVec3> = HashSet::new();
        for s in 0..=samples {
            let t = s as f32 / samples as f32;
            let pos = at(t);
            let forward = tangent(t).normalize_or(spec.start_dir);
            let up_g = world.up_at(pos);
            let mut up = up_g - forward * up_g.dot(forward);
            if up.length_squared() < 1e-6 {
                up = forward.any_orthonormal_vector();
            }
            let up = up.normalize();
            let right = up.cross(forward);
            let cell = |o: Vec3| o.floor().as_ivec3();
            for k in -half..=half {
                let side = right * k as f32;
                solid.entry(cell(pos + side - up)).or_insert(self.palette.belt);
                clear.insert(cell(pos + side));
            }
            for k in [-(half + 1), half + 1] {
                let side = right * k as f32;
                solid.insert(cell(pos + side - up), self.palette.rail);
                solid.insert(cell(pos + side), self.palette.rail);
            }
            let c = cell(pos);
            if on_path.insert(c) {
                path.push(c);
            }
        }
        path.retain(|c| !solid.contains_key(c));
        let clear = clear.into_iter().filter(|c| !solid.contains_key(c)).collect();
        Layout { solid: solid.into_iter().collect(), clear, function: Function::Conveyor { path } }
    }

    /// Oriented bounds of a placement, for the preview ghost.
    pub fn bounds(&self, p: &Placement) -> Obb {
        if let Some(spec) = &p.belt {
            let chord = spec.end - spec.start;
            let forward = chord.normalize_or(spec.start_dir);
            let up = forward.any_orthonormal_vector();
            let rotation = basis_rotation(up, forward);
            let w = BELT_HALF_WIDTH_M / self.rates.voxel_m + 1.5;
            return Obb { center: (spec.start + spec.end) * 0.5, half_extents: Vec3::new(w, w, chord.length() * 0.5 + 1.0), rotation };
        }
        let parts = Self::parts(p.kind, p.length_m);
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for part in parts.iter().filter(|part| part.paint != Paint::Clear) {
            lo = lo.min(part.min);
            hi = hi.max(part.max);
        }
        let x = Xform::new(p, self.rates.voxel_m);
        Obb { center: x.to_world((lo + hi) * 0.5), half_extents: (hi - lo) * 0.5 * x.scale, rotation: p.rotation }
    }

    /// Machines a placement may overlap: a belt merges into the machines it connects.
    fn allowed_overlap(p: &Placement) -> [Option<u32>; 2] {
        p.belt.map(|b| [b.source, b.sink]).unwrap_or([None, None])
    }

    pub fn check(&self, world: &World, p: &Placement) -> Result<(), PlaceError> {
        if let Some(spec) = &p.belt {
            let len_m = spec.start.distance(spec.end) * self.rates.voxel_m;
            if !(BELT_MIN_M..=BELT_MAX_M).contains(&len_m) {
                return Err(PlaceError::Length);
            }
        }
        let allowed = Self::allowed_overlap(p);
        for (c, _) in self.layout(world, p).solid {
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

    /// Builds a machine. Terrain inside the footprint is cleared (excavated during construction);
    /// cells already owned by other machines are left alone. Belts link to their source and sink.
    pub fn place(&mut self, world: &mut World, placement: Placement) -> Result<u32, PlaceError> {
        self.check(world, &placement)?;
        let layout = self.layout(world, &placement);
        let id = self.next_id;
        self.next_id += 1;
        for &c in &layout.clear {
            if !self.occupied.contains_key(&c) {
                world.set(c, AIR);
            }
        }
        let mut cells = Vec::with_capacity(layout.solid.len());
        for &(c, m) in &layout.solid {
            if self.occupied.contains_key(&c) {
                continue;
            }
            world.set(c, m);
            self.occupied.insert(c, id);
            cells.push(c);
        }
        let state = match &layout.function {
            Function::Drill { .. } => {
                State::Drill { work: 0.0, buffer: VecDeque::new(), depth: 0, status: DrillStatus::Drilling }
            }
            Function::Conveyor { path } => State::Conveyor { items: vec![None; path.len().max(1)] },
            Function::Elevator { .. } => State::Elevator { queue: VecDeque::new() },
            Function::Hopper { .. } => State::Hopper { contents: BTreeMap::new(), total: 0 },
            Function::Generator => State::Generator,
        };
        if placement.kind == MachineKind::GravityGenerator {
            self.generator_revision += 1;
        }
        let mut output = None;
        if let Some(spec) = placement.belt {
            if let Some(source) = spec.source.and_then(|s| index_of(&self.machines, s)) {
                self.machines[source].output = Some(id);
            }
            output = spec.sink;
        }
        self.machines.push(Machine { id, placement, cells, function: layout.function, state, output });
        Ok(id)
    }

    /// Removes the machine owning `cell`. Buffered material and belt items are lost.
    pub fn remove_at(&mut self, world: &mut World, cell: IVec3) -> bool {
        let Some(&id) = self.occupied.get(&cell) else { return false };
        let Some(index) = index_of(&self.machines, id) else { return false };
        let machine = self.machines.remove(index);
        if machine.placement.kind == MachineKind::GravityGenerator {
            self.generator_revision += 1;
        }
        for p in machine.cells {
            self.occupied.remove(&p);
            world.set(p, AIR);
        }
        if let Function::Conveyor { path } = &machine.function {
            for &c in path {
                if world.materials().get(world.get(c)).state == MaterialState::Carried {
                    world.set(c, AIR);
                }
            }
        }
        for m in &mut self.machines {
            if m.output == Some(id) {
                m.output = None;
            }
        }
        true
    }

    /// One-line status of the machine owning `cell`.
    pub fn describe(&self, world: &World, cell: IVec3) -> Option<String> {
        let id = *self.occupied.get(&cell)?;
        let m = self.machines.iter().find(|m| m.id == id)?;
        let name = m.placement.kind.display_name();
        let v = self.rates.voxel_m;
        let linked = if m.output.is_some() { ", linked" } else { "" };
        Some(match (&m.state, &m.function) {
            (State::Drill { buffer, depth, status, .. }, _) => format!(
                "{name}: depth {:.1} m, buffer {}/{}, {status:?}, power {:.0}%{linked}",
                *depth as f32 * v,
                buffer.len(),
                self.rates.drill_buffer,
                self.drill_efficiency(world, m.placement.kind, m.placement.anchor) * 100.0
            ),
            (State::Generator, _) => format!("{name}: {GENERATOR_STRENGTH:.2} m/s² within {GENERATOR_RADIUS_M:.0} m"),
            (State::Conveyor { items }, Function::Conveyor { path }) => {
                let n = items.iter().flatten().count();
                let end = if m.output.is_some() { "delivering" } else { "open end, spilling" };
                format!("{name}: {:.1} m, {n} items, {end}", path.len() as f32 * v)
            }
            (State::Elevator { queue }, Function::Elevator { capacity, .. }) => {
                format!("{name}: {:.1} m, carrying {}/{capacity}{linked}", m.placement.length_m, queue.len())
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
                    shipped.push(Cargo { position: m.placement.anchor.as_vec3() + Vec3::splat(0.5), mass_kg: kg });
                }
                contents.clear();
                *total = 0;
            }
        }
        self.credits += earned;
        (earned, shipped)
    }

    /// Mass held inside machines (drill buffers, elevator buckets, belt stacks, hoppers), one
    /// entry per machine. It still belongs to the moon until sold.
    pub fn cargo(&self, materials: &MaterialRegistry) -> Vec<Cargo> {
        let voxel = (self.rates.voxel_m as f64).powi(3);
        let kg = |material: MaterialId, voxels: f64| MassProfile::kg(voxel * voxels, materials.get(material).density);
        let mut out = Vec::new();
        for m in &self.machines {
            let mut mass = 0.0;
            let mut position = m.placement.anchor.as_vec3() + Vec3::splat(0.5);
            match &m.state {
                State::Drill { buffer, .. } => mass = buffer.iter().map(|&mat| kg(mat, 1.0)).sum(),
                State::Elevator { queue } => mass = queue.iter().map(|&(mat, _)| kg(mat, 1.0)).sum(),
                State::Hopper { contents, .. } => mass = contents.iter().map(|(&mat, &n)| kg(mat, n as f64)).sum(),
                State::Conveyor { items } => {
                    // Every item shows one voxel in the grid; the rest of its stack is cargo.
                    mass = items.iter().flatten().map(|it| kg(it.material, it.count.saturating_sub(1) as f64)).sum();
                    if let Some(spec) = m.placement.belt {
                        position = (spec.start + spec.end) * 0.5;
                    }
                }
                State::Generator => {}
            }
            if mass > 0.0 {
                out.push(Cargo { position, mass_kg: mass });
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

    /// Hands `item` from machine `from` to its linked output. Returns `true` if accepted.
    fn offer(&mut self, from: usize, item: Item) -> bool {
        let Some(target) = self.machines[from].output.and_then(|id| index_of(&self.machines, id)) else { return false };
        target != from && self.machines[target].accept(item, &self.rates, self.tick)
    }

    /// Advances all machines by one simulation tick.
    pub fn tick(&mut self, world: &mut World) {
        self.tick += 1;
        let tick = self.tick;
        for i in 0..self.machines.len() {
            match self.machines[i].placement.kind {
                MachineKind::Drill | MachineKind::FlyingDrill => self.tick_drill(world, i),
                MachineKind::GravityGenerator => {}
                MachineKind::Conveyor => {
                    if tick % BELT_PERIOD == 0 {
                        self.tick_belt(world, i);
                    }
                }
                MachineKind::Elevator => self.tick_elevator(world, i),
                MachineKind::Hopper => self.tick_hopper(world, i),
            }
        }
    }

    /// How much of its nominal grinding power a drill rig delivers where it stands.
    ///
    /// A ground rig leans on the rock with its own weight, so its output follows local gravity
    /// (artificial included); a hover rig is held up by thrusters and pays a fixed price.
    pub fn drill_efficiency(&self, world: &World, kind: MachineKind, anchor: IVec3) -> f32 {
        match kind {
            MachineKind::FlyingDrill => HOVER_DRILL_EFFICIENCY,
            _ => {
                let g = world.gravity_at(anchor.as_vec3() + Vec3::splat(0.5)).length();
                world.body().traction(g)
            }
        }
    }

    fn tick_drill(&mut self, world: &mut World, i: usize) {
        let efficiency = self.drill_efficiency(world, self.machines[i].placement.kind, self.machines[i].placement.anchor);
        {
            let m = &mut self.machines[i];
            if let (State::Drill { work, buffer, depth, status }, Function::Drill { bore, .. }) = (&mut m.state, &m.function) {
                let gain = self.rates.drill_work_per_tick * efficiency;
                drill_dig(world, &self.occupied, &self.rates, gain, bore, work, buffer, depth, status);
            }
        }
        if self.machines[i].output.is_some() {
            let item = match &self.machines[i].state {
                State::Drill { buffer, .. } => peek_item(buffer, self.rates.stack, |&m| Some(m)),
                _ => None,
            };
            if let Some(item) = item {
                if self.offer(i, item) {
                    if let State::Drill { buffer, .. } = &mut self.machines[i].state {
                        buffer.drain(..item.count as usize);
                    }
                }
            }
            return;
        }
        let m = &mut self.machines[i];
        if let (State::Drill { buffer, .. }, Function::Drill { port, .. }) = (&mut m.state, &m.function) {
            for &c in port {
                let Some(&mat) = buffer.front() else { break };
                if world.get(c) == AIR {
                    world.set(c, mat);
                    buffer.pop_front();
                }
            }
        }
    }

    /// Belt step: hand the end item to the sink (or spill it off an open end), advance items by
    /// one cell, pick up loose voxels that fell onto the ride line, then redraw items as carried
    /// voxels.
    fn tick_belt(&mut self, world: &mut World, i: usize) {
        let last = match &self.machines[i].state {
            State::Conveyor { items } => items.last().copied().flatten(),
            _ => None,
        };
        if let Some(item) = last {
            let remaining = if self.machines[i].output.is_some() {
                if self.offer(i, item) { 0 } else { item.count }
            } else {
                let spec = self.machines[i].placement.belt.expect("conveyor has a belt spec");
                spill(world, spec.end + spec.end_dir * 1.5, item)
            };
            if let State::Conveyor { items } = &mut self.machines[i].state {
                let slot = items.last_mut().expect("belt has cells");
                *slot = (remaining > 0).then_some(Item { material: item.material, count: remaining });
            }
        }
        let stack = self.rates.stack;
        let m = &mut self.machines[i];
        let (State::Conveyor { items }, Function::Conveyor { path }) = (&mut m.state, &m.function) else { return };
        for k in (0..items.len().saturating_sub(1)).rev() {
            if items[k].is_some() && items[k + 1].is_none() {
                items[k + 1] = items[k].take();
            }
        }
        for (k, &c) in path.iter().enumerate() {
            let here = world.get(c);
            if world.materials().is_granular(here) {
                let fits = match &mut items[k] {
                    slot @ None => {
                        *slot = Some(Item { material: here, count: 1 });
                        true
                    }
                    Some(it) if it.material == here && it.count < stack => {
                        it.count += 1;
                        true
                    }
                    _ => false,
                };
                if !fits {
                    continue;
                }
                world.set(c, AIR);
            }
            let shown = world.get(c);
            if shown == AIR || world.materials().get(shown).state == MaterialState::Carried {
                let want = items[k].map(|it| world.materials().carried(it.material)).unwrap_or(AIR);
                world.set(c, want);
            }
        }
    }

    fn tick_elevator(&mut self, world: &mut World, i: usize) {
        let tick = self.tick;
        if self.machines[i].output.is_some() {
            let item = match &self.machines[i].state {
                State::Elevator { queue } => {
                    peek_item(queue, self.rates.stack, |&(m, ready)| (ready <= tick).then_some(m))
                }
                _ => None,
            };
            if let Some(item) = item {
                if self.offer(i, item) {
                    if let State::Elevator { queue } = &mut self.machines[i].state {
                        queue.drain(..item.count as usize);
                    }
                }
            }
        }
        let suction = self.rates.suction_per_tick;
        let linked = self.machines[i].output.is_some();
        let m = &mut self.machines[i];
        let (State::Elevator { queue }, Function::Elevator { intake, port, travel_ticks, capacity }) = (&mut m.state, &m.function)
        else {
            return;
        };
        if !linked {
            for &c in port {
                match queue.front() {
                    Some(&(mat, ready)) if ready <= tick && world.get(c) == AIR => {
                        world.set(c, mat);
                        queue.pop_front();
                    }
                    _ => {}
                }
            }
        }
        let mut taken = 0;
        for &c in intake {
            if queue.len() >= *capacity || taken >= suction {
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

    fn tick_hopper(&mut self, world: &mut World, i: usize) {
        let capacity = self.rates.hopper_capacity;
        let m = &mut self.machines[i];
        let (State::Hopper { contents, total }, Function::Hopper { intake }) = (&mut m.state, &m.function) else { return };
        for &c in intake {
            if *total >= capacity {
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
}

/// Throws an item off an open belt end as loose voxels into empty cells around `at`, nearest
/// first; the granular automaton lets them fall and pile up. Returns the voxels that didn't fit.
fn spill(world: &mut World, at: Vec3, item: Item) -> u32 {
    let centre = at.floor().as_ivec3();
    let mut left = item.count;
    for r in 0..=2 {
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    let o = IVec3::new(x, y, z);
                    if left == 0 {
                        return 0;
                    }
                    if o.abs().max_element() != r {
                        continue;
                    }
                    if world.get(centre + o) == AIR && world.set(centre + o, item.material) {
                        left -= 1;
                    }
                }
            }
        }
    }
    left
}

/// Drill rig dig step: suck loose matter from the shallowest occupied layer of the bore,
/// otherwise grind the rock there.
#[allow(clippy::too_many_arguments)]
fn drill_dig(
    world: &mut World,
    occupied: &HashMap<IVec3, u32>,
    rates: &Rates,
    work_gain: f32,
    bore: &[Vec<IVec3>],
    work: &mut f32,
    buffer: &mut VecDeque<MaterialId>,
    depth: &mut usize,
    status: &mut DrillStatus,
) {
    *status = DrillStatus::Bottom;
    'layers: for (d, layer) in bore.iter().enumerate() {
        let mut any = false;
        let mut sucked = 0;
        let mut rock: Vec<IVec3> = Vec::new();
        for &c in layer {
            if occupied.contains_key(&c) {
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
            continue;
        }
        *depth = d + 1;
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
