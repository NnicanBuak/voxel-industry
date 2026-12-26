use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::{IVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::units::RAIL_SCALE;
use vi_core::{MaterialId, MaterialRegistry, MaterialState, AIR};
use vi_moon::{Cargo, MassProfile};
use vi_world::VoxelWorld;

use crate::mining::fracture_with_normal;
use crate::placement::{dominant_axis, ray_box_entry, PortPose};
use crate::progression::{CampaignProgress, ProgressionConfig};

mod rocket;
mod flat;
mod displace;
mod ground;
mod rigs;
pub use rigs::{BucketVisual, EXCAVATOR_BUCKET_COUNT, RigControl, RigPose, EXCAVATOR_INNER_RADIUS_M, EXCAVATOR_OUTER_RADIUS_M};
use rigs::{Rig, EXCAVATOR_DEPTH_M};

pub use flat::BuildSurface;

pub use ground::{MAX_AIR_FRACTION, MAX_BURIED_FRACTION};
pub use rocket::{QuotaRequirement, RocketPhase, RocketStatus, DECK_HEIGHT_M, FLIGHT_S, LAUNCH_MODEL_SCALE, PAD_RADIUS_M, PLANET_PROJECTOR_LOCAL, ROCKET_HALF_M, ROCKET_HEIGHT_M};

/// Legacy building cell edge, metres.
pub const BLOCK_M: f32 = LEGACY_BLOCK_M;
/// Edge of a drill's building cell, metres.
pub const LEGACY_BLOCK_M: f32 = 0.5;
/// Extra height autolift adds beyond the exact solution, metres.
pub const AUTOLIFT_MARGIN_M: f32 = 0.01;
/// Foundation module footprint and deck thickness, metres.
pub const PLATFORM_M: f32 = 5.0;
pub const PLATFORM_HEIGHT_M: f32 = 1.0;
/// Gap between the starting pad's deck underside and the crater floor under it, metres.
pub const PAD_GROUND_GAP_M: f32 = 0.1;
/// Footprint of the launch pad's Foundation, metres.
pub const PAD_PLATFORM_M: f32 = PLATFORM_M;
/// Highest a foundation's legs may reach above the ground or the foundation below, metres.
pub const PLATFORM_MAX_RISE_M: f32 = 10.0;
/// Longest leg a foundation may stand on, metres: the rise plus what a slope under its footprint adds.
pub const PLATFORM_MAX_LEG_M: f32 = PLATFORM_MAX_RISE_M + 5.0;
/// Edge of the square texture repeated over a foundation, metres.
const PLATFORM_GRID_M: f32 = 1.0;
/// Width of the border of a foundation's top face that aims at the neighbouring slot; the
/// square inside it aims at the slot on top, metres.
pub const PLATFORM_EDGE_M: f32 = 1.0;
const PLATFORM_POST_M: f32 = 0.2;
/// Offset of each leg's axis from the foundation centre along x and z, metres: the middle of
/// the corner cell of the deck's one-metre grid.
fn platform_leg_offset_m(edge_m: f32) -> f32 {
    (edge_m - PLATFORM_GRID_M) * 0.5
}

fn platform_leg_origins(length_m: f32) -> [Vec3; 4] {
    let corner = platform_leg_offset_m(platform_edge_m(length_m));
    [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
        .map(|(x, z)| Vec3::new(x * corner, 0.0, z * corner))
}

/// Footprint edge of a foundation whose `Placement::length_m` is `length_m`, metres.
pub fn platform_edge_m(length_m: f32) -> f32 {
    if length_m < 1.0 {
        return 10.0;
    }
    // Whole voxels, like every other building's bounds.
    let voxel = vi_core::units::WORLD_VOXEL_SIZE_M;
    (length_m / voxel).round() * voxel
}
/// Hydraulic sleeve under the deck: width and maximum length, metres.
const PLATFORM_SLEEVE_M: f32 = 0.5;
const PLATFORM_SLEEVE_LEN_M: f32 = 0.9;
/// Footpad at the bottom of a leg: width and thickness, metres.
const PLATFORM_PAD_M: f32 = 0.8;
const PLATFORM_PAD_THICKNESS_M: f32 = 0.15;
/// Scale of newly built ground-drill models relative to the source glTF.
pub const DRILL_MODEL_SCALE: f32 = 1.0;
/// Outside diameter of each circular cut. Allow for the moving drive, casing and voxel rounding.
pub const DRILL_BORE_M: f32 = 2.4;
/// Horizontal pivots of Drill_kop_L/R in drill.glb, in local metres.
pub const DRILL_HEAD_OFFSETS_M: [Vec3; 2] = [
    Vec3::new(0.002_414, 0.0, 2.442_906),
    Vec3::new(0.002_414, 0.0, -2.442_906),
];
const ENLARGED_DRILL_MODEL_SCALE: f32 = 0.75;
const PREVIOUS_DRILL_MODEL_SCALE: f32 = 0.5;
const DRILL_SOURCE_SIZE: Vec3 = Vec3::new(6.534, 13.886, 6.435);

fn drill_port_m(legacy: bool, model_scale: f32) -> f32 {
    if legacy { 0.75 } else { model_scale }
}

/// Round collision bounds outward to world voxels, retaining a centred output.
fn drill_size(scale: f32) -> Vec3 {
    let voxel = vi_core::units::WORLD_VOXEL_SIZE_M;
    let mut cells = (DRILL_SOURCE_SIZE * scale / voxel - Vec3::splat(1e-4)).ceil();
    if cells.z as i32 % 2 == 0 { cells.z += 1.0; }
    cells * voxel
}
/// Most blocks one dragged line builds.
pub const MAX_LINE_BLOCKS: usize = 64;
/// Outlet floor clearance, one world voxel.
const OUTPUT_FLOOR_M: f32 = vi_core::units::WORLD_VOXEL_SIZE_M;
/// Deepest a drill rig bores below its base, metres.
pub const DRILL_MAX_DEPTH_M: f32 = 48.0;
/// Rig limit; cheese (14) is reachable but slow.
pub const DRILL_MAX_HARDNESS: f32 = 20.0;
/// Drill grinding power: cubic metres of hardness-1 rock per second.
const DRILL_POWER_M3: f32 = 0.15;
/// Teeth kick chips up the bore before the auger catches them, m/s.
const DRILL_CHIP_SPEED_M_S: f32 = 1.5;
/// Loose matter the drill can suck up and push out of its port, m³/s.
const SUCTION_M3: f32 = 0.3;
/// Drill buffer, m³.
/// Most bore layers a rig clears in one tick, bounding its cost in soft rock.
const DRILL_LAYERS_PER_TICK: usize = 16;
/// Speed matter rides the auger up the casing to the spout, m/s. A deep rig keeps its
/// throughput but takes depth / speed to deliver its first grains.
const AUGER_LIFT_SPEED: f32 = 3.0;
/// Auger turns per second while it lifts.
const AUGER_TURNS_PER_S: f32 = 1.5;
/// Casing wall band at the edge of the bore, voxels.
const CASING_WALL_VOXELS: f32 = 1.5;
/// Spacing of the drawn auger blades and casing rings, metres.
const AUGER_BLADE_PITCH_M: f32 = 0.125;
const CASING_RING_PITCH_M: f32 = 0.5;
/// Thickness of the layer drills lay through their front face, metres.
const OUTPUT_LAYER_M: f32 = 0.15;
/// Simulation rate the machines are ticked at, Hz.
const TICK_HZ: f32 = 30.0;
/// How far outside a block face a voxel centre may lie and still count as the block's, voxels.
const SEAM_TOLERANCE: f32 = 0.02;
/// Voxel layers of a face a new building may share with flush neighbours: the seam; anything
/// deeper is a real intersection.
const SEAM_LAYERS: f32 = 1.5;
/// Build time of the smallest player building, seconds.
const BUILD_SECONDS_MIN: f32 = 1.5;
/// Build time of the largest player building, seconds.
const BUILD_SECONDS_MAX: f32 = 3.0;
/// Placement volume that builds in [`BUILD_SECONDS_MIN`] or faster, m³.
const BUILD_VOLUME_MIN_M3: f32 = 10.0;
/// Placement volume that builds in [`BUILD_SECONDS_MAX`] or slower, m³.
const BUILD_VOLUME_MAX_M3: f32 = 100.0;
/// Extra wait of each next building in a placed row, simulation ticks (a build wave).
pub(crate) const BUILD_LINE_STAGGER_TICKS: u32 = 6;

/// Build duration in simulation ticks: log-interpolated by placement volume between
/// [`BUILD_SECONDS_MIN`] and [`BUILD_SECONDS_MAX`].
pub fn build_ticks_for(kind: MachineKind, length_m: f32) -> u32 {
    let size = kind.size_m(length_m);
    let volume = (size.x * size.y * size.z).max(BUILD_VOLUME_MIN_M3);
    let t = (volume / BUILD_VOLUME_MIN_M3).ln() / (BUILD_VOLUME_MAX_M3 / BUILD_VOLUME_MIN_M3).ln();
    let seconds = BUILD_SECONDS_MIN + (BUILD_SECONDS_MAX - BUILD_SECONDS_MIN) * t.clamp(0.0, 1.0);
    (seconds * TICK_HZ).round() as u32
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum MachineKind {
    /// Bores a square shaft under itself, shattering rock and sucking up the loose matter;
    /// lays it out through its front face onto the block in front, and stops when that is full.
    Drill,
    /// Cargo rocket on its launch pad: accepts cargo through its inventory UI and flies
    /// it off for sale once the quota is aboard. Built with the world, not by the player, and
    /// cannot be removed.
    Rocket,
    Container,
    /// Compresses three loose voxels into one dense voxel.
    Compressor,
    /// A foundation with four independently sized legs.
    Platform,
    /// The starting lander doubles as the cargo ship once it touches down.
    CargoCapsule,
    Excavator,
    TunnelDrill,
    Crusher,
    Collector,
    MiniExcavator,
}

impl MachineKind {
    /// Dimensions of the placement volume in local metres.
    pub fn size_m(self, height_m: f32) -> Vec3 {
        match self {
            Self::Drill => drill_size(DRILL_MODEL_SCALE),
            Self::Platform => Vec3::new(platform_edge_m(height_m), PLATFORM_HEIGHT_M, platform_edge_m(height_m)),
            Self::Container => Vec3::new(2.0, 2.0, 5.0),
            Self::Compressor => Vec3::new(2.6, 3.0, 3.9),
            Self::Rocket => Vec3::new(2.0 * ROCKET_HALF_M, ROCKET_HEIGHT_M, 2.0 * ROCKET_HALF_M),
            Self::CargoCapsule => Vec3::new(2.6, 2.8, 3.0),
            // The excavator's rotating arm sweeps outside its stationary chassis.
            Self::Excavator | Self::MiniExcavator => {
                // Only the reservation rounds outward. The mesh and arm keep their exact scale.
                let voxel = vi_core::units::WORLD_VOXEL_SIZE_M;
                let size = Vec3::new(17.0, 39.0, 19.0) * self.excavator_scale();
                (size / voxel).ceil() * voxel
            }
            Self::TunnelDrill => Vec3::new(2.6, 2.5, 11.2),
            Self::Crusher => Vec3::new(5.3, 3.0, 6.0),
            Self::Collector => Vec3::new(6.6, 6.0, 6.5),
        }
    }
    pub const ALL: [MachineKind; 10] = [
        MachineKind::Platform,
        MachineKind::Drill,
        MachineKind::Rocket,
        MachineKind::Container,
        MachineKind::Compressor,
        MachineKind::Excavator,
        MachineKind::TunnelDrill,
        MachineKind::Crusher,
        MachineKind::Collector,
        MachineKind::MiniExcavator,
    ];

    fn is_rig(self) -> bool {
        self.is_excavator() || matches!(self, Self::TunnelDrill | Self::Crusher | Self::Collector)
    }

    pub fn is_excavator(self) -> bool {
        matches!(self, Self::Excavator | Self::MiniExcavator)
    }

    /// Scale of the excavator's shared authored GLB and tooling dimensions.
    pub const TUNNEL_DRILL_SCALE: f32 = 2.5 / 19.8;

    pub fn excavator_scale(self) -> f32 {
        match self {
            Self::Excavator => 0.5,
            Self::MiniExcavator => 0.25,
            _ => 1.0,
        }
    }

    /// Whether this kind bores down like a drill rig.
    pub fn is_drill(self) -> bool {
        self == MachineKind::Drill
    }

    /// Never ticked and never counted against the machine budget.
    pub fn is_passive(self) -> bool {
        self == MachineKind::Platform
    }

    fn is_cargo_ship(self) -> bool {
        matches!(self, Self::Rocket | Self::CargoCapsule)
    }

    /// Foundations are structural and may cross other buildings.
    pub fn clearance(self) -> Clearance {
        match self {
            Self::Platform => Clearance::Soft,
            _ => Clearance::Hard,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            MachineKind::Drill => "Drill rig",
            MachineKind::Rocket => "Cargo rocket",
            MachineKind::CargoCapsule => "Cargo capsule",
            MachineKind::Platform => "Foundation",
            MachineKind::Container => "Container",
            MachineKind::Compressor => "Compressor",
            MachineKind::Excavator => "Экскаватор",
            MachineKind::MiniExcavator => "Мини-экскаватор",
            MachineKind::TunnelDrill => "Тоннельная дрель",
            MachineKind::Crusher => "Дробитель",
            MachineKind::Collector => "Собиратель",
        }
    }

    /// Default `length_m` for [`Placement`]: foundation edge or rocket height.
    pub fn default_length_m(self) -> f32 {
        match self {
            MachineKind::Platform => PLATFORM_M,
            MachineKind::Rocket => ROCKET_HEIGHT_M,
            _ => BLOCK_M,
        }
    }
}

/// Where and how a machine is built.
///
/// Position and orientation are free: buildings are not aligned to the planet's voxel grid.
/// A building is one [`BLOCK_M`] block in machine-local metres (x right, y up, z forward;
/// x and z in ±half a block, y from 0 at `origin` up). The planet only receives an invisible
/// hull of the block, for physics and shadows.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Placement {
    pub kind: MachineKind,
    /// Centre of the block's bottom face, world voxel coordinates.
    pub origin: Vec3,
    /// Local-to-world orientation.
    pub rotation: Quat,
    /// Foundation edge length, metres; ignored by other kinds.
    pub length_m: f32,
}

impl Placement {
    pub fn new(kind: MachineKind, origin: Vec3, rotation: Quat) -> Self {
        Self { kind, origin, rotation, length_m: kind.default_length_m() }
    }
}

/// Dynamic rig state used by the shared machine-model renderer.
#[derive(Clone, Copy, Debug)]
pub struct DrillModelPose {
    pub legacy: bool,
    pub depth_m: f32,
    pub scale: f32,
}

/// Which part of the launch site a model placement is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SiteModelPose {
    /// The cargo rocket; `altitude_m` is its height over the pad, `None` while out of sight.
    Rocket { altitude_m: Option<f32> },
    Capsule { altitude_m: Option<f32>, openness: f32 },
}

/// A machine placement with optional animated rig state.
#[derive(Clone, Copy, Debug)]
pub struct MachineModelPlacement {
    pub rig: Option<RigPose>,
    pub placement: Placement,
    pub drill: Option<DrillModelPose>,
    /// Local origins in metres and the saved reach of each foundation leg.
    pub platform_legs: Option<[(Vec3, f32); 4]>,
    pub site: Option<SiteModelPose>,
    /// Construction progress 0..1 including the part of the current tick elapsed; `None` once built.
    pub build: Option<f32>,
}

/// A building under construction, for particles and effects.
#[derive(Clone, Copy, Debug)]
pub struct BuildingInProgress {
    pub id: u32,
    /// Centre of the placement volume, world voxels.
    pub center: Vec3,
    /// Local-to-world orientation of the placement.
    pub rotation: Quat,
    /// Placement volume dimensions in local metres.
    pub size_m: Vec3,
    /// Construction progress 0..1.
    pub progress: f32,
}

/// A straight horizontal row of buildings laid out from one block.
#[derive(Clone, Copy, Debug)]
pub struct LineSpec {
    pub kind: MachineKind,
    /// Origin and orientation of the first block.
    pub origin: Vec3,
    pub rotation: Quat,
    /// Unit step between blocks along one of the first block's local axes.
    pub step: IVec3,
    /// Blocks in the row, at least 1.
    pub count: usize,
    /// Optional row height, metres.
    pub height_m: f32,
}

/// Oriented box in world voxel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Obb {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
}

/// Slot for a new foundation chosen by [`MachineSystem::platform_aim`].
#[derive(Clone, Copy, Debug)]
pub struct PlatformAim {
    /// Bottom centre of the new foundation, world voxels.
    pub origin: Vec3,
    pub rotation: Quat,
    /// Bottom centre of the aimed foundation.
    pub anchor: Vec3,
    /// The new foundation stands on the aimed one rather than beside it.
    pub stacked: bool,
    /// Local unit direction of the aimed edge.
    pub edge: Vec3,
    /// Footprint edge of the aimed foundation, metres.
    pub edge_m: f32,
}

/// A box to draw: building blocks and their moving parts.
#[derive(Clone, Copy, Debug)]
pub struct Visual {
    pub obb: Obb,
    pub material: MaterialId,
    /// Edge of the block grid drawn on its faces, voxels; 0 for plain boxes.
    pub block: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Building bodies are orange (`Frame`); `Dark` is for details on them.
enum Paint {
    Frame,
    Dark,
    Glow,
}

/// Box in machine-local metres.
#[derive(Clone, Copy, Debug)]
struct Part {
    min: Vec3,
    max: Vec3,
    paint: Paint,
    /// Draw the block grid on its faces.
    grid: bool,
}

fn part(min: [f32; 3], max: [f32; 3], paint: Paint) -> Part {
    Part { min: Vec3::from_array(min), max: Vec3::from_array(max), paint, grid: false }
}

fn block_part(min: [f32; 3], max: [f32; 3], paint: Paint) -> Part {
    Part { grid: true, ..part(min, max, paint) }
}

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

    fn obb(self, min: Vec3, max: Vec3) -> Obb {
        Obb { center: self.to_world((min + max) * 0.5), half_extents: (max - min) * 0.5 * self.scale, rotation: self.rotation }
    }

    /// Voxels whose centres lie inside a local box, not in `exclude`, ordered by `key` of their
    /// local centre (ascending).
    fn cells(self, min: Vec3, max: Vec3, exclude: &HashSet<IVec3>, key: impl Fn(Vec3) -> f32) -> Vec<IVec3> {
        let mut cells: Vec<(f32, IVec3)> = obb_cells(&self.obb(min, max))
            .into_iter()
            .filter(|c| !exclude.contains(c))
            .map(|c| (key(self.to_local(c.as_vec3() + Vec3::splat(0.5))), c))
            .collect();
        cells.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| (a.1.x, a.1.y, a.1.z).cmp(&(b.1.x, b.1.y, b.1.z))));
        // determinism: ok — a sorted Vec, not a hash collection
        cells.into_iter().map(|(_, c)| c).collect()
    }
}

/// Voxels whose centres lie inside an oriented box or within a hair of its faces. Two blocks of
/// one grid evaluate a shared face with independent f32 noise (world coordinates reach 10⁴
/// voxels, where f32 resolves ~0.002), so an exact rule would leave random one-voxel holes in
/// seams that sand drains through. The tolerance turns those into shared cells instead: the
/// first building keeps them.
fn obb_cells(obb: &Obb) -> Vec<IVec3> {
    iter_obb_cells(obb).collect()
}

fn iter_obb_cells(obb: &Obb) -> impl Iterator<Item = IVec3> + use<> {
    let half = obb.half_extents;
    let reach = (obb.rotation * Vec3::new(half.x, 0.0, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, half.y, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, 0.0, half.z)).abs();
    let lo = (obb.center - reach).floor().as_ivec3();
    let hi = (obb.center + reach).floor().as_ivec3();
    let inv = obb.rotation.inverse();
    let center = obb.center;
    let eps = Vec3::splat(SEAM_TOLERANCE);
    (lo.z..=hi.z).flat_map(move |z| (lo.y..=hi.y).flat_map(move |y| {
        (lo.x..=hi.x).filter_map(move |x| {
            let cell = IVec3::new(x, y, z);
            let local = inv * (cell.as_vec3() + Vec3::splat(0.5) - center);
            local.abs().cmple(half + eps).all().then_some(cell)
        })
    }))
}


#[derive(Clone)]
struct Palette {
    frame: MaterialId,
    dark: MaterialId,
    light: MaterialId,

    glow: MaterialId,
    hull: MaterialId,
    spark: MaterialId,
}

impl Palette {
    fn material(&self, paint: Paint) -> MaterialId {
        match paint {
            Paint::Frame => self.frame,
            Paint::Dark => self.dark,
            Paint::Glow => self.glow,
        }
    }
}

struct Layout {
    /// Invisible hull cells written into the planet.
    hull: Vec<IVec3>,
    /// Terrain excavated at construction (loose matter stays).
    clear: Vec<IVec3>,
    visuals: Vec<Visual>,
    function: Function,
}

enum Function {
    Drill {
        bore: DrillBore,
    },

    Rocket,
    /// Nothing to do: a plain block.
    Passive,
}

#[derive(Clone, Serialize, Deserialize)]
enum State {
    Drill {
        work: f32,
        /// Matter at the top of the casing waiting for room in the port.
        buffer: VecDeque<MaterialId>,
        depth: usize,
        front: usize,
        /// Cells of the layer being dug; `true` marks the casing wall band.
        layer: Vec<(IVec3, bool)>,
        status: DrillStatus,
        /// Matter riding the auger, oldest first.
        lift: VecDeque<LiftBatch>,
        lift_held: usize,
        /// Ticks the auger has turned; stops while the top is backed up.
        clock: u64,
        turning: bool,
    },

    Rocket(rocket::Rocket),
    Passive,

    Storage(BTreeMap<MaterialId, u32>),
    Compressor { input: BTreeMap<MaterialId, u32>, output: BTreeMap<MaterialId, u32>, progress: u32 },
    Platform { supports: [f32; 4] },
    Rig(Rig),
}

/// Grains of one material dug in one tick from one layer, reaching the top at `arrival`
/// (auger clock ticks).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct LiftBatch {
    arrival: u64,
    material: MaterialId,
    count: u32,
}

/// What a drill rig is doing, for the HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrillStatus {
    Drilling,
    /// Buffer full while the output in front is full or covered: digging waits.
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
    /// Old saves retain their original small drill hull and outlet.
    legacy_drill: bool,
    drill_scale: f32,
    bricks: Arc<[IVec3]>,
    visuals: Arc<[Visual]>,
    function: Arc<Function>,
    state: State,
    last_served: u64,
    /// Part of the launch site: the player cannot remove it.
    fixed: bool,
    /// Credits actually paid by the player; scenario and launch-site objects stay at zero.
    paid_cost: f64,
    /// Simulation ticks until the building starts working; 0 when built.
    build_ticks_left: u32,
    /// Full build duration in ticks, for progress.
    build_ticks_total: u32,
}

impl Machine {
    /// Construction progress 0..1 (`alpha` is the part of the current tick elapsed), `None`
    /// once built. A row's stagger delay holds it at 0.
    fn build_progress(&self, alpha: f32) -> Option<f32> {
        if self.build_ticks_left == 0 { return None; }
        let total = self.build_ticks_total.max(1) as f32;
        let done = total - self.build_ticks_left as f32 + alpha.clamp(0.0, 1.0);
        Some((done / total).clamp(0.0, 1.0))
    }
}

/// One machine as a save file keeps it; its layout is rebuilt from the placement.
#[derive(Clone, Serialize, Deserialize)]
struct MachineSave {
    id: u32,
    placement: Placement,
    bricks: Vec<IVec3>,
    state: State,
    last_served: u64,
    fixed: bool,
    paid_cost: f64,
    /// Absent in old saves: those buildings count as built.
    #[serde(default)]
    build_ticks_left: u32,
    #[serde(default)]
    build_ticks_total: u32,
}

/// Owners of one 8³ brick of hull cells: a single id or 512 per-voxel ids.
#[derive(Clone, Serialize, Deserialize)]
enum OwnersSave {
    Uniform(u32),
    Dense(Vec<u32>),
}

/// Everything a save file keeps of a [`MachineSystem`] except the campaign, which belongs to
/// the progression module and is saved by the caller. The hull cells themselves are part of
/// the saved voxels; occupancy is stored as is, so seams keep their original owners.
#[derive(Clone, Serialize, Deserialize)]
pub struct MachinesSave {
    machines: Vec<MachineSave>,
    occupancy: Vec<(IVec3, OwnersSave)>,
    next_id: u32,
    tick: u64,
    generator_revision: u64,
    credits: f64,
    quota_materials: Vec<(u32, MaterialId, u32)>,
}

/// Ownership follows the world's 8³ bricks. Solid interiors use one owner id per brick;
/// only boundary bricks need per-voxel ids. Snapshots share those boundary arrays.
#[derive(Clone, Default)]
struct Occupancy {
    bricks: HashMap<IVec3, Owners>,
    /// Unique per mutation across all systems, so a cached query can tell whether the map it
    /// read is still the one it sees (see [`MachineSystem::occupancy_revision`]).
    revision: u64,
}

fn next_occupancy_revision() -> u64 {
    static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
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
        self.revision = next_occupancy_revision();
        let (brick, voxel) = Self::address(cell);
        let owners = self.bricks.entry(brick).or_insert(Owners::Uniform(0));
        if let Owners::Uniform(owner) = owners {
            if *owner == value {
                return;
            }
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
    heads: Vec<Vec3>,
    transform: Xform,
    /// Cross-section samples; `true` for the wall band that becomes casing.
    samples: Vec<(Vec3, bool)>,
    layers: usize,
}

impl DrillBore {
    /// Cells of one layer, each once; a cell hit by any wall sample is wall, so the casing
    /// stays closed where the layer is off the lattice.
    fn layer(&self, depth: usize, voxel_m: f32) -> Vec<(IVec3, bool)> {
        let mut seen: HashMap<IVec3, usize> = HashMap::new();
        let mut out: Vec<(IVec3, bool)> = Vec::new();
        let y = -(depth as f32 + 0.5) * voxel_m;
        for &(sample, wall) in &self.samples {
            let cell = (self.transform.to_world(sample + Vec3::Y * y)).floor().as_ivec3();
            match seen.entry(cell) {
                std::collections::hash_map::Entry::Occupied(e) => out[*e.get()].1 |= wall,
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(out.len());
                    out.push((cell, wall));
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct MachineInventory {
    pub id: u32,
    pub kind: MachineKind,
    pub input: BTreeMap<MaterialId, u32>,
    pub output: BTreeMap<MaterialId, u32>,
    pub capacity: u32,
    pub read_only: bool,
}

/// Direction of material flow through a building connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortKind {
    /// Carries away what the building produces.
    Output,
    /// Delivers material into the building.
    Input,
}

/// Building connection pose, oriented along material flow.
#[derive(Clone, Copy, Debug)]
pub struct Port {
    pub machine: u32,
    pub kind: PortKind,
    pub pose: PortPose,
}

/// How a building treats the volumes of other buildings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clearance {
    /// May intersect other buildings; the ghost only warns.
    Soft,
    /// Functional building: its voxels may not intersect other hard volumes.
    Hard,
}

/// Why a placement was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceError {
    OutOfWorld,
    Overlap,
    /// More of the building would sink into the terrain than [`MAX_BURIED_FRACTION`] allows.
    TooMuchTerrain,
    /// More of the base would hang over air than [`MAX_AIR_FRACTION`] allows.
    TooMuchAir,
    Locked,
    InsufficientCredits,
    NoFoundation,
    /// A drill needs the moon's surface under it, not a foundation.
    OnFoundation,
}

/// Per-voxel rates derived from the metric constants and the voxel size.
#[derive(Clone)]
struct Rates {
    voxel_m: f32,
    drill_work_per_tick: f32,
    suction_per_tick: usize,

}

/// All player-built machines and the money they earned.
#[derive(Clone)]
pub struct MachineSystem {
    palette: Palette,
    rates: Rates,
    machines: Vec<Machine>,
    rails: crate::rail::RailSystem,
    occupied: Arc<Occupancy>,
    next_id: u32,
    tick: u64,
    /// Kept in save data for compatibility with older saves.
    generator_revision: u64,
    /// Credits from sold material.
    pub credits: f64,
    progression: ProgressionConfig,
    campaign: CampaignProgress,
    quota_materials: Vec<(u32, MaterialId, u32)>,
    compressed_for: [MaterialId; 256],
    pub stats: MachineStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MachineStats {
    pub processed: usize,
    pub deferred: usize,
    pub tick_ms: f32,
}

/// Work limit for active machines per tick. Counted in machines, never in time, so the set of
/// machines served depends only on the world, the focus and the machines' own logical ages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineBudget {
    pub max_machines: usize,
}

/// Whether a machine's hull is written into the world as voxels. Modelled bodies and the
/// launch site (rocket and pad) keep ownership of their cells but collide through boxes.
fn voxel_hull(kind: MachineKind) -> bool {
    !(matches!(kind, MachineKind::Drill | MachineKind::Compressor | MachineKind::Container) || kind.is_cargo_ship() || kind.is_rig())
}

/// Blocks in a placement's column.
fn column_blocks(p: &Placement) -> i32 {
    match p.kind {
        MachineKind::Rocket => (ROCKET_HEIGHT_M / LEGACY_BLOCK_M).round() as i32,
        _ => 1,
    }
}

/// Half the width of a building's footprint, metres.
fn footprint_half(p: &Placement) -> f32 {
    if p.kind == MachineKind::Rocket {
        ROCKET_HALF_M
    } else if p.kind == MachineKind::CargoCapsule {
        p.kind.size_m(p.length_m).x * 0.5
    } else if p.kind == MachineKind::Platform {
        platform_edge_m(p.length_m) * 0.5
    } else {
        BLOCK_M * 0.5
    }
}

impl MachineSystem {
    pub fn new(materials: &MaterialRegistry) -> Result<Self> {
        let voxel_size_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let voxel_volume = voxel_size_m.powi(3);
        let progression = ProgressionConfig::load_default()?;
        let quota_materials = progression.quotas.iter().filter_map(|rule| {
            materials.id(&rule.material).map(|material| (rule.starts_at, material, rule.initial_voxels))
        }).collect();
        let campaign = CampaignProgress::default();
        Ok(Self {
            palette: Palette {
                frame: materials.require("machine_frame")?,
                dark: materials.require("machine_dark")?,
                light: materials.require("machine_light")?,

                glow: materials.require("glow")?,
                hull: materials.require("machine_hull")?,
                spark: materials.require("spark")?,
            },
            rates: Rates {
                voxel_m: voxel_size_m,
                drill_work_per_tick: DRILL_POWER_M3 / TICK_HZ / voxel_volume,
                suction_per_tick: ((SUCTION_M3 / TICK_HZ / voxel_volume) as usize).max(1),

            },
            machines: Vec::new(),
            rails: crate::rail::RailSystem::default(),
            occupied: Arc::new(Occupancy::default()),
            next_id: 1,
            tick: 0,
            generator_revision: 0,
            credits: 100.0,
            progression,
            campaign,
            quota_materials,
            compressed_for: std::array::from_fn(|id| materials.compressed(id as u8).unwrap_or(AIR)),
            stats: MachineStats::default(),
        })
    }

    /// Nearby operating machines, attenuated by distance in metres.
    pub fn vibration_level(&self, listener: Vec3, voxel_m: f32) -> f32 {
        let mut drill = 0.0_f32;
        for machine in &self.machines {
            let distance = machine.placement.origin.distance(listener) * voxel_m;
            let gain = 1.0 / (1.0 + (distance / 8.0).powi(2));
            if machine.build_ticks_left > 0 { continue; }
            match &machine.state {
                State::Drill { turning: true, .. } => drill += gain,

                _ => {}
            }
        }
        drill.min(1.0)
    }

    /// Closest audible source of each machine family, for directional sound captions.
    pub fn vibration_origins(&self, listener: Vec3) -> [Option<Vec3>; 1] {
        let mut origins = [None; 1];
        let mut distances = [f32::INFINITY; 1];
        for machine in &self.machines {
            if machine.build_ticks_left > 0 { continue; }
            let family = match machine.state {
                State::Drill { turning: true, .. } => 0,

                _ => continue,
            };
            let origin = machine.placement.origin;
            let distance = origin.distance_squared(listener);
            if distance < distances[family] {
                distances[family] = distance;
                origins[family] = Some(origin);
            }
        }
        origins
    }

    pub fn count(&self) -> usize {
        self.machines.len()
    }

    /// State for a save file; see [`MachinesSave`].
    /// Canonical state: hash-map and hash-set order never reaches the result, so equal states
    /// serialize to equal bytes.
    pub fn save_state(&self) -> MachinesSave {
        let mut occupancy: Vec<(IVec3, OwnersSave)> = self.occupied.bricks.iter().map(|(&brick, owners)| (brick, match owners {
            Owners::Uniform(id) => OwnersSave::Uniform(*id),
            Owners::Dense(ids) => OwnersSave::Dense(ids.to_vec()),
        })).collect();
        occupancy.sort_unstable_by_key(|(brick, _)| (brick.x, brick.y, brick.z));
        MachinesSave {
            machines: self.machines.iter().map(|m| {
                let mut bricks = m.bricks.to_vec();
                bricks.sort_unstable_by_key(|b| (b.x, b.y, b.z));
                MachineSave {
                    id: m.id,
                    placement: m.placement,
                    bricks,
                    state: m.state.clone(),
                    last_served: m.last_served,
                    fixed: m.fixed,
                    paid_cost: m.paid_cost,
                    build_ticks_left: m.build_ticks_left,
                    build_ticks_total: m.build_ticks_total,
                }
            }).collect(),
            occupancy,
            next_id: self.next_id,
            tick: self.tick,
            generator_revision: self.generator_revision,
            credits: self.credits,
            quota_materials: self.quota_materials.clone(),
        }
    }

    /// Replaces saved machines. Saved world voxels already
    /// hold the hulls. Advance the generator revision to refresh gravity sources.
    pub fn restore_state(&mut self, world: &mut VoxelWorld, save: MachinesSave) {
        let mut site_hulls = Vec::new();
        self.machines = save.machines.into_iter().map(|mut m| {
            let legacy_drill = m.placement.kind == MachineKind::Drill && m.bricks.len() <= 27;
            let drill_scale = if m.placement.kind == MachineKind::Drill && !legacy_drill {
                let saved: HashSet<_> = m.bricks.iter().copied().collect();
                let x = Xform::new(&m.placement, self.rates.voxel_m);
                let mismatch = |scale: f32| {
                    let size = drill_size(scale);
                    let lo = Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5);
                    let hi = Vec3::new(size.x * 0.5, size.y, size.z * 0.5);
                    let expected: HashSet<_> = obb_cells(&x.obb(lo, hi)).into_iter().map(|c| Occupancy::address(c).0).collect();
                    saved.symmetric_difference(&expected).count()
                };
                [DRILL_MODEL_SCALE, PREVIOUS_DRILL_MODEL_SCALE, ENLARGED_DRILL_MODEL_SCALE]
                    .into_iter().min_by_key(|&scale| mismatch(scale)).unwrap()
            } else { DRILL_MODEL_SCALE };
            let mut layout = self.layout_with_legacy(&m.placement, legacy_drill, drill_scale, !m.placement.kind.is_rig());
            // A saved partial layer can contain cells from the former central shaft.
            if let (State::Drill { front, layer, .. }, Function::Drill { bore }) = (&mut m.state, &layout.function) {
                if !layer.is_empty() { *layer = bore.layer(*front, self.rates.voxel_m); }
            }
            if let State::Platform { supports } = &m.state {
                self.add_platform_supports(world, &m.placement, *supports, &mut layout);
            }
            if m.placement.kind.is_cargo_ship() {
                site_hulls.push((m.id, layout.hull.clone()));
            }
            Machine {
                id: m.id,
                placement: m.placement,
                legacy_drill,
                drill_scale,
                bricks: Arc::from(m.bricks),
                visuals: Arc::from(layout.visuals),
                function: Arc::new(layout.function),
                state: match m.state {
                    State::Rig(mut rig) => {
                        rig.restore_authored_geometry(m.placement.kind);
                        State::Rig(rig)
                    }
                    state => state,
                },
                last_served: m.last_served,
                fixed: m.fixed,
                paid_cost: m.paid_cost,
                build_ticks_left: m.build_ticks_left,
                build_ticks_total: m.build_ticks_total,
            }
        }).collect();
        let mut occupied = Occupancy::default();
        for (brick, owners) in save.occupancy {
            let owners = match owners {
                OwnersSave::Uniform(id) => Owners::Uniform(id),
                OwnersSave::Dense(ids) => match <[u32; 512]>::try_from(ids) {
                    Ok(ids) => Owners::Dense(Arc::new(ids)),
                    Err(_) => continue,
                },
            };
            occupied.bricks.insert(brick, owners);
        }
        occupied.revision = next_occupancy_revision();
        self.occupied = Arc::new(occupied);
        // Old saves stored voxel collision geometry for these models. Keep ownership for
        // placement and interaction while removing the obsolete world geometry.
        for machine in self.machines.iter().filter(|m| !voxel_hull(m.placement.kind) && !m.placement.kind.is_rig()) {
            if machine.placement.kind == MachineKind::Drill {
                let height = if machine.legacy_drill { LEGACY_BLOCK_M } else { drill_size(machine.drill_scale).y };
                let center = Xform::new(&machine.placement, self.rates.voxel_m).to_world(Vec3::Y * (height * 0.5));
                if world.get(center.floor().as_ivec3()) != self.palette.hull { continue; }
            }
            // determinism: ok — Vec of bricks; clearing distinct cells does not depend on order
            for &brick in machine.bricks.iter() {
                for z in 0..8 { for y in 0..8 { for x in 0..8 {
                    let cell = brick * 8 + IVec3::new(x, y, z);
                    if self.occupied.get(&cell) == Some(&machine.id) && world.get(cell) == self.palette.hull {
                        world.set(cell, AIR);
                    }
                } } }
            }
        }
        // Rebuild model ownership from current dimensions, including saves made at scale 0.6.
        // Preserve cells belonging to neighbouring player buildings.
        for (id, hull) in site_hulls {
            let machine = self.machines.iter_mut().find(|m| m.id == id).unwrap();
            let occupied = Arc::make_mut(&mut self.occupied);
            let mut dirty = HashSet::new();
            // determinism: ok — Vec of bricks; removing distinct cells does not depend on order
            for &brick in machine.bricks.iter() {
                for z in 0..8 { for y in 0..8 { for x in 0..8 {
                    let cell = brick * 8 + IVec3::new(x, y, z);
                    if occupied.get(&cell) == Some(&id) { occupied.remove(&cell); dirty.insert(brick); }
                } } }
            }
            let mut bricks = HashSet::new();
            // determinism: ok — a Vec of hull cells; each cell is handled independently
            for cell in hull {
                if world.in_bounds(cell) && world.get(cell) == AIR && !occupied.contains_key(&cell) {
                    occupied.insert(cell, id);
                    let brick = Occupancy::address(cell).0;
                    bricks.insert(brick);
                    dirty.insert(brick);
                }
            }
            // determinism: ok — compacting distinct bricks does not depend on order
            for brick in dirty { occupied.compact(brick); }
            machine.bricks = Arc::from(sorted_cells(bricks));
        }
        self.restore_authored_hulls(world);
        self.next_id = save.next_id.max(self.machines.iter().map(|m| m.id + 1).max().unwrap_or(1));
        self.tick = save.tick;
        self.generator_revision = save.generator_revision.max(self.generator_revision) + 1;
        self.credits = save.credits;
        for machine in &mut self.machines {
            if let State::Rocket(rocket) = &mut machine.state {
                self.credits += rocket.restore_for_trading(self.tick);
            }
        }
        if !save.quota_materials.is_empty() {
            self.quota_materials = save.quota_materials;
        }
    }

    fn restore_authored_hulls(&mut self, world: &mut VoxelWorld) {
        let occupied = Arc::make_mut(&mut self.occupied);
        for machine in &mut self.machines {
            let p = &machine.placement;
            let (lo, hi) = Self::column(p);
            let transform = Xform::new(p, self.rates.voxel_m);
            let bounds = transform.obb(lo, hi);
            if matches!(p.kind, MachineKind::Container | MachineKind::Compressor | MachineKind::Excavator | MachineKind::TunnelDrill) {
                    // These bodies are smaller than some previous saves' volumes.
                    let mut keys = Vec::with_capacity(machine.bricks.len());
                    let inverse = bounds.rotation.inverse();
                    // determinism: ok — the saved brick list is canonical and each edit is independent
                    for &key in machine.bricks.iter() {
                        for z in 0..8 { for y in 0..8 { for x in 0..8 {
                            let cell = key * 8 + IVec3::new(x, y, z);
                            if occupied.get(&cell) != Some(&machine.id) { continue; }
                            let local = inverse * (cell.as_vec3() + Vec3::splat(0.5) - bounds.center);
                            if local.abs().cmpgt(bounds.half_extents + Vec3::splat(SEAM_TOLERANCE)).any() {
                                occupied.remove(&cell);
                                if voxel_hull(p.kind) && world.get(cell) == self.palette.hull {
                                    world.set(cell, AIR);
                                }
                            }
                        } } }
                        occupied.compact(key);
                        if occupied.bricks.get(&key).is_some_and(|owners| match owners {
                            Owners::Uniform(id) => *id == machine.id,
                            Owners::Dense(ids) => ids.contains(&machine.id),
                        }) {
                            keys.push(key);
                        }
                    }
                    machine.bricks = Arc::from(keys);
            }
            match p.kind {
                kind if kind.is_rig() && kind != MachineKind::MiniExcavator => {
                    let old = match kind {
                        MachineKind::Excavator => Vec3::new(3.4, 7.8, 3.8),
                        MachineKind::TunnelDrill => Vec3::new(3.1, 3.1, 13.4),
                        MachineKind::Crusher => Vec3::new(2.7, 1.5, 3.0),
                        MachineKind::Collector => Vec3::new(3.3, 3.0, 3.3),
                        _ => unreachable!(),
                    };
                    let center = Vec3::Y * old.y * 0.5;
                    let half = old * 0.5 + Vec3::splat(self.rates.voxel_m * 7.0);
                    if machine.bricks.iter().any(|key| {
                        let brick_center = (*key * 8).as_vec3() + Vec3::splat(4.0);
                        (transform.to_local(brick_center) - center).abs().cmpgt(half).any()
                    }) {
                        continue;
                    }
                    let mut keys: HashSet<_> = machine.bricks.iter().copied().collect();
                    for cell in iter_obb_cells(&bounds) {
                        if world.in_bounds(cell) && world.get(cell) == AIR && !occupied.contains_key(&cell) {
                            occupied.insert(cell, machine.id);
                            keys.insert(Occupancy::address(cell).0);
                        }
                    }
                    // determinism: ok — compacting distinct bricks does not depend on order
                    for &key in &keys { occupied.compact(key); }
                    machine.bricks = Arc::from(sorted_cells(keys));
                }
                _ => {}
            }
        }
    }

    /// Replaces the campaign progress (loading a save).
    pub fn set_campaign(&mut self, mut campaign: CampaignProgress) {
        campaign.selected_offers.truncate(1);
        self.campaign = campaign;
    }

    /// Position follows an ejection arc while the cargo doors open, then rests on the deck.
    pub fn parcel_position(&self, id: u64, alpha: f32) -> Option<Vec3> {
        let _ = (id, alpha);
        None
    }

    pub fn collect_reward(&mut self, id: u64, eye: Vec3, _look: Vec3) -> bool {
        let Some((origin, _)) = self.rocket_placement() else { return false; };
        if origin.distance(eye) * self.rates.voxel_m > 12.0 { return false; }
        let collected = self.campaign.collect_parcel(id);
        if collected { self.generator_revision += 1; }
        collected
    }

    /// Miniatures use the same building parts as the full-sized structures.
    pub fn reward_building_visuals(&self, kind: MachineKind) -> Vec<Visual> {
        let placement = Placement { kind, origin: Vec3::ZERO, rotation: Quat::IDENTITY, length_m: kind.default_length_m() };
        let x = Xform::new(&placement, self.rates.voxel_m);
        let parts: Vec<_> = Self::parts(kind, column_blocks(&placement), placement.length_m).into_iter().map(|p| Visual {
            obb: x.obb(p.min, p.max), material: self.palette.material(p.paint), block: 0.0,
        }).collect();

        parts
    }

    /// Origin and orientation of the first rocket, `None` before the launch site is built.
    pub fn rocket_placement(&self) -> Option<(Vec3, Quat)> {
        self.cargo_ship().map(|m| (m.placement.origin, m.placement.rotation))
    }

    fn cargo_ship(&self) -> Option<&Machine> {
        self.machines.iter().find(|m| m.placement.kind.is_cargo_ship())
    }

    pub fn cargo_capsule_placement(&self) -> Option<(Vec3, Quat)> {
        self.cargo_ship().filter(|m| m.placement.kind == MachineKind::CargoCapsule)
            .map(|m| (m.placement.origin, m.placement.rotation))
    }

    /// Stable, saved landing slots in installation order. Capsule and foundation IDs are
    /// permanent, so repeated lobby preparation never duplicates an existing slot.
    pub fn capsule_slots(&self) -> impl Iterator<Item = (Vec3, Quat, bool)> + '_ {
        self.machines.iter().filter_map(|m| match (&m.state, m.placement.kind) {
            (State::Rocket(rocket), MachineKind::CargoCapsule) => Some((
                m.placement.origin, m.placement.rotation, rocket.phase == RocketPhase::Arrival,
            )),
            _ => None,
        })
    }

    /// Network arrival is per actor, rather than the first actor unlocking every ship.
    pub fn finish_actor_capsule_descent(&mut self, actor: u32) {
        let primary = self.cargo_ship().map(|m| m.id);
        if let Some(machine) = self.machines.iter_mut()
            .filter(|m| m.placement.kind == MachineKind::CargoCapsule).nth(actor as usize)
        {
            if let State::Rocket(rocket) = &mut machine.state {
                if Some(machine.id) == primary { rocket.finish_descent(self.tick); }
                else { rocket.finish_passenger_descent(self.tick); }
            }
        } else if actor == 0 {
            // Legacy rocket-only image, unchanged from the old common landing bit.
            self.finish_capsule_descent();
        }
    }

    pub fn finish_capsule_descent(&mut self) {
        if let Some(State::Rocket(rocket)) = self.machines.iter_mut()
            .find(|machine| machine.placement.kind.is_cargo_ship())
            .map(|machine| &mut machine.state)
        {
            rocket.finish_descent(self.tick);
        }
    }

    /// All machine placements for lookup in the shared model registry. `alpha` (0..1) is the
    /// fraction of the current tick elapsed, so a flying rocket glides between ticks.
    pub fn model_placements(&self, alpha: f32) -> impl Iterator<Item = MachineModelPlacement> + '_ {
        self.machines.iter().map(move |m| MachineModelPlacement {
            rig: if m.last_served == self.tick { m.interpolated_rig_pose(alpha) } else { m.rig_pose() },
            placement: m.placement,
            drill: match &m.state {
                State::Drill { front, .. } => Some(DrillModelPose {
                    legacy: m.legacy_drill, depth_m: *front as f32 * self.rates.voxel_m, scale: m.drill_scale,
                }),
                _ => None,
            },
            platform_legs: match &m.state {
                State::Platform { supports } => {
                    let origins = platform_leg_origins(m.placement.length_m);
                    Some(std::array::from_fn(|i| (origins[i], supports[i])))
                }
                _ => None,
            },
            build: m.build_progress(alpha),
            site: match &m.state {
                State::Rocket(rocket) if m.placement.kind == MachineKind::CargoCapsule => Some(SiteModelPose::Capsule {
                    altitude_m: rocket.altitude_at(self.tick, alpha),
                    openness: rocket.openness_at(self.tick, alpha),
                }),
                State::Rocket(rocket) => Some(SiteModelPose::Rocket { altitude_m: rocket.altitude_at(self.tick, alpha) }),
                _ => None,
            },
        })
    }

    /// Placements of ground drills, including those restored from a save or worker snapshot.
    pub fn drill_placements(&self) -> impl Iterator<Item = (Placement, bool, f32, f32)> + '_ {
        self.machines.iter().filter(|m| m.placement.kind == MachineKind::Drill).map(|m| {
            let depth = match &m.state { State::Drill { front, .. } => *front as f32 * self.rates.voxel_m, _ => 0.0 };
            (m.placement, m.legacy_drill, depth, m.drill_scale)
        })
    }

    pub fn launch_site_colliders(&self) -> impl Iterator<Item = Obb> + '_ {
        self.machines.iter().flat_map(|machine| self.site_colliders(machine))
    }

    fn site_colliders(&self, machine: &Machine) -> Vec<Obb> {
        let x = Xform::new(&machine.placement, self.rates.voxel_m);
        match &machine.state {
            State::Rocket(rocket) if !matches!(rocket.phase, RocketPhase::Flight | RocketPhase::Arrival) => {
                if machine.placement.kind == MachineKind::CargoCapsule { rocket::capsule_colliders(x) } else { rocket::rocket_colliders(x) }
            }
            _ => Vec::new(),
        }
    }

    /// Modelled machine bodies use oriented box colliders, independent of terrain voxels. The
    /// launch site is a set of boxes fitted to its models; the rocket's leave with it.
    pub fn model_colliders(&self) -> impl Iterator<Item = Obb> + '_ {
        self.machines.iter().flat_map(|m| -> Vec<Obb> {
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            match m.placement.kind {
                MachineKind::Container => vec![self.bounds(&m.placement)],
                kind if kind.is_rig() => vec![self.bounds(&m.placement)],
                MachineKind::Drill | MachineKind::Compressor => {
                    let size = if m.placement.kind == MachineKind::Compressor {
                        m.placement.kind.size_m(m.placement.length_m)
                    } else if m.legacy_drill { Vec3::splat(LEGACY_BLOCK_M) } else { drill_size(m.drill_scale) };
                    vec![x.obb(Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5))]
                }
                _ => self.site_colliders(m),
            }
        })
    }

    /// Player-only collision for the solid wheel, following its authoritative
    /// turret yaw, reach, and depth. The thin outer bucket rim is not solid.
    /// A pair of coaxial cylinders fits the wider but tapered side plates.
    /// Keep these out of model_colliders: they do not stop machine actuators
    /// or affect granular transfer through the bucket ring.
    pub fn excavator_wheel_colliders(&self) -> impl Iterator<Item = vi_core::OrientedCylinder> + '_ {
        self.machines.iter()
            .filter(|m| m.build_ticks_left == 0 && m.placement.kind.is_excavator())
            .filter_map(|m| m.wheel_colliders(self.rates.voxel_m))
            .flatten()
    }

    pub fn raycast_model(&self, origin: Vec3, direction: Vec3, reach: f32) -> Option<vi_world::RayHit> {
        let direction = direction.normalize_or_zero();
        if direction == Vec3::ZERO { return None; }
        self.model_colliders().filter_map(|bounds| self.ray_box(origin, direction, reach, bounds))
            .min_by(|a, b| a.distance.total_cmp(&b.distance))
    }

    fn ray_box(&self, origin: Vec3, direction: Vec3, reach: f32, bounds: Obb) -> Option<vi_world::RayHit> {
            let inverse = bounds.rotation.inverse();
            let o = inverse * (origin - bounds.center);
            let d = inverse * direction;
            let mut near = 0.0_f32;
            let mut far = reach;
            let mut normal = Vec3::ZERO;
            for axis in 0..3 {
                if d[axis].abs() < 1e-8 {
                    if o[axis].abs() > bounds.half_extents[axis] { return None; }
                    continue;
                }
                let a = (-bounds.half_extents[axis] - o[axis]) / d[axis];
                let b = (bounds.half_extents[axis] - o[axis]) / d[axis];
                if a.min(b) > near {
                    near = a.min(b);
                    normal = Vec3::ZERO;
                    normal[axis] = -d[axis].signum();
                }
                far = far.min(a.max(b));
                if near > far { return None; }
            }
            let point = origin + direction * near;
            Some(vi_world::RayHit { cell: (point + direction).floor().as_ivec3(),
                normal: dominant_axis(bounds.rotation * normal), distance: near, point, material: self.palette.hull })
    }

    /// Persistent granular simulation areas, in world voxels. Include the whole drill shaft,
    /// intakes/outlets and a skirt for piles. Elevated outlets also keep
    /// their fall to the terrain active, even when the player has left the factory.
    pub fn simulation_regions(&self, world: &VoxelWorld) -> Vec<(Vec3, Vec3)> {
        let mut regions = Vec::new();
        let primary = self.cargo_ship().map(|m| m.id);
        for m in &self.machines {
            let p = &m.placement;
            let xform = Xform::new(p, self.rates.voxel_m);
            if p.kind.is_passive() || (p.kind == MachineKind::CargoCapsule && Some(m.id) != primary) {
                continue;
            }
            let (mut lo, mut hi) = if p.kind == MachineKind::Drill && !m.legacy_drill {
                let size = drill_size(m.drill_scale);
                (Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5))
            } else { Self::column(p) };
            lo -= Vec3::splat(2.0);
            hi += Vec3::splat(2.0);
            if p.kind.is_cargo_ship() {
                lo.x = -PAD_RADIUS_M;
                lo.z = -PAD_RADIUS_M;
                hi.x = PAD_RADIUS_M;
                hi.z = PAD_RADIUS_M;
            }
            if p.kind.is_drill() {
                lo.y -= DRILL_MAX_DEPTH_M;
            }
            if p.kind.is_excavator() {
                let scale = p.kind.excavator_scale();
                let reach = EXCAVATOR_OUTER_RADIUS_M * scale + rigs::wheel_chord(scale) + 2.0;
                lo = Vec3::new(-reach, -EXCAVATOR_DEPTH_M * scale - 2.0, -reach);
                hi = Vec3::new(reach, hi.y, reach);
            }
            let radial = p.origin - world.center();
            let up = radial.normalize_or(Vec3::Y);
            let height = (radial.length() - world.generator().surface_radius(up)).max(0.0);
            let drop = -world.up_at(p.origin) * height;
            // Short bounds follow tilted shafts and falling streams. One box enclosing an
            // entire 48 m diagonal shaft would also admit terrain far away from the shaft.
            // These are cached interest bounds, independent of simulation task sizes.
            let slices = ((hi.y - lo.y) / 4.0).ceil().max(1.0) as usize;
            let drops = (height * self.rates.voxel_m / 4.0).ceil().max(1.0) as usize;
            for slice in 0..slices {
                let mut bottom = lo;
                let mut top = hi;
                bottom.y = lo.y + (hi.y - lo.y) * slice as f32 / slices as f32;
                top.y = lo.y + (hi.y - lo.y) * (slice + 1) as f32 / slices as f32;
                let obb = xform.obb(bottom, top);
                let half = (obb.rotation * Vec3::X).abs() * obb.half_extents.x
                    + (obb.rotation * Vec3::Y).abs() * obb.half_extents.y
                    + (obb.rotation * Vec3::Z).abs() * obb.half_extents.z;
                for step in 0..drops {
                    let from = drop * (step as f32 / drops as f32);
                    let to = drop * ((step + 1) as f32 / drops as f32);
                    regions.push((
                        obb.center - half + from.min(to),
                        obb.center + half + from.max(to),
                    ));
                }
            }
        }
        regions
    }

    /// Fixed boxes of a building in local metres.
    fn parts(kind: MachineKind, _blocks: i32, length_m: f32) -> Vec<Part> {
        use Paint::*;
        let (b, h) = if kind == MachineKind::Drill { (LEGACY_BLOCK_M, LEGACY_BLOCK_M * 0.5) } else { (BLOCK_M, BLOCK_M * 0.5) };
        // Faces that sit on a block face poke out by this much so they do not z-fight.
        let e = 0.004;
        match kind {
            MachineKind::Drill => vec![
                block_part([-h, 0.0, -h], [h, b, h], Frame),
                part([-h - e, 0.25, -h - e], [h + e, 0.33, h + e], Dark),
                // Outlet low on the front face: output leaves as a layer onto the block in front.
                part([-0.16, 0.03, h - 0.02], [0.16, 0.03 + OUTPUT_LAYER_M, h + 0.06], Dark),
                part([-0.05, b, -0.05], [0.05, b + 0.02, 0.05], Glow),
            ],
            // The pad and the rocket are drawn by `rocket`; the body moves in flight.
            MachineKind::Rocket | MachineKind::CargoCapsule => Vec::new(),
            // Rendered by the GLB model; occupancy and collision are handled separately.
            MachineKind::Compressor | MachineKind::Excavator | MachineKind::MiniExcavator | MachineKind::TunnelDrill
                | MachineKind::Crusher | MachineKind::Collector => Vec::new(),
            MachineKind::Container => vec![part([-0.5 * kind.size_m(length_m).x, 0.0, -0.5 * kind.size_m(length_m).z], [0.5 * kind.size_m(length_m).x, kind.size_m(length_m).y, 0.5 * kind.size_m(length_m).z], Frame)],
            // Drawn with a repeating one-metre grid, see `PLATFORM_GRID_M`.
            MachineKind::Platform => {
                let half = platform_edge_m(length_m) * 0.5;
                vec![
                    block_part([-half, 0.0, -half], [half, PLATFORM_HEIGHT_M - 0.08, half], Dark),
                    block_part([-half, PLATFORM_HEIGHT_M - 0.08, -half], [half, PLATFORM_HEIGHT_M, half], Frame),
                ]
            }
        }
    }

    /// Local box of a placement's block column, metres.
    fn column(p: &Placement) -> (Vec3, Vec3) {
        let size = p.kind.size_m(p.length_m);
        (Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5))
    }

    fn hull_cells(&self, p: &Placement) -> Vec<IVec3> {
        if p.kind.is_cargo_ship() {
            return rocket::ship_hull_cells(Xform::new(p, self.rates.voxel_m), p.kind == MachineKind::CargoCapsule);
        }
        let (lo, hi) = Self::column(p);

        obb_cells(&Xform::new(p, self.rates.voxel_m).obb(lo, hi))
    }

    fn layout(&self, p: &Placement) -> Layout {
        self.layout_with_legacy(p, false, DRILL_MODEL_SCALE, true)
    }

    fn layout_with_legacy(&self, p: &Placement, legacy_drill: bool, drill_scale: f32, include_hull: bool) -> Layout {
        let x = Xform::new(p, self.rates.voxel_m);
        let blocks = column_blocks(p);
        let hull_cells = if !include_hull {
            Vec::new()
        } else if legacy_drill {
            let h = LEGACY_BLOCK_M * 0.5;
            obb_cells(&x.obb(Vec3::new(-h, 0.0, -h), Vec3::new(h, LEGACY_BLOCK_M, h)))
        } else if p.kind == MachineKind::Drill {
            let size = drill_size(drill_scale);
            obb_cells(&x.obb(Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5)))
        } else { self.hull_cells(p) };
        let visuals: Vec<Visual> = Self::parts(p.kind, blocks, p.length_m)
            .into_iter()
            .map(|part| Visual {
                obb: x.obb(part.min, part.max),
                material: self.palette.material(part.paint),
                block: if part.grid { (if p.kind == MachineKind::Platform { PLATFORM_GRID_M } else { BLOCK_M }) * x.scale } else { 0.0 },
            })
            .collect();
        let v = self.rates.voxel_m;
        let b = drill_port_m(legacy_drill, drill_scale);
        let h = b * 0.5;
        // Output layer through the front face, nearest the face first.
        let outlet = |base: f32| {
            let (floor, side) = (base + OUTPUT_FLOOR_M, h - v);
            let front = if p.kind == MachineKind::Drill && !legacy_drill { drill_size(drill_scale).z * 0.5 } else { h };
            let hull: HashSet<_> = hull_cells.iter().copied().collect();
            x.cells(Vec3::new(-side, floor, front), Vec3::new(side, floor + OUTPUT_LAYER_M, front + b), &hull, |l| l.z * 1000.0 + l.y)
        };
        let (function, clear) = match p.kind {
            MachineKind::Drill => {
                // Both heads share one depth and work budget. Alternate corresponding
                // samples so a limited tick can work on both sides of the rig.
                let heads = if legacy_drill {
                    vec![Vec3::ZERO]
                } else {
                    DRILL_HEAD_OFFSETS_M.map(|p| p * drill_scale).to_vec()
                };
                let h = DRILL_BORE_M * 0.5;
                let step = v * 0.5;
                let n = ((h - step * 0.5) / step).floor() as i32;
                let inner = h - CASING_WALL_VOXELS * v;
                let mut samples = Vec::new();
                for iz in -n..=n {
                    for ix in -n..=n {
                        let s = Vec3::new(ix as f32 * step, 0.0, iz as f32 * step);
                        let r2 = s.length_squared();
                        if r2 > h * h { continue; }
                        let wall = r2 > inner * inner;
                        for head in &heads { samples.push((*head + s, wall)); }
                    }
                }
                let bore = DrillBore { transform: x, heads, samples, layers: (DRILL_MAX_DEPTH_M / v) as usize };
                let port = outlet(0.0);
                (Function::Drill { bore }, port)
            }
            MachineKind::Rocket | MachineKind::CargoCapsule => (Function::Rocket, Vec::new()),
            _ => (Function::Passive, Vec::new()),
        };
        Layout { hull: hull_cells, clear, visuals, function }
    }

    /// Oriented bounds of a placement, for the preview ghost.
    pub fn bounds(&self, p: &Placement) -> Obb {
        let (lo, hi) = Self::column(p);
        Xform::new(p, self.rates.voxel_m).obb(lo, hi)
    }

    /// Default placement length for a row's building kind.
    fn row_length_m(spec: &LineSpec) -> f32 {
        spec.kind.default_length_m()
    }

    /// Buildings placed along a row in the selected building's local grid.
    pub fn line_placements(&self, spec: &LineSpec) -> Vec<Placement> {
        let size = spec.kind.size_m(Self::row_length_m(spec)) / self.rates.voxel_m;
        (0..spec.count.clamp(1, MAX_LINE_BLOCKS)).map(|i| {
            Placement::new(spec.kind, spec.origin + spec.rotation * (spec.step.as_vec3() * size * i as f32), spec.rotation)
        }).collect()
    }

    /// One box around a whole row, in the first block's frame.
    pub fn line_bounds(&self, spec: &LineSpec) -> Obb {
        let frame = Xform { origin: spec.origin, rotation: spec.rotation, scale: 1.0 / self.rates.voxel_m };
        self.placements_bounds(&frame, &self.line_placements(spec))
    }

    fn placements_bounds(&self, frame: &Xform, placements: &[Placement]) -> Obb {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for p in placements {
            let base = frame.to_local(p.origin);
            let (a, b) = Self::column(p);
            lo = lo.min(base + a);
            hi = hi.max(base + b);
        }
        frame.obb(lo, hi)
    }

    /// A foundation leg rests on solid natural rock or on another foundation, never on loose
    /// material or other structures.
    fn supports_leg(&self, world: &VoxelWorld, own: &Placement, cell: IVec3, material: MaterialId) -> bool {
        match self.occupied.get(&cell) {
            // The foundation's own legs and deck never hold it up.
            Some(&id) => self.machines.iter().any(|m| {
                m.id == id && m.placement.kind == MachineKind::Platform
                    && !(m.placement.origin == own.origin && m.placement.rotation == own.rotation)
            }),
            None => world.materials().get(material).state == MaterialState::Solid,
        }
    }

    /// Find solid natural rock or a lower foundation beneath each corner.
    fn platform_supports(&self, world: &VoxelWorld, p: &Placement) -> Result<[f32; 4], PlaceError> {
        let x = Xform::new(p, self.rates.voxel_m);
        let mut lengths = [0.0; 4];
        for (i, foot) in platform_leg_origins(p.length_m).into_iter().enumerate() {
            let origin = x.to_world(foot);
            let hit = vi_world::raycast_where(world, origin, -(p.rotation * Vec3::Y), f32::MAX,
                |cell, material| self.supports_leg(world, p, cell, material))
                .ok_or(PlaceError::NoFoundation)?;
            let mut depth = hit.distance * self.rates.voxel_m;
            // A wide post can meet rock at its side before its centre ray does. Stop at
            // the first contact across its entire voxel footprint, keeping rock intact and
            // leaving the remaining post fully owned if the rock is later excavated.
            let half = PLATFORM_POST_M * 0.5;
            let (cx, cz) = (foot.x, foot.z);
            let slices = (depth / 2.0).ceil().max(1.0) as usize;
            let voxel_projection = (p.rotation * Vec3::Y).abs().element_sum() * self.rates.voxel_m * 0.5;
            let mut contact = depth;
            for slice in 0..slices {
                let y0 = -depth + depth * slice as f32 / slices as f32;
                let y1 = -depth + depth * (slice + 1) as f32 / slices as f32;
                for cell in obb_cells(&x.obb(Vec3::new(cx - half, y0, cz - half), Vec3::new(cx + half, y1, cz + half))) {
                    let material = world.get(cell);
                    if material != AIR && self.supports_leg(world, p, cell, material) {
                        let top = x.to_local(cell.as_vec3() + Vec3::splat(0.5)).y + voxel_projection;
                        contact = contact.min((-top).max(0.0));
                    }
                }
            }
            depth = contact;
            lengths[i] = depth;
        }
        if lengths.iter().any(|&leg| leg > PLATFORM_MAX_LEG_M) { return Err(PlaceError::NoFoundation); }
        let mut layout = Layout { hull: Vec::new(), clear: Vec::new(), visuals: Vec::new(), function: Function::Passive };
        self.add_platform_supports(world, p, lengths, &mut layout);
        if layout.hull.iter().any(|cell| !world.in_bounds(*cell)) { return Err(PlaceError::OutOfWorld); }
        // Foundations have soft clearance: legs may pass through other buildings.
        Ok(lengths)
    }

    /// Support lengths are saved in the platform state. Slice long,
    /// tilted posts to avoid rasterizing a large mostly-empty axis-aligned box.
    fn add_platform_supports(&self, world: &VoxelWorld, p: &Placement, lengths: [f32; 4], layout: &mut Layout) {
        let x = Xform::new(p, self.rates.voxel_m);
        let half = PLATFORM_POST_M * 0.5;
        let mut cells: HashSet<IVec3> = layout.hull.iter().copied().collect();
        for (foot, depth) in platform_leg_origins(p.length_m).into_iter().zip(lengths) {
            let (cx, cz) = (foot.x, foot.z);
            let sleeve_half = PLATFORM_SLEEVE_M * 0.5;
            // The hydraulic sleeve stays visible even when the deck touches the ground.
            let sleeve = depth.min(PLATFORM_SLEEVE_LEN_M).max(0.12);
            layout.visuals.push(Visual {
                obb: x.obb(Vec3::new(cx - sleeve_half, -sleeve, cz - sleeve_half), Vec3::new(cx + sleeve_half, 0.0, cz + sleeve_half)),
                material: self.palette.dark, block: 0.0,
            });
            // Mounting collar where the cylinder meets the deck.
            let collar = sleeve_half + 0.06;
            layout.visuals.push(Visual {
                obb: x.obb(Vec3::new(cx - collar, -0.12, cz - collar), Vec3::new(cx + collar, 0.0, cz + collar)),
                material: self.palette.frame, block: 0.0,
            });
            if depth <= 0.0 { continue; }
            let lo = Vec3::new(cx - half, -depth, cz - half);
            let hi = Vec3::new(cx + half, 0.0, cz + half);
            // The piston rod pushed out of the sleeve; the sleeve hides its upper part.
            layout.visuals.push(Visual { obb: x.obb(lo, hi), material: self.palette.light, block: 0.0 });
            // Footpad, widest at the rock with a stepped shoulder under the rod.
            let pad = PLATFORM_PAD_M * 0.5;
            let shoulder = pad * 0.55;
            layout.visuals.push(Visual {
                obb: x.obb(Vec3::new(cx - pad, -depth, cz - pad), Vec3::new(cx + pad, -depth + PLATFORM_PAD_THICKNESS_M, cz + pad)),
                material: self.palette.frame, block: 0.0,
            });
            layout.visuals.push(Visual {
                obb: x.obb(Vec3::new(cx - shoulder, -depth + PLATFORM_PAD_THICKNESS_M, cz - shoulder), Vec3::new(cx + shoulder, -depth + PLATFORM_PAD_THICKNESS_M + 0.12, cz + shoulder)),
                material: self.palette.dark, block: 0.0,
            });
            let slices = (depth / 2.0).ceil().max(1.0) as usize;
            for slice in 0..slices {
                let y0 = -depth + depth * slice as f32 / slices as f32;
                let y1 = -depth + depth * (slice + 1) as f32 / slices as f32;
                for cell in obb_cells(&x.obb(Vec3::new(lo.x, y0, lo.z), Vec3::new(hi.x, y1, hi.z))) {
                    // Never replace natural material: empty cells become part of the post
                    // as the ground is excavated or loose material moves out of the way.
                    let m = world.get(cell);
                    if m != AIR && !self.occupied.contains_key(&cell) { continue; }
                    if cells.insert(cell) { layout.hull.push(cell); }
                }
            }
        }
    }

    /// Recheck a staggered subset of foundations each tick. When their rock moves, update
    /// the saved lengths, visible supports and owned collision cells together.
    fn refresh_platform_supports(&mut self, world: &mut VoxelWorld, tick: u64) {
        let due: Vec<_> = self.machines.iter().enumerate().filter_map(|(index, m)| match m.state {
            State::Platform { supports } if m.id as u64 % 30 == tick % 30 => Some((index, m.id, m.placement, supports)),
            _ => None,
        }).collect();
        for (index, id, placement, old_lengths) in due {
            let Ok(lengths) = self.platform_supports(world, &placement) else { continue };
            // The hull follows from the placement and the support lengths alone. Rebuilding it for
            // unchanged lengths cost hundreds of milliseconds every 30 ticks on the launch pad
            // (about 870 000 cells), a frame spike with no building on the map.
            if lengths == old_lengths { continue; }
            let mut layout = self.layout(&placement);
            self.add_platform_supports(world, &placement, lengths, &mut layout);
            let new_cells: HashSet<_> = layout.hull.iter().copied()
                .filter(|cell| self.occupied.get(cell).is_none_or(|owner| *owner == id))
                .collect();
            let old_bricks = self.machines[index].bricks.clone();
            let old_cells: HashSet<_> = old_bricks.iter().flat_map(|&brick| {
                (0..8).flat_map(move |z| (0..8).flat_map(move |y| (0..8).map(move |x| brick * 8 + IVec3::new(x, y, z))))
            }).filter(|cell| self.occupied.get(cell) == Some(&id)).collect();
            if new_cells == old_cells && lengths == old_lengths { continue; }
            let mut dirty = HashSet::new();
            for &brick in old_bricks.iter() {
                for z in 0..8 { for y in 0..8 { for x in 0..8 {
                    let cell = brick * 8 + IVec3::new(x, y, z);
                    if self.occupied.get(&cell) == Some(&id) && !new_cells.contains(&cell) {
                        Arc::make_mut(&mut self.occupied).remove(&cell);
                        if world.get(cell) == self.palette.hull { world.set(cell, AIR); }
                        dirty.insert(brick);
                    }
                } } }
            }
            let mut bricks = HashSet::new();
            // determinism: ok — each distinct cell is placed independently
            for cell in new_cells {
                if self.occupied.get(&cell).is_none() {
                    if world.get(cell) == AIR {
                        world.set(cell, self.palette.hull);
                    }
                    Arc::make_mut(&mut self.occupied).insert(cell, id);
                }
                if self.occupied.get(&cell) == Some(&id) {
                    let brick = Occupancy::address(cell).0;
                    bricks.insert(brick);
                    dirty.insert(brick);
                }
            }
            // determinism: ok — compacting distinct bricks does not depend on order
            for brick in dirty { Arc::make_mut(&mut self.occupied).compact(brick); }
            let m = &mut self.machines[index];
            m.bricks = Arc::from(sorted_cells(bricks));
            m.visuals = Arc::from(layout.visuals);
            m.state = State::Platform { supports: lengths };
        }
    }

    /// Fast approximate check for previews: probes a few points of every block.
    pub fn check_quick(&self, world: &VoxelWorld, p: &Placement) -> Result<(), PlaceError> {
        if matches!(p.kind, MachineKind::Drill) || p.kind.is_rig() {
            return self.check(world, p);
        }
        let x = Xform::new(p, self.rates.voxel_m);
        let h = footprint_half(p) - self.rates.voxel_m;
        for j in 0..column_blocks(p) {
            let y0 = j as f32 * BLOCK_M;
            for ix in [-h, 0.0, h] {
                for iy in [y0 + self.rates.voxel_m, y0 + BLOCK_M * 0.5, y0 + BLOCK_M - self.rates.voxel_m] {
                    for iz in [-h, 0.0, h] {
                        let c = x.to_world(Vec3::new(ix, iy, iz)).floor().as_ivec3();
                        if !world.in_bounds(c) {
                            return Err(PlaceError::OutOfWorld);
                        }
                        if self.occupied.contains_key(&c) {
                            return Err(PlaceError::Overlap);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// [`Self::check_quick`] for every building of a row.
    pub fn check_line_quick(&self, world: &VoxelWorld, spec: &LineSpec) -> Result<(), PlaceError> {
        let spec = if spec.kind == MachineKind::Platform { *spec } else { self.line_above_terrain(world, spec) };
        self.check_line_exact(world, &spec)
    }

    /// [`Self::check_line_quick`] for a row whose height is final, e.g. already lifted or held by hand.
    pub fn check_line_exact(&self, world: &VoxelWorld, spec: &LineSpec) -> Result<(), PlaceError> {
        self.line_placements(spec).iter().try_for_each(|p| self.check_player_placement(world, p))
    }

    /// Player construction: free of other buildings, within the ground rules of
    /// [`Self::check_ground`], and with at most a little terrain in a drill's outlet.
    pub fn check_player_placement(&self, world: &VoxelWorld, p: &Placement) -> Result<(), PlaceError> {
        let layout = self.layout(p);
        self.check_cells(world, p, &layout.hull)?;
        if p.kind == MachineKind::Platform {
            self.platform_supports(world, p)?;
            // A foundation may sink into terrain: it levels rough ground and is never autolifted.
            return Ok(());
        }
        self.check_ground(world, p)?;
        // At most 10% of the hull and 0.1 m³ of solid terrain may block the outlet.
        let cap = ((0.1 / self.rates.voxel_m.powi(3)).floor() as usize).max(1);
        let limit = (layout.hull.len() / 10).max(1).min(cap);
        let blocked = layout.clear.iter().filter(|&&cell| {
            let material = world.get(cell);
            material != AIR && !world.materials().is_granular(material) && !self.occupied.contains_key(&cell)
        }).count();
        if blocked > limit { return Err(PlaceError::TooMuchTerrain); }
        Ok(())
    }

    pub fn check(&self, world: &VoxelWorld, p: &Placement) -> Result<(), PlaceError> {
        self.check_cells(world, p, &self.hull_cells(p))
    }

    /// Hull cells must lie in the world and may share at most a seam with other buildings.
    /// A box-shaped hull may share any cell within [`SEAM_LAYERS`] of its faces, so a block
    /// can touch neighbours on all sides; belts and rockets may share up to one voxel layer of
    /// the column's largest face (doubled for float noise).
    fn check_cells(&self, world: &VoxelWorld, p: &Placement, hull: &[IVec3]) -> Result<(), PlaceError> {
        self.check_cells_with(world, p, hull, p.kind.clearance() == Clearance::Soft)
    }

    /// Whether `p` would intersect another building beyond a seam. Only buildings with
    /// [`Clearance::Soft`] may be built regardless; the ghost shows this as a warning.
    pub fn soft_overlap(&self, world: &VoxelWorld, p: &Placement) -> bool {
        p.kind.clearance() == Clearance::Soft
            && self.check_cells_with(world, p, &self.hull_cells(p), false) == Err(PlaceError::Overlap)
    }

    /// [`Self::soft_overlap`] for every building of a row.
    pub fn line_soft_overlap(&self, world: &VoxelWorld, spec: &LineSpec) -> bool {
        self.line_placements(spec).iter().any(|p| self.soft_overlap(world, p))
    }

    /// `soft_clearance` skips the overlap refusal; the shared cells then stay with their owner.
    fn check_cells_with(&self, world: &VoxelWorld, p: &Placement, hull: &[IVec3], soft_clearance: bool) -> Result<(), PlaceError> {
        let block = (BLOCK_M / self.rates.voxel_m).round() + 1.0;
        let column = column_blocks(p) as f32 * (block - 1.0) + 1.0;
        let width = (2.0 * footprint_half(p) / self.rates.voxel_m).round() + 1.0;
        let allowed = (width * column * SEAM_LAYERS) as usize;
        let boxed = !p.kind.is_cargo_ship();
        let x = Xform::new(p, self.rates.voxel_m);
        let (lo, hi) = Self::column(p);
        let (middle, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        let seam = SEAM_LAYERS * self.rates.voxel_m;
        if p.kind == MachineKind::Drill {
            let below = obb_cells(&x.obb(Vec3::new(lo.x, -2.0 * self.rates.voxel_m, lo.z), Vec3::new(hi.x, 0.0, hi.z)));
            let on_platform = below.iter().chain(hull).filter_map(|c| self.occupied.get(c))
                .any(|&id| self.machines.iter().any(|m| m.id == id && m.placement.kind == MachineKind::Platform));
            if on_platform {
                return Err(PlaceError::OnFoundation);
            }
        }
        let mut shared = 0;
        let foundation = world.materials().id("launch_foundation");
        // determinism: ok — a Vec of hull cells; the result is a count
        for c in hull {
            if !world.in_bounds(*c) {
                return Err(PlaceError::OutOfWorld);
            }
            if foundation.is_some_and(|material| world.get(*c) == material) {
                return Err(PlaceError::Overlap);
            }
            if !self.occupied.contains_key(c) {
                continue;
            }
            if boxed {
                let depth = (half - (x.to_local(c.as_vec3() + Vec3::splat(0.5)) - middle).abs()).min_element();
                if depth > seam && !soft_clearance {
                    return Err(PlaceError::Overlap);
                }
                continue;
            }
            shared += 1;
            if shared > allowed && !soft_clearance {
                return Err(PlaceError::Overlap);
            }
        }
        Ok(())
    }

    /// Builds a machine. Terrain inside its working space is excavated; its hull replaces
    /// whatever voxels it covers, except seam cells a neighbour already owns.
    pub fn place(&mut self, world: &mut VoxelWorld, placement: Placement) -> Result<u32, PlaceError> {
        self.place_as(world, placement, false)
    }

    /// Places one player building and charges its configured price only after placement succeeds.
    /// The building then spends its build time idle; see [`Self::is_building`].
    pub fn place_paid(&mut self, world: &mut VoxelWorld, placement: Placement) -> Result<u32, PlaceError> {
        self.place_paid_delayed(world, placement, 0, false)
    }

    /// [`Self::place_paid`] with `delay_ticks` of extra waiting before the build timer runs out.
    fn place_paid_delayed(&mut self, world: &mut VoxelWorld, placement: Placement, delay_ticks: u32, personal_unlock: bool) -> Result<u32, PlaceError> {
        if !personal_unlock && !self.campaign.unlocked(placement.kind) { return Err(PlaceError::Locked); }
        let price = self.placement_price(&placement);
        if self.credits + f64::EPSILON < price { return Err(PlaceError::InsufficientCredits); }
        self.check_player_placement(world, &placement)?;
        let id = self.place(world, placement)?;
        if let Some(machine) = self.machines.iter_mut().find(|machine| machine.id == id) {
            machine.paid_cost = price;
        }
        self.begin_build(id, delay_ticks);
        self.credits -= price;
        Ok(id)
    }

    fn placement_price(&self, placement: &Placement) -> f64 {
        let Some(price) = self.progression.building_price(placement.kind) else { return f64::INFINITY };
        price
    }

    /// Total configured cost of a proposed line, regardless of placement validity.
    pub fn line_cost(&self, spec: &LineSpec) -> f64 {
        self.line_placements(spec).iter().map(|placement| self.placement_price(placement)).sum()
    }

    /// Scenario and test helper: every building unlocked and credits to spare.
    pub fn grant_everything(&mut self) {
        self.campaign.buildings.extend(MachineKind::ALL);
        self.credits = self.credits.max(1.0e9);
    }

    /// Debug helper: max all equipment upgrades and unlock every building.
    pub fn grant_all_upgrades_and_buildings(&mut self) {
        self.campaign.grant_all_upgrades_and_buildings();
    }

    /// Grant all shared equipment and research tiers without changing a player's cargo or credits.
    pub fn grant_all_world_progression(&mut self) {
        self.campaign.grant_all_upgrades_and_buildings();
        self.campaign.research.drone = 1;
        self.campaign.research.suction = 4;
        self.campaign.research.storage = 4;
        self.campaign.research.drill = 4;
    }

    pub fn building_unlocked(&self, kind: MachineKind) -> bool {
        self.campaign.unlocked(kind)
    }

    /// Includes machines still under construction.
    pub fn has_machine(&self, kind: MachineKind) -> bool {
        self.machines.iter().any(|machine| machine.placement.kind == kind)
    }

    pub fn campaign(&self) -> &CampaignProgress { &self.campaign }

    /// Selects or deselects a reward card in the current rocket offer set.
    pub fn toggle_reward(&mut self, index: usize) -> bool {
        self.campaign.choose_credit_reward(index)
    }

    /// A choice is tied to the exact offer set presented to the player. A late
    /// click from a different peer must not spend the next queued credit reward.
    pub fn choose_observed_reward(&mut self, quota: u32, index: usize) -> bool {
        self.campaign.quota == quota && self.toggle_reward(index)
    }

    /// The order is fixed once the rocket starts closing; it can be changed while loading and
    /// right after a return, when the next quota's cards are already on offer.
    pub fn order_open(&self) -> bool {
        let primary = self.cargo_ship().map(|m| m.id);
        self.machines.iter().all(|m| match &m.state {
            State::Rocket(rocket) if m.placement.kind == MachineKind::Rocket || Some(m.id) == primary =>
                matches!(rocket.phase, RocketPhase::Loading | RocketPhase::Opening),
            _ => true,
        })
    }

    pub fn reward_choices_complete(&self) -> bool { self.campaign.choices_complete() }

    pub fn progression(&self) -> &ProgressionConfig { &self.progression }

    /// [`Self::place`]; a `fixed` building cannot be removed.
    fn place_as(&mut self, world: &mut VoxelWorld, placement: Placement, fixed: bool) -> Result<u32, PlaceError> {
        let mut layout = self.layout(&placement);
        let supports = if placement.kind == MachineKind::Platform {
            let supports = self.platform_supports(world, &placement)?;
            self.add_platform_supports(world, &placement, supports, &mut layout);
            Some(supports)
        } else { None };
        self.place_layout(world, placement, fixed, layout, supports)
    }

    fn place_layout(&mut self, world: &mut VoxelWorld, placement: Placement, fixed: bool, layout: Layout, supports: Option<[f32; 4]>) -> Result<u32, PlaceError> {
        self.check_cells(world, &placement, &layout.hull)?;
        Ok(self.install_layout(world, placement, fixed, layout, supports))
    }

    fn install_layout(&mut self, world: &mut VoxelWorld, placement: Placement, fixed: bool, layout: Layout, supports: Option<[f32; 4]>) -> u32 {
        let preserve_terrain = placement.kind.is_cargo_ship();
        let foundation = world.materials().id("launch_foundation");
        let id = self.next_id;
        self.next_id += 1;
        // Terrain under the building is pushed aside, not deleted.
        let mut displaced: Vec<(IVec3, MaterialId)> = Vec::new();
        let mut bricks = HashSet::new();
        // determinism: ok — `layout.hull` is a Vec in layout order
        for &c in &layout.hull {
            if self.occupied.contains_key(&c) || (preserve_terrain && world.get(c) != AIR) {
                continue;
            }
            // Modelled bodies and the launch site keep ownership but write no voxel geometry.
            if !preserve_terrain {
                let m = world.get(c);
                if m != AIR && Some(m) != foundation && world.materials().is_granular(m) {
                    displaced.push((c, m));
                    world.set(c, if voxel_hull(placement.kind) { self.palette.hull } else { AIR });
                } else if m == AIR && voxel_hull(placement.kind) {
                    world.set(c, self.palette.hull);
                }
            }
            Arc::make_mut(&mut self.occupied).insert(c, id);
            bricks.insert(Occupancy::address(c).0);
        }
        // determinism: ok — compacting distinct bricks does not depend on order
        for &brick in &bricks {
            Arc::make_mut(&mut self.occupied).compact(brick);
        }
        if !displaced.is_empty() {
            let footprint: HashSet<IVec3> = layout.hull.iter().chain(&layout.clear).copied().collect();
            self.displace_voxels(world, &footprint, &displaced);
        }

        let state = match &layout.function {
            Function::Drill { .. } => State::Drill {
                work: 0.0,
                buffer: VecDeque::new(),
                depth: 0,
                front: 0,
                layer: Vec::new(),
                status: DrillStatus::Drilling,
                lift: VecDeque::new(),
                lift_held: 0,
                clock: 0,
                turning: false,
            },
            Function::Rocket => {
                let mut rocket = rocket::Rocket::new(self.tick);
                if placement.kind == MachineKind::CargoCapsule { rocket.phase = RocketPhase::Arrival; }
                State::Rocket(rocket)
            }
            Function::Passive if placement.kind == MachineKind::Platform => State::Platform { supports: supports.unwrap_or([0.0; 4]) },
            Function::Passive if placement.kind == MachineKind::Compressor => State::Compressor { input: BTreeMap::new(), output: BTreeMap::new(), progress: 0 },
            Function::Passive if placement.kind == MachineKind::Container => State::Storage(BTreeMap::new()),
            Function::Passive if placement.kind.is_rig() => State::Rig(Rig::new(placement.kind)),
            Function::Passive => State::Passive,
        };
        self.machines.push(Machine {
            id,
            placement,
            legacy_drill: false,
            drill_scale: DRILL_MODEL_SCALE,
            bricks: Arc::from(sorted_cells(bricks)),
            visuals: Arc::from(layout.visuals),
            function: Arc::new(layout.function),
            state,
            last_served: self.tick,
            fixed,
            paid_cost: 0.0,
            build_ticks_left: 0,
            build_ticks_total: 0,
        });
        id
    }

    /// Starts construction of a player-placed building: it holds still for `delay` ticks
    /// (row stagger) plus its build duration. Hull and colliders are in the world already.
    fn begin_build(&mut self, id: u32, delay_ticks: u32) {
        if let Some(m) = self.machines.iter_mut().find(|m| m.id == id) {
            let total = build_ticks_for(m.placement.kind, m.placement.length_m);
            m.build_ticks_left = total + delay_ticks;
            m.build_ticks_total = total;
        }
    }

    /// Remaining and total build ticks of a building, for tests.
    #[cfg(test)]
    pub(crate) fn build_ticks(&self, id: u32) -> Option<(u32, u32)> {
        self.machines.iter().find(|m| m.id == id).map(|m| (m.build_ticks_left, m.build_ticks_total))
    }

    /// Serialized work state of a building, for tests.
    #[cfg(test)]
    pub(crate) fn state_text(&self, id: u32) -> Option<String> {
        self.machines.iter().find(|m| m.id == id).map(|m| ron::to_string(&m.state).unwrap())
    }

    /// Observation used to guard network actions against ID reassignment
    /// after a speculative building is rejected or another actor builds first.
    pub fn placement_by_id(&self, id: u32) -> Option<Placement> {
        self.machines.iter().find(|machine| machine.id == id).map(|machine| machine.placement)
    }

    /// Whether a building with this id still stands (built or under construction).
    pub fn exists(&self, id: u32) -> bool {
        self.machines.iter().any(|m| m.id == id)
    }

    /// Whether the building is still under construction (idle, not usable).
    pub fn is_building(&self, id: u32) -> bool {
        self.machines.iter().any(|m| m.id == id && m.build_ticks_left > 0)
    }

    /// Whether the building owning `cell` is still under construction.
    pub fn is_building_at(&self, cell: IVec3) -> bool {
        self.occupied.get(&cell).is_some_and(|&id| self.is_building(id))
    }

    /// Buildings under construction with their progress at `alpha` (0..1) into the tick.
    pub fn buildings_in_progress(&self, alpha: f32) -> impl Iterator<Item = BuildingInProgress> + '_ {
        self.machines.iter().filter_map(move |m| {
            let progress = m.build_progress(alpha)?;
            let size_m = m.placement.kind.size_m(m.placement.length_m);
            let center = Xform::new(&m.placement, self.rates.voxel_m).to_world(Vec3::new(0.0, size_m.y * 0.5, 0.0));
            Some(BuildingInProgress { id: m.id, center, rotation: m.placement.rotation, size_m, progress })
        })
    }

    /// Builds every building of a row that fits; returns their ids and the first refusal.
    pub fn place_line(&mut self, world: &mut VoxelWorld, spec: &LineSpec) -> (Vec<u32>, Option<PlaceError>) {
        let mut built = Vec::new();
        let mut refused = None;
        for p in self.line_placements(spec) {
            match self.place(world, p) {
                Ok(id) => built.push(id),
                Err(e) => {
                    refused.get_or_insert(e);
                }
            }
        }
        (built, refused)
    }

    /// Player building route: locked kinds are rejected and each successful block is charged.
    /// A line stops when the next valid placement cannot be paid for.
    pub fn place_line_paid(&mut self, world: &mut VoxelWorld, spec: &LineSpec) -> (Vec<u32>, Option<PlaceError>) {
        let spec = if spec.kind == MachineKind::Platform { *spec } else { self.line_above_terrain(world, spec) };
        self.place_line_exact(world, &spec)
    }

    /// [`Self::place_line_paid`] at the row's own height, without lifting it over terrain.
    pub fn place_line_exact(&mut self, world: &mut VoxelWorld, spec: &LineSpec) -> (Vec<u32>, Option<PlaceError>) {
        self.place_line_exact_with_access(world, spec, false)
    }

    /// Places a row using an actor's personal unlock or the shared campaign unlock.
    pub fn place_line_exact_with_access(&mut self, world: &mut VoxelWorld, spec: &LineSpec, personal_unlock: bool) -> (Vec<u32>, Option<PlaceError>) {
        let mut built = Vec::new();
        let mut refused = None;
        for placement in self.line_placements(spec) {
            // Each next building of the row starts after the previous one: a build wave.
            let delay = built.len() as u32 * BUILD_LINE_STAGGER_TICKS;
            match self.place_paid_delayed(world, placement, delay, personal_unlock) {
                Ok(id) => built.push(id),
                Err(error) => {
                    refused.get_or_insert(error);
                    if error == PlaceError::InsufficientCredits || error == PlaceError::Locked { break; }
                }
            }
        }
        (built, refused)
    }

    /// Identity and bounds of the building owning a targeted cell.
    pub fn target_machine(&self, cell: IVec3) -> Option<(u32, Obb)> {
        let id = *self.occupied.get(&cell)?;
        let machine = self.machines.iter().find(|m| m.id == id)?;
        let bounds = self.bounds(&machine.placement);
        Some((id, bounds))
    }

    /// Whether a targeted machine can be removed by the player.
    pub fn target_is_removable(&self, cell: IVec3) -> bool {
        let Some(&id) = self.occupied.get(&cell) else { return false };
        self.machines.iter().any(|m| m.id == id && !m.fixed && !m.placement.kind.is_cargo_ship())
    }

    /// Remove exactly the identified building, if it still exists.
    pub fn remove_by_id(&mut self, world: &mut VoxelWorld, id: u32) -> bool {
        self.remove_machine(world, id)
    }

    /// Player demolition: salvage excavator cargo to the acting player's existing
    /// inventory instead of requiring them to wait for every scoop to empty.
    /// A one-time refund may overfill a stack; ordinary intake capacity still
    /// applies to later mining/transfers until the player unloads it.
    pub fn remove_by_id_with_salvage(&mut self, world: &mut VoxelWorld, id: u32,
        backpack: &mut BTreeMap<MaterialId, u32>) -> bool {
        self.remove_machine_inner(world, id, Some(backpack))
    }

    /// Removes the machine owning `cell`. Buffered material is lost.
    pub fn remove_at(&mut self, world: &mut VoxelWorld, cell: IVec3) -> bool {
        let Some(&id) = self.occupied.get(&cell) else { return false };
        self.remove_machine(world, id)
    }

    /// Removes every machine with at least one voxel inside the inclusive cell box
    /// `min..=max`; returns how many were removed. Only bricks overlapping the box are visited.
    pub fn remove_in_box(&mut self, world: &mut VoxelWorld, min: IVec3, max: IVec3) -> usize {
        let mut ids = Vec::new();
        for machine in &self.machines {
            let hit = machine.bricks.iter().any(|&brick| {
                let lo = (brick * 8).max(min);
                let hi = (brick * 8 + IVec3::splat(7)).min(max);
                if lo.cmpgt(hi).any() {
                    return false;
                }
                (lo.z..=hi.z).any(|z| {
                    (lo.y..=hi.y).any(|y| {
                        (lo.x..=hi.x).any(|x| self.occupied.get(&IVec3::new(x, y, z)) == Some(&machine.id))
                    })
                })
            });
            if hit {
                ids.push(machine.id);
            }
        }
        ids.into_iter().filter(|&id| self.remove_machine(world, id)).count()
    }

    /// Removes buildings with owned voxel centres inside the oriented selection.
    /// Ignore shared seam cells on its faces so adjacent grid blocks stay intact.
    pub fn remove_in_obb(&mut self, world: &mut VoxelWorld, bounds: Obb) -> usize {
        let inv = bounds.rotation.inverse();
        let half = bounds.half_extents - Vec3::splat(SEAM_TOLERANCE * 2.0);
        let reach = (bounds.rotation * Vec3::X).abs() * half.x
            + (bounds.rotation * Vec3::Y).abs() * half.y
            + (bounds.rotation * Vec3::Z).abs() * half.z;
        let min = (bounds.center - reach).floor().as_ivec3();
        let max = (bounds.center + reach).floor().as_ivec3();
        let ids: Vec<_> = self.machines.iter().filter(|machine| {
            machine.bricks.iter().any(|&brick| {
                let lo = (brick * 8).max(min);
                let hi = (brick * 8 + IVec3::splat(7)).min(max);
                if lo.cmpgt(hi).any() {
                    return false;
                }
                (lo.z..=hi.z).any(|z| (lo.y..=hi.y).any(|y| (lo.x..=hi.x).any(|x| {
                    let cell = IVec3::new(x, y, z);
                    let local = inv * (cell.as_vec3() + Vec3::splat(0.5) - bounds.center);
                    local.abs().cmplt(half).all() && self.occupied.get(&cell) == Some(&machine.id)
                })))
            })
        }).map(|m| m.id).collect();
        ids.into_iter().filter(|&id| self.remove_machine(world, id)).count()
    }

    /// Rockets and the launch pad stay: the game has no way to build another.
    fn remove_machine(&mut self, world: &mut VoxelWorld, id: u32) -> bool {
        self.remove_machine_inner(world, id, None)
    }

    fn remove_machine_inner(&mut self, world: &mut VoxelWorld, id: u32,
        backpack: Option<&mut BTreeMap<MaterialId, u32>>) -> bool {
        let Some(index) = self.machines.iter().position(|m| m.id == id) else { return false };
        if self.machines[index].placement.kind.is_cargo_ship() || self.machines[index].fixed {
            return false;
        }
        if matches!(&self.machines[index].state, State::Storage(items) if items.values().any(|&count| count > 0)) { return false; }
        // Stage the complete refund before changing the rail or world state.
        // A non-player removal has no destination; keep its previous safety gate.
        let mut salvage = BTreeMap::new();
        if let State::Rig(rig) = &self.machines[index].state {
            if rig.has_cargo() {
                let Some(destination) = backpack.as_ref().filter(|_| self.machines[index].placement.kind.is_excavator()) else { return false };
                for (&material, &count) in rig.items.iter().chain(rig.bucket_cargo()) {
                    if count == 0 { continue; }
                    let total = salvage.entry(material).or_insert_with(|| destination.get(&material).copied().unwrap_or(0));
                    let Some(sum) = total.checked_add(count) else { return false };
                    *total = sum;
                }
            }
        }
        if matches!(&self.machines[index].state, State::Compressor { input, output, .. } if !input.is_empty() || !output.is_empty()) { return false; }
        if self.rails.detach_machine(id).is_err() { return false; }
        let machine = self.machines.remove(index);
        self.credits += machine.paid_cost;
        if let Some(destination) = backpack { destination.extend(salvage); }
        // determinism: ok — Vec of bricks; clearing distinct cells does not depend on order
        for &brick in machine.bricks.iter() {
            let origin = brick * 8;
            for z in 0..8 {
                for y in 0..8 {
                    for x in 0..8 {
                        let p = origin + IVec3::new(x, y, z);
                        if self.occupied.get(&p) == Some(&id) {
                            Arc::make_mut(&mut self.occupied).remove(&p);
                            if world.get(p) == self.palette.hull {
                                world.set(p, AIR);
                            }
                        }
                    }
                }
            }
            Arc::make_mut(&mut self.occupied).compact(brick);
        }
        true
    }

    /// If `cell` belongs to a building, the block next to the aimed face on that building's grid
    /// (origin, rotation), so new blocks stack onto and line up with existing ones.
    pub fn snap_to_building(&self, cell: IVec3, point: Vec3, normal: IVec3) -> Option<(Vec3, Quat)> {
        let (origin, rotation) = self.aimed_block(cell, point, normal)?;
        let face = dominant_axis(rotation.inverse() * normal.as_vec3());
        Some((origin + rotation * face.as_vec3() * (BLOCK_M / self.rates.voxel_m), rotation))
    }

    /// Where a new foundation goes relative to the foundation under the crosshair: on top of it
    /// when its inner square is aimed, otherwise in the neighbouring slot beside the aimed edge
    /// or side face. A stack that does not fit falls back to the neighbour.
    pub fn platform_aim(&self, world: &VoxelWorld, cell: IVec3, point: Vec3, normal: IVec3) -> Option<PlatformAim> {
        let id = *self.occupied.get(&cell)?;
        let machine = self.machines.iter().find(|m| m.id == id && m.placement.kind == MachineKind::Platform)?;
        let p = machine.placement;
        let edge_m = platform_edge_m(p.length_m);
        let local = Xform::new(&p, self.rates.voxel_m).to_local(point);
        let face = dominant_axis(p.rotation.inverse() * normal.as_vec3());
        let nearest_edge = if local.x.abs() >= local.z.abs() { Vec3::X * local.x.signum() } else { Vec3::Z * local.z.signum() };
        let inner = edge_m * 0.5 - PLATFORM_EDGE_M;
        let on_top = face.y > 0 && local.x.abs() <= inner && local.z.abs() <= inner;
        let edge = if face.y != 0 { nearest_edge } else { face.as_vec3() };
        // A neighbour is a standard foundation, so it sits flush against the aimed one's edge.
        let beside = p.origin + p.rotation * edge * ((edge_m + PLATFORM_M) * 0.5 / self.rates.voxel_m);
        let above = p.origin + p.rotation * Vec3::Y * (PLATFORM_HEIGHT_M / self.rates.voxel_m);
        // Foundations may cross other buildings, so a stack only has to stay inside the world.
        let stacked = on_top && self.in_world(world, &Placement::new(MachineKind::Platform, above, p.rotation));
        Some(PlatformAim { origin: if stacked { above } else { beside }, rotation: p.rotation, anchor: p.origin, stacked, edge, edge_m })
    }

    /// Thin highlight boxes on the aimed foundation's top face: the inner square for stacking and
    /// a strip along each edge for the neighbours; the zone that `aim` picked is lit.
    pub fn platform_zones(&self, aim: &PlatformAim) -> Vec<Visual> {
        let x = Xform::new(&Placement::new(MachineKind::Platform, aim.anchor, aim.rotation), self.rates.voxel_m);
        let (half, inner) = (aim.edge_m * 0.5, aim.edge_m * 0.5 - PLATFORM_EDGE_M);
        let (y0, y1) = (PLATFORM_HEIGHT_M + 0.01, PLATFORM_HEIGHT_M + 0.04);
        let zone = |lo: (f32, f32), hi: (f32, f32), lit: bool| Visual {
            obb: x.obb(Vec3::new(lo.0, y0, lo.1), Vec3::new(hi.0, y1, hi.1)),
            material: if lit { self.palette.glow } else { self.palette.dark },
            block: 0.0,
        };
        let strip = |dir: Vec3| {
            let lit = !aim.stacked && aim.edge == dir;
            if dir.x != 0.0 {
                let (a, b) = if dir.x > 0.0 { (inner, half) } else { (-half, -inner) };
                zone((a, -inner), (b, inner), lit)
            } else {
                let (a, b) = if dir.z > 0.0 { (inner, half) } else { (-half, -inner) };
                zone((-inner, a), (inner, b), lit)
            }
        };
        vec![
            zone((-inner, -inner), (inner, inner), aim.stacked),
            strip(Vec3::X), strip(-Vec3::X), strip(Vec3::Z), strip(-Vec3::Z),
        ]
    }

    /// Bottom centre and rotation of the aimed building block, including column levels.
    pub fn aimed_block(&self, cell: IVec3, point: Vec3, normal: IVec3) -> Option<(Vec3, Quat)> {
        let id = *self.occupied.get(&cell)?;
        let m = self.machines.iter().find(|m| m.id == id)?;
        let x = Xform::new(&m.placement, self.rates.voxel_m);
        let face = dominant_axis(m.placement.rotation.inverse() * normal.as_vec3());
        // Step just inside the face to find the aimed block.
        let local = x.to_local(point) - face.as_vec3() * (self.rates.voxel_m * 0.5);
        let aimed = IVec3::new((local.x / BLOCK_M).round() as i32, (local.y / BLOCK_M).floor() as i32, (local.z / BLOCK_M).round() as i32);
        Some((x.to_world(aimed.as_vec3() * BLOCK_M), m.placement.rotation))
    }

    /// Closest free face-adjacent grid slot within `radius` of the aimed block's `center`
    /// (both world voxels). Column height never increases the sideways capture distance.
    pub fn snap_near(&self, center: Vec3, radius: f32) -> Option<(Vec3, Quat)> {
        let mut closest = (radius * self.rates.voxel_m).powi(2);
        let mut snapped = None;
        for m in &self.machines {
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            let local = x.to_local(center);
            let blocks = column_blocks(&m.placement) as f32;
            let level = (local.y / BLOCK_M - 0.5).round().clamp(0.0, blocks - 1.0);
            // Slot centres beside the footprint, in blocks; a wide footprint has several per side.
            let out = footprint_half(&m.placement) / BLOCK_M + 0.5;
            let across = |v: f32| (v / BLOCK_M).round().clamp(1.0 - out, out - 1.0);
            let (ax, az) = (across(local.x), across(local.z));
            // Four side slots at the aimed level and the two ends: constant work even for a tower.
            let side = Vec3::Y * level;
            for slot in [
                side + Vec3::new(out, 0.0, az),
                side + Vec3::new(-out, 0.0, az),
                side + Vec3::new(ax, 0.0, out),
                side + Vec3::new(ax, 0.0, -out),
                Vec3::new(ax, blocks, az),
                Vec3::new(ax, -1.0, az),
            ] {
                let slot = slot * BLOCK_M;
                let center = slot + Vec3::Y * (BLOCK_M * 0.5);
                let distance = center.distance_squared(local);
                if distance > closest || self.occupied.contains_key(&x.to_world(center).floor().as_ivec3()) {
                    continue;
                }
                closest = distance;
                snapped = Some((x.to_world(slot), m.placement.rotation));
            }
        }
        snapped
    }

    /// Empty block beside a building under the view ray, including when the ray misses the
    /// building itself. `reach` is capped at the first world hit, so terrain occludes the grid.
    /// Tests six neighbouring boxes per building.
    pub fn snap_along_ray(&self, eye: Vec3, look: Vec3, reach: f32) -> Option<(Vec3, Quat)> {
        let look = look.normalize_or_zero();
        if look == Vec3::ZERO || reach <= 0.0 {
            return None;
        }
        let mut closest = reach * self.rates.voxel_m;
        let mut snapped = None;
        for m in &self.machines {
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            let eye = x.to_local(eye);
            let dir = m.placement.rotation.inverse() * look;
            let h = footprint_half(&m.placement);
            let (lo, hi) = (Vec3::new(-h, 0.0, -h), Vec3::new(h, column_blocks(&m.placement) as f32 * BLOCK_M, h));
            // Slots beside a wide footprint line up with the block the ray passes.
            let reach = (h / BLOCK_M - 0.5).max(0.0);
            let across = |v: f32| (v / BLOCK_M).round().clamp(-reach, reach) * BLOCK_M;
            for axis in 0..3 {
                for sign in [-1.0, 1.0] {
                    let (mut a, mut b) = (lo, hi);
                    a[axis] = if sign > 0.0 { hi[axis] } else { lo[axis] - BLOCK_M };
                    b[axis] = a[axis] + BLOCK_M;
                    let Some(distance) = ray_box_entry(eye, dir, a, b, closest) else { continue };
                    let point = eye + dir * (distance + 1e-4);
                    let level = (point.y / BLOCK_M).floor().clamp(0.0, column_blocks(&m.placement) as f32 - 1.0);
                    let mut slot = Vec3::new(across(point.x), level * BLOCK_M, across(point.z));
                    slot[axis] = match axis {
                        1 if sign > 0.0 => hi.y,
                        1 => -BLOCK_M,
                        _ => sign * (h + BLOCK_M * 0.5),
                    };
                    let center = x.to_world(slot + Vec3::Y * (BLOCK_M * 0.5)).floor().as_ivec3();
                    if self.occupied.contains_key(&center) {
                        continue;
                    }
                    closest = distance;
                    snapped = Some((x.to_world(slot), m.placement.rotation));
                }
            }
        }
        snapped
    }

    pub fn rails(&self) -> &crate::rail::RailSystem { &self.rails }

    pub fn rails_save(&self) -> crate::rail::RailSave { self.rails.save() }

    pub fn restore_rails(&mut self, save: crate::rail::RailSave) -> Result<(), crate::rail::RailBuildError> {
        use crate::rail::{RailBuildError, RailEndpoint};
        let rails = crate::rail::RailSystem::restore(save, self.rates.voxel_m)?;
        let ports = self.rail_ports_for(&rails);
        for endpoint in rails.sections().iter().flat_map(|s| [s.from, s.to]).chain(rails.turnarounds().iter().copied()) {
            if let RailEndpoint::Port { machine, kind } = endpoint {
                if !ports.iter().any(|p| p.machine == machine && p.kind == kind) { return Err(RailBuildError::InvalidEndpoint); }
            }
        }
        self.rails = rails;
        Ok(())
    }

    /// Connection points are on the front or back face, in world voxel coordinates.
    pub fn rail_ports(&self) -> Vec<crate::rail::RailPort> {
        self.rail_ports_for(&self.rails)
    }

    fn rail_ports_for(&self, rails: &crate::rail::RailSystem) -> Vec<crate::rail::RailPort> {
        use crate::rail::{RailEndpoint, RailPort};
        use crate::rail_geometry::RailAnchor;
        // Recessed end panels in warehouse.glb. Centreline mesh sampling
        // measures the input opening at y=0.430..1.466 and output at
        // y=0.298..1.460. A shared axis at 0.915 m is within 4 cm of both
        // centres and keeps level warehouses connectable by straight rails.
        const WAREHOUSE_PORTS_M: [f32; 2] = [-2.007, 2.079];
        const WAREHOUSE_PORT_AXIS_M: f32 = 0.915;
        let mut out = Vec::new();
        for m in &self.machines {
            let legacy_output = RailEndpoint::Port { machine: m.id, kind: PortKind::Output };
            let kinds: &[PortKind] = match m.placement.kind {
                MachineKind::Drill | MachineKind::Excavator | MachineKind::MiniExcavator
                    | MachineKind::Crusher | MachineKind::Collector => &[PortKind::Output],
                MachineKind::Container => &[PortKind::Input, PortKind::Output],
                // Keep existing saved tracks loadable until the player dismantles them.
                MachineKind::TunnelDrill if rails.connected_anchor(legacy_output).is_some()
                    || rails.turnarounds().contains(&legacy_output) => &[PortKind::Output],
                MachineKind::Compressor if rails.connected_anchor(legacy_output).is_some()
                    || rails.turnarounds().contains(&legacy_output) => &[PortKind::Input, PortKind::Output],
                MachineKind::Compressor => &[PortKind::Input],
                _ => &[],
            };
            let size = if m.placement.kind == MachineKind::Drill { drill_size(m.drill_scale) } else { m.placement.kind.size_m(m.placement.length_m) };
            for &kind in kinds {
                let side = if kind == PortKind::Output { 1.0 } else { -1.0 };
                let warehouse = m.placement.kind == MachineKind::Container;
                let z = if warehouse {
                    WAREHOUSE_PORTS_M[usize::from(kind == PortKind::Output)]
                } else {
                    side * (size.z * 0.5 + crate::rail_geometry::PORT_REACH_M)
                };
                let y = if warehouse { WAREHOUSE_PORT_AXIS_M } else { crate::rail_geometry::PORT_AXIS_M };
                let rotation = m.placement.rotation;
                let anchor = RailAnchor {
                    position: m.placement.origin + rotation * Vec3::new(0.0, y, z) / self.rates.voxel_m,
                    outward: rotation * Vec3::Z * side,
                    up: rotation * Vec3::Y,
                };
                let endpoint = RailEndpoint::Port { machine: m.id, kind };
                let saved_anchor = rails.connected_anchor(endpoint);
                let connected = saved_anchor.is_some();
                let anchor = saved_anchor.unwrap_or(anchor);
                out.push(RailPort { machine: m.id, kind, anchor, connected, depot: !warehouse && kind == kinds[0] });
            }
        }
        out
    }

    pub fn rail_endpoint_anchor(&self, endpoint: crate::rail::RailEndpoint) -> Option<crate::rail_geometry::RailAnchor> {
        use crate::rail::RailEndpoint;
        match endpoint {
            RailEndpoint::Port { machine, kind } => self.rail_ports().into_iter().find(|p| p.machine == machine && p.kind == kind).map(|p| p.anchor),
            RailEndpoint::Ground { anchor } => Some(anchor),
            RailEndpoint::Support { id, end } if end <= 1 => self.rails.supports.iter().find(|s| s.id == id && s.section.is_none()).map(|s| {
                let mut a = s.anchor; if end == 1 { a.outward = -a.outward; } a
            }),
            RailEndpoint::Free { section, end } if end <= 1 => self.rails.sections.iter().find(|s| s.id == section && matches!(if end == 0 { s.from } else { s.to }, RailEndpoint::Ground { .. })).map(|s| {
                let mut a = if end == 0 { s.anchors.0 } else { s.anchors.1 }; a.outward = -a.outward; a
            }),
            _ => None,
        }
    }

    /// First terrain cell touched by the rail envelope, in world voxels.
    fn rail_blocked_at(&self, world: &VoxelWorld, path: &crate::rail_geometry::RailPath) -> Option<Vec3> {
        let steps = (path.len_m() / (self.rates.voxel_m * 0.5)).ceil().max(1.0) as usize;
        let width = 0.039 * RAIL_SCALE / self.rates.voxel_m;
        let thickness = 0.021 * RAIL_SCALE / self.rates.voxel_m;
        for step in 0..=steps {
            let pose = path.sample(path.len_m() * step as f32 / steps as f32);
            for x in [-width, 0.0, width] {
                for y in [-thickness, 0.0, thickness] {
                    let cell = (pose.position + pose.rotation * Vec3::new(x, y, 0.0)).floor().as_ivec3();
                    if !world.in_bounds(cell) || self.rail_terrain_at(world, cell) {
                        return Some(cell.as_vec3() + Vec3::splat(0.5));
                    }
                }
            }
        }
        None
    }

    fn rail_terrain_at(&self, world: &VoxelWorld, cell: IVec3) -> bool {
        let material = world.get(cell);
        material != AIR && !(material == self.palette.hull && self.occupied.contains_key(&cell))
    }

    /// End anchors of a section as the builder routes them (ground ends aim at each other).
    pub fn rail_section_anchors(&self, from: crate::rail::RailEndpoint, to: crate::rail::RailEndpoint, mode: crate::rail_geometry::RailMode) -> Result<(crate::rail_geometry::RailAnchor, crate::rail_geometry::RailAnchor), crate::rail::RailBuildError> {
        use crate::rail::{RailBuildError as E, RailEndpoint};
        use crate::rail_geometry::RailMode;
        let mut a = self.rail_endpoint_anchor(from).ok_or(E::InvalidEndpoint)?;
        let mut b = self.rail_endpoint_anchor(to).ok_or(E::InvalidEndpoint)?;
        let direction = (b.position - a.position).try_normalize().ok_or(E::InvalidGeometry)?;
        if mode != RailMode::Corner && matches!(from, RailEndpoint::Ground { .. }) { a.outward = direction; }
        if mode == RailMode::Straight && matches!(to, RailEndpoint::Ground { .. }) { b.outward = -direction; }
        Ok((a, b))
    }

    /// Ghost of a section that `rail_plan` refused: the traced route, its first offence and
    /// the first blocked cell. Empty for commands that are not sections.
    pub fn rail_failure(&self, world: &VoxelWorld, command: crate::rail::RailBuild) -> Option<crate::rail::RailFailure> {
        let crate::rail::RailBuild::Section { from, to, mode } = command else { return None };
        let (a, b) = self.rail_section_anchors(from, to, mode).ok()?;
        let diagnosis = crate::rail_geometry::RailPath::diagnose(a, b, mode, self.rates.voxel_m);
        let blocked_at = match (&diagnosis.path, &diagnosis.violation) {
            (Some(path), None) => self.rail_blocked_at(world, path),
            _ => None,
        };
        Some(crate::rail::RailFailure { anchors: (a, b), diagnosis, blocked_at })
    }

    pub fn rail_plan(&self, world: &VoxelWorld, command: crate::rail::RailBuild) -> Result<crate::rail::RailPlan, crate::rail::RailBuildError> {
        use crate::rail::{RailBuild, RailBuildError as E, RailEndpoint, RailPlan, RailSupport};
        use crate::rail_geometry::RailAnchor;
        let support = |anchor: RailAnchor| -> Option<RailSupport> {
            let up = anchor.up.try_normalize()?;
            let steps = (30.0 / self.rates.voxel_m).ceil() as usize;
            for i in 1..=steps {
                let p = anchor.position - up * i as f32;
                let cell = p.floor().as_ivec3();
                if self.rail_terrain_at(world, cell) {
                    return Some(RailSupport { id: 0, anchor, ground: p + up, section: None });
                }
            }
            None
        };
        let clear_path = |path: &crate::rail_geometry::RailPath| self.rail_blocked_at(world, path).is_none();
        let mut plan = RailPlan { command, path: None, auto_supports: Vec::new(), revision: self.rails.revision, anchors: None };
        match command {
            RailBuild::Section { from, to, mode } => {
                if from == to || self.rails.connected(from) || self.rails.connected(to) { return Err(E::Occupied); }
                let mut ports = Vec::new();
                for endpoint in [from, to] {
                    if matches!(endpoint, RailEndpoint::Port { .. }) { ports.push(endpoint); }
                    if let Some(id) = self.rails.attached_section(endpoint) { ports.extend(self.rails.component_ports(id)); }
                }
                if ports.len() > 2 { return Err(E::InvalidEndpoint); }
                if let [RailEndpoint::Port { machine: a, kind: ka }, RailEndpoint::Port { machine: b, kind: kb }] = ports.as_slice() {
                    if a == b || ka == kb { return Err(E::InvalidEndpoint); }
                }
                let (a, b) = self.rail_section_anchors(from, to, mode)?;
                let path = crate::rail_geometry::RailPath::between(a, b, mode, self.rates.voxel_m).ok_or(E::InvalidGeometry)?;
                if !clear_path(&path) { return Err(E::Collision); }
                for pose in path.support_poses(2.0) {
                    let anchor = RailAnchor { position: pose.position, outward: pose.rotation * Vec3::Z, up: world.up_at(pose.position) };
                    if !self.rails.supports.iter().any(|s| s.anchor.position.distance(anchor.position) * self.rates.voxel_m < 0.25 * RAIL_SCALE) {
                        plan.auto_supports.extend(support(anchor));
                    }
                }
                for (endpoint, anchor) in [(from, a), (to, b)] {
                    if matches!(endpoint, RailEndpoint::Ground { .. }) &&
                        !self.rails.supports.iter().chain(plan.auto_supports.iter()).any(|s| s.anchor.position.distance(anchor.position) * self.rates.voxel_m < 0.25 * RAIL_SCALE) {
                        plan.auto_supports.extend(support(anchor));
                    }
                }
                plan.anchors = Some((a, b));
                plan.path = Some(path);
            }
            RailBuild::Support { anchor } => {
                if !anchor.position.is_finite() || anchor.up.try_normalize().is_none() || anchor.outward.try_normalize().is_none() { return Err(E::InvalidGeometry); }
                plan.auto_supports.push(support(anchor).ok_or(E::Collision)?);
            }
            RailBuild::Turnaround { port } => {
                if !matches!(port, RailEndpoint::Port { .. }) || self.rails.turnarounds.contains(&port) { return Err(E::InvalidEndpoint); }
                let anchor = self.rail_endpoint_anchor(port).ok_or(E::InvalidEndpoint)?;
                let path = crate::rail_geometry::RailPath::turnaround(anchor, self.rates.voxel_m);
                if !clear_path(&path) { return Err(E::Collision); }
                plan.path = Some(path);
            }
            RailBuild::Cart { section, distance_m, lane } => {
                let s = self.rails.sections.iter().find(|s| s.id == section).ok_or(E::NotFound)?;
                if !distance_m.is_finite() || !(0.0..=s.path.len_m()).contains(&distance_m) { return Err(E::InvalidEndpoint); }
                let route = self.rails.route(section).ok_or(E::IncompleteLine)?;
                if self.rails.carts.iter().filter(|c| route.iter().any(|(id, _)| *id == c.section)).count() >= crate::rail::LINE_CART_CAPACITY { return Err(E::CartLimit); }
                if self.rails.carts.iter().any(|c| route.iter().any(|(id, _)| *id == c.section)
                    && !matches!(c.phase, crate::rail::RailCartPhase::Parked { .. }) && c.lane != lane) { return Err(E::Occupied); }
                let reserved = self.rails.carts.iter().filter(|c| route.iter().any(|(id, _)| *id == c.section) &&
                    (c.lane == lane) != matches!(c.phase, crate::rail::RailCartPhase::Turnaround { .. })).count();
                if self.rails.terminals(&route).is_some() {
                    if reserved >= crate::rail::DEPOT_CAPACITY { return Err(E::DepotFull); }
                    if self.rails.carts.iter().any(|c| c.section == section && (c.distance_m - distance_m).abs() < crate::rail::CART_SPACING_M) { return Err(E::TooClose); }
                } else {
                    let lengths = self.rails.section_lengths(&route);
                    let total: f32 = lengths.iter().sum();
                    let candidate = crate::rail::RailCart {
                        id: 0, section, distance_m, lane, cargo: BTreeMap::new(),
                        phase: crate::rail::RailCartPhase::Travelling,
                    };
                    let position = crate::rail::RailSystem::route_position(&route, &lengths, &candidate).unwrap();
                    for cart in &self.rails.carts {
                        if let Some(other) = crate::rail::RailSystem::route_position(&route, &lengths, cart) {
                            let gap = (position - other).abs();
                            if gap.min(total - gap) <= crate::rail::CART_SPACING_M { return Err(E::TooClose); }
                        }
                    }
                }
            }
        }
        Ok(plan)
    }

    pub fn rail_commit(&mut self, world: &VoxelWorld, plan: crate::rail::RailPlan) -> Result<(), crate::rail::RailBuildError> {
        use crate::rail::{RailBuild, RailBuildError as E, RailCart, RailCartPhase, RailSection};
        if plan.revision != self.rails.revision { return Err(E::StalePlan); }
        let plan = self.rail_plan(world, plan.command)?;
        match plan.command {
            RailBuild::Section { from, to, mode } => {
                let id = self.rails.allocate_id();
                self.rails.sections.push(RailSection { id, from, to, mode, path: plan.path.ok_or(E::InvalidGeometry)?, anchors: plan.anchors.ok_or(E::InvalidGeometry)? });
                for mut support in plan.auto_supports { support.id = self.rails.allocate_id(); support.section = Some(id); self.rails.supports.push(support); }
            }
            RailBuild::Support { .. } => { let mut support = plan.auto_supports.into_iter().next().ok_or(E::Collision)?; support.id = self.rails.allocate_id(); self.rails.supports.push(support); }
            RailBuild::Turnaround { port } => self.rails.turnarounds.push(port),
            RailBuild::Cart { section, distance_m, lane } => {
                let id = self.rails.allocate_id();
                self.rails.carts.push(RailCart { id, section, distance_m, lane, cargo: BTreeMap::new(), phase: RailCartPhase::Travelling });
            }
        }
        self.rails.revision = self.rails.revision.wrapping_add(1);
        Ok(())
    }

    pub fn remove_rail(&mut self, id: u32) -> Result<(), crate::rail::RailBuildError> {
        use crate::rail::{RailBuildError as E, RailEndpoint};
        if let Some(i) = self.rails.sections.iter().position(|s| s.id == id) {
            let component = self.rails.component(id);
            self.rails.clear_empty_carts(&component)?;
            let removed = self.rails.sections.remove(i);
            let mut detached = Vec::new();
            for section in &mut self.rails.sections {
                if matches!(section.from, RailEndpoint::Free { section: owner, .. } if owner == id) {
                    section.from = RailEndpoint::Ground { anchor: section.anchors.0 };
                    detached.push((section.id, section.anchors.0.position));
                }
                if matches!(section.to, RailEndpoint::Free { section: owner, .. } if owner == id) {
                    section.to = RailEndpoint::Ground { anchor: section.anchors.1 };
                    detached.push((section.id, section.anchors.1.position));
                }
            }
            for support in &mut self.rails.supports {
                if support.section == Some(id) {
                    if let Some((new_id, _)) = detached.iter().find(|(_, p)| p.distance(support.anchor.position) * self.rates.voxel_m < 0.25 * RAIL_SCALE) {
                        support.section = Some(*new_id);
                    }
                }
            }
            self.rails.turnarounds.retain(|p| *p != removed.from && *p != removed.to);
            self.rails.supports.retain(|s| s.section != Some(id));
        } else if let Some(i) = self.rails.supports.iter().position(|s| s.id == id) {
            if self.rails.supports[i].section.is_some() { return Err(E::InUse); }
            if self.rails.sections.iter().any(|s| [s.from, s.to].iter().any(|e| matches!(e, RailEndpoint::Support { id: support, .. } if *support == id))) { return Err(E::InUse); }
            self.rails.supports.remove(i);
        } else { return Err(E::NotFound); }
        self.rails.revision = self.rails.revision.wrapping_add(1);
        Ok(())
    }

    pub fn remove_turnaround(&mut self, port: crate::rail::RailEndpoint) -> Result<(), crate::rail::RailBuildError> {
        let component = self.rails.sections.iter().find(|s| s.from == port || s.to == port).map(|s| self.rails.component(s.id)).unwrap_or_default();
        let i = self.rails.turnarounds.iter().position(|p| *p == port).ok_or(crate::rail::RailBuildError::NotFound)?;
        self.rails.clear_empty_carts(&component)?;
        self.rails.turnarounds.remove(i);
        self.rails.revision = self.rails.revision.wrapping_add(1);
        Ok(())
    }

    pub fn remove_rail_cart(&mut self, id: u32) -> Result<(), crate::rail::RailBuildError> {
        let i = self.rails.carts.iter().position(|c| c.id == id).ok_or(crate::rail::RailBuildError::NotFound)?;
        if !self.rails.carts[i].cargo.is_empty() { return Err(crate::rail::RailBuildError::InUse); }
        self.rails.carts.remove(i);
        self.rails.revision = self.rails.revision.wrapping_add(1);
        Ok(())
    }

    pub fn rail_cart_pose(&self, cart: &crate::rail::RailCart) -> Option<crate::rail_geometry::RailPose> {
        let section = self.rails.sections.iter().find(|s| s.id == cart.section)?;
        let route = self.rails.route(cart.section)?;
        let reversed = route.iter().find(|(id, _)| *id == cart.section)?.1;
        let mut pose = section.path.sample(cart.distance_m);
        if reversed { pose.rotation *= Quat::from_rotation_y(std::f32::consts::PI); }
        if cart.lane == crate::rail::RailLane::Lower {
            pose.rotation *= Quat::from_rotation_x(std::f32::consts::PI);
        }
        Some(pose)
    }

    /// Find the entire complete line for this exact terminal, including the
    /// arrival lane of carts physically waiting in its depot.
    fn rail_depot_route(&self, endpoint: crate::rail::RailEndpoint) -> Option<(Vec<(u32, bool)>, crate::rail::RailLane)> {
        use crate::rail::{RailEndpoint, RailLane};
        let RailEndpoint::Port { machine, kind } = endpoint else { return None };
        let section = self.rails.sections.iter().find(|s| s.from == endpoint || s.to == endpoint)?;
        let route = self.rails.route(section.id)?;
        let (source, destination) = self.rails.terminals(&route)?;
        let lane = match kind {
            PortKind::Output if source == machine => RailLane::Lower,
            PortKind::Input if destination == machine => RailLane::Upper,
            _ => return None,
        };
        Some((route, lane))
    }

    pub fn rail_depot_carts(&self, endpoint: crate::rail::RailEndpoint) -> Vec<&crate::rail::RailCart> {
        use crate::rail::RailCartPhase;
        let Some((route, lane)) = self.rail_depot_route(endpoint) else { return Vec::new() };
        self.rails.carts.iter().filter(|cart| cart.lane == lane
            && matches!(cart.phase, RailCartPhase::Parked { .. } | RailCartPhase::Waiting)
            && route.iter().any(|(id, _)| *id == cart.section)).collect()
    }

    pub fn rail_depot_status(&self, endpoint: crate::rail::RailEndpoint) -> Option<crate::rail::RailDepotStatus> {
        use crate::rail::{RailCartPhase, RailDepotStatus, RailEndpoint, DEPOT_CAPACITY, LINE_CART_CAPACITY};
        if !matches!(endpoint, RailEndpoint::Port { .. }) { return None; }
        self.rail_endpoint_anchor(endpoint)?;
        let mut status = RailDepotStatus { capacity: DEPOT_CAPACITY, line_count: 0, line_capacity: LINE_CART_CAPACITY,
            complete_line: false, waiting: 0, reserved: 0, blocked_with_cargo: false };
        let Some((route, lane)) = self.rail_depot_route(endpoint) else { return Some(status) };
        status.complete_line = true;
        for cart in self.rails.carts.iter().filter(|c| route.iter().any(|(id, _)| *id == c.section)) {
            status.line_count += 1;
            if (cart.lane == lane) != matches!(cart.phase, RailCartPhase::Turnaround { .. }) { status.reserved += 1; }
            if cart.lane == lane && matches!(cart.phase, RailCartPhase::Parked { .. } | RailCartPhase::Waiting) {
                status.waiting += 1;
                status.blocked_with_cargo |= !cart.cargo.is_empty();
            }
        }
        Some(status)
    }

    /// Add a new empty cart directly into the selected depot, not into the
    /// live traffic on the track. It leaves through the normal parked phase.
    pub fn add_rail_depot_cart(&mut self, endpoint: crate::rail::RailEndpoint) -> Result<(), crate::rail::RailBuildError> {
        use crate::rail::{RailBuildError as E, RailCart, RailCartPhase, RailLane, RailSystem};
        let (route, lane) = self.rail_depot_route(endpoint).ok_or(E::IncompleteLine)?;
        let status = self.rail_depot_status(endpoint).ok_or(E::InvalidEndpoint)?;
        if status.line_count >= status.line_capacity { return Err(E::CartLimit); }
        if status.reserved >= status.capacity { return Err(E::DepotFull); }
        let lengths = self.rails.section_lengths(&route);
        let mut cart = RailCart { id: 0, section: route[0].0, distance_m: 0.0, lane,
            cargo: BTreeMap::new(), phase: RailCartPhase::Waiting };
        let position = if lane == RailLane::Upper { lengths.iter().sum() } else { 0.0 };
        RailSystem::move_cart(&route, &lengths, &mut cart, position);
        let slot = self.rails.free_depot_slot(&route, &cart).ok_or(E::DepotFull)?;
        cart.id = self.rails.allocate_id();
        cart.phase = RailCartPhase::Parked { slot };
        self.rails.carts.push(cart);
        self.rails.revision = self.rails.revision.wrapping_add(1);
        Ok(())
    }

    /// Only remove the explicitly requested empty cart still waiting in this
    /// depot. A delayed or concurrent action cannot erase a moving/loaded cart.
    pub fn take_rail_depot_cart(&mut self, endpoint: crate::rail::RailEndpoint, id: u32) -> Result<(), crate::rail::RailBuildError> {
        use crate::rail::RailBuildError as E;
        let cart = self.rail_depot_carts(endpoint).into_iter().find(|c| c.id == id).ok_or(E::NotFound)?;
        if !cart.cargo.is_empty() { return Err(E::InUse); }
        self.remove_rail_cart(id)
    }

    /// Reason a cart waits, or `None` while it is moving.
    pub fn rail_cart_wait(&self, cart: &crate::rail::RailCart) -> Option<crate::rail::RailWait> {
        use crate::rail::{RailCartPhase as Phase, RailLane, RailWait};
        let rails = &self.rails;
        let route = rails.route(cart.section)?;
        match cart.phase {
            Phase::Waiting | Phase::Entering { .. } | Phase::Turnaround { .. } => {
                rails.free_depot_slot(&route, cart).is_none().then_some(RailWait::DepotFull)
            }
            Phase::Parked { .. } => {
                let target = match cart.lane {
                    RailLane::Upper if !cart.cargo.is_empty() => return Some(RailWait::ReceiverFull),
                    RailLane::Lower if cart.cargo.is_empty() => return Some(RailWait::NoCargo),
                    RailLane::Upper => RailLane::Lower,
                    RailLane::Lower => RailLane::Upper,
                };
                let lengths = rails.section_lengths(&route);
                rails.departure_blocked(&route, &lengths, cart.id, target)
                    .then_some(RailWait::TrackBusy)
            }
            Phase::Travelling => None,
        }
    }

    fn rail_load(&mut self, machine: u32, destination: u32, cargo: &mut BTreeMap<MaterialId, u32>, materials: &MaterialRegistry) {
        let room = crate::rail::CART_CAPACITY.saturating_sub(cargo.values().sum());
        if room == 0 { return; }
        let compressed_only = match self.machines.iter().find(|m| m.id == destination).map(|m| &m.state) {
            Some(State::Storage(_)) => false,
            Some(State::Compressor { .. }) => true,
            _ => return,
        };
        let accepts = |material: MaterialId| !compressed_only || materials.compressed(material).is_some();
        let Some(m) = self.machines.iter_mut().find(|m| m.id == machine) else { return };
        match &mut m.state {
            State::Drill { buffer, .. } => {
                let mut left = room;
                buffer.retain(|&material| {
                    if left > 0 && accepts(material) { left -= 1; *cargo.entry(material).or_default() += 1; false } else { true }
                });
            }
            State::Storage(items) | State::Compressor { output: items, .. } | State::Rig(Rig { items, .. }) => {
                let mut left = room;
                for (&mat, count) in items.iter_mut() {
                    if !accepts(mat) { continue; }
                    let n = left.min(*count); *count -= n; left -= n;
                    if n > 0 { *cargo.entry(mat).or_default() += n; }
                    if left == 0 { break; }
                }
                items.retain(|_, n| *n > 0);
            }
            _ => {}
        }
    }

    fn rail_unload(&mut self, machine: u32, cargo: &mut BTreeMap<MaterialId, u32>, materials: &MaterialRegistry) {
        let Some(m) = self.machines.iter_mut().find(|m| m.id == machine) else { return };
        let (items, capacity, compressed_only) = match &mut m.state {
            State::Storage(items) => (items, 20_000u32, false),
            State::Compressor { input, .. } => (input, 500u32, true),
            _ => return,
        };
        let room_before = capacity.saturating_sub(items.values().sum());
        let mut room = room_before;
        for (&mat, count) in cargo.iter_mut() {
            if compressed_only && materials.compressed(mat).is_none() { continue; }
            let n = room.min(*count); *count -= n; room -= n;
            if n > 0 { *items.entry(mat).or_default() += n; }
            if room == 0 { break; }
        }
        cargo.retain(|_, n| *n > 0);
        if compressed_only {
            let accepted = room_before - room;
            self.campaign.production.delivered = self.campaign.production.delivered.saturating_add(u64::from(accepted));
        }
    }

    fn tick_rails(&mut self, materials: &MaterialRegistry) {
        use crate::rail::{RailCartPhase as Phase, RailLane};
        let mut rails = std::mem::take(&mut self.rails);
        let speed = crate::rail::CART_SPEED_M_S / TICK_HZ;
        for i in 0..rails.carts.len() {
            let mut cart = rails.carts[i].clone();
            let Some(route) = rails.route(cart.section) else { continue };
            if !route.iter().any(|(id, _)| *id == cart.section) { continue; }
            let lengths = rails.section_lengths(&route);
            let total: f32 = lengths.iter().sum();
            let global = |c: &crate::rail::RailCart| crate::rail::RailSystem::route_position(&route, &lengths, c);
            let Some((source, destination)) = rails.terminals(&route) else {
                let current = global(&cart).unwrap();
                let direction = if cart.lane == RailLane::Upper { 1.0 } else { -1.0 };
                let mut advance = speed;
                for other in &rails.carts {
                    if other.id == cart.id { continue; }
                    if let Some(position) = global(other) {
                        let gap = ((position - current) * direction).rem_euclid(total);
                        advance = advance.min((gap - crate::rail::CART_SPACING_M).max(0.0));
                    }
                }
                let next = (current + direction * advance).rem_euclid(total);
                crate::rail::RailSystem::move_cart(&route, &lengths, &mut cart, next);
                rails.carts[i] = cart;
                continue;
            };
            // Older saves can contain carts travelling in opposite directions on
            // what is now one physical track. Retire the higher-id direction to
            // its destination depot before advancing either cart.
            if matches!(cart.phase, Phase::Travelling) && rails.carts.iter().any(|c| c.id < cart.id && c.lane != cart.lane && matches!(c.phase, Phase::Travelling | Phase::Waiting) && global(c).is_some()) {
                if let Some(slot) = rails.free_depot_slot(&route, &cart) {
                    let j = if cart.lane == RailLane::Upper { route.len() - 1 } else { 0 };
                    cart.section = route[j].0;
                    let end = if cart.lane == RailLane::Upper { lengths[j] } else { 0.0 };
                    cart.distance_m = if route[j].1 { lengths[j] - end } else { end };
                    cart.phase = Phase::Parked { slot };
                }
            }
            match cart.phase {
                Phase::Travelling => {
                    let current = global(&cart).unwrap();
                    let forward = cart.lane == RailLane::Upper;
                    let mut next = if forward { (current + speed).min(total) } else { (current - speed).max(0.0) };
                    for other in &rails.carts {
                        if other.id == cart.id || other.lane != cart.lane || matches!(other.phase, Phase::Parked { .. }) { continue; }
                        if let Some(pos) = global(other) {
                            if forward && pos >= current { next = next.min((pos - crate::rail::CART_SPACING_M).max(current)); }
                            if !forward && pos <= current { next = next.max((pos + crate::rail::CART_SPACING_M).min(current)); }
                        }
                    }
                    crate::rail::RailSystem::move_cart(&route, &lengths, &mut cart, next);
                    if (forward && next >= total) || (!forward && next <= 0.0) { cart.phase = Phase::Waiting; }
                }
                Phase::Waiting | Phase::Entering { .. } | Phase::Turnaround { .. } => {
                    // Legacy loop phases rejoin the depot queue before departure.
                    if let Some(slot) = rails.free_depot_slot(&route, &cart) {
                        cart.phase = Phase::Parked { slot };
                    }
                }
                Phase::Parked { .. } => {
                    if cart.lane == RailLane::Upper { self.rail_unload(destination, &mut cart.cargo, materials); }
                    if cart.lane == RailLane::Lower && cart.cargo.is_empty() { self.rail_load(source, destination, &mut cart.cargo, materials); }
                    let ready = if cart.lane == RailLane::Upper { cart.cargo.is_empty() } else { !cart.cargo.is_empty() };
                    let target = if cart.lane == RailLane::Upper { RailLane::Lower } else { RailLane::Upper };
                    if ready && !rails.departure_blocked(&route, &lengths, cart.id, target) {
                        cart.lane = target;
                        cart.phase = Phase::Travelling;
                    }
                }
            }
            rails.carts[i] = cart;
        }
        self.rails = rails;
    }

    /// Input and output connection poses of buildings.
    pub fn ports(&self) -> Vec<Port> {
        let mut ports = Vec::new();
        for m in self.machines.iter().filter(|m| m.build_ticks_left == 0) {
            match m.placement.kind {
                MachineKind::Drill => {
                    if let Some((origin, rotation)) = self.output_block(m.id) {
                        ports.push(Port { machine: m.id, kind: PortKind::Output, pose: PortPose { origin, rotation } });
                    }

                }
                _ => {}
            }
        }
        ports
    }

    /// Changes whenever any cell changes owner; equal values mean equal placement answers.
    pub fn occupancy_revision(&self) -> u64 {
        self.occupied.revision
    }

    /// Origin and rotation of the building slot receiving a drill's output.
    pub fn output_block(&self, id: u32) -> Option<(Vec3, Quat)> {
        let m = self.machines.iter().find(|m| m.id == id)?;
        let level = match m.placement.kind {
            MachineKind::Drill => 0,
            _ => return None,
        };
        let x = Xform::new(&m.placement, self.rates.voxel_m);
        let forward = if !m.legacy_drill { (drill_size(m.drill_scale).z + drill_port_m(false, m.drill_scale)) * 0.5 } else { BLOCK_M };
        Some((x.to_world(Vec3::new(0.0, level as f32 * BLOCK_M, forward)), m.placement.rotation))
    }

    /// Building geometry and moving parts. `alpha` (0..1) is
    /// the fraction of the current tick elapsed, so moving parts glide between ticks.
    pub fn visuals(&self, alpha: f32) -> Vec<Visual> {
        self.visuals_impl(alpha, false)
    }

    /// Box visuals for the scene that also draws imported models.
    pub fn visuals_with_models(&self, alpha: f32) -> Vec<Visual> {
        self.visuals_impl(alpha, true)
    }

    fn visuals_impl(&self, alpha: f32, imported_models: bool) -> Vec<Visual> {
        let mut out: Vec<Visual> = Vec::new();
        for m in &self.machines {
            if !imported_models || !matches!(m.placement.kind, MachineKind::Drill | MachineKind::Compressor | MachineKind::Container | MachineKind::Platform) {
                out.extend(m.visuals.iter().copied());
            }
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            match (&m.state, m.function.as_ref()) {

                (State::Drill { front, lift, clock, turning, .. }, Function::Drill { bore }) if *front > 0 && !(imported_models && m.placement.kind == MachineKind::Drill && !m.legacy_drill) => {
                    let v = self.rates.voxel_m;
                    let bore_m = DRILL_BORE_M;
                    let h = bore_m * 0.5;
                    let bottom = -(*front as f32) * v;
                    for &head in &bore.heads {
                        let x = Xform { origin: x.to_world(head), ..x };
                        let plain = |min: Vec3, max: Vec3, material: MaterialId| Visual { obb: x.obb(min, max), material, block: 0.0 };
                        // Casing drawn as an open truss so the auger shows; the wall itself is the
                        // invisible structure band of the shaft.
                        let t = CASING_WALL_VOXELS * v;
                        let rings = (-bottom / CASING_RING_PITCH_M) as usize;
                        let half_span = h * (std::f32::consts::PI / 16.0).tan();
                        for i in 0..16 {
                            let angle = i as f32 * std::f32::consts::TAU / 16.0;
                            let segment = Xform { rotation: x.rotation * Quat::from_rotation_y(angle), ..x };
                            let mut frame = |width: f32, lo: f32, hi: f32| {
                                let obb = segment.obb(Vec3::new(-width, lo, h - t), Vec3::new(width, hi, h));
                                out.push(Visual { obb, material: self.palette.frame, block: 0.0 });
                            };
                            if i % 4 == 0 {
                                frame(t * 0.5, bottom, 0.0);
                            }
                            for k in 1..=rings {
                                let y = -(k as f32) * CASING_RING_PITCH_M;
                                frame(half_span, y - t * 0.5, y + t * 0.5);
                            }
                        }
                        // Auger: a rod and one blade per pitch, a quarter turn apart, grown to the front.
                        out.push(plain(Vec3::new(-0.025, bottom, -0.025), Vec3::new(0.025, 0.0, 0.025), self.palette.light));
                        let turned = (*clock as f32 + if *turning { alpha } else { 0.0 }) / TICK_HZ;
                        let spin = turned * AUGER_TURNS_PER_S * std::f32::consts::TAU;
                        let blades = (-bottom / AUGER_BLADE_PITCH_M) as usize;
                        // Height of each batch on the auger; a blade carrying one is drawn loaded.
                        let mut loads: Vec<Option<MaterialId>> = vec![None; blades];
                        for batch in lift {
                            let left_s = (batch.arrival as f32 - *clock as f32 - if *turning { alpha } else { 0.0 }) / TICK_HZ;
                            let y = drill_port_m(m.legacy_drill, m.drill_scale) - left_s.max(0.0) * AUGER_LIFT_SPEED;
                            // A shallow shaft can already carry material before its first full blade fits.
                            if blades > 0 && y < 0.0 && y > bottom {
                                let blade = ((-y / AUGER_BLADE_PITCH_M) as usize).min(blades - 1);
                                loads[blade].get_or_insert(batch.material);
                            }
                        }
                        let radius = h - t - 0.02;
                        for (i, load) in loads.iter().enumerate() {
                            let y = -(i as f32 + 0.5) * AUGER_BLADE_PITCH_M;
                            let angle = spin + i as f32 * std::f32::consts::FRAC_PI_4;
                            let blade = |half: Vec3, lift_m: f32, material| Visual {
                                obb: Obb {
                                    center: x.to_world(Vec3::new(0.0, y + lift_m, 0.0)),
                                    half_extents: half * x.scale,
                                    rotation: m.placement.rotation * Quat::from_rotation_y(angle),
                                },
                                material,
                                block: 0.0,
                            };
                            out.push(blade(Vec3::new(radius, 0.01, 0.04), 0.0, self.palette.dark));
                            if let Some(material) = *load {
                                out.push(blade(Vec3::new(radius * 0.8, 0.02, 0.035), 0.03, material));
                            }
                        }
                    }
                }

                (State::Rocket(rocket), _) => {
                    rocket::rocket_visuals(x, rocket, self.tick, alpha, m.placement.kind == MachineKind::CargoCapsule, &self.palette, &mut out);
                }
                _ => {}
            }
        }
        out
    }

    /// One-line status of the machine owning `cell`.
    pub fn describe(&self, world: &VoxelWorld, cell: IVec3) -> Option<String> {
        let id = *self.occupied.get(&cell)?;
        let m = self.machines.iter().find(|m| m.id == id)?;
        let name = m.placement.kind.display_name();
        let v = self.rates.voxel_m;
        if m.build_ticks_left > 0 {
            let progress = m.build_progress(0.0).unwrap_or(0.0);
            return Some(format!("{name}: building, {:.0}%", progress * 100.0));
        }
        Some(match (&m.state, m.function.as_ref()) {
            (State::Drill { buffer, depth, status, lift_held, .. }, _) => format!(
                "{name}: depth {:.1} m, lifting {:.2} m3, buffer {}/∞, {status:?}, power {:.0}%",
                *depth as f32 * v,
                *lift_held as f32 * v.powi(3),
                buffer.len(),
                drill_efficiency(world, m.placement.origin) * 100.0
            ),

            (State::Rocket(rocket), _) => {
                let requirements = self.current_quota_requirements();
                let status = rocket.status(self.tick, self.campaign.quota, &requirements, &self.compressed_for, &self.campaign.offers, &self.campaign.selected_offers);
                match status.phase {
                    RocketPhase::Loading => format!(
                        "{name}: loading {:.0} / {:.0} kg, worth {:.0} cr",
                        status.loaded_kg, status.quota_kg, status.value
                    ),
                    RocketPhase::Flight => format!("{name}: in flight, back in {:.0} s", status.seconds_left),
                    phase => format!("{name}: {phase:?}"),
                }
            }
            _ => name.to_string(),
        })
    }

    /// Status lines of every machine, in build order, for logs.
    pub fn describe_all(&self, world: &VoxelWorld) -> Vec<String> {
        self.machines
            .iter()
            .filter_map(|m| {
                let cell = Xform::new(&m.placement, self.rates.voxel_m).to_world(Vec3::new(0.0, BLOCK_M * 0.5, 0.0)).floor().as_ivec3();
                self.describe(world, cell)
            })
            .collect()
    }

    /// Cargo aboard all rockets.
    pub fn rocket_contents(&self) -> BTreeMap<MaterialId, u32> {
        let mut out = BTreeMap::new();
        for m in &self.machines {
            if let State::Rocket(rocket) = &m.state {
                for (&mat, &n) in &rocket.contents {
                    *out.entry(mat).or_insert(0) += n;
                }
            }
        }
        out
    }

    fn current_quota_requirements(&self) -> BTreeMap<MaterialId, u32> {
        self.quota_materials.iter().filter(|(starts_at, _, _)| self.campaign.quota >= *starts_at).map(|&(starts_at, material, initial)| {
            let trip = self.campaign.quota.saturating_sub(starts_at) as f64 + 1.0;
            let voxels = (initial as f64 * trip * trip).min(u32::MAX as f64) as u32;
            (material, voxels)
        }).collect()
    }

    /// The first rocket's state, for the HUD.
    pub fn rocket(&self) -> Option<RocketStatus> {
        let requirements = self.current_quota_requirements();
        self.machines.iter().find_map(|m| match &m.state {
            State::Rocket(rocket) => {
                let mut status = rocket.status(
                    self.tick, self.campaign.quota, &requirements, &self.compressed_for,
                    &self.campaign.offers, &self.campaign.selected_offers,
                );
                status.offer_labels = self.campaign.offers.iter().map(|&reward| self.campaign.reward_label(reward, &[])).collect();
                let mut earlier = Vec::new();
                for &index in &self.campaign.selected_offers {
                    if let Some(&reward) = self.campaign.offers.get(index) {
                        status.selection_preview.push(self.campaign.reward_label(reward, &earlier));
                        earlier.push(index);
                    }
                }
                Some(status)
            }
            _ => None,
        })
    }

    /// Public snapshots and bounded operations for machine inventory panels.
    pub fn inventory_at(&self, cell: IVec3) -> Option<MachineInventory> {
        let id = *self.occupied.get(&cell)?;
        let machine = self.machines.iter().find(|m| m.id == id && m.build_ticks_left == 0)?;
        let (input, output, capacity, read_only) = match &machine.state {
            State::Drill { buffer, .. } => {
                let mut output = BTreeMap::new();
                for &material in buffer { *output.entry(material).or_default() += 1; }
                (BTreeMap::new(), output, u32::MAX, false)
            }
            State::Compressor { input, output, .. } => (input.clone(), output.clone(), 500, false),
            State::Storage(items) => (items.clone(), BTreeMap::new(), 20_000, false),
            State::Rig(rig) => (BTreeMap::new(), rig.items.clone(), if machine.placement.kind.is_excavator() { u32::MAX } else { rigs::CAPACITY }, false),

            _ => return None,
        };
        Some(MachineInventory { id, kind: machine.placement.kind, input, output, capacity, read_only })
    }

    pub fn inventory_add(&mut self, id: u32, material: MaterialId, count: u32, materials: &MaterialRegistry) -> u32 {
        let Some(machine) = self.machines.iter_mut().find(|m| m.id == id && m.build_ticks_left == 0) else { return 0 };
        match &mut machine.state {
            State::Rig(rig) if machine.placement.kind == MachineKind::Collector && material != AIR && !materials.is_machine(material) => {
                let accepted = count.min(rig.room());
                if accepted > 0 { *rig.items.entry(material).or_default() += accepted; }
                accepted
            }
            State::Drill { buffer, .. } if materials.is_granular(material) => {
                let accepted = count.min(100_000).min(u32::MAX.saturating_sub(buffer.len().min(u32::MAX as usize) as u32));
                buffer.extend(std::iter::repeat_n(material, accepted as usize)); accepted
            }
            State::Storage(items) if material != AIR && !materials.is_machine(material) => {
                let accepted = count.min(20_000u32.saturating_sub(items.values().sum::<u32>()));
                if accepted > 0 { *items.entry(material).or_default() += accepted; } accepted
            }
            State::Compressor { input, .. } if materials.compressed(material).is_some() => {
                let accepted = count.min(500u32.saturating_sub(input.values().sum::<u32>()));
                if accepted > 0 { *input.entry(material).or_default() += accepted; } accepted
            }
            _ => 0,
        }
    }

    pub fn inventory_take(&mut self, id: u32, material: MaterialId, count: u32) -> u32 {
        let Some(machine) = self.machines.iter_mut().find(|m| m.id == id && m.build_ticks_left == 0) else { return 0 };
        match &mut machine.state {
            State::Drill { buffer, .. } => {
                let mut taken = 0; buffer.retain(|&m| { if m == material && taken < count { taken += 1; false } else { true } }); taken
            }
            State::Storage(items) | State::Rig(Rig { items, .. }) => {
                let Some(n) = items.get_mut(&material) else { return 0 }; let taken = (*n).min(count); *n -= taken;
                if *n == 0 { items.remove(&material); } taken
            }
            State::Compressor { input, output, .. } => {
                let items = if output.contains_key(&material) { output } else { input };
                let Some(n) = items.get_mut(&material) else { return 0 }; let taken = (*n).min(count); *n -= taken;
                if *n == 0 { items.remove(&material); } taken
            }
            _ => 0,
        }
    }

    /// Whether the voxel under the crosshair belongs to the rocket hull.
    pub fn is_rocket_cell(&self, cell: IVec3) -> bool {
        let Some(&id) = self.occupied.get(&cell) else { return false };
        let primary = self.cargo_ship().map(|m| m.id);
        self.machines.iter().any(|m| m.id == id && (m.placement.kind == MachineKind::Rocket || Some(id) == primary))
    }

    /// Pours `count` voxels of `material` from a hand tool into the rocket owning `cell`;
    /// returns how many it took (0 unless its bays are open for loading).
    pub fn load_rocket_at(&mut self, materials: &MaterialRegistry, cell: IVec3, material: MaterialId, count: u32) -> u32 {
        let Some(&id) = self.occupied.get(&cell) else { return 0 };
        let primary = self.cargo_ship().map(|m| m.id);
        if !self.machines.iter().any(|m| m.id == id && (m.placement.kind == MachineKind::Rocket || Some(id) == primary)) { return 0; }
        let voxel_m3 = (self.rates.voxel_m as f64).powi(3);
        self.machines.iter_mut()
            .find(|machine| machine.id == id)
            .map_or(0, |machine| match &mut machine.state {
                State::Rocket(rocket) if material != AIR && !materials.is_machine(material) => rocket.load_from_hand(materials, voxel_m3, material, count),
                _ => 0,
            })
    }

    /// Visual endpoint for explicitly created cargo effects; never collects world material.
    pub fn rocket_receiver_at(&self, cell: IVec3, from: Vec3) -> Option<Vec3> {
        let id = self.occupied.get(&cell)?;
        let primary = self.cargo_ship().map(|m| m.id);
        let machine = self.machines.iter().find(|m| m.id == *id && (m.placement.kind == MachineKind::Rocket || Some(*id) == primary))?;
        Some(rocket::receiver_near(Xform::new(&machine.placement, self.rates.voxel_m), from,
            machine.placement.kind == MachineKind::CargoCapsule))
    }

    /// Positions of the collection mouths, in world voxel coordinates.
    pub fn rocket_receivers(&self) -> Vec<Vec3> {
        let Some(machine) = self.cargo_ship() else { return Vec::new() };
        let x = Xform::new(&machine.placement, self.rates.voxel_m);
        if machine.placement.kind == MachineKind::CargoCapsule {
            return rocket::CAPSULE_MOUTHS.into_iter().map(|center| x.to_world(center)).collect();
        }
        rocket::PAD_INTAKES.iter().map(|(center, _)| x.to_world(*center)).collect()
    }

    /// Eight corners per collection zone, for diagnostics. This is a trigger, not a solid collider.
    pub fn rocket_receiver_zones(&self) -> Vec<[Vec3; 8]> {
        let Some(machine) = self.cargo_ship() else { return Vec::new() };
        let x = Xform::new(&machine.placement, self.rates.voxel_m);
        if machine.placement.kind == MachineKind::CargoCapsule {
            const SIDES: usize = 16;
            return (0..SIDES).map(|side| std::array::from_fn(|i| {
                let angle = std::f32::consts::TAU * (side + (i % 2)) as f32 / SIDES as f32;
                let (sin, cos) = angle.sin_cos();
                let radius = rocket::CAPSULE_RADIUS_M;
                let height = if i % 4 < 2 { rocket::CAPSULE_FLOOR_M } else { rocket::CAPSULE_TOP_M };
                x.to_world(Vec3::new(radius * cos, height, radius * sin))
            })).collect();
        }
        rocket::PAD_INTAKES.iter().map(|&(center, outward)| {
            let across = Vec3::Y.cross(outward);
            std::array::from_fn(|i| {
                let depth = if i < 4 { rocket::INTAKE_NEAR } else { rocket::INTAKE_FAR };
                let half = rocket::intake_half_width(depth);
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                let height = if i % 4 < 2 { -1.0 } else { 1.0 };
                x.to_world(center + outward * depth + across * side * half + Vec3::Y * height * half)
            })
        }).collect()
    }

    /// Sets the first-quota size of every required resource, voxels; a test and debugging aid.
    pub fn set_quota_voxels(&mut self, voxels: u32) {
        for rule in &mut self.quota_materials {
            rule.2 = voxels;
        }
    }

    /// Test aid: every loading rocket shuts its bays and launches with what it holds; the
    /// quota stays.
    pub fn send_rockets_off(&mut self) {
        let tick = self.tick;
        for m in &mut self.machines {
            if let State::Rocket(rocket) = &mut m.state {
                rocket.send_off(tick);
            }
        }
    }

    /// Set the base of the deck model above the terrain sampled across its footprint.
    /// Foundation legs bridge the remaining gaps down to solid rock.
    pub fn launch_site_origin(&self, world: &VoxelWorld, anchor: Vec3, rotation: Quat) -> Vec3 {
        let up = rotation * Vec3::Y;
        let center = world.center();
        let radial = anchor - center;
        let half = PAD_RADIUS_M / self.rates.voxel_m;
        // The model's base and stairs extend past the nominal foundation square.
        let reach = half + 2.5 / self.rates.voxel_m;
        let samples = (reach * self.rates.voxel_m / 0.5).ceil() as i32;
        let mut rise = 0.0f32;
        for z in -samples..=samples {
            for x in -samples..=samples {
                let offset = rotation * Vec3::new(x as f32, 0.0, z as f32) * (reach / samples as f32);
                let dir = (radial + offset).normalize();
                let ground = dir * world.generator().surface_radius(dir);
                rise = rise.max((ground - radial).dot(up));
            }
        }
        // Sink the tall base into the crater floor so the deck is reachable from the ground.
        const DECK_LOWERING_M: f32 = 2.0;
        anchor + up * (rise + (DECK_HEIGHT_M - DECK_LOWERING_M) / self.rates.voxel_m + 1.0)
    }

    /// Installs the pad and rocket at a prepared deck elevation without changing world voxels.
    pub fn place_launch_site(&mut self, world: &mut VoxelWorld, origin: Vec3, rotation: Quat) -> Result<u32, PlaceError> {
        self.install_launch_site(world, origin, rotation, MachineKind::Rocket)
    }

    /// Stands the rocket on a Foundation whose bottom hangs [`PAD_GROUND_GAP_M`] over the
    /// highest crater-floor voxel under its footprint. The terrain is never edited.
    pub fn place_crater_launch_site(&mut self, world: &mut VoxelWorld, floor: Vec3, rotation: Quat) -> Result<u32, PlaceError> {
        self.place_crater_site(world, floor, rotation, MachineKind::Rocket)
    }

    pub fn place_crater_capsule_site(&mut self, world: &mut VoxelWorld, floor: Vec3, rotation: Quat) -> Result<u32, PlaceError> {
        self.place_crater_site(world, floor, rotation, MachineKind::CargoCapsule)
    }

    /// Height of the highest solid voxel face under a pad centred above `floor`, along the pad's
    /// up axis and relative to `floor`, in voxels.
    pub fn crater_ground_rise(&self, world: &VoxelWorld, floor: Vec3, rotation: Quat) -> f32 {
        let up = rotation * Vec3::Y;
        let center = world.center();
        let radial = floor - center;
        let half = platform_edge_m(PAD_PLATFORM_M) * 0.5 / self.rates.voxel_m;
        let steps = half.round() as i32;
        let mut rise = f32::MIN;
        for z in -steps..=steps {
            for x in -steps..=steps {
                let dir = (radial + rotation * Vec3::new(x as f32, 0.0, z as f32)).normalize();
                let start = world.generator().surface_radius(dir) + 8.0;
                let Some(hit) = vi_world::raycast(world, center + dir * start, -dir, start) else { continue };
                let ground = dir * (start - hit.distance);
                rise = rise.max((ground - radial).dot(up));
            }
        }
        if rise == f32::MIN { 0.0 } else { rise }
    }

    fn place_crater_site(&mut self, world: &mut VoxelWorld, floor: Vec3, rotation: Quat, ship: MachineKind) -> Result<u32, PlaceError> {
        let rise = self.crater_ground_rise(world, floor, rotation);
        // The ship stands on a standard Foundation: its hull bottom hangs the gap over the
        // ground, the pistons reach down to the rock, the deck top is the foundation's height.
        let top = rise + (PAD_GROUND_GAP_M + PLATFORM_HEIGHT_M) / self.rates.voxel_m;
        let origin = floor + rotation * Vec3::Y * top;
        self.install_launch_site(world, origin, rotation, ship)
    }

    fn install_launch_site(&mut self, world: &mut VoxelWorld, origin: Vec3, rotation: Quat, ship: MachineKind) -> Result<u32, PlaceError> {
        let rocket = Placement::new(ship, origin, rotation);
        let rocket_layout = self.layout(&rocket);
        self.check_cells(world, &rocket, &rocket_layout.hull)?;

        let pad_origin = origin - rotation * Vec3::Y * (PLATFORM_HEIGHT_M / self.rates.voxel_m);
        let mut pad = Placement::new(MachineKind::Platform, pad_origin, rotation);
        pad.length_m = PAD_PLATFORM_M;
        let supports = self.platform_supports(world, &pad)?;
        let mut pad_layout = self.layout(&pad);
        self.add_platform_supports(world, &pad, supports, &mut pad_layout);
        self.check_cells(world, &pad, &pad_layout.hull)?;

        // The models touch at the deck. Give the rocket first claim to their shared cells.
        let id = self.install_layout(world, rocket, false, rocket_layout, None);
        self.install_layout(world, pad, true, pad_layout, Some(supports));
        Ok(id)
    }

    /// Mass held inside machines, one entry per machine. It belongs to the moon until launch.
    pub fn cargo(&self, materials: &MaterialRegistry) -> Vec<Cargo> {
        let voxel = (self.rates.voxel_m as f64).powi(3);
        let kg = |material: MaterialId, voxels: f64| MassProfile::kg(voxel * voxels, materials.get(material).density);
        let mut out = Vec::new();
        for m in &self.machines {
            let mass: f64 = match &m.state {
                State::Drill { buffer, lift, .. } => {
                    buffer.iter().map(|&mat| kg(mat, 1.0)).sum::<f64>()
                        + lift.iter().map(|b| kg(b.material, b.count as f64)).sum::<f64>()
                }

                State::Storage(items) => items.iter().map(|(&m, &n)| kg(m,n as f64)).sum(),
                State::Rig(rig) => rig.items.iter().chain(rig.bucket_cargo()).map(|(&m,&n)| kg(m,n as f64)).sum(),
                State::Compressor { input, output, .. } => input.iter().chain(output.iter()).map(|(&m, &n)| kg(m,n as f64)).sum(),
                State::Rocket(rocket) => rocket.mass_kg,
                State::Passive | State::Platform { .. } => 0.0,
            };
            if mass > 0.0 {
                out.push(Cargo { position: m.placement.origin + Vec3::splat(0.5), mass_kg: mass });
            }
        }
        for cart in self.rails.carts() {
            let mass = cart.cargo.iter().map(|(&m, &n)| kg(m, n as f64)).sum::<f64>();
            if mass > 0.0 {
                if let Some(pose) = self.rail_cart_pose(cart) {
                    out.push(Cargo { position: pose.position, mass_kg: mass });
                }
            }
        }
        if let Some((position, rotation)) = self.rocket_placement() {
            let mass_kg: f64 = self.campaign.research.spent.iter().map(|(&id, &count)| kg(id, count as f64)).sum();
            if mass_kg > 0.0 {
                let offset = if self.cargo_capsule_placement().is_some() { Vec3::new(2.0, 0.5, 0.0) } else { Vec3::new(0.0, 0.5, 2.0) };
                out.push(Cargo { position: position + rotation * offset / self.rates.voxel_m, mass_kg });
            }
        }
        out
    }

    /// No machine supplies artificial gravity.
    pub fn gravity_sources(&self) -> Vec<vi_moon::GravityGenerator> {
        Vec::new()
    }

    /// Revision retained for the simulation worker's legacy synchronization path.
    pub fn generator_revision(&self) -> u64 {
        self.generator_revision
    }

    /// How much of its nominal grinding power a drill rig delivers where it stands.
    ///
    /// A ground rig leans on the rock with its own weight, so its output follows local gravity.
    pub fn drill_efficiency(&self, world: &VoxelWorld, _kind: MachineKind, origin: Vec3) -> f32 {
        drill_efficiency(world, origin)
    }

    /// Advances all machines by one simulation tick.
    pub fn tick(&mut self, world: &mut VoxelWorld) {
        self.advance(world, None);
    }

    /// Completed production/construction world ticks.
    pub fn tick_count(&self) -> u64 { self.tick }

    /// Like [`Self::tick`], but drills and rockets beyond the budget wait, nearest to `focus`
    /// and longest waiting first.
    pub fn tick_budgeted(&mut self, world: &mut VoxelWorld, focus: Vec3, budget: MachineBudget) {
        self.tick_budgeted_with_focuses(world, std::slice::from_ref(&focus), budget);
    }

    /// Shared-world budget uses the nearest active player; construction timers,
    /// production and transport still advance only once per world tick.
    pub fn tick_budgeted_with_focuses(&mut self, world: &mut VoxelWorld, focuses: &[Vec3], budget: MachineBudget) {
        self.advance(world, Some((focuses, budget)));
    }

    fn advance(&mut self, world: &mut VoxelWorld, budget: Option<(&[Vec3], MachineBudget)>) {
        let started = Instant::now();
        self.tick += 1;
        let tick = self.tick;
        self.refresh_platform_supports(world, tick);
        let upgraded_rates = self.rates.clone();
        let factor = |campaign: &CampaignProgress, kind| (1u32 << campaign.building_level(kind).max(1).saturating_sub(1)) as f32;

        let rates = &upgraded_rates;
        // Construction timers run for every building, passive ones included; a building that is
        // still under construction this tick does no work.
        let mut idle = vec![false; self.machines.len()];
        for (i, machine) in self.machines.iter_mut().enumerate() {
            if machine.build_ticks_left > 0 {
                machine.build_ticks_left -= 1;
                idle[i] = true;
            }
        }
        let primary = self.cargo_ship().map(|m| m.id);
        let mut order: Vec<usize> = (0..self.machines.len())
            .filter(|&i| {
                let m = &self.machines[i];
                !idle[i] && !m.placement.kind.is_passive()
                    && (m.placement.kind != MachineKind::CargoCapsule || Some(m.id) == primary)
            }).collect();
        let active = order.len();
        if let Some((focuses, _)) = budget {
            let priority = |index: usize| {
                let machine = &self.machines[index];
                let distance = focuses.iter().map(|&focus| machine.placement.origin.distance_squared(focus))
                    .min_by(f32::total_cmp).unwrap_or(0.0) as f64 * (rates.voxel_m * rates.voxel_m / 16.0) as f64;
                let age = tick.saturating_sub(machine.last_served) as f64;
                distance - age * age
            };
            order.sort_by(|&a, &b| priority(a).total_cmp(&priority(b)).then_with(|| a.cmp(&b)));
        }
        let mut processed = 0;
        let mut budgeted = 0;
        let mut earned = 0.0;
        let quota_requirements = self.current_quota_requirements();
        // Casing walls of finished bore layers, stamped after the pass (ownership is read
        // during it).
        let mut casings: Vec<(usize, Vec<IVec3>)> = Vec::new();
        for index in order {
            let machine = &mut self.machines[index];
            if let Some((_, budget)) = budget {
                if budgeted >= budget.max_machines {
                    if let State::Rig(rig) = &mut machine.state {
                        rig.input = None;
                        rig.working = false;
                    }
                    continue;
                }
            }
            budgeted += 1;
            machine.last_served = tick;
            processed += 1;
            match (&mut machine.state, machine.function.as_ref()) {
                (State::Rig(_), _) => {
                    let connected = self.rails.contains_machine(machine.id);
                    machine.advance_rig(world, &mut self.occupied, rates.voxel_m, connected, factor(&self.campaign, machine.placement.kind) as u32);
                }
                (
                    State::Drill { work, buffer, depth, front, layer, status, lift, lift_held, clock, turning },
                    Function::Drill { bore },
                ) => {
                    // The top of the auger empties into the buffer; with the buffer full the
                    // auger stops, and with it the digging.
                    *turning = true;
                    while let Some(batch) = lift.front_mut() {
                        if batch.arrival > *clock {
                            break;
                        }
                        let room = batch.count as usize;
                        buffer.extend(std::iter::repeat_n(batch.material, room));
                        batch.count -= room as u32;
                        *lift_held -= room;
                        if batch.count > 0 {
                            *turning = false;
                            break;
                        }
                        lift.pop_front();
                    }
                    if *turning {
                        *clock += 1;
                    }
                    // The auger holds what a full-rate dig puts on it on the way up.
                    let bore_m = DRILL_BORE_M;
                    let lift_height = drill_port_m(machine.legacy_drill, machine.drill_scale);
                    let room = if *turning { usize::MAX.saturating_sub(buffer.len().saturating_add(*lift_held)) } else { 0 };
                    // Nowhere to put matter: the whole rig waits, it does not even grind.
                    if room == 0 {
                        *status = DrillStatus::Backed;
                    } else {
                        let gain = rates.drill_work_per_tick * factor(&self.campaign, machine.placement.kind) * drill_efficiency(world, machine.placement.origin);
                        let (mut dug, mut casing) = (Vec::new(), Vec::new());
                        // Catch last tick's chips inside this shaft only. New chips get a
                        // physical flight step before they can enter the auger on a later tick.
                        let x = bore.transform;
                        let bottom = -(*front as f32 + 1.0) * rates.voxel_m;
                        let caught = world.catch_grains_where(room.min(rates.suction_per_tick), |pos| {
                            let p = x.to_local(pos);
                            p.y >= bottom - rates.voxel_m && p.y <= 0.0 && bore.heads.iter().any(|head| {
                                let d = p - *head;
                                d.x * d.x + d.z * d.z <= (bore_m * 0.5).powi(2)
                            })
                        });
                        for (pos, material) in caught {
                            let from = (-x.to_local(pos).y / rates.voxel_m).max(0.0) as usize;
                            dug.push((material, from));
                        }
                        let extracted = drill_dig(
                            world, &self.occupied, machine.id, rates, gain, bore, bore_m, room, work, &mut dug, &mut casing, depth, front, layer, status,
                        );
                        self.campaign.production.drilled = self.campaign.production.drilled.saturating_add(extracted);
                        for (material, from) in dug {
                            let arrival = *clock + lift_ticks(rates, from, lift_height);
                            match lift.back_mut() {
                                Some(b) if b.arrival == arrival && b.material == material => b.count += 1,
                                _ => lift.push_back(LiftBatch { arrival, material, count: 1 }),
                            }
                            *lift_held += 1;
                        }
                        if !casing.is_empty() {
                            casings.push((index, casing));
                        }
                    }
                }

                (State::Compressor { input, output, progress }, _) => {
                    *progress = progress.saturating_add(factor(&self.campaign, MachineKind::Compressor) as u32);
                    while *progress >= 3 {
                        *progress -= 3;
                        let next = input.iter().find_map(|(&source, &n)| {
                            let product = world.materials().compressed(source)?;
                            (n >= 3 && output.values().sum::<u32>() < 500).then_some((source, product))
                        });
                        if let Some((source, product)) = next {
                            let n = input.get_mut(&source).unwrap(); *n -= 3;
                            if *n == 0 { input.remove(&source); }
                            *output.entry(product).or_default() += 1;
                            self.campaign.production.compressed = self.campaign.production.compressed.saturating_add(1);
                        } else {
                            // An idle or blocked compressor cannot bank extra future work.
                            *progress %= 3;
                            break;
                        }
                    }
                }
                (State::Rocket(rocket), Function::Rocket) => {
                    if rocket.phase == RocketPhase::Loading {
                        let x = Xform::new(&machine.placement, rates.voxel_m);
                        let capsule = machine.placement.kind == MachineKind::CargoCapsule;
                        let pad_half = platform_edge_m(PAD_PLATFORM_M) * 0.5;
                        let voxel_m3 = (rates.voxel_m as f64).powi(3);
                        let materials = world.materials().clone();
                        let caught = world.catch_grains_matching(256, |position, material| {
                            let p = x.to_local(position);
                            if material == AIR || materials.is_machine(material) { return false; }
                            if capsule {
                                rocket::capsule_contains(p, pad_half)
                            } else {
                                rocket::PAD_INTAKES.iter().any(|&(center, outward)| {
                                    let delta = p - center;
                                    let depth = delta.dot(outward);
                                    let across = delta.dot(Vec3::Y.cross(outward)).abs();
                                    (rocket::INTAKE_NEAR..=rocket::INTAKE_FAR).contains(&depth)
                                        && across <= rocket::intake_half_width(depth)
                                        && delta.y.abs() <= rocket::intake_half_width(depth)
                                })
                            }
                        });
                        for (position, material) in caught {
                            let mouth = rocket::receiver_near(x, position, capsule);
                            rocket.load_from_hand(world.materials(), voxel_m3, material, 1);
                            world.fly_rocket_intake(position - Vec3::splat(0.5), mouth - Vec3::splat(0.5), material, receiver_flight_ticks(position));
                        }
                        // Sample the exposed surface in the intake volumes in bounded rotating
                        // batches. Only exposed granular cells can be sold.
                        let depth_count = (rocket::INTAKE_FAR / rates.voxel_m).ceil() as usize;
                        let max_half = rocket::intake_half_width(rocket::INTAKE_FAR);
                        let width_count = (2.0 * max_half / rates.voxel_m).ceil() as usize;
                        let per_side = depth_count * width_count;
                        // The capsule can rotate relative to the voxel grid. A half-voxel pitch
                        // avoids gaps where a full-voxel grid can miss an entire loose cell.
                        let capsule_pitch = rates.voxel_m * 0.5;
                        let capsule_width = (2.0 * rocket::CAPSULE_RADIUS_M / capsule_pitch).ceil() as usize;
                        let columns = if capsule { capsule_width * capsule_width } else { per_side * rocket::PAD_INTAKES.len() };
                        let first = (tick as usize).wrapping_mul(512) % columns;
                        let mut taken = 0;
                        for offset in 0..512.min(columns) {
                            if taken >= 64 { break; }
                            let i = (first + offset) % columns;
                            let (top, bottom, center_y, half) = if capsule {
                                let sample = |index| (index as f32 + 0.5) * capsule_pitch - rocket::CAPSULE_RADIUS_M;
                                let top = Vec3::new(sample(i % capsule_width), rocket::CAPSULE_TOP_M, sample(i / capsule_width));
                                if !rocket::capsule_contains(top, pad_half) { continue; }
                                let bottom = if top.x.abs().max(top.z.abs()) <= pad_half { 0.0 } else { rocket::CAPSULE_FLOOR_M };
                                (top + Vec3::Y * rates.voxel_m, bottom, 0.0, 0.0)
                            } else {
                                let (center, outward) = rocket::PAD_INTAKES[i / per_side];
                                let local = i % per_side;
                                let depth = (local / width_count) as f32 * rates.voxel_m + rates.voxel_m * 0.5;
                                let across = (local % width_count) as f32 * rates.voxel_m + rates.voxel_m * 0.5 - max_half;
                                let half = rocket::intake_half_width(depth);
                                if across.abs() > half { continue; }
                                let top = center + outward * depth + Vec3::Y.cross(outward) * across + Vec3::Y * (half + rates.voxel_m);
                                (top, center.y - half - rates.voxel_m, center.y, half)
                            };
                            let Some(hit) = vi_world::raycast(world, x.to_world(top), x.rotation * Vec3::NEG_Y,
                                (top.y - bottom) * x.scale) else { continue };
                            let position = hit.cell.as_vec3() + Vec3::splat(0.5);
                            let local = x.to_local(position);
                            let in_intake = if capsule { rocket::capsule_contains(local, pad_half) } else {
                                local.y >= 0.0 && (local.y - center_y).abs() <= half
                            };
                            if !in_intake || !world.materials().is_granular(hit.material) { continue; }
                            // The capsule reaches the ground around its pad. Trade loose cargo
                            // deposited there without consuming the moon's native surface.
                            if capsule && world.generator().voxel(hit.cell) == hit.material { continue; }
                            if world.set(hit.cell, AIR) {
                                rocket.load_from_hand(world.materials(), voxel_m3, hit.material, 1);
                                let mouth = rocket::receiver_near(x, position, capsule);
                                world.fly_rocket_intake(position - Vec3::splat(0.5), mouth - Vec3::splat(0.5), hit.material, receiver_flight_ticks(position));
                                taken += 1;
                            }
                        }
                    }
                    if rocket.phase == RocketPhase::Loading {
                        let (mass_kg, value) = rocket.settle_sale();
                        if mass_kg > 0.0 { world.body_mut().ship(Cargo { position: machine.placement.origin, mass_kg }, Vec3::ZERO); }
                        earned += value;
                    }
                    earned += rocket.step(
                        world,
                        tick,
                        machine.placement.origin,
                        &quota_requirements,
                        &self.compressed_for,
                        &self.campaign.offers,
                        &self.campaign.selected_offers,
                    );
                }
                _ => {}
            }
        }
        self.credits += earned;
        if earned > 0.0 { self.campaign.record_credits(self.credits); }
        for (index, cells) in casings {
            let machine = &mut self.machines[index];
            let occupied = Arc::make_mut(&mut self.occupied);
            let mut bricks: HashSet<IVec3> = machine.bricks.iter().copied().collect();
            let before = bricks.len();
            // determinism: ok — a Vec of cells in canonical order
            for c in cells {
                if !occupied.contains_key(&c) && world.get(c) == AIR {
                    world.set(c, self.palette.hull);
                    occupied.insert(c, machine.id);
                    bricks.insert(Occupancy::address(c).0);
                }
            }
            if bricks.len() != before {
                machine.bricks = Arc::from(sorted_cells(bricks));
            }
        }
        self.tick_rails(world.materials());
        self.stats = MachineStats { processed, deferred: active - processed, tick_ms: started.elapsed().as_secs_f32() * 1000.0 };
    }
}

/// Stagger fragments of a caught portion into a stream rather than collapsing together.
fn receiver_flight_ticks(position: Vec3) -> u16 {
    let p = position.floor().as_ivec3();
    let hash = (p.x as u32).wrapping_mul(73856093) ^ (p.y as u32).wrapping_mul(19349663)
        ^ (p.z as u32).wrapping_mul(83492791);
    12 + (hash % 13) as u16
}

/// Auger ticks from bore layer `layer` up through the rig to its spout.
fn lift_ticks(rates: &Rates, layer: usize, lift_height: f32) -> u64 {
    (((layer as f32 + 0.5) * rates.voxel_m + lift_height) / AUGER_LIFT_SPEED * TICK_HZ).ceil() as u64
}

/// How much of its nominal grinding power a drill rig delivers at `origin` (world voxels).
fn drill_efficiency(world: &VoxelWorld, origin: Vec3) -> f32 {
    let g = world.gravity_at(origin + Vec3::splat(0.5)).length();
    world.body().traction(g)
}

/// Drill rig dig step: suck loose matter and grind rock at the digging front, layer after
/// layer while grinding power lasts. At most `room` grains are taken; each goes to `dug` with
/// its layer. A finished layer's wall band goes to `casing`: the caller turns it into structure,
/// so the shaft walls hold and the ground around does not pour in.
#[allow(clippy::too_many_arguments)]
fn drill_dig(
    world: &mut VoxelWorld,
    occupied: &Occupancy,
    owner: u32,
    rates: &Rates,
    work_gain: f32,
    bore: &DrillBore,
    bore_m: f32,
    room: usize,
    work: &mut f32,
    dug: &mut Vec<(MaterialId, usize)>,
    casing: &mut Vec<IVec3>,
    depth: &mut usize,
    front: &mut usize,
    layer: &mut Vec<(IVec3, bool)>,
    status: &mut DrillStatus,
) -> u64 {
    *status = DrillStatus::Bottom;
    *work += work_gain;
    let limit = room.min(rates.suction_per_tick);
    let mut thrown = 0;
    let mut extracted = 0;
    let mut layers = 0;
    let mut blocked = None;
    'layers: while *front < bore.layers && layers < DRILL_LAYERS_PER_TICK {
        let origin = bore.transform.to_world(Vec3::new(0.0, -(*front as f32) * rates.voxel_m, 0.0));
        let direction = -(bore.transform.rotation * Vec3::Y);
        let remaining = (bore.layers - *front) as f32;
        let margin = bore_m * 0.5 / rates.voxel_m + 2.0;
        if bore.heads.iter().all(|head| {
            let start = origin + bore.transform.rotation * *head / rates.voxel_m;
            world.path_world_interval(start, direction, remaining, margin).is_none()
        }) {
            *front = bore.layers;
            layer.clear();
            break;
        }
        if layer.is_empty() {
            *layer = bore.layer(*front, rates.voxel_m);
        }
        let mut any = false;
        let mut left = false;
        for &(c, _) in layer.iter() {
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
            let material = world.materials().get(m);
            let has_room = dug.len() + thrown < limit;
            match material.state {
                MaterialState::Granular if has_room => {
                    if world.set(c, AIR) {
                        dug.push((m, *front));
                        extracted += 1;
                    }
                }
                MaterialState::Solid if material.hardness > DRILL_MAX_HARDNESS => {
                    blocked = Some(DrillStatus::TooHard);
                    left = true;
                }
                MaterialState::Solid if work_gain <= 1e-4 => {
                    blocked = Some(DrillStatus::NoGrip);
                    left = true;
                }
                MaterialState::Solid if has_room && *work >= material.hardness => {
                    *work -= material.hardness;
                    let source_normal = bore.transform.rotation * Vec3::Y;
                    let velocity = source_normal * DRILL_CHIP_SPEED_M_S;
                    if fracture_with_normal(world, c, velocity, source_normal) && world.get(c) == AIR {
                        extracted += 1;
                    }
                    thrown += 1;
                    // Don't stamp casing over chips or advance past their pickup layer.
                    left = true;
                }
                _ => left = true,
            }
        }
        if any {
            *depth = *front + 1;
            *status = DrillStatus::Drilling;
        }
        if left {
            break;
        }
        casing.extend(layer.iter().filter(|&&(_, wall)| wall).map(|&(c, _)| c));
        *front += 1;
        layer.clear();
        layers += 1;
    }
    *work = work.min(work_gain + DRILL_MAX_HARDNESS);
    if room == 0 {
        *status = DrillStatus::Backed;
    } else if let Some(reason) = blocked {
        *status = reason;
    }
    extracted
}

/// Hash set to a Vec in x, y, z order, so stored lists do not depend on hash iteration order.
fn sorted_cells(cells: HashSet<IVec3>) -> Vec<IVec3> {
    let mut list: Vec<IVec3> = cells.into_iter().collect();
    list.sort_unstable_by_key(|c| (c.x, c.y, c.z));
    list
}

#[cfg(test)]
mod drill_save_size_tests {
    use super::*;
    use vi_world::test_util::small_world;

    #[test]
    fn auto_section_preserves_ground_end_heading() {
        use crate::rail::RailEndpoint;
        use crate::rail_geometry::{RailAnchor, RailMode};
        let world = small_world(256);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let a = RailEndpoint::Ground { anchor: RailAnchor { position: Vec3::ZERO, outward: Vec3::Z, up: Vec3::Y } };
        let b = RailEndpoint::Ground { anchor: RailAnchor { position: Vec3::Z * 10.0, outward: Vec3::X, up: Vec3::Y } };
        assert_eq!(machines.rail_section_anchors(a, b, RailMode::Auto).unwrap().1.outward, Vec3::X);
        assert_eq!(machines.rail_section_anchors(a, b, RailMode::Straight).unwrap().1.outward, -Vec3::Z);
    }

    #[test]
    fn rails_cross_machine_hulls_and_each_other_but_stop_at_terrain() {
        use crate::rail::{RailBuild, RailBuildError, RailEndpoint};
        use crate::rail_geometry::{RailAnchor, RailMode};

        let mut world = vi_world::test_util::small_world(256);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().radius() + 50.0)).floor();
        let middle = base + Vec3::splat(0.5);
        let cell = middle.floor().as_ivec3();
        let hull = machines.palette.hull;
        world.set(cell, hull);
        Arc::make_mut(&mut machines.occupied).insert(cell, 1);
        let section = |axis: Vec3| RailBuild::Section {
            from: RailEndpoint::Ground { anchor: RailAnchor { position: middle - axis * 10.0, outward: axis, up: Vec3::Y } },
            to: RailEndpoint::Ground { anchor: RailAnchor { position: middle + axis * 10.0, outward: -axis, up: Vec3::Y } },
            mode: RailMode::Auto,
        };
        let plan = machines.rail_plan(&world, section(Vec3::X)).unwrap();
        machines.rail_commit(&world, plan).unwrap();
        let plan = machines.rail_plan(&world, section(Vec3::Z)).unwrap();
        machines.rail_commit(&world, plan).unwrap();
        assert_eq!(machines.rails().sections().len(), 2);

        let rock = world.materials().require("anorthosite").unwrap();
        world.set(cell, rock);
        let diagonal = section(Vec3::new(1.0, 0.0, 1.0).normalize());
        assert!(matches!(machines.rail_plan(&world, diagonal), Err(RailBuildError::Collision)));
    }

    #[test]
    fn tunnel_drill_restore_releases_legacy_hull_cells() {
        let mut world = vi_world::test_util::small_world(256);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = (world.center() + Vec3::Y * (world.generator().radius() + 50.0)).floor();
        let placement = Placement::new(MachineKind::TunnelDrill, origin, Quat::IDENTITY);
        let mut old_layout = machines.layout(&placement);
        let old_cell = origin.as_ivec3() + IVec3::Y * 40;
        old_layout.hull.push(old_cell);
        machines.install_layout(&mut world, placement, false, old_layout, None);
        assert!(machines.rail_ports().is_empty());
        assert!(machines.occupied.contains_key(&old_cell));

        machines.restore_authored_hulls(&mut world);
        assert!(!machines.occupied.contains_key(&old_cell));
        assert!(machines.occupied.contains_key(&(origin.as_ivec3() + IVec3::Y)));
        assert_eq!(MachineKind::TunnelDrill.size_m(0.0).y, 2.5);
    }

    #[test]
    fn rail_transports_drill_output_through_compressor_without_taking_its_input() {
        use crate::rail::{RailBuild, RailCartPhase, RailEndpoint, RailLane};
        use crate::rail_geometry::RailMode;
        let mut world = small_world(256);
        let materials = world.materials().clone();
        let raw = materials.require("regolith").unwrap();
        let dense = materials.compressed(raw).unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        machines.rates.drill_work_per_tick = 0.0;
        // Keep both sections over the fixture moon so their intermediate supports reach ground.
        let origin = world.center() + Vec3::Y * (world.generator().radius() + 30.0);
        let mut ids = Vec::new();
        for (kind, z) in [(MachineKind::Drill, -80.0 * RAIL_SCALE), (MachineKind::Compressor, 0.0), (MachineKind::Container, 80.0 * RAIL_SCALE)] {
            let rotation = Quat::IDENTITY;
            let placement = Placement::new(kind, origin + Vec3::Z * z, rotation);
            let layout = machines.layout(&placement);
            ids.push(machines.install_layout(&mut world, placement, false, layout, None));
        }
        let output = |machine| RailEndpoint::Port { machine, kind: PortKind::Output };
        let input = |machine| RailEndpoint::Port { machine, kind: PortKind::Input };
        let compressor_outlet = output(ids[1]);
        assert!(machines.rail_endpoint_anchor(compressor_outlet).is_none());
        let sink_ports: Vec<_> = machines.rail_ports().into_iter().filter(|port| port.machine == ids[2]).collect();
        assert_eq!(sink_ports.len(), 2);
        assert_eq!(sink_ports[0].anchor.outward, -Vec3::Z);
        assert_eq!(sink_ports[1].anchor.outward, Vec3::Z);
        assert!(sink_ports.iter().all(|port| !port.depot));
        let gap = sink_ports[1].anchor.position - sink_ports[0].anchor.position;
        assert!(gap.abs_diff_eq(Vec3::Z * (4.086 / machines.rates.voxel_m), 1e-3));

        // An existing outlet remains usable when loading a layout from before single-sided compressors.
        machines.rails.turnarounds.push(compressor_outlet);
        machines.restore_rails(machines.rails_save()).unwrap();
        for (a, b, mode) in [(output(ids[0]), input(ids[1]), RailMode::Straight), (compressor_outlet, input(ids[2]), RailMode::Auto)] {
            for port in [a, b].into_iter().filter(|port| *port != compressor_outlet) {
                let p = machines.rail_plan(&world, RailBuild::Turnaround { port }).unwrap();
                machines.rail_commit(&world, p).unwrap();
            }
            let p = machines.rail_plan(&world, RailBuild::Section { from: a, to: b, mode }).unwrap();
            machines.rail_commit(&world, p).unwrap();
            let section = machines.rails.sections.last().unwrap().id;
            let p = machines.rail_plan(&world, RailBuild::Cart { section, distance_m: 0.0, lane: RailLane::Upper }).unwrap();
            machines.rail_commit(&world, p).unwrap();
        }
        machines.restore_rails(machines.rails_save()).unwrap();
        if let State::Drill { buffer, .. } = &mut machines.machines.iter_mut().find(|m| m.id == ids[0]).unwrap().state {
            buffer.extend(std::iter::repeat_n(raw, 9));
        } else { panic!("drill state"); }
        machines.tick(&mut world);
        assert!(matches!(&machines.machines.iter().find(|m| m.id == ids[0]).unwrap().state, State::Drill { buffer, .. } if buffer.iter().filter(|&&m| m == raw).count() >= 9), "connected drill must not emit its buffer into the world");
        // Isolate the lifted buffer from unrelated terrain caught by the auger.
        machines.machines.iter_mut().find(|m| m.id == ids[0]).unwrap().function = Arc::new(Function::Passive);
        if let State::Compressor { input, .. } = &mut machines.machines.iter_mut().find(|m| m.id == ids[1]).unwrap().state { input.insert(raw, 1); }
        let mut cart = BTreeMap::new();
        machines.rail_load(ids[1], ids[2], &mut cart, &materials);
        assert!(cart.is_empty(), "output must never drain unprocessed input");
        assert_eq!(machines.inventory_add(ids[2], raw, 20_000, &materials), 20_000);
        for _ in 0..1000 { machines.tick(&mut world); }
        assert!(machines.rails.carts.iter().any(|c| c.lane == RailLane::Upper && matches!(c.phase, RailCartPhase::Parked { .. }) && c.cargo.get(&dense).copied().unwrap_or(0) > 0), "full receiver must retain cargo in its depot: {:?}", machines.rails.carts);
        assert_eq!(machines.inventory_take(ids[2], raw, 20_000), 20_000);
        for _ in 0..1500 { machines.tick(&mut world); }
        let storage = machines.machines.iter().find(|m| m.id == ids[2]).unwrap();
        assert!(matches!(&storage.state, State::Storage(items) if items.get(&dense) == Some(&3)), "storage={:?} cargo={:?}", machines.inventory_at((storage.placement.origin + Vec3::Y).floor().as_ivec3()), machines.rails.carts);
        assert!(machines.rails.carts.iter().all(|c| c.lane != RailLane::Lower || c.phase != RailCartPhase::Travelling || c.cargo.is_empty()));
        let cart = machines.rails.carts.first().unwrap();
        let mut upper = cart.clone();
        upper.lane = RailLane::Upper;
        let mut lower = upper.clone();
        lower.lane = RailLane::Lower;
        let upper_pose = machines.rail_cart_pose(&upper).unwrap();
        let lower_pose = machines.rail_cart_pose(&lower).unwrap();
        assert_eq!(upper_pose.position, lower_pose.position);
        assert!((upper_pose.rotation * Vec3::Y).dot(Vec3::Y) > 0.99);
        assert!((lower_pose.rotation * Vec3::Y).dot(Vec3::Y) < -0.99);
        assert!((upper_pose.rotation * Vec3::Z).dot(lower_pose.rotation * Vec3::Z) < -0.99);
        assert_eq!(machines.campaign().production.delivered, 9);
        assert_eq!(machines.campaign().production.compressed, 3);
    }

    #[test]
    fn production_counts_only_successful_work_with_full_buffers() {
        let mut world = small_world(128);
        let materials = world.materials().clone();
        let raw = materials.require("regolith").unwrap();
        let dense = materials.compressed(raw).unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().radius() + 30.0);
        let placement = Placement::new(MachineKind::Compressor, origin, Quat::IDENTITY);
        let layout = machines.layout(&placement);
        let id = machines.install_layout(&mut world, placement, false, layout, None);
        let State::Compressor { input, output, .. } = &mut machines.machines[0].state else {
            panic!("compressor state");
        };
        input.insert(raw, 499);
        output.insert(dense, 500);
        let mut cargo = BTreeMap::from([(raw, 5)]);

        machines.rail_unload(id, &mut cargo, &materials);
        machines.rail_unload(id, &mut cargo, &materials);
        for _ in 0..6 { machines.tick(&mut world); }
        assert_eq!(cargo[&raw], 4);
        assert_eq!(machines.campaign().production.delivered, 1);
        assert_eq!(machines.campaign().production.compressed, 0);

        assert_eq!(machines.inventory_take(id, dense, 1), 1);
        for _ in 0..6 { machines.tick(&mut world); }
        assert_eq!(machines.campaign().production.compressed, 1);
        machines.rail_unload(id, &mut cargo, &materials);
        assert_eq!(cargo[&raw], 1);
        assert_eq!(machines.campaign().production.delivered, 4);
    }

    #[test]
    fn selling_mixed_materials_pays_immediately_and_updates_credit_record() {
        let mut world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().radius() + 10.0);
        machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
        let hull = Xform::new(&Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY), machines.rates.voxel_m).to_world(Vec3::Y * 15.5).floor().as_ivec3();
        let first = world.materials().require("regolith").unwrap();
        let second = world.materials().require("anorthosite_sand").unwrap();
        let mass_before = world.body().shipped_kg();
        assert_eq!(machines.load_rocket_at(world.materials(), hull, first, 50), 50);
        assert_eq!(machines.load_rocket_at(world.materials(), hull, second, 10), 10);
        machines.tick(&mut world);
        assert!(machines.credits >= 210.0, "both materials must be paid, alongside any material collected by the intakes");
        assert_eq!(machines.campaign().credit_progress.pending, 1);
        assert!(machines.rocket_contents().is_empty());
        assert!(world.body().shipped_kg() > mass_before);
        assert_eq!(machines.rocket().unwrap().phase, RocketPhase::Loading);
    }

    #[test]
    fn legacy_flight_payment_is_settled_when_restored() {
        let mut world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().radius() + 10.0);
        machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
        let hull = Xform::new(&Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY), machines.rates.voxel_m).to_world(Vec3::Y * 15.5).floor().as_ivec3();
        let material = world.materials().require("regolith").unwrap();
        assert_eq!(machines.load_rocket_at(world.materials(), hull, material, 9), 9);
        machines.send_rockets_off();
        for _ in 0..200 {
            if machines.rocket().unwrap().phase == RocketPhase::Flight { break; }
            machines.tick(&mut world);
        }
        assert_eq!(machines.rocket().unwrap().phase, RocketPhase::Flight);
        assert_eq!(machines.credits, 100.0);
        let saved = machines.save_state();
        let mut restored = MachineSystem::new(world.materials()).unwrap();
        restored.restore_state(&mut world, saved);
        assert_eq!(restored.rocket().unwrap().phase, RocketPhase::Loading);
        assert_eq!(restored.credits, 109.0);
        restored.tick(&mut world);
        assert!(restored.credits >= 109.0);
    }

    #[test]
    fn pad_intakes_sell_every_caught_grain() {
        for (center, outward) in rocket::PAD_INTAKES {
            let mut world = small_world(640);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let origin = world.center() + Vec3::Y * (world.generator().radius() + 10.0);
            let rotation = Quat::from_rotation_y(0.7);
            machines.place_launch_site(&mut world, origin, rotation).unwrap();
            let required = machines.rocket().unwrap().requirements[0].material;
            let x = Xform::new(&Placement::new(MachineKind::Rocket, origin, rotation), machines.rates.voxel_m);
            let pos = x.to_world(center + outward);
            world.import_sand_balls(&[(pos, Vec3::ZERO, required, 8)]);
            machines.tick(&mut world);
            assert!(machines.rocket_contents().is_empty());
            assert_eq!(world.grain_count(), 0);
            assert!(machines.credits >= 108.0);
            assert!(world.flights().iter().filter(|f| f.tag == vi_world::FLIGHT_TAG_ROCKET).count() >= 8);
            let positions: Vec<_> = world.flights().iter().filter(|f| f.tag == vi_world::FLIGHT_TAG_ROCKET).map(|f| f.from).collect();
            assert!(positions.iter().any(|p| p.distance_squared(positions[0]) > 0.01), "the caught ball must unfold into spatially distinct grains");
            machines.tick(&mut world);
            assert_eq!(world.grain_count(), 0);
        }
    }

    #[test]
    fn capsule_collects_moving_and_grounded_cargo_around_its_full_perimeter() {
        let mut world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        // Keep the pickup test clear of material displaced while placing the foundation.
        let origin = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 32.0);
        let rotation = Quat::from_rotation_y(0.7);
        machines.install_launch_site(&mut world, origin, rotation, MachineKind::CargoCapsule).unwrap();
        machines.finish_capsule_descent();
        let x = Xform::new(&Placement::new(MachineKind::CargoCapsule, origin, rotation), machines.rates.voxel_m);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let mut piles = Vec::new();
        let mut balls = Vec::new();
        for i in 0..8 {
            let angle = std::f32::consts::TAU * i as f32 / 8.0;
            let outward = Vec3::new(angle.cos(), 0.0, angle.sin());
            balls.push((x.to_world(outward * 3.9 + Vec3::Y * 1.2), Vec3::ZERO, sand, 8));
            let cell = x.to_world(outward * 4.1 - Vec3::Y * 0.3).floor().as_ivec3();
            world.set(cell - IVec3::Y, world.materials().require("anorthosite").unwrap());
            world.set(cell, sand);
            piles.push(cell);
        }
        let outside = x.to_world(Vec3::new(5.0, 1.2, 0.0));
        balls.push((outside, Vec3::ZERO, sand, 8));
        world.import_sand_balls(&balls);
        machines.tick(&mut world);
        assert_eq!(world.grain_count(), 8, "only the ball outside the intake radius should remain");
        for _ in 0..65 { machines.tick(&mut world); }
        for cell in piles {
            assert_eq!(world.get(cell), AIR, "grounded cargo was not collected at {cell}; earned {}", machines.credits);
        }
        assert_eq!(machines.credits, 100.0 + 72.0 * world.materials().get(sand).price as f64,
            "only deposited and airborne cargo should be sold");
    }

    #[test]
    fn the_intake_collects_exposed_grounded_sand_without_touching_other_material() {
        for (center, outward) in rocket::PAD_INTAKES {
            let mut world = small_world(640);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let origin = world.center() + Vec3::Y * (world.generator().radius() + 10.0);
            machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
            let sand = world.materials().require("anorthosite_sand").unwrap();
            let rock = world.materials().require("anorthosite").unwrap();
            machines.quota_materials = vec![(1, sand, 1)];
            let x = Xform::new(&Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY), machines.rates.voxel_m);
            let cell = x.to_world(center + outward * 1.05).floor().as_ivec3();
            for y in 1..=24 { world.set(cell + IVec3::Y * y, AIR); }
            world.set(cell, sand);
            let other = cell + IVec3::Y * -2;
            world.set(other, rock);
            for _ in 0..24 { machines.tick(&mut world); }
            assert_eq!(world.get(cell), AIR, "grounded sand at {center:?} was not collected");
            assert_eq!(world.get(other), rock, "solid matter must stay in place");
            assert!(machines.rocket_contents().is_empty());
            assert!(machines.credits >= 106.0);
        }
    }

    #[test]
    fn intake_does_not_sell_terrain_under_the_deck() {
        let mut world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().radius() + 10.0);
        machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
        let sand = world.materials().require("regolith").unwrap();
        let (center, outward) = rocket::PAD_INTAKES[0];
        let x = Xform::new(&Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY), machines.rates.voxel_m);
        let cell = x.to_world(center + outward * 1.05 - Vec3::Y * 1.3).floor().as_ivec3();
        for y in 1..=30 { world.set(cell + IVec3::Y * y, AIR); }
        world.set(cell, sand);
        for _ in 0..24 { machines.tick(&mut world); }
        assert_eq!(world.get(cell), sand);
    }

    #[test]
    fn disconnected_drill_retains_stored_output_across_restore() {
        let mut world = small_world(128);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let sand = world.materials().require("regolith").unwrap();
        let origin = world.center() + Vec3::Y * 160.0;
        let id = machines.place(&mut world, Placement::new(MachineKind::Drill, origin, Quat::IDENTITY)).unwrap();
        assert_eq!(machines.inventory_add(id, sand, 5, world.materials()), 5);
        let saved = machines.save_state();
        machines.restore_state(&mut world, saved);
        for _ in 0..12 { machines.tick(&mut world); }
        assert_eq!(machines.inventory_take(id, sand, 5), 5);
    }

    #[test]
    fn restored_launch_models_rebuild_ownership_at_source_size() {
        let mut world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().radius() + 10.0);
        let rocket = Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY);
        machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
        let mut saved = machines.save_state();
        // Old saves only reserved cells belonging to the reduced models.
        saved.occupancy.clear();
        let credits = saved.credits;
        machines.restore_state(&mut world, saved);
        assert_eq!(machines.credits, credits);
        let x = Xform::new(&rocket, machines.rates.voxel_m);
        for point in [Vec3::new(0.0, 15.5, 0.0)] {
            let cell = x.to_world(point).floor().as_ivec3();
            assert!(machines.describe(&world, cell).is_some(), "restored model has no ownership at {point:?}");
            assert_eq!(world.get(cell), AIR, "restored model must not stamp voxel geometry");
        }
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let hull = x.to_world(Vec3::Y * 15.5).floor().as_ivec3();
        assert_eq!(machines.load_rocket_at(world.materials(), hull, sand, 1), 1);
    }

    #[test]
    fn restored_drills_keep_their_saved_footprint_and_output() {
        for angle in [0.0, 0.37, 0.9] {
            let mut world = small_world(640);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let placement = Placement::new(MachineKind::Drill, world.center(), Quat::from_rotation_y(angle));
            let id = machines.place(&mut world, placement).unwrap();
            let saved_new = machines.save_state();
            let x = Xform::new(&placement, machines.rates.voxel_m);
            for old_scale in [PREVIOUS_DRILL_MODEL_SCALE, ENLARGED_DRILL_MODEL_SCALE] {
                let mut saved_old = saved_new.clone();
                let size = drill_size(old_scale);
                let full = x.obb(Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5));
                let bricks: HashSet<_> = obb_cells(&full).into_iter().map(|cell| Occupancy::address(cell).0).collect();
                saved_old.machines[0].bricks = bricks.into_iter().collect();
                machines.restore_state(&mut world, saved_old);
                assert_eq!(machines.drill_placements().next().unwrap().3, old_scale);
                let old_front = placement.origin + placement.rotation * Vec3::Z * ((size.z + old_scale) * 0.5 / machines.rates.voxel_m);
                assert!(machines.output_block(id).unwrap().0.distance(old_front) < 1e-3);
            }
            machines.restore_state(&mut world, saved_new);
            assert_eq!(machines.drill_placements().next().unwrap().3, DRILL_MODEL_SCALE);
        }
    }

    #[test]
    fn restored_legacy_machine_hulls_follow_the_authored_models() {
        let mut world = small_world(128);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * 160.0;
        let collector = Placement::new(MachineKind::Collector, origin, Quat::IDENTITY);
        let container = Placement::new(MachineKind::Container, origin + Vec3::Z * 114.0, Quat::IDENTITY);
        let cases = [
            (collector, Vec3::new(3.3, 3.0, 3.3)),
            (container, Vec3::new(3.0, 3.0, 7.5)),
        ];
        let mut saved = MachineSystem::new(world.materials()).unwrap();
        for (placement, size) in cases {
            let id = saved.place(&mut world, placement).unwrap();
            let x = Xform::new(&placement, saved.rates.voxel_m);
            let lo = Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5);
            let hi = Vec3::new(size.x * 0.5, size.y, size.z * 0.5);
            let mut keys = HashSet::new();
            let current = saved.bounds(&placement);
            let occupied = Arc::make_mut(&mut saved.occupied);
            for cell in iter_obb_cells(&current) {
                occupied.remove(&cell);
                if voxel_hull(placement.kind) {
                    world.set(cell, AIR);
                }
            }
            for cell in iter_obb_cells(&x.obb(lo, hi)) {
                occupied.insert(cell, id);
                keys.insert(Occupancy::address(cell).0);
                if voxel_hull(placement.kind) {
                    world.set(cell, saved.palette.hull);
                }
            }
            saved.machines[(id - 1) as usize].bricks = Arc::from(sorted_cells(keys));
        }
        let added = (origin + Vec3::new(0.0, 40.0, 10.0)).as_ivec3();
        let removed = (container.origin + Vec3::new(0.0, 10.0, 30.0)).as_ivec3();
        let terrain = (origin + Vec3::new(0.0, 40.0, 15.0)).as_ivec3();
        let rock = world.materials().require("breccia").unwrap();
        world.set(terrain, rock);
        assert!(saved.target_machine(added).is_none());
        assert!(saved.target_machine(removed).is_some());
        machines.restore_state(&mut world, saved.save_state());
        assert_eq!(machines.target_machine(added).unwrap().0, 1);
        assert!(machines.target_machine(removed).is_none());
        assert!(machines.target_machine(terrain).is_none());
        assert_eq!(world.get(removed), AIR);
        assert_eq!(world.get(terrain), rock);
    }
}
