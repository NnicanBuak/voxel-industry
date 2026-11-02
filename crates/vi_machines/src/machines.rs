use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::{IVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry, MaterialState, AIR};
use vi_moon::{Cargo, MassProfile};
use vi_world::{voxel_index, BrickView, World};

use crate::mining::fracture_with_impulse;
use crate::route;
use crate::placement::{dominant_axis, ray_box_entry};
use crate::progression::{CampaignProgress, ProgressionConfig};

mod rocket;
mod belt;
mod flat;

pub use flat::BuildSurface;

pub use rocket::{QuotaRequirement, RocketPhase, RocketStatus, DECK_HEIGHT_M, FLIGHT_S, LAUNCH_MODEL_SCALE, PAD_MODEL_OFFSET_M, PAD_RADIUS_M, PLANET_PROJECTOR_LOCAL, ROCKET_HALF_M, ROCKET_HEIGHT_M};

/// Edge of one belt or lift cell, metres: every belt is one such cell and an elevator is a
/// column of them, in their own grid, independent of the planet's voxel grid.
// NOTE: rails and lifts are to become 2 x 2 building blocks of
// `vi_core::units::BUILDING_BLOCK_SIZE_M`; the belt lattice, its tests and saves are still sized for 0.5 m.
pub const BLOCK_M: f32 = LEGACY_BLOCK_M;
/// Edge of a drill's building cell, metres.
pub const LEGACY_BLOCK_M: f32 = 0.5;
/// Clearance left above the highest terrain voxel when a building is lifted over it, metres.
pub const AUTOLIFT_MARGIN_M: f32 = 0.01;
/// Most passes of the autolift search; each climbs one band of terrain.
const AUTOLIFT_MAX_PASSES: usize = 64;
/// Foundation module footprint and deck thickness, metres.
pub const PLATFORM_M: f32 = 5.0;
pub const PLATFORM_HEIGHT_M: f32 = 1.0;
/// Footprint of the launch pad's foundation, metres, matching the unscaled deck model.
pub const PAD_PLATFORM_M: f32 = 16.7;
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
pub const DRILL_MODEL_SCALE: f32 = 0.5;
const PREVIOUS_DRILL_MODEL_SCALE: f32 = 1.0 / 1.5;
// Includes the wide model platform (the visual supports extend far beyond the drill body).
const DRILL_SOURCE_SIZE: Vec3 = Vec3::new(8.0, 5.2, 8.0);

/// Round collision bounds outward to world voxels, retaining a centred conveyor outlet.
fn drill_size(scale: f32) -> Vec3 {
    let voxel = vi_core::units::WORLD_VOXEL_SIZE_M;
    let mut cells = (DRILL_SOURCE_SIZE * scale / voxel - Vec3::splat(1e-4)).ceil();
    if cells.z as i32 % 2 == 0 { cells.z += 1.0; }
    cells * voxel
}
/// Default elevator lift height, metres.
pub const ELEVATOR_HEIGHT_M: f32 = ELEVATOR_MIN_BLOCKS as f32 * BLOCK_M;
/// Most blocks one dragged line builds.
pub const MAX_LINE_BLOCKS: usize = 64;
/// Belt surface speed, m/s.
pub const BELT_SPEED: f32 = 0.75;
/// Physical belt bed thickness, one world voxel; independent of the building footprint.
pub const BELT_HEIGHT_M: f32 = vi_core::units::WORLD_VOXEL_SIZE_M;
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
const DRILL_BUFFER_M3: f32 = 0.5;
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
/// Elevator chain speed, m/s. Lifts ~0.06 m³/s, about what one [`OUTPUT_LAYER_M`] layer on a
/// belt carries away at [`BELT_SPEED`].
const ELEVATOR_SPEED: f32 = 0.3;
/// Thickness of the layer drills and elevator heads lay through their front face, metres.
/// Output only fills this layer of the slot in front, so it never outruns the belt there.
const OUTPUT_LAYER_M: f32 = 0.15;
/// Thickness of the skirt along an elevator's sides its buckets scoop from, metres.
const ELEVATOR_SKIRT_M: f32 = 0.1;
/// Fewest blocks in an elevator: boot, shaft and head.
pub const ELEVATOR_MIN_BLOCKS: i32 = 3;
/// Distance between buckets along the chain, metres.
const BUCKET_PITCH_M: f32 = 0.25;
/// Load of one bucket, m³.
const BUCKET_M3: f32 = 0.05;
/// Edge thickness of the cage drawn around belt and elevator shaft blocks, metres.
const CAGE_EDGE_M: f32 = 0.03;
/// Side walls end at the top of the reserved building block; the bed is at its bottom.
const BELT_WALL_HEIGHT_M: f32 = BLOCK_M - BELT_HEIGHT_M;
/// Physical side-wall thickness, in voxels.
const BELT_WALL_VOXELS: f32 = 1.0;
/// Simulation rate the machines are ticked at, Hz.
const TICK_HZ: f32 = 30.0;
/// How far outside a block face a voxel centre may lie and still count as the block's, voxels.
const SEAM_TOLERANCE: f32 = 0.02;
/// Voxel layers of a face a new building may share with flush neighbours: the seam; anything
/// deeper is a real intersection.
const SEAM_LAYERS: f32 = 1.5;
/// Most animated grains one machine launches per tick; the rest just appear.
const MAX_FLIGHTS_PER_MACHINE: usize = 96;
/// Spread direct voxel output from drills and elevators across simulation ticks.
const OUTPUT_SPAWN_INTERVAL_TICKS: u64 = 3;
const OUTPUT_SPAWN_VOXELS_PER_TICK: usize = 16;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum MachineKind {
    /// Bores a square shaft under itself, shattering rock and sucking up the loose matter;
    /// lays it out through its front face onto the block in front, and stops when that is full.
    Drill,
    /// Belt block: loose matter resting on top is carried forward onto the next block.
    Conveyor,
    /// Column of blocks with a bucket chain: every block below the head scoops loose matter
    /// along its sides; the head block throws it out through its front face. The chain stops
    /// while that output is full.
    Elevator,
    /// Cargo rocket on its launch pad: takes loose matter through bays at its foot and flies
    /// it off for sale once the quota is aboard. Built with the world, not by the player, and
    /// cannot be removed.
    Rocket,
    Container,
    /// Compresses three loose voxels into one dense voxel.
    Compressor,
    /// A foundation with four independently sized legs.
    Platform,
}

impl MachineKind {
    /// Dimensions of the placement volume in local metres.
    pub fn size_m(self, height_m: f32) -> Vec3 {
        match self {
            Self::Drill => drill_size(DRILL_MODEL_SCALE),
            Self::Platform => Vec3::new(platform_edge_m(height_m), PLATFORM_HEIGHT_M, platform_edge_m(height_m)),
            Self::Container => Vec3::new(2.0, 2.0, 5.0),
            Self::Compressor => Vec3::new(2.6, 3.4, 3.9),
            Self::Rocket => Vec3::new(2.0 * ROCKET_HALF_M, ROCKET_HEIGHT_M, 2.0 * ROCKET_HALF_M),
            Self::Elevator => Vec3::new(BLOCK_M, elevator_blocks(height_m) as f32 * BLOCK_M, BLOCK_M),
            _ => Vec3::splat(BLOCK_M),
        }
    }
    pub const ALL: [MachineKind; 7] = [
        MachineKind::Platform,
        MachineKind::Drill,
        MachineKind::Conveyor,
        MachineKind::Elevator,
        MachineKind::Rocket,
        MachineKind::Container,
        MachineKind::Compressor,
    ];

    /// Whether this kind bores down like a drill rig.
    pub fn is_drill(self) -> bool {
        self == MachineKind::Drill
    }

    /// Transport runs every tick regardless of the machine budget.
    pub fn is_transport(self) -> bool {
        matches!(self, MachineKind::Conveyor | MachineKind::Elevator)
    }

    /// Never ticked and never counted against the machine budget.
    pub fn is_passive(self) -> bool {
        self == MachineKind::Platform
    }

    /// Foundations and belts are structural and may cross other buildings.
    pub fn clearance(self) -> Clearance {
        match self {
            Self::Platform | Self::Conveyor => Clearance::Soft,
            _ => Clearance::Hard,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            MachineKind::Drill => "Drill rig",
            MachineKind::Conveyor => "Conveyor",
            MachineKind::Elevator => "Elevator",
            MachineKind::Rocket => "Cargo rocket",
            MachineKind::Platform => "Foundation",
            MachineKind::Container => "Container",
            MachineKind::Compressor => "Compressor",
        }
    }

    /// Default `length_m` for [`Placement`]: an elevator's height, a foundation's edge.
    pub fn default_length_m(self) -> f32 {
        match self {
            MachineKind::Platform => PLATFORM_M,
            MachineKind::Elevator => ELEVATOR_HEIGHT_M,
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
    /// Local-to-world orientation; a conveyor carries matter along its local +z.
    pub rotation: Quat,
    /// Elevator height, metres (rounded to whole blocks), or a foundation's edge; ignored by other kinds.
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
    /// The launch pad's deck, standing on the pad foundation.
    Pad,
    /// The cargo rocket; `altitude_m` is its height over the pad, `None` while out of sight.
    Rocket { altitude_m: Option<f32> },
}

/// A machine placement with optional animated rig state.
#[derive(Clone, Copy, Debug)]
pub struct MachineModelPlacement {
    pub placement: Placement,
    pub drill: Option<DrillModelPose>,
    pub site: Option<SiteModelPose>,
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
    /// Elevator height when the row does not run vertically, metres.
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

/// Open block frame between heights `y0` and `y1` (local metres): four corner posts and the four
/// top edges. The bottom edges belong to the block below or the bed.
fn cage(y0: f32, y1: f32) -> Vec<Part> {
    let (h, t) = (BLOCK_M * 0.5, CAGE_EDGE_M);
    let mut parts = Vec::with_capacity(8);
    for (sx, sz) in [(-1.0f32, -1.0f32), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
        let (x0, z0) = (if sx < 0.0 { -h } else { h - t }, if sz < 0.0 { -h } else { h - t });
        parts.push(part([x0, y0, z0], [x0 + t, y1, z0 + t], Paint::Frame));
    }
    for side in [-h, h - t] {
        parts.push(part([-h, y1 - t, side], [h, y1, side + t], Paint::Frame));
        parts.push(part([side, y1 - t, -h], [side + t, y1, h], Paint::Frame));
    }
    parts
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
        cells.into_iter().map(|(_, c)| c).collect()
    }
}

/// Voxels whose centres lie inside an oriented box or within a hair of its faces. Two blocks of
/// one grid evaluate a shared face with independent f32 noise (world coordinates reach 10⁴
/// voxels, where f32 resolves ~0.002), so an exact rule would leave random one-voxel holes in
/// seams that sand drains through. The tolerance turns those into shared cells instead: the
/// first building keeps them.
fn obb_cells(obb: &Obb) -> Vec<IVec3> {
    let half = obb.half_extents;
    let reach = (obb.rotation * Vec3::new(half.x, 0.0, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, half.y, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, 0.0, half.z)).abs();
    let lo = (obb.center - reach).floor().as_ivec3();
    let hi = (obb.center + reach).floor().as_ivec3();
    let inv = obb.rotation.inverse();
    let eps = Vec3::splat(SEAM_TOLERANCE);
    let mut out = Vec::new();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let c = IVec3::new(x, y, z);
                let l = inv * (c.as_vec3() + Vec3::splat(0.5) - obb.center);
                if l.abs().cmple(half + eps).all() {
                    out.push(c);
                }
            }
        }
    }
    out
}

/// Cells grouped by the 8³ brick they lie in, so a scan reads each brick's storage once and
/// skips whole bricks that cannot match. Machines scan their intakes and belt zones every tick;
/// voxel-by-voxel world reads made that the dominant machine cost.
struct CellSet {
    /// In the order the owner wants them visited.
    cells: Vec<IVec3>,
    /// (a cell of the brick, members as (voxel index in the brick, position in `cells`)).
    groups: Vec<(IVec3, Vec<(u16, u32)>)>,
}

impl CellSet {
    fn new(cells: Vec<IVec3>) -> Self {
        let mut by_brick: HashMap<IVec3, usize> = HashMap::new();
        let mut groups: Vec<(IVec3, Vec<(u16, u32)>)> = Vec::new();
        for (i, &c) in cells.iter().enumerate() {
            let g = *by_brick.entry(c >> 3).or_insert_with(|| {
                groups.push((c, Vec::new()));
                groups.len() - 1
            });
            groups[g].1.push((voxel_index(c.x, c.y, c.z) as u16, i as u32));
        }
        Self { cells, groups }
    }

    fn len(&self) -> usize {
        self.cells.len()
    }

    /// Positions in `cells` of the cells whose material matches, in visiting order.
    fn matching(&self, world: &World, pred: impl Fn(MaterialId) -> bool, out: &mut Vec<u32>) {
        out.clear();
        for (probe, members) in &self.groups {
            match world.brick_view(*probe) {
                BrickView::Uniform(m) => {
                    if pred(m) {
                        out.extend(members.iter().map(|&(_, i)| i));
                    }
                }
                BrickView::Dense(data) => {
                    out.extend(members.iter().filter(|&&(v, _)| pred(data[v as usize])).map(|&(_, i)| i));
                }
                BrickView::Unknown => {
                    out.extend(members.iter().filter(|&&(_, i)| pred(world.get(self.cells[i as usize]))).map(|&(_, i)| i));
                }
            }
        }
        out.sort_unstable();
    }
}

#[derive(Clone)]
struct Palette {
    frame: MaterialId,
    dark: MaterialId,
    light: MaterialId,
    belt: MaterialId,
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

/// Bucket chain of an elevator in machine-local metres: up the back half of the column
/// (z = -z), across the head, down the front half and back across the boot.
#[derive(Clone, Copy, Debug)]
struct ChainPath {
    y0: f32,
    y1: f32,
    z: f32,
}

impl ChainPath {
    fn run(&self) -> f32 {
        self.y1 - self.y0
    }

    fn length(&self) -> f32 {
        2.0 * self.run() + 4.0 * self.z
    }

    /// Point at chain distance `s` (0 = boot, back side, climbing).
    fn point(&self, s: f32) -> Vec3 {
        let (run, z) = (self.run(), self.z);
        let s = s.rem_euclid(self.length());
        if s < run {
            Vec3::new(0.0, self.y0 + s, -z)
        } else if s < run + 2.0 * z {
            Vec3::new(0.0, self.y1, -z + (s - run))
        } else if s < 2.0 * run + 2.0 * z {
            Vec3::new(0.0, self.y1 - (s - run - 2.0 * z), z)
        } else {
            Vec3::new(0.0, self.y0, z - (s - 2.0 * run - 2.0 * z))
        }
    }

    /// Length of chain over which a bucket scoops: across the boot and up the climb to the head.
    fn scoop_length(&self) -> f32 {
        2.0 * self.z + self.run()
    }

    fn scooping(&self, s: f32) -> bool {
        let s = s.rem_euclid(self.length());
        s >= 2.0 * self.run() + 2.0 * self.z || s < self.run()
    }

    /// Direction of travel at `s`; a bucket's mouth faces it.
    fn tangent(&self, s: f32) -> Vec3 {
        let (run, z) = (self.run(), self.z);
        let s = s.rem_euclid(self.length());
        if s < run {
            Vec3::Y
        } else if s < run + 2.0 * z {
            Vec3::Z
        } else if s < 2.0 * run + 2.0 * z {
            Vec3::NEG_Y
        } else {
            Vec3::NEG_Z
        }
    }

    /// Buckets tip out while crossing the head towards the front.
    fn discharging(&self, s: f32) -> bool {
        let s = s.rem_euclid(self.length());
        s >= self.run() && s < self.run() + 2.0 * self.z
    }
}

/// An excavator-style bucket on the chain at local `at` (metres), mouth along the travel
/// direction `tangent` and its body sticking out away from the chain loop: open towards the
/// top while climbing, tipping forward over the head. `fill` is (material, 0..1 of capacity).
fn bucket_visuals(x: Xform, at: Vec3, tangent: Vec3, fill: Option<(MaterialId, f32)>, steel: MaterialId, edge: MaterialId) -> Vec<Visual> {
    // Bucket frame: local Y = mouth, local -Z = outwards, X across the chain.
    let turn = Quat::from_rotation_x(tangent.z.atan2(tangent.y));
    let (w, a, d, t) = (0.15, 0.06, 0.09, 0.012);
    let mut boxes = vec![
        // Back plate against the chain, bottom, sides, front lip and three teeth.
        (Vec3::new(-w, -a, -t), Vec3::new(w, a, 0.0), steel),
        (Vec3::new(-w, -a, -d), Vec3::new(w, -a + t, 0.0), steel),
        (Vec3::new(-w, -a, -d), Vec3::new(-w + t, a * 0.5, 0.0), steel),
        (Vec3::new(w - t, -a, -d), Vec3::new(w, a * 0.5, 0.0), steel),
        (Vec3::new(-w, -a, -d), Vec3::new(w, 0.0, -d + t), edge),
    ];
    for tooth in [-0.1, 0.0, 0.1] {
        boxes.push((Vec3::new(tooth - 0.012, 0.0, -d), Vec3::new(tooth + 0.012, 0.025, -d + t), edge));
    }
    if let Some((material, share)) = fill {
        let top = -a + t + (a * 1.4 - t) * share.clamp(0.1, 1.0);
        boxes.push((Vec3::new(-w + t, -a + t, -d + t), Vec3::new(w - t, top, -t), material));
    }
    boxes
        .into_iter()
        .map(|(lo, hi, material)| Visual {
            obb: Obb {
                center: x.to_world(at + turn * ((lo + hi) * 0.5)),
                half_extents: (hi - lo) * 0.5 * x.scale,
                rotation: x.rotation * turn,
            },
            material,
            block: 0.0,
        })
        .collect()
}

/// Geometry and functional cells of a placement.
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
        port: CellSet,
        /// Centre cell of the slot in front: an elevator there takes the output directly.
        front: IVec3,
    },
    /// World intake candidates, bounded by the conveyor block.
    Conveyor {
        zone: CellSet,
        /// Cells of the left (-x) and right (+x) side walls; stamped while a wall is closed.
        walls: [Vec<IVec3>; 2],
    },
    Elevator {
        transform: Xform,
        path: ChainPath,
        /// Skirt around the foot and the sides of every block below the head, lowest first.
        intake: CellSet,
        /// Bottom layer of the slot in front of the head, nearest the face first.
        port: CellSet,
        /// Centre cell of the slot in front of the head; see [`Function::Drill`].
        front: IVec3,
        buckets: usize,
    },
    Rocket(rocket::RocketLayout),
    /// Nothing to do: a plain block.
    Passive,
}

/// Matter in one elevator bucket, run-length by material.
#[derive(Clone, Default, Serialize, Deserialize)]
struct Bucket {
    load: Vec<(MaterialId, u32)>,
    total: u32,
}

impl Bucket {
    fn push(&mut self, m: MaterialId) {
        match self.load.last_mut() {
            Some((last, n)) if *last == m => *n += 1,
            _ => self.load.push((m, 1)),
        }
        self.total += 1;
    }

    fn pop(&mut self) -> Option<MaterialId> {
        let (m, n) = self.load.last_mut()?;
        let m = *m;
        *n -= 1;
        if *n == 0 {
            self.load.pop();
        }
        self.total -= 1;
        Some(m)
    }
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
    /// Fractional belt steps carried over between ticks; side walls (left, right).
    Conveyor { progress: f32, walls: [BeltWall; 2] },
    /// Chain position of bucket 0, metres along [`ChainPath`]; `stalled` while the outlet in
    /// front of the head is full or covered, which stops the whole elevator. `feed` holds matter
    /// handed straight in by a rig or elevator facing it, scooped before the skirt.
    Elevator { phase: f32, buckets: Vec<Bucket>, stalled: bool, feed: VecDeque<MaterialId> },
    Rocket(rocket::Rocket),
    Passive,
    /// Local lattice cargo; appended to preserve the old serialized variant indices.
    ConveyorGrid { progress: f32, walls: [BeltWall; 2], slots: BTreeMap<[i32; 3], belt::Grain> },
    Storage(BTreeMap<MaterialId, u32>),
    Compressor { input: BTreeMap<MaterialId, u32>, output: BTreeMap<MaterialId, u32>, progress: u32 },
    Platform { supports: [f32; 4] },
}

/// One side wall of a belt. It closes by itself unless something feeds the belt from that
/// side; the player can force it either way.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct BeltWall {
    closed: bool,
    /// Player's choice overriding the automatic one.
    manual: Option<bool>,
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

/// What a belt connection does with the building it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortKind {
    /// A belt cell here carries away what the building produces.
    Output,
    /// A belt cell here delivers into the building.
    Input,
}

/// A place where a belt connects to a building: the belt cell's pose, running with the flow.
#[derive(Clone, Copy, Debug)]
pub struct Port {
    pub machine: u32,
    pub kind: PortKind,
    pub pose: route::Pose,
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
    TooMuchTerrain,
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
    drill_buffer: usize,
    /// Voxel steps a belt makes per tick.
    belt_steps: f32,
    bucket_capacity: u32,
    /// Chain travel per tick, metres.
    chain_step_m: f32,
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

/// Limits for machines other than transport, which always runs. A running machine update
/// completes before the deadline is checked again.
#[derive(Clone, Copy, Debug)]
pub struct MachineBudget {
    pub max_machines: usize,
    pub max_ms: f32,
}

/// Whether a machine's hull is written into the world as voxels. Modelled bodies and the
/// launch site (rocket and pad) keep ownership of their cells but collide through boxes.
fn voxel_hull(kind: MachineKind, fixed: bool) -> bool {
    !(matches!(kind, MachineKind::Drill | MachineKind::Compressor | MachineKind::Rocket) || (kind == MachineKind::Platform && fixed))
}

/// Elevator shaft height in whole blocks.
fn elevator_blocks(length_m: f32) -> i32 {
    ((length_m / BLOCK_M).round() as i32).max(ELEVATOR_MIN_BLOCKS)
}

/// Blocks in a placement's column.
fn column_blocks(p: &Placement) -> i32 {
    match p.kind {
        MachineKind::Elevator => elevator_blocks(p.length_m),
        MachineKind::Rocket => (ROCKET_HEIGHT_M / LEGACY_BLOCK_M).round() as i32,
        _ => 1,
    }
}

/// Half the width of a building's footprint, metres.
fn footprint_half(p: &Placement) -> f32 {
    if p.kind == MachineKind::Rocket {
        ROCKET_HALF_M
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
        let mut campaign = CampaignProgress::default();
        campaign.refresh_offers(1);
        Ok(Self {
            palette: Palette {
                frame: materials.require("machine_frame")?,
                dark: materials.require("machine_dark")?,
                light: materials.require("machine_light")?,
                belt: materials.require("belt")?,
                glow: materials.require("glow")?,
                hull: materials.require("machine_hull")?,
                spark: materials.require("spark")?,
            },
            rates: Rates {
                voxel_m: voxel_size_m,
                drill_work_per_tick: DRILL_POWER_M3 / TICK_HZ / voxel_volume,
                suction_per_tick: ((SUCTION_M3 / TICK_HZ / voxel_volume) as usize).max(1),
                drill_buffer: ((DRILL_BUFFER_M3 / voxel_volume) as usize).max(8),
                belt_steps: BELT_SPEED / TICK_HZ / voxel_size_m,
                bucket_capacity: ((BUCKET_M3 / voxel_volume) as u32).max(4),
                chain_step_m: ELEVATOR_SPEED / TICK_HZ,
            },
            machines: Vec::new(),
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
    pub fn vibration_levels(&self, listener: Vec3, voxel_m: f32) -> (f32, f32) {
        let mut drill = 0.0_f32;
        let mut conveyor = 0.0_f32;
        for machine in &self.machines {
            let distance = machine.placement.origin.distance(listener) * voxel_m;
            let gain = 1.0 / (1.0 + (distance / 8.0).powi(2));
            match &machine.state {
                State::Drill { turning: true, .. } => drill += gain,
                State::ConveyorGrid { .. } => conveyor += gain,
                State::Elevator { stalled: false, .. } => conveyor += gain,
                _ => {}
            }
        }
        (drill.min(1.0), conveyor.min(1.0))
    }

    /// Closest audible source of each machine family, for directional sound captions.
    pub fn vibration_origins(&self, listener: Vec3) -> [Option<Vec3>; 2] {
        let mut origins = [None; 2];
        let mut distances = [f32::INFINITY; 2];
        for machine in &self.machines {
            let family = match machine.state {
                State::Drill { turning: true, .. } => 0,
                State::ConveyorGrid { .. } | State::Elevator { stalled: false, .. } => 1,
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
    pub fn save_state(&self) -> MachinesSave {
        MachinesSave {
            machines: self.machines.iter().map(|m| MachineSave {
                id: m.id,
                placement: m.placement,
                bricks: m.bricks.to_vec(),
                state: m.state.clone(),
                last_served: m.last_served,
                fixed: m.fixed,
                paid_cost: m.paid_cost,
            }).collect(),
            occupancy: self.occupied.bricks.iter().map(|(&brick, owners)| (brick, match owners {
                Owners::Uniform(id) => OwnersSave::Uniform(*id),
                Owners::Dense(ids) => OwnersSave::Dense(ids.to_vec()),
            })).collect(),
            next_id: self.next_id,
            tick: self.tick,
            generator_revision: self.generator_revision,
            credits: self.credits,
            quota_materials: self.quota_materials.clone(),
        }
    }

    /// Replaces saved machines and their transport volumes. Saved world voxels already
    /// hold the hulls. Advance the generator revision to refresh gravity sources.
    pub fn restore_state(&mut self, world: &mut World, save: MachinesSave) {
        for machine in &self.machines {
            belt::register(world, &machine.state, false);
        }
        let resized_pads: Vec<_> = save.machines.iter()
            .filter(|m| m.fixed && m.placement.kind == MachineKind::Platform && m.placement.length_m < PAD_PLATFORM_M)
            .map(|m| m.placement).collect();
        let mut site_hulls = Vec::new();
        self.machines = save.machines.into_iter().map(|mut m| {
            if m.fixed && m.placement.kind == MachineKind::Platform {
                m.placement.length_m = PAD_PLATFORM_M;
            }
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
                [DRILL_MODEL_SCALE, PREVIOUS_DRILL_MODEL_SCALE, 1.0]
                    .into_iter().min_by_key(|&scale| mismatch(scale)).unwrap()
            } else { DRILL_MODEL_SCALE };
            let mut layout = self.layout_with_legacy(&m.placement, legacy_drill, drill_scale);
            if let State::Platform { supports } = &m.state {
                self.add_platform_supports(world, &m.placement, *supports, &mut layout);
            }
            if m.fixed { self.add_pad_cells(&m.placement, &mut layout); }
            if m.placement.kind == MachineKind::Rocket || (m.fixed && m.placement.kind == MachineKind::Platform) {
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
                    State::Conveyor { progress, walls } => State::ConveyorGrid { progress, walls, slots: BTreeMap::new() },
                    state => state,
                },
                last_served: m.last_served,
                fixed: m.fixed,
                paid_cost: m.paid_cost,
            }
        }).collect();
        for machine in &self.machines {
            belt::register(world, &machine.state, true);
        }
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
        for machine in self.machines.iter().filter(|m| !voxel_hull(m.placement.kind, m.fixed)) {
            if machine.placement.kind == MachineKind::Drill {
                let height = if machine.legacy_drill { LEGACY_BLOCK_M } else { drill_size(machine.drill_scale).y };
                let center = Xform::new(&machine.placement, self.rates.voxel_m).to_world(Vec3::Y * (height * 0.5));
                if world.get(center.floor().as_ivec3()) != self.palette.hull { continue; }
            }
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
            for &brick in machine.bricks.iter() {
                for z in 0..8 { for y in 0..8 { for x in 0..8 {
                    let cell = brick * 8 + IVec3::new(x, y, z);
                    if occupied.get(&cell) == Some(&id) { occupied.remove(&cell); dirty.insert(brick); }
                } } }
            }
            let mut bricks = HashSet::new();
            for cell in hull {
                if world.in_bounds(cell) && !occupied.contains_key(&cell) {
                    occupied.insert(cell, id);
                    let brick = Occupancy::address(cell).0;
                    bricks.insert(brick);
                    dirty.insert(brick);
                }
            }
            for brick in dirty { occupied.compact(brick); }
            machine.bricks = Arc::from(bricks.into_iter().collect::<Vec<_>>());
        }
        for pad in resized_pads {
            let origin = pad.origin + pad.rotation * Vec3::Y * (PLATFORM_HEIGHT_M / self.rates.voxel_m);
            let placement = Placement::new(MachineKind::Rocket, origin, pad.rotation);
            let crater = rocket::Crater::new(Xform::new(&placement, self.rates.voxel_m), world);
            rocket::carve_crater(&crater, world);
        }
        self.next_id = save.next_id.max(self.machines.iter().map(|m| m.id + 1).max().unwrap_or(1));
        self.tick = save.tick;
        self.generator_revision = save.generator_revision.max(self.generator_revision) + 1;
        self.credits = save.credits;
        if !save.quota_materials.is_empty() {
            self.quota_materials = save.quota_materials;
        }
        self.sync_belt_visuals(world);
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
        let mut parts: Vec<_> = Self::parts(kind, column_blocks(&placement), placement.length_m).into_iter().map(|p| Visual {
            obb: x.obb(p.min, p.max), material: self.palette.material(p.paint), block: 0.0,
        }).collect();
        if kind == MachineKind::Conveyor {
            let half = BLOCK_M * 0.5;
            parts.push(Visual { obb: x.obb(Vec3::new(-half, 0.0, -half), Vec3::new(half, BELT_HEIGHT_M, half)), material: self.palette.frame, block: 0.0 });
            parts.push(Visual { obb: x.obb(Vec3::new(-half + self.rates.voxel_m, BELT_HEIGHT_M, -half), Vec3::new(half - self.rates.voxel_m, BELT_HEIGHT_M + 0.001, half)), material: self.palette.belt, block: 0.0 });
        }
        parts
    }

    /// Origin and orientation of the first rocket, `None` before the launch site is built.
    pub fn rocket_placement(&self) -> Option<(Vec3, Quat)> {
        self.machines.iter().find(|m| m.placement.kind == MachineKind::Rocket).map(|m| (m.placement.origin, m.placement.rotation))
    }

    /// Transport poses and closed-side masks for the shared polygon models.
    pub fn transport_placements(&self) -> impl Iterator<Item = (Placement, usize)> + '_ {
        self.machines.iter().filter(|m| matches!(m.placement.kind, MachineKind::Conveyor | MachineKind::Elevator)).map(|m| {
            let mask = if let State::ConveyorGrid { walls, .. } = &m.state { usize::from(walls[0].closed) | (usize::from(walls[1].closed) << 1) } else { 0 };
            (m.placement, mask)
        })
    }

    /// All machine placements for lookup in the shared model registry. `alpha` (0..1) is the
    /// fraction of the current tick elapsed, so a flying rocket glides between ticks.
    pub fn model_placements(&self, alpha: f32) -> impl Iterator<Item = MachineModelPlacement> + '_ {
        self.machines.iter().map(move |m| MachineModelPlacement {
            placement: m.placement,
            drill: match &m.state {
                State::Drill { front, .. } => Some(DrillModelPose {
                    legacy: m.legacy_drill, depth_m: *front as f32 * self.rates.voxel_m, scale: m.drill_scale,
                }),
                _ => None,
            },
            site: match &m.state {
                State::Rocket(rocket) => Some(SiteModelPose::Rocket { altitude_m: rocket.altitude_at(self.tick, alpha) }),
                State::Platform { .. } if m.fixed => Some(SiteModelPose::Pad),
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

    /// Modelled machine bodies use oriented box colliders, independent of terrain voxels. The
    /// launch site is a set of boxes fitted to its models; the rocket's leave with it.
    pub fn model_colliders(&self) -> impl Iterator<Item = Obb> + '_ {
        self.machines.iter().flat_map(|m| -> Vec<Obb> {
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            match m.placement.kind {
                MachineKind::Drill | MachineKind::Compressor => {
                    let size = if m.placement.kind == MachineKind::Compressor {
                        m.placement.kind.size_m(m.placement.length_m)
                    } else if m.legacy_drill { Vec3::splat(LEGACY_BLOCK_M) } else { drill_size(m.drill_scale) };
                    vec![x.obb(Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5))]
                }
                MachineKind::Rocket if !matches!(&m.state, State::Rocket(r) if r.phase == RocketPhase::Flight) => rocket::rocket_colliders(x),
                MachineKind::Platform if m.fixed => rocket::pad_colliders(x),
                _ => Vec::new(),
            }
        })
    }

    pub fn raycast_model(&self, origin: Vec3, direction: Vec3, reach: f32) -> Option<vi_world::RayHit> {
        let direction = direction.normalize_or_zero();
        if direction == Vec3::ZERO { return None; }
        self.model_colliders().filter_map(|bounds| {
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
        }).min_by(|a, b| a.distance.total_cmp(&b.distance))
    }

    /// Persistent granular simulation areas, in world voxels. Include the whole drill shaft,
    /// elevator column, intakes/outlets and a skirt for piles. Elevated outlets also keep
    /// their fall to the terrain active, even when the player has left the factory.
    pub fn simulation_regions(&self, world: &World) -> Vec<(Vec3, Vec3)> {
        let mut regions = Vec::new();
        for m in &self.machines {
            let p = &m.placement;
            let xform = Xform::new(p, self.rates.voxel_m);
            if p.kind.is_passive() {
                continue;
            }
            let (mut lo, mut hi) = if p.kind == MachineKind::Drill && !m.legacy_drill {
                let size = drill_size(m.drill_scale);
                (Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5))
            } else { Self::column(p) };
            lo -= Vec3::splat(2.0);
            hi += Vec3::splat(2.0);
            if p.kind == MachineKind::Rocket {
                lo.x = -PAD_RADIUS_M;
                lo.z = -PAD_RADIUS_M;
                hi.x = PAD_RADIUS_M;
                hi.z = PAD_RADIUS_M;
            }
            if p.kind.is_drill() {
                lo.y -= DRILL_MAX_DEPTH_M;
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
    fn parts(kind: MachineKind, blocks: i32, length_m: f32) -> Vec<Part> {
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
            // The cage frames the block; the flush bed, markings and walls are drawn with state.
            MachineKind::Conveyor => cage(BELT_HEIGHT_M, b),
            MachineKind::Elevator => {
                let top = blocks as f32 * b;
                let head = top - b;
                let path = Self::chain_path(blocks);
                let mut parts = vec![
                    block_part([-h, 0.0, -h], [h, 0.05, h], Dark),
                    // Head: a closed casing the buckets tip into, with its thrower spout low on
                    // the front face where the output layer leaves.
                    block_part([-h, head, -h], [h, top, h], Frame),
                    part([-h - e, head + 0.30, -h - e], [h + e, head + 0.36, h + e], Dark),
                    part([-0.16, head + 0.03, h - 0.02], [0.16, head + OUTPUT_LAYER_M + 0.03, h + 0.08], Dark),
                    part([-0.16, head + OUTPUT_LAYER_M + 0.03, h - 0.02], [0.16, head + OUTPUT_LAYER_M + 0.05, h + 0.12], Frame),
                    part([-0.04, top, -0.04], [0.04, top + 0.02, 0.04], Glow),
                    // Chain strands and the boot pulley; the head pulley is inside the casing.
                    part([-0.015, path.y0, -path.z - 0.01], [0.015, head, -path.z + 0.01], Dark),
                    part([-0.015, path.y0, path.z - 0.01], [0.015, head, path.z + 0.01], Dark),
                    part([-0.04, path.y0 - 0.03, -path.z], [0.04, path.y0 + 0.04, path.z], Dark),
                ];
                // Every shaft block is an open cage, like a belt block.
                for j in 0..blocks - 1 {
                    parts.extend(cage(j as f32 * b, (j + 1) as f32 * b));
                }
                parts
            }
            // The pad and the rocket are drawn by `rocket`; the body moves in flight.
            MachineKind::Rocket => Vec::new(),
            // Rendered by the GLB model; occupancy and collision are handled separately.
            MachineKind::Compressor => Vec::new(),
            MachineKind::Container => vec![part([-1.0, 0.0, -2.5], [1.0, 2.0, 2.5], Frame)],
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

    fn chain_path(blocks: i32) -> ChainPath {
        // The chain turns over inside the head casing.
        ChainPath { y0: 0.1, y1: (blocks as f32 - 0.5) * BLOCK_M, z: 0.12 }
    }

    /// Local box of a placement's block column, metres.
    fn column(p: &Placement) -> (Vec3, Vec3) {
        let size = p.kind.size_m(p.length_m);
        (Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5))
    }

    fn hull_cells(&self, p: &Placement) -> Vec<IVec3> {
        if p.kind == MachineKind::Rocket {
            return rocket::hull_cells(Xform::new(p, self.rates.voxel_m));
        }
        let (mut lo, mut hi) = Self::column(p);
        if p.kind == MachineKind::Conveyor {
            hi.y = BELT_HEIGHT_M;
            // A one-cell digital plane must block diagonal lattice steps too. At a tilt,
            // centre-only rasterization leaves tunnels through a one-voxel slab. Cover
            // the plane by the projection of a world voxel onto its normal instead.
            let up = p.rotation * Vec3::Y;
            let padding = (up.abs().element_sum() - 1.0).max(0.0) * self.rates.voxel_m * 0.5;
            lo.y -= padding;
            hi.y += padding;
        }
        obb_cells(&Xform::new(p, self.rates.voxel_m).obb(lo, hi))
    }

    fn layout(&self, p: &Placement) -> Layout {
        self.layout_with_legacy(p, false, DRILL_MODEL_SCALE)
    }

    fn layout_with_legacy(&self, p: &Placement, legacy_drill: bool, drill_scale: f32) -> Layout {
        let x = Xform::new(p, self.rates.voxel_m);
        let blocks = column_blocks(p);
        let hull_cells = if legacy_drill {
            let h = LEGACY_BLOCK_M * 0.5;
            obb_cells(&x.obb(Vec3::new(-h, 0.0, -h), Vec3::new(h, LEGACY_BLOCK_M, h)))
        } else if p.kind == MachineKind::Drill {
            let size = drill_size(drill_scale);
            obb_cells(&x.obb(Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5)))
        } else { self.hull_cells(p) };
        let hull: HashSet<IVec3> = hull_cells.iter().copied().collect();
        let visuals: Vec<Visual> = Self::parts(p.kind, blocks, p.length_m)
            .into_iter()
            .map(|part| Visual {
                obb: x.obb(part.min, part.max),
                material: self.palette.material(part.paint),
                block: if part.grid { (if p.kind == MachineKind::Platform { PLATFORM_GRID_M } else { BLOCK_M }) * x.scale } else { 0.0 },
            })
            .collect();
        let v = self.rates.voxel_m;
        let (h, b) = (BLOCK_M * 0.5, BLOCK_M);
        // Output layer through the front face of the block at `base` (local metres): resting on
        // a belt bed in that slot, nearest the face first so matter leaves from the side.
        let outlet = |base: f32| {
            let (floor, side) = (base + BELT_HEIGHT_M, h - BELT_WALL_VOXELS * v);
            let front = if p.kind == MachineKind::Drill && !legacy_drill { drill_size(drill_scale).z * 0.5 } else { h };
            x.cells(Vec3::new(-side, floor, front), Vec3::new(side, floor + OUTPUT_LAYER_M, front + b), &hull, |l| l.z * 1000.0 + l.y)
        };
        let slot_centre = |base: f32| {
            let front = if p.kind == MachineKind::Drill && !legacy_drill { drill_size(drill_scale).z * 0.5 + h } else { b };
            x.to_world(Vec3::new(0.0, base + b * 0.5, front)).floor().as_ivec3()
        };
        let (function, clear) = match p.kind {
            MachineKind::Drill => {
                // Square bore of the block's footprint, so a row of rigs cuts one trench.
                let step = v * 0.5;
                let n = ((h - step * 0.5) / step).floor() as i32;
                let inner = h - CASING_WALL_VOXELS * v;
                let mut samples = Vec::new();
                for iz in -n..=n {
                    for ix in -n..=n {
                        let s = Vec3::new(ix as f32 * step, 0.0, iz as f32 * step);
                        samples.push((s, s.x.abs().max(s.z.abs()) > inner));
                    }
                }
                let bore = DrillBore { transform: x, samples, layers: (DRILL_MAX_DEPTH_M / v) as usize };
                let port = outlet(0.0);
                (Function::Drill { bore, port: CellSet::new(port.clone()), front: slot_centre(0.0) }, port)
            }
            MachineKind::Conveyor => {
                // Candidate intake cells are strictly bounded by this building block.
                let zone = x.cells(Vec3::new(-h, BELT_HEIGHT_M, -h), Vec3::new(h, BLOCK_M, h), &hull, |l| -l.z);
                let (t, top) = (BELT_WALL_VOXELS * v, BELT_HEIGHT_M + BELT_WALL_HEIGHT_M);
                let walls = [
                    x.cells(Vec3::new(-h, BELT_HEIGHT_M, -h), Vec3::new(-h + t, top, h), &hull, |l| l.z),
                    x.cells(Vec3::new(h - t, BELT_HEIGHT_M, -h), Vec3::new(h, top, h), &hull, |l| l.z),
                ];
                let clear = x.cells(Vec3::new(-h, BELT_HEIGHT_M, -h), Vec3::new(h, b, h), &hull, |l| l.y);
                (Function::Conveyor { zone: CellSet::new(zone), walls }, clear)
            }
            MachineKind::Elevator => {
                let head = (blocks - 1) as f32 * b;
                let s = ELEVATOR_SKIRT_M;
                // Every block below the head takes matter pressed against its sides.
                let intake = x.cells(Vec3::new(-h - s, -s, -h - s), Vec3::new(h + s, head, h + s), &hull, |l| l.y * 1000.0 + l.length());
                let port = outlet(head);
                let path = Self::chain_path(blocks);
                let buckets = ((path.length() / BUCKET_PITCH_M).floor() as usize).max(2);
                let function = Function::Elevator {
                    transform: x,
                    path,
                    intake: CellSet::new(intake),
                    port: CellSet::new(port.clone()),
                    front: slot_centre(head),
                    buckets,
                };
                (function, port)
            }
            MachineKind::Rocket => (Function::Rocket(rocket::layout(x, &hull)), Vec::new()),
            MachineKind::Container | MachineKind::Compressor | MachineKind::Platform => (Function::Passive, Vec::new()),
        };
        Layout { hull: hull_cells, clear, visuals, function }
    }

    /// Oriented bounds of a placement, for the preview ghost.
    pub fn bounds(&self, p: &Placement) -> Obb {
        let (lo, hi) = Self::column(p);
        Xform::new(p, self.rates.voxel_m).obb(lo, hi)
    }

    /// The `length_m` the buildings of a row are made with: only elevators take the row's height.
    fn row_length_m(spec: &LineSpec) -> f32 {
        if spec.kind == MachineKind::Elevator { spec.height_m } else { spec.kind.default_length_m() }
    }

    /// Buildings a row makes. A conveyor row turns every belt to run along the row; an
    /// elevator row stepping up or down becomes one elevator that tall, at least
    /// [`ELEVATOR_MIN_BLOCKS`] blocks.
    pub fn line_placements(&self, spec: &LineSpec) -> Vec<Placement> {
        let count = spec.count.clamp(1, MAX_LINE_BLOCKS);
        let step = spec.step.as_vec3();
        let mut size = spec.kind.size_m(Self::row_length_m(spec)) / self.rates.voxel_m;
        if spec.kind == MachineKind::Elevator && spec.step.y != 0 {
            size.y = BLOCK_M / self.rates.voxel_m;
        }
        let at = |i: usize| spec.origin + spec.rotation * (step * size * i as f32);
        if spec.kind == MachineKind::Elevator && spec.step.y != 0 && count >= 2 {
            let lowest = if spec.step.y > 0 { 0 } else { count - 1 };
            let mut p = Placement::new(MachineKind::Elevator, at(lowest), spec.rotation);
            p.length_m = count.max(ELEVATOR_MIN_BLOCKS as usize) as f32 * BLOCK_M;
            return vec![p];
        }
        let rotation = if spec.kind == MachineKind::Conveyor && spec.step.y == 0 && spec.step != IVec3::ZERO && count > 1 {
            spec.rotation * Quat::from_rotation_y(step.x.atan2(step.z))
        } else {
            spec.rotation
        };
        (0..count)
            .map(|i| {
                let mut p = Placement::new(spec.kind, at(i), rotation);
                if spec.kind == MachineKind::Elevator {
                    p.length_m = spec.height_m;
                }
                p
            })
            .collect()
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

    /// Lift a player-built line until every building's full footprint clears the highest
    /// terrain voxel beneath it. The voxel corners are projected into each building's local
    /// frame, so tilted voxel-grid steps are included even when their centres sit below the base.
    pub fn line_above_terrain(&self, world: &World, spec: &LineSpec) -> LineSpec {
        let mut adjusted = *spec;
        adjusted.origin += adjusted.rotation * Vec3::Y * (self.line_lift_m(world, spec) / self.rates.voxel_m);
        adjusted
    }

    /// Height in metres along the row's local up that clears the highest terrain voxel under
    /// every building of the row, plus [`AUTOLIFT_MARGIN_M`]. Terrain anywhere in the lower
    /// half of a building's volume counts, so a pillar is climbed rather than clipped. Zero
    /// when the row already clears the terrain, so lifting twice changes nothing.
    pub fn line_lift_m(&self, world: &World, spec: &LineSpec) -> f32 {
        self.placements_lift_m(world, &self.line_placements(spec))
    }

    fn placements_lift_m(&self, world: &World, placements: &[Placement]) -> f32 {
        let mut total = 0.0f32;
        // Each pass lifts to the highest voxel it saw; terrain above the old reach is then
        // inside the new one, until the building rests on top of the whole obstacle.
        for _ in 0..AUTOLIFT_MAX_PASSES {
            let lift = placements.iter()
                .map(|placement| {
                    let mut raised = *placement;
                    raised.origin += raised.rotation * Vec3::Y * (total / self.rates.voxel_m);
                    self.terrain_clearance(world, &raised)
                })
                .fold(0.0f32, f32::max);
            if lift <= 0.0 { break; }
            total += lift;
        }
        if total > 0.0 { total + AUTOLIFT_MARGIN_M } else { 0.0 }
    }

    fn terrain_clearance(&self, world: &World, p: &Placement) -> f32 {
        let x = Xform::new(p, self.rates.voxel_m);
        let (lo, hi) = Self::column(p);
        let voxel_half = self.rates.voxel_m * 0.5;
        let local_x = p.rotation * Vec3::X;
        let local_y = p.rotation * Vec3::Y;
        let local_z = p.rotation * Vec3::Z;
        let support = Vec3::new(local_x.abs().element_sum(), local_y.abs().element_sum(), local_z.abs().element_sum()) * voxel_half;
        let reach = ((hi.y - lo.y) * 0.5).max(voxel_half + support.y);
        let search = x.obb(Vec3::new(lo.x, -self.rates.voxel_m * 2.0, lo.z), Vec3::new(hi.x, reach + self.rates.voxel_m, hi.z));
        let mut highest = 0.0f32;
        for cell in obb_cells(&search) {
            if !world.in_bounds(cell) || self.occupied.contains_key(&cell) || world.get(cell) == AIR {
                continue;
            }
            let centre = cell.as_vec3() + Vec3::splat(0.5);
            let local = x.to_local(centre);
            if local.x < lo.x - support.x || local.x > hi.x + support.x
                || local.z < lo.z - support.z || local.z > hi.z + support.z
                || local.y > reach {
                continue;
            }
            // A world voxel is axis-aligned. Its highest corner in local building-up gives the
            // actual clearance needed when that voxel leans into the platform footprint.
            highest = highest.max(local.y + support.y);
        }
        highest
    }

    /// A foundation leg rests on solid natural rock or on another foundation, never on loose
    /// material or other structures.
    fn supports_leg(&self, world: &World, own: &Placement, cell: IVec3, material: MaterialId) -> bool {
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
    fn platform_supports(&self, world: &World, p: &Placement) -> Result<[f32; 4], PlaceError> {
        let x = Xform::new(p, self.rates.voxel_m);
        let corner = platform_leg_offset_m(platform_edge_m(p.length_m));
        let mut lengths = [0.0; 4];
        for (i, (sx, sz)) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].into_iter().enumerate() {
            let origin = x.to_world(Vec3::new(sx * corner, 0.0, sz * corner));
            let hit = vi_world::raycast_where(world, origin, -(p.rotation * Vec3::Y), f32::MAX,
                |cell, material| self.supports_leg(world, p, cell, material))
                .ok_or(PlaceError::NoFoundation)?;
            let mut depth = hit.distance * self.rates.voxel_m;
            // A wide post can meet rock at its side before its centre ray does. Stop at
            // the first contact across its entire voxel footprint, keeping rock intact and
            // leaving the remaining post fully owned if the rock is later excavated.
            let half = PLATFORM_POST_M * 0.5;
            let (cx, cz) = (sx * corner, sz * corner);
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

    /// The launch pad owns the cells of the models' box colliders as well as its slab, so
    /// nothing is built into its towers and tools find the pad there.
    fn add_pad_cells(&self, p: &Placement, layout: &mut Layout) {
        let mut cells: HashSet<IVec3> = layout.hull.iter().copied().collect();
        for obb in rocket::pad_colliders(Xform::new(p, self.rates.voxel_m)) {
            for cell in obb_cells(&obb) {
                if cells.insert(cell) { layout.hull.push(cell); }
            }
        }
    }

    /// Support lengths are saved in the platform state. Slice long,
    /// tilted posts to avoid rasterizing a large mostly-empty axis-aligned box.
    fn add_platform_supports(&self, world: &World, p: &Placement, lengths: [f32; 4], layout: &mut Layout) {
        let x = Xform::new(p, self.rates.voxel_m);
        let corner = platform_leg_offset_m(platform_edge_m(p.length_m));
        let half = PLATFORM_POST_M * 0.5;
        let mut cells: HashSet<IVec3> = layout.hull.iter().copied().collect();
        for (i, (sx, sz)) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].into_iter().enumerate() {
            let depth = lengths[i];
            let (cx, cz) = (sx * corner, sz * corner);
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
    fn refresh_platform_supports(&mut self, world: &mut World, tick: u64) {
        let due: Vec<_> = self.machines.iter().enumerate().filter_map(|(index, m)| match m.state {
            State::Platform { supports } if m.id as u64 % 30 == tick % 30 => Some((index, m.id, m.placement, supports)),
            _ => None,
        }).collect();
        for (index, id, placement, old_lengths) in due {
            let Ok(lengths) = self.platform_supports(world, &placement) else { continue };
            let mut layout = self.layout(&placement);
            self.add_platform_supports(world, &placement, lengths, &mut layout);
            let fixed = self.machines[index].fixed;
            if fixed { self.add_pad_cells(&placement, &mut layout); }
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
            for cell in new_cells {
                if self.occupied.get(&cell).is_none() {
                    if voxel_hull(MachineKind::Platform, fixed) { world.set(cell, self.palette.hull); }
                    Arc::make_mut(&mut self.occupied).insert(cell, id);
                }
                if self.occupied.get(&cell) == Some(&id) {
                    let brick = Occupancy::address(cell).0;
                    bricks.insert(brick);
                    dirty.insert(brick);
                }
            }
            for brick in dirty { Arc::make_mut(&mut self.occupied).compact(brick); }
            let m = &mut self.machines[index];
            m.bricks = Arc::from(bricks.into_iter().collect::<Vec<_>>());
            m.visuals = Arc::from(layout.visuals);
            m.state = State::Platform { supports: lengths };
        }
    }

    /// Fast approximate check for previews: probes a few points of every block.
    pub fn check_quick(&self, world: &World, p: &Placement) -> Result<(), PlaceError> {
        if matches!(p.kind, MachineKind::Conveyor | MachineKind::Drill) {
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
    pub fn check_line_quick(&self, world: &World, spec: &LineSpec) -> Result<(), PlaceError> {
        let spec = if spec.kind == MachineKind::Platform { *spec } else { self.line_above_terrain(world, spec) };
        self.check_line_exact(world, &spec)
    }

    /// [`Self::check_line_quick`] for a row whose height is final, e.g. already lifted or held by hand.
    pub fn check_line_exact(&self, world: &World, spec: &LineSpec) -> Result<(), PlaceError> {
        self.line_placements(spec).iter().try_for_each(|p| self.check_player_placement(world, p))
    }

    /// Player construction may replace only a small amount of terrain, including the cleared outlet.
    pub fn check_player_placement(&self, world: &World, p: &Placement) -> Result<(), PlaceError> {
        let layout = self.layout(p);
        self.check_cells(world, p, &layout.hull)?;
        if p.kind == MachineKind::Platform {
            self.platform_supports(world, p)?;
            // A foundation may sink into terrain; autolift keeps it out unless the player opts out.
            return Ok(());
        }
        // At most 10% of the hull and 0.1 m³, allowing small surface irregularities.
        let cap = ((0.1 / self.rates.voxel_m.powi(3)).floor() as usize).max(1);
        let limit = (layout.hull.len() / 10).max(1).min(cap);
        let transform = Xform::new(p, self.rates.voxel_m);
        let mut affected = HashSet::new();
        for &cell in &layout.hull {
            if !self.occupied.contains_key(&cell) && world.get(cell) != AIR {
                // Permit only a shallow contact at the base, not terrain inside the building.
                let local = transform.to_local(cell.as_vec3() + Vec3::splat(0.5));
                if local.y > self.rates.voxel_m * 1.0 { return Err(PlaceError::TooMuchTerrain); }
                affected.insert(cell);
                if affected.len() > limit { return Err(PlaceError::TooMuchTerrain); }
            }
        }
        for &cell in &layout.clear {
            let material = world.get(cell);
            if material != AIR && !world.materials().is_granular(material) && !self.occupied.contains_key(&cell) {
                affected.insert(cell);
                if affected.len() > limit { return Err(PlaceError::TooMuchTerrain); }
            }
        }
        Ok(())
    }

    pub fn check(&self, world: &World, p: &Placement) -> Result<(), PlaceError> {
        self.check_cells(world, p, &self.hull_cells(p))
    }

    /// Hull cells must lie in the world and may share at most a seam with other buildings.
    /// A box-shaped hull may share any cell within [`SEAM_LAYERS`] of its faces, so a block
    /// can touch neighbours on all sides; belts and rockets may share up to one voxel layer of
    /// the column's largest face (doubled for float noise).
    fn check_cells(&self, world: &World, p: &Placement, hull: &[IVec3]) -> Result<(), PlaceError> {
        self.check_cells_with(world, p, hull, p.kind.clearance() == Clearance::Soft)
    }

    /// Whether `p` would intersect another building beyond a seam. Only buildings with
    /// [`Clearance::Soft`] may be built regardless; the ghost shows this as a warning.
    pub fn soft_overlap(&self, world: &World, p: &Placement) -> bool {
        p.kind.clearance() == Clearance::Soft
            && self.check_cells_with(world, p, &self.hull_cells(p), false) == Err(PlaceError::Overlap)
    }

    /// [`Self::soft_overlap`] for every building of a row.
    pub fn line_soft_overlap(&self, world: &World, spec: &LineSpec) -> bool {
        self.line_placements(spec).iter().any(|p| self.soft_overlap(world, p))
    }

    /// `soft_clearance` skips the overlap refusal; the shared cells then stay with their owner.
    fn check_cells_with(&self, world: &World, p: &Placement, hull: &[IVec3], soft_clearance: bool) -> Result<(), PlaceError> {
        let block = (BLOCK_M / self.rates.voxel_m).round() + 1.0;
        let column = column_blocks(p) as f32 * (block - 1.0) + 1.0;
        let width = (2.0 * footprint_half(p) / self.rates.voxel_m).round() + 1.0;
        let allowed = if p.kind == MachineKind::Conveyor {
            (2.0 * block * SEAM_LAYERS) as usize
        } else {
            (width * column * SEAM_LAYERS) as usize
        };
        let boxed = !matches!(p.kind, MachineKind::Conveyor | MachineKind::Rocket);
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
        for c in hull {
            if !world.in_bounds(*c) {
                return Err(PlaceError::OutOfWorld);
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
    pub fn place(&mut self, world: &mut World, placement: Placement) -> Result<u32, PlaceError> {
        self.place_as(world, placement, false)
    }

    /// Places one player building and charges its configured price only after placement succeeds.
    pub fn place_paid(&mut self, world: &mut World, placement: Placement) -> Result<u32, PlaceError> {
        if !self.campaign.unlocked(placement.kind) { return Err(PlaceError::Locked); }
        let price = self.placement_price(&placement);
        if self.credits + f64::EPSILON < price { return Err(PlaceError::InsufficientCredits); }
        self.check_player_placement(world, &placement)?;
        let id = self.place(world, placement)?;
        if let Some(machine) = self.machines.iter_mut().find(|machine| machine.id == id) {
            machine.paid_cost = price;
        }
        self.credits -= price;
        Ok(id)
    }

    fn placement_price(&self, placement: &Placement) -> f64 {
        let Some(price) = self.progression.building_price(placement.kind) else { return f64::INFINITY };
        if placement.kind == MachineKind::Elevator { price * column_blocks(placement) as f64 } else { price }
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

    pub fn building_unlocked(&self, kind: MachineKind) -> bool {
        self.campaign.unlocked(kind)
    }

    pub fn campaign(&self) -> &CampaignProgress { &self.campaign }

    /// Selects or deselects a reward card in the current rocket offer set.
    pub fn toggle_reward(&mut self, index: usize) -> bool {
        if !self.order_open() { return false; }
        self.campaign.toggle_offer(index)
    }

    /// The order is fixed once the rocket starts closing; it can be changed while loading and
    /// right after a return, when the next quota's cards are already on offer.
    pub fn order_open(&self) -> bool {
        self.machines.iter().all(|m| match &m.state {
            State::Rocket(rocket) => matches!(rocket.phase, RocketPhase::Loading | RocketPhase::Opening),
            _ => true,
        })
    }

    pub fn reward_choices_complete(&self) -> bool { self.campaign.choices_complete() }

    pub fn progression(&self) -> &ProgressionConfig { &self.progression }

    /// [`Self::place`]; a `fixed` building cannot be removed.
    fn place_as(&mut self, world: &mut World, placement: Placement, fixed: bool) -> Result<u32, PlaceError> {
        let mut layout = self.layout(&placement);
        let supports = if placement.kind == MachineKind::Platform {
            let supports = self.platform_supports(world, &placement)?;
            self.add_platform_supports(world, &placement, supports, &mut layout);
            if fixed { self.add_pad_cells(&placement, &mut layout); }
            Some(supports)
        } else { None };
        self.place_layout(world, placement, fixed, layout, supports)
    }

    fn place_layout(&mut self, world: &mut World, placement: Placement, fixed: bool, layout: Layout, supports: Option<[f32; 4]>) -> Result<u32, PlaceError> {
        self.check_cells(world, &placement, &layout.hull)?;
        let id = self.next_id;
        self.next_id += 1;
        for &c in &layout.clear {
            let m = world.get(c);
            if m != AIR && !self.occupied.contains_key(&c) && !world.materials().is_granular(m) {
                world.set(c, AIR);
            }
        }
        let mut bricks = HashSet::new();
        for &c in &layout.hull {
            if self.occupied.contains_key(&c) {
                continue;
            }
            // Modelled bodies and the launch site keep ownership but write no voxel geometry.
            world.set(c, if voxel_hull(placement.kind, fixed) { self.palette.hull } else { AIR });
            Arc::make_mut(&mut self.occupied).insert(c, id);
            bricks.insert(Occupancy::address(c).0);
        }
        for &brick in &bricks {
            Arc::make_mut(&mut self.occupied).compact(brick);
        }
        if let Function::Conveyor { walls, .. } = &layout.function {
            bricks.extend(walls.iter().flatten().map(|&c| Occupancy::address(c).0));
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
            // A belt steps only every few ticks; spreading the phase over belts keeps those
            // steps from all landing on the same tick (tick p99), at the same throughput.
            Function::Conveyor { .. } => State::ConveyorGrid { progress: (id as f32 * 0.618_034).fract(), walls: [BeltWall::default(); 2], slots: BTreeMap::new() },
            Function::Elevator { buckets, .. } => State::Elevator { phase: 0.0, buckets: vec![Bucket::default(); *buckets], stalled: false, feed: VecDeque::new() },
            Function::Rocket(_) => State::Rocket(rocket::Rocket::new(self.tick)),
            Function::Passive if placement.kind == MachineKind::Platform => State::Platform { supports: supports.unwrap_or([0.0; 4]) },
            Function::Passive if placement.kind == MachineKind::Compressor => State::Compressor { input: BTreeMap::new(), output: BTreeMap::new(), progress: 0 },
            Function::Passive if placement.kind == MachineKind::Container => State::Storage(BTreeMap::new()),
            Function::Passive => State::Passive,
        };
        self.machines.push(Machine {
            id,
            placement,
            legacy_drill: false,
            drill_scale: DRILL_MODEL_SCALE,
            bricks: Arc::from(bricks.into_iter().collect::<Vec<_>>()),
            visuals: Arc::from(layout.visuals),
            function: Arc::new(layout.function),
            state,
            last_served: self.tick,
            fixed,
            paid_cost: 0.0,
        });
        self.refresh_walls(world, placement.origin);
        Ok(id)
    }

    /// Recomputes the automatic side walls of belts around `around` (world voxels).
    fn refresh_walls(&mut self, world: &mut World, around: Vec3) {
        let reach = 1.6 * BLOCK_M / self.rates.voxel_m;
        let near: Vec<usize> = (0..self.machines.len())
            .filter(|&i| {
                let p = &self.machines[i].placement;
                p.kind == MachineKind::Conveyor && p.origin.distance(around) <= reach
            })
            .collect();
        for i in near {
            for side in 0..2 {
                let State::ConveyorGrid { walls, .. } = &self.machines[i].state else { continue };
                let closed = walls[side].manual.unwrap_or(!self.fed_from(i, side));
                self.set_wall(world, i, side, closed);
            }
        }
    }

    /// Whether something delivers onto belt `index` across its side `side` (0 left, 1 right):
    /// a belt pointing into it or a machine whose output block it is.
    fn fed_from(&self, index: usize, side: usize) -> bool {
        let belt = &self.machines[index].placement;
        let block = BLOCK_M / self.rates.voxel_m;
        let outward = belt.rotation * Vec3::X * if side == 0 { -1.0 } else { 1.0 };
        let neighbour = belt.origin + outward * block;
        self.machines.iter().enumerate().any(|(j, m)| {
            if j == index {
                return false;
            }
            match m.placement.kind {
                MachineKind::Conveyor => {
                    m.placement.origin.distance(neighbour) < block * 0.3 && (m.placement.rotation * Vec3::Z).dot(-outward) > 0.9
                }
                _ => self.output_block(m.id).is_some_and(|(out, _)| {
                    out.distance(belt.origin) < block * 0.3 && (m.placement.origin - belt.origin).dot(outward) > block * 0.4
                }),
            }
        })
    }

    /// Stamps or clears one side wall of belt `index`. Cells holding matter or owned by others
    /// are left alone.
    fn set_wall(&mut self, world: &mut World, index: usize, side: usize, closed: bool) {
        let id = self.machines[index].id;
        let function = self.machines[index].function.clone();
        let Function::Conveyor { walls: cells, .. } = function.as_ref() else { return };
        let State::ConveyorGrid { walls, .. } = &mut self.machines[index].state else { return };
        if walls[side].closed == closed {
            return;
        }
        walls[side].closed = closed;
        let hull = self.palette.hull;
        let occupied = Arc::make_mut(&mut self.occupied);
        let mut bricks = HashSet::new();
        for &c in &cells[side] {
            match (closed, occupied.get(&c).copied()) {
                (true, None) if world.get(c) == AIR => {
                    world.set(c, hull);
                    occupied.insert(c, id);
                }
                (false, Some(owner)) if owner == id => {
                    occupied.remove(&c);
                    world.set(c, AIR);
                }
                _ => continue,
            }
            bricks.insert(Occupancy::address(c).0);
        }
        for brick in bricks {
            occupied.compact(brick);
        }
    }

    /// Opens or closes the side wall of the belt owning `cell` on the side of `point`: the
    /// player's override of the automatic choice. Returns (left side, now open), or `None` if
    /// `cell` is not a belt.
    pub fn toggle_wall(&mut self, world: &mut World, cell: IVec3, point: Vec3) -> Option<(bool, bool)> {
        let id = *self.occupied.get(&cell)?;
        let index = self.machines.iter().position(|m| m.id == id)?;
        let placement = self.machines[index].placement;
        if placement.kind != MachineKind::Conveyor {
            return None;
        }
        let side = usize::from(Xform::new(&placement, self.rates.voxel_m).to_local(point).x >= 0.0);
        let automatic = !self.fed_from(index, side);
        let State::ConveyorGrid { walls, .. } = &mut self.machines[index].state else { return None };
        let closed = !walls[side].closed;
        walls[side].manual = (closed != automatic).then_some(closed);
        self.set_wall(world, index, side, closed);
        Some((side == 0, !closed))
    }

    /// Builds every building of a row that fits; returns their ids and the first refusal.
    pub fn place_line(&mut self, world: &mut World, spec: &LineSpec) -> (Vec<u32>, Option<PlaceError>) {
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
    pub fn place_line_paid(&mut self, world: &mut World, spec: &LineSpec) -> (Vec<u32>, Option<PlaceError>) {
        let spec = if spec.kind == MachineKind::Platform { *spec } else { self.line_above_terrain(world, spec) };
        self.place_line_exact(world, &spec)
    }

    /// [`Self::place_line_paid`] at the row's own height, without lifting it over terrain.
    pub fn place_line_exact(&mut self, world: &mut World, spec: &LineSpec) -> (Vec<u32>, Option<PlaceError>) {
        let mut built = Vec::new();
        let mut refused = None;
        for placement in self.line_placements(spec) {
            match self.place_paid(world, placement) {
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

    /// Remove exactly the identified building, if it still exists.
    pub fn remove_by_id(&mut self, world: &mut World, id: u32) -> bool {
        self.remove_machine(world, id)
    }

    /// Removes the machine owning `cell`. Buffered material is lost; matter resting on a belt
    /// stays and falls.
    pub fn remove_at(&mut self, world: &mut World, cell: IVec3) -> bool {
        let Some(&id) = self.occupied.get(&cell) else { return false };
        self.remove_machine(world, id)
    }

    /// Removes every machine with at least one voxel inside the inclusive cell box
    /// `min..=max`; returns how many were removed. Only bricks overlapping the box are visited.
    pub fn remove_in_box(&mut self, world: &mut World, min: IVec3, max: IVec3) -> usize {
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
    pub fn remove_in_obb(&mut self, world: &mut World, bounds: Obb) -> usize {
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
    fn remove_machine(&mut self, world: &mut World, id: u32) -> bool {
        let Some(index) = self.machines.iter().position(|m| m.id == id) else { return false };
        if self.machines[index].placement.kind == MachineKind::Rocket || self.machines[index].fixed {
            return false;
        }
        if matches!(&self.machines[index].state, State::Storage(items) if items.values().any(|&count| count > 0)) { return false; }
        if matches!(&self.machines[index].state, State::Compressor { input, output, .. } if !input.is_empty() || !output.is_empty()) { return false; }
        let machine = self.machines.remove(index);
        belt::register(world, &machine.state, false);
        self.credits += machine.paid_cost;
        for &brick in machine.bricks.iter() {
            let origin = brick * 8;
            for z in 0..8 {
                for y in 0..8 {
                    for x in 0..8 {
                        let p = origin + IVec3::new(x, y, z);
                        if self.occupied.get(&p) == Some(&id) {
                            Arc::make_mut(&mut self.occupied).remove(&p);
                            if voxel_hull(machine.placement.kind, machine.fixed) || world.get(p) == self.palette.hull {
                                world.set(p, AIR);
                            }
                        }
                    }
                }
            }
            Arc::make_mut(&mut self.occupied).compact(brick);
        }
        self.refresh_walls(world, machine.placement.origin);
        self.sync_belt_visuals(world);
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
    pub fn platform_aim(&self, world: &World, cell: IVec3, point: Vec3, normal: IVec3) -> Option<PlatformAim> {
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
    /// Tests six neighbouring boxes per building, independent of an elevator's height.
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

    /// Velocity (world voxels per second) at which a belt carries an object resting at `point`:
    /// inside a belt block's carried volume, the belt's surface speed along its direction.
    pub fn belt_drift(&self, point: Vec3) -> Option<Vec3> {
        let h = BLOCK_M * 0.5;
        self.machines.iter().filter(|m| m.placement.kind == MachineKind::Conveyor).find_map(|m| {
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            let l = x.to_local(point);
            let inside = l.x.abs() <= h && l.z.abs() <= h && l.y >= 0.0 && l.y <= BLOCK_M;
            inside.then(|| m.placement.rotation * Vec3::Z * (BELT_SPEED / self.rates.voxel_m))
        })
    }

    /// Every belt connection of every building: where a belt cell stands to take a building's
    /// output, or to deliver into its input.
    pub fn ports(&self) -> Vec<Port> {
        let block = BLOCK_M / self.rates.voxel_m;
        let mut ports = Vec::new();
        for m in &self.machines {
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            match m.placement.kind {
                MachineKind::Drill | MachineKind::Elevator => {
                    if let Some((origin, rotation)) = self.output_block(m.id) {
                        ports.push(Port { machine: m.id, kind: PortKind::Output, pose: route::Pose { origin, rotation } });
                    }
                    if m.placement.kind == MachineKind::Elevator {
                        // The foot takes grains from every side, so a belt may arrive on each.
                        for side in 0..4 {
                            let toward = m.placement.rotation * Quat::from_rotation_y(side as f32 * std::f32::consts::FRAC_PI_2);
                            ports.push(Port {
                                machine: m.id,
                                kind: PortKind::Input,
                                pose: route::Pose {
                                    origin: m.placement.origin + toward * Vec3::Z * block,
                                    rotation: toward * Quat::from_rotation_y(std::f32::consts::PI),
                                },
                            });
                        }
                    }
                }
                MachineKind::Rocket => {
                    for (origin, rotation) in rocket::belt_inputs(x) {
                        ports.push(Port { machine: m.id, kind: PortKind::Input, pose: route::Pose { origin, rotation } });
                    }
                }
                _ => {}
            }
        }
        ports
    }

    /// The free port of `kind` closest to `point` within `radius` voxels.
    pub fn nearest_port(&self, world: &World, point: Vec3, radius: f32, kind: PortKind) -> Option<Port> {
        self.ports().into_iter()
            .filter(|port| port.kind == kind && port.pose.origin.distance(point) <= radius)
            .filter(|port| self.belt_cell_free(world, port.pose))
            .min_by(|a, b| a.pose.origin.distance(point).total_cmp(&b.pose.origin.distance(point)))
    }

    /// Changes whenever any cell changes owner; equal values mean equal placement answers.
    pub fn occupancy_revision(&self) -> u64 {
        self.occupied.revision
    }

    /// Whether a belt cell may stand at `pose` without crossing another building's volume.
    pub fn belt_cell_free(&self, world: &World, pose: route::Pose) -> bool {
        let placement = Placement::new(MachineKind::Conveyor, pose.origin, pose.rotation);
        self.check_cells_with(world, &placement, &self.hull_cells(&placement), false).is_ok()
    }

    /// Belt cells from `start` to `end` (see [`route::plan`]), none standing in another building.
    pub fn plan_route(&self, world: &World, start: route::Pose, end: route::Pose, start_fixed: bool, end_fixed: bool) -> Result<Vec<Placement>, route::RouteError> {
        let cells = route::plan(start, end, start_fixed, end_fixed, BLOCK_M / self.rates.voxel_m, &mut |pose| !self.belt_cell_free(world, pose))?;
        Ok(cells.into_iter().map(|pose| Placement::new(MachineKind::Conveyor, pose.origin, pose.rotation)).collect())
    }

    /// Total configured cost of a proposed route.
    pub fn path_cost(&self, path: &[Placement]) -> f64 {
        path.iter().map(|placement| self.placement_price(placement)).sum()
    }

    /// Lift in metres along local up that puts every cell of `path` above the terrain.
    pub fn path_lift_m(&self, world: &World, path: &[Placement]) -> f32 {
        self.placements_lift_m(world, path)
    }

    /// [`Self::check_player_placement`] for each cell of a route.
    pub fn check_path_exact(&self, world: &World, path: &[Placement]) -> Result<(), PlaceError> {
        path.iter().try_for_each(|p| self.check_player_placement(world, p))
    }

    /// Whether any belt of the route crosses another building.
    pub fn path_soft_overlap(&self, world: &World, path: &[Placement]) -> bool {
        path.iter().any(|p| self.soft_overlap(world, p))
    }

    /// One box around a route, in the frame of its first cell.
    pub fn path_bounds(&self, path: &[Placement]) -> Obb {
        let first = path.first().copied().unwrap_or_else(|| Placement::new(MachineKind::Conveyor, Vec3::ZERO, Quat::IDENTITY));
        let frame = Xform { origin: first.origin, rotation: first.rotation, scale: 1.0 / self.rates.voxel_m };
        self.placements_bounds(&frame, path)
    }

    /// Builds each cell of a route that can be paid for, at its own height.
    pub fn place_path_exact(&mut self, world: &mut World, path: &[Placement]) -> (Vec<u32>, Option<PlaceError>) {
        let mut built = Vec::new();
        let mut refused = None;
        for placement in path {
            match self.place_paid(world, *placement) {
                Ok(id) => built.push(id),
                Err(error) => {
                    refused.get_or_insert(error);
                    if error == PlaceError::InsufficientCredits || error == PlaceError::Locked { break; }
                }
            }
        }
        (built, refused)
    }

    /// Origin and rotation of the building slot receiving the output, in front of a
    /// drill or elevator head. The thin belt rests at the bottom of this slot.
    pub fn output_block(&self, id: u32) -> Option<(Vec3, Quat)> {
        let m = self.machines.iter().find(|m| m.id == id)?;
        let level = match m.placement.kind {
            MachineKind::Drill => 0,
            MachineKind::Elevator => column_blocks(&m.placement) - 1,
            _ => return None,
        };
        let x = Xform::new(&m.placement, self.rates.voxel_m);
        let forward = if m.placement.kind == MachineKind::Drill && !m.legacy_drill { drill_size(m.drill_scale).z * 0.5 + BLOCK_M * 0.5 } else { BLOCK_M };
        Some((x.to_world(Vec3::new(0.0, level as f32 * BLOCK_M, forward)), m.placement.rotation))
    }

    /// Everything to draw: building blocks, belt treads and elevator buckets. `alpha` (0..1) is
    /// the fraction of the current tick elapsed, so moving parts glide between ticks.
    pub fn visuals(&self, alpha: f32) -> Vec<Visual> {
        self.visuals_impl(alpha, false)
    }

    /// Box visuals when ground-drill bodies are supplied by polygon models.
    pub fn visuals_with_drill_models(&self, alpha: f32) -> Vec<Visual> {
        self.visuals_impl(alpha, true)
    }

    fn visuals_impl(&self, alpha: f32, drill_models: bool) -> Vec<Visual> {
        let mut out: Vec<Visual> = Vec::new();
        let h = BLOCK_M * 0.5;
        let travel = ((self.tick as f32 + alpha) * BELT_SPEED / TICK_HZ).rem_euclid(BLOCK_M * 0.5);
        for m in &self.machines {
            // The launch pad's deck is a polygon model; its foundation only gives it a hull.
            let modelled_pad = m.fixed && m.placement.kind == MachineKind::Platform;
            if !modelled_pad && (!drill_models || !matches!(m.placement.kind, MachineKind::Drill | MachineKind::Conveyor | MachineKind::Elevator | MachineKind::Compressor)) {
                out.extend(m.visuals.iter().copied());
            }
            let x = Xform::new(&m.placement, self.rates.voxel_m);
            let plain = |min: Vec3, max: Vec3, material: MaterialId| Visual { obb: x.obb(min, max), material, block: 0.0 };
            match (&m.state, m.function.as_ref()) {
                (State::ConveyorGrid { walls, slots, .. }, Function::Conveyor { .. }) => {
                    for (&slot, grain) in slots {
                        let center = belt::local_center(grain.previous, self.rates.voxel_m).lerp(
                            belt::local_center(slot, self.rates.voxel_m),
                            (grain.travel + alpha * self.rates.belt_steps).min(1.0));
                        out.push(plain(center - Vec3::splat(self.rates.voxel_m * 0.5), center + Vec3::splat(self.rates.voxel_m * 0.5), grain.material));
                    }
                    // Opaque walls in the building colour; an open side shows only the cage.
                    let (t, top) = (BELT_WALL_VOXELS * self.rates.voxel_m, BELT_HEIGHT_M + BELT_WALL_HEIGHT_M);
                    let lane = h - t;
                    // One flush base, independent of the world's voxel rasterization. Its
                    // painted sides meet the walls, and its underside is exactly at block y=0.
                    if !drill_models {
                    out.push(plain(Vec3::new(-h, 0.0, -h), Vec3::new(h, BELT_HEIGHT_M, h), self.palette.frame));
                    out.push(plain(
                        Vec3::new(-lane, BELT_HEIGHT_M * 0.5, -h),
                        Vec3::new(lane, BELT_HEIGHT_M + 0.0005, h),
                        self.palette.belt,
                    ));
                    if walls[0].closed {
                        out.push(plain(Vec3::new(-h, BELT_HEIGHT_M, -h), Vec3::new(-h + t, top, h), self.palette.frame));
                    }
                    if walls[1].closed {
                        out.push(plain(Vec3::new(h - t, BELT_HEIGHT_M, -h), Vec3::new(h, top, h), self.palette.frame));
                    }
                    }
                    // Clip moving treads to the lane and both ends in building coordinates.
                    // A submillimetre offset avoids z-fighting without protruding at the sides.
                    for k in -1..=2 {
                        let z = -h + travel + k as f32 * BLOCK_M * 0.5;
                        let (back, front) = (z.max(-h), (z + 0.04).min(h));
                        if front > back {
                            out.push(plain(
                                Vec3::new(-lane, BELT_HEIGHT_M * 0.8, back),
                                Vec3::new(lane, BELT_HEIGHT_M + 0.001, front),
                                self.palette.light,
                            ));
                        }
                    }
                }
                (State::Drill { front, lift, clock, turning, .. }, Function::Drill { .. }) if *front > 0 && !(drill_models && m.placement.kind == MachineKind::Drill && !m.legacy_drill) => {
                    let v = self.rates.voxel_m;
                    let bottom = -(*front as f32) * v;
                    // Casing drawn as an open truss so the auger shows; the wall itself is the
                    // invisible structure band of the shaft.
                    let t = CASING_WALL_VOXELS * v;
                    for (sx, sz) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                        let (cx, cz) = (sx * (h - t * 0.5), sz * (h - t * 0.5));
                        out.push(plain(Vec3::new(cx - t * 0.5, bottom, cz - t * 0.5), Vec3::new(cx + t * 0.5, 0.0, cz + t * 0.5), self.palette.frame));
                    }
                    let rings = (-bottom / CASING_RING_PITCH_M) as usize;
                    for k in 1..=rings {
                        let y = -(k as f32) * CASING_RING_PITCH_M;
                        let (lo, hi) = (y - t * 0.5, y + t * 0.5);
                        out.push(plain(Vec3::new(-h, lo, -h), Vec3::new(h, hi, -h + t), self.palette.frame));
                        out.push(plain(Vec3::new(-h, lo, h - t), Vec3::new(h, hi, h), self.palette.frame));
                        out.push(plain(Vec3::new(-h, lo, -h + t), Vec3::new(-h + t, hi, h - t), self.palette.frame));
                        out.push(plain(Vec3::new(h - t, lo, -h + t), Vec3::new(h, hi, h - t), self.palette.frame));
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
                        let y = BLOCK_M - left_s.max(0.0) * AUGER_LIFT_SPEED;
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
                (State::Elevator { phase, buckets, stalled, .. }, Function::Elevator { path, .. }) => {
                    let spacing = path.length() / buckets.len() as f32;
                    let phase = if *stalled { *phase } else { phase + alpha * self.rates.chain_step_m };
                    let head = path.y1 - BLOCK_M * 0.5;
                    for (i, bucket) in buckets.iter().enumerate() {
                        let s = phase + i as f32 * spacing;
                        let c = path.point(s);
                        // Inside the closed head casing.
                        if c.y > head {
                            continue;
                        }
                        let fill = bucket.load.first().map(|&(material, _)| (material, bucket.total as f32 / self.rates.bucket_capacity as f32));
                        out.extend(bucket_visuals(x, c, path.tangent(s), fill, self.palette.dark, self.palette.frame));
                    }
                }
                (State::Rocket(rocket), _) => rocket::rocket_visuals(x, rocket, self.tick, alpha, &self.palette, &mut out),
                _ => {}
            }
        }
        out
    }

    /// One-line status of the machine owning `cell`.
    pub fn describe(&self, world: &World, cell: IVec3) -> Option<String> {
        let id = *self.occupied.get(&cell)?;
        let m = self.machines.iter().find(|m| m.id == id)?;
        let name = if m.fixed { "Launch pad" } else { m.placement.kind.display_name() };
        let v = self.rates.voxel_m;
        Some(match (&m.state, m.function.as_ref()) {
            (State::Drill { buffer, depth, status, lift_held, .. }, _) => format!(
                "{name}: depth {:.1} m, lifting {:.2} m3, buffer {}/{}, {status:?}, power {:.0}%",
                *depth as f32 * v,
                *lift_held as f32 * v.powi(3),
                buffer.len(),
                self.rates.drill_buffer,
                drill_efficiency(world, m.placement.origin) * 100.0
            ),
            (State::ConveyorGrid { walls, .. }, Function::Conveyor { zone, .. }) => {
                let mut loaded = Vec::new();
                zone.matching(world, |mat| world.materials().is_granular(mat), &mut loaded);
                let wall = |w: &BeltWall| format!("{}{}", if w.closed { "wall" } else { "open" }, if w.manual.is_some() { " (set)" } else { "" });
                format!(
                    "{name}: {BELT_SPEED:.2} m/s, {:.0}% loaded, left {}, right {}",
                    loaded.len() as f32 * 100.0 / zone.len().max(1) as f32,
                    wall(&walls[0]),
                    wall(&walls[1])
                )
            }
            (State::Elevator { buckets, stalled, .. }, _) => {
                let carried: u32 = buckets.iter().map(|b| b.total).sum();
                let full = buckets.iter().filter(|b| b.total > 0).count();
                format!(
                    "{name}: {:.1} m, {} buckets ({full} loaded), carrying {:.2} m³{}",
                    column_blocks(&m.placement) as f32 * BLOCK_M,
                    buckets.len(),
                    carried as f32 * v.powi(3),
                    if *stalled { ", output full: stopped" } else { "" }
                )
            }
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
    pub fn describe_all(&self, world: &World) -> Vec<String> {
        self.machines
            .iter()
            .filter_map(|m| {
                let cell = Xform::new(&m.placement, self.rates.voxel_m).to_world(Vec3::new(0.0, if m.placement.kind == MachineKind::Conveyor { BELT_HEIGHT_M * 0.5 } else { BLOCK_M * 0.5 }, 0.0)).floor().as_ivec3();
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
        let machine = self.machines.iter().find(|m| m.id == id)?;
        let (input, output, capacity, read_only) = match &machine.state {
            State::Drill { buffer, .. } => {
                let mut output = BTreeMap::new();
                for &material in buffer { *output.entry(material).or_default() += 1; }
                (BTreeMap::new(), output, self.rates.drill_buffer as u32, false)
            }
            State::Compressor { input, output, .. } => (input.clone(), output.clone(), 500, false),
            State::Storage(items) => (items.clone(), BTreeMap::new(), 20_000, false),
            State::Elevator { buckets, feed, .. } => {
                let mut cargo = BTreeMap::new();
                for bucket in buckets { for &(material, n) in &bucket.load { *cargo.entry(material).or_default() += n; } }
                for &material in feed { *cargo.entry(material).or_default() += 1; }
                (cargo, BTreeMap::new(), (buckets.len() as u32 + 2) * self.rates.bucket_capacity, true)
            }
            State::ConveyorGrid { slots, .. } => {
                let mut cargo = BTreeMap::new();
                for grain in slots.values() { *cargo.entry(grain.material).or_default() += 1; }
                let capacity = match machine.function.as_ref() { Function::Conveyor { zone, .. } => zone.len() as u32, _ => 1 };
                (cargo, BTreeMap::new(), capacity.max(1), true)
            }
            State::Conveyor { .. } => (BTreeMap::new(), BTreeMap::new(), 1, true),
            _ => return None,
        };
        Some(MachineInventory { id, kind: machine.placement.kind, input, output, capacity, read_only })
    }

    pub fn inventory_add(&mut self, id: u32, material: MaterialId, count: u32, materials: &MaterialRegistry) -> u32 {
        let Some(machine) = self.machines.iter_mut().find(|m| m.id == id) else { return 0 };
        match &mut machine.state {
            State::Drill { buffer, .. } if materials.is_granular(material) => {
                let accepted = count.min((self.rates.drill_buffer as u32).saturating_sub(buffer.len() as u32));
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
        let Some(machine) = self.machines.iter_mut().find(|m| m.id == id) else { return 0 };
        match &mut machine.state {
            State::Drill { buffer, .. } => {
                let mut taken = 0; buffer.retain(|&m| { if m == material && taken < count { taken += 1; false } else { true } }); taken
            }
            State::Storage(items) => {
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
        self.machines.iter().any(|machine| machine.id == id && matches!(&machine.state, State::Rocket(_)))
    }

    /// Pours `count` voxels of `material` from a hand tool into the rocket owning `cell`;
    /// returns how many it took (0 unless its bays are open for loading).
    pub fn load_rocket_at(&mut self, materials: &MaterialRegistry, cell: IVec3, material: MaterialId, count: u32) -> u32 {
        let Some(&id) = self.occupied.get(&cell) else { return 0 };
        let requirements = self.current_quota_requirements();
        let voxel_m3 = (self.rates.voxel_m as f64).powi(3);
        self.machines.iter_mut()
            .find(|machine| machine.id == id)
            .map_or(0, |machine| match &mut machine.state {
                State::Rocket(rocket) => rocket.load_from_hand(materials, voxel_m3, material, count.min(rocket.remaining(material, &requirements, &self.compressed_for))),
                _ => 0,
            })
    }

    pub fn rocket_receiver_at(&self, cell: IVec3, from: Vec3) -> Option<Vec3> {
        let id = self.occupied.get(&cell)?;
        let machine = self.machines.iter().find(|m| m.id == *id)?;
        let Function::Rocket(layout) = machine.function.as_ref() else { return None };
        Some(layout.receiver_near(from))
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

    /// Lays the indestructible launch pad with its top plane through `origin` (world voxels)
    /// and stands a rocket in its middle; `rotation` turns a bay towards the local +z.
    pub fn place_launch_site(&mut self, world: &mut World, origin: Vec3, rotation: Quat) -> Result<u32, PlaceError> {
        let placement = Placement::new(MachineKind::Rocket, origin, rotation);
        self.check(world, &placement)?;
        let x = Xform::new(&placement, self.rates.voxel_m);
        let crater = rocket::Crater::new(x, world);
        rocket::carve_crater(&crater, world);
        // The deck is a grid of ordinary foundations, so player buildings join that grid; only
        // the player cannot take them down.
        for at in rocket::pad_foundations(x) {
            // NOTE: a foundation that overlaps an earlier building is simply left out.
            let mut pad = Placement::new(MachineKind::Platform, at, rotation);
            pad.length_m = PAD_PLATFORM_M;
            let _ = self.place_as(world, pad, true);
        }
        self.place(world, placement)
    }

    /// Mass held inside machines (drill buffers, elevator buckets, rockets on the pad), one
    /// entry per machine. It still belongs to the moon until the rocket lifts off; matter on
    /// belts is in the voxel grid.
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
                State::Elevator { buckets, feed, .. } => {
                    buckets.iter().flat_map(|b| b.load.iter()).map(|&(mat, n)| kg(mat, n as f64)).sum::<f64>()
                        + feed.iter().map(|&mat| kg(mat, 1.0)).sum::<f64>()
                }
                State::Storage(items) => items.iter().map(|(&m, &n)| kg(m,n as f64)).sum(),
                State::Compressor { input, output, .. } => input.iter().chain(output.iter()).map(|(&m, &n)| kg(m,n as f64)).sum(),
                State::Rocket(rocket) => rocket.mass_kg,
                State::Conveyor { .. } | State::ConveyorGrid { .. } | State::Passive | State::Platform { .. } => 0.0,
            };
            if mass > 0.0 {
                out.push(Cargo { position: m.placement.origin + Vec3::splat(0.5), mass_kg: mass });
            }
        }
        out
    }

    fn sync_belt_visuals(&mut self, world: &mut World) {
        for machine in &mut self.machines {
            if let State::ConveyorGrid { slots, .. } = &mut machine.state {
                belt::release_unsupported(world, slots);
            }
        }
        world.set_transport_proxies(self.machines.iter().filter_map(|m| match &m.state {
            State::ConveyorGrid { slots, .. } => Some(slots),
            _ => None,
        }).flat_map(|slots| slots.values().map(|g| (g.cell, g.material))));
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
    pub fn drill_efficiency(&self, world: &World, _kind: MachineKind, origin: Vec3) -> f32 {
        drill_efficiency(world, origin)
    }

    /// Advances all machines by one simulation tick.
    pub fn tick(&mut self, world: &mut World) {
        self.advance(world, None);
    }

    /// Like [`Self::tick`], but drills and rockets beyond the budget wait, nearest to `focus`
    /// and longest waiting first. Conveyors and elevators always run.
    pub fn tick_budgeted(&mut self, world: &mut World, focus: Vec3, budget: MachineBudget) {
        self.advance(world, Some((focus, budget)));
    }

    fn advance(&mut self, world: &mut World, budget: Option<(Vec3, MachineBudget)>) {
        let started = Instant::now();
        self.tick += 1;
        let tick = self.tick;
        self.refresh_platform_supports(world, tick);
        let mut upgraded_rates = self.rates.clone();
        let factor = |kind| (1u32 << self.campaign.building_level(kind).max(1).saturating_sub(1)) as f32;
        upgraded_rates.belt_steps *= factor(MachineKind::Conveyor);
        upgraded_rates.chain_step_m *= factor(MachineKind::Elevator);
        let rates = &upgraded_rates;
        let mut order: Vec<usize> = (0..self.machines.len()).filter(|&i| !self.machines[i].placement.kind.is_passive()).collect();
        let active = order.len();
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
        let mut budgeted = 0;
        let mut scratch = Vec::new();
        let materials = world.materials().clone();
        let granular = |m: MaterialId| materials.is_granular(m);
        // Elevators facing a rig or another elevator's head take its output straight into
        // their feed. Room is booked during the pass; the matter lands after it.
        let index_of: HashMap<u32, usize> = self.machines.iter().enumerate().map(|(i, m)| (m.id, i)).collect();
        let kinds: Vec<MachineKind> = self.machines.iter().map(|m| m.placement.kind).collect();
        let feed_cap = 2 * rates.bucket_capacity as usize;
        let mut feed_room: Vec<usize> = self
            .machines
            .iter()
            .map(|m| match &m.state {
                State::Elevator { feed, .. } => feed_cap.saturating_sub(feed.len()),
                _ => 0,
            })
            .collect();
        let mut deliveries: Vec<(usize, MaterialId)> = Vec::new();
        let mut earned = 0.0;
        let quota_requirements = self.current_quota_requirements();
        let mut quota_returned = false;
        // Casing walls of finished bore layers, stamped after the pass (ownership is read
        // during it).
        let mut casings: Vec<(usize, Vec<IVec3>)> = Vec::new();
        let occupied = &self.occupied;
        let elevator_at = |cell: IVec3, from: usize| {
            let j = *index_of.get(occupied.get(&cell)?)?;
            (j != from && kinds[j] == MachineKind::Elevator).then_some(j)
        };
        for index in order {
            let machine = &mut self.machines[index];
            let output_tick = tick % OUTPUT_SPAWN_INTERVAL_TICKS == machine.id as u64 % OUTPUT_SPAWN_INTERVAL_TICKS;
            if !machine.placement.kind.is_transport() {
                if let Some((_, budget)) = budget {
                    if budgeted >= budget.max_machines
                        || budget.max_ms <= 0.0
                        || (budgeted > 0 && started.elapsed().as_secs_f32() * 1000.0 >= budget.max_ms)
                    {
                        continue;
                    }
                }
                budgeted += 1;
            }
            machine.last_served = tick;
            processed += 1;
            match (&mut machine.state, machine.function.as_ref()) {
                (
                    State::Drill { work, buffer, depth, front, layer, status, lift, lift_held, clock, turning },
                    Function::Drill { bore, port, front: slot },
                ) => {
                    // The top of the auger empties into the buffer; with the buffer full the
                    // auger stops, and with it the digging.
                    *turning = true;
                    while let Some(batch) = lift.front_mut() {
                        if batch.arrival > *clock {
                            break;
                        }
                        let room = rates.drill_buffer.saturating_sub(buffer.len()).min(batch.count as usize);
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
                    // Room for output this tick: an elevator facing the rig takes it straight
                    // into its buckets, otherwise the free cells of the outlet layer.
                    let target = elevator_at(*slot, index);
                    let out_room = match target {
                        Some(j) => feed_room[j],
                        None => {
                            port.matching(world, |m| m == AIR, &mut scratch);
                            if output_tick {
                                scratch.len().min(rates.suction_per_tick).min(OUTPUT_SPAWN_VOXELS_PER_TICK)
                            } else {
                                0
                            }
                        }
                    };
                    // The auger holds what a full-rate dig puts on it on the way up.
                    let capacity = rates.drill_buffer + rates.suction_per_tick * lift_ticks(rates, *front) as usize;
                    let room = if *turning { capacity.saturating_sub(buffer.len() + *lift_held) } else { 0 };
                    // Nowhere to put matter: the whole rig waits, it does not even grind.
                    if room == 0 {
                        *status = DrillStatus::Backed;
                    } else {
                        let gain = rates.drill_work_per_tick * factor(machine.placement.kind) * drill_efficiency(world, machine.placement.origin);
                        let (mut dug, mut casing) = (Vec::new(), Vec::new());
                        // Catch last tick's chips inside this shaft only. New chips get a
                        // physical flight step before they can enter the auger on a later tick.
                        let x = bore.transform;
                        let bottom = -(*front as f32 + 1.0) * rates.voxel_m;
                        let caught = world.catch_grains_where(room.min(rates.suction_per_tick), |pos| {
                            let p = x.to_local(pos);
                            p.x.abs() <= BLOCK_M * 0.5 && p.z.abs() <= BLOCK_M * 0.5
                                && p.y >= bottom - rates.voxel_m && p.y <= 0.0
                        });
                        for (pos, material) in caught {
                            let from = (-x.to_local(pos).y / rates.voxel_m).max(0.0) as usize;
                            dug.push((material, from));
                        }
                        drill_dig(
                            world, &self.occupied, machine.id, rates, gain, bore, room, work, &mut dug, &mut casing, depth, front, layer, status,
                        );
                        for (material, from) in dug {
                            let arrival = *clock + lift_ticks(rates, from);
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
                    let out = out_room.min(buffer.len());
                    match target {
                        Some(j) => {
                            deliveries.extend(buffer.drain(..out).map(|m| (j, m)));
                            feed_room[j] -= out;
                        }
                        None => {
                            for &i in &scratch[..out] {
                                let m = buffer.pop_front().expect("counted above");
                                world.set(port.cells[i as usize], m);
                            }
                        }
                    }
                }
                (State::ConveyorGrid { progress, slots, .. }, Function::Conveyor { zone, .. }) => {
                    belt::advance(world, &machine.placement, rates, progress, slots, zone, &mut scratch, occupied, machine.id);
                }
                (State::Elevator { phase, buckets, stalled, feed }, Function::Elevator { transform, path, intake, port, front: slot, .. }) => {
                    // Where the head delivers: into an elevator facing it, or the free cells of
                    // the outlet layer. With no room at all the whole elevator stands still.
                    let target = elevator_at(*slot, index);
                    let mut free = Vec::new();
                    let mut room = match target {
                        Some(j) => feed_room[j],
                        None => {
                            port.matching(world, |m| m == AIR, &mut free);
                            free.len()
                        }
                    };
                    *stalled = room == 0;
                    if *stalled {
                        continue;
                    }
                    *phase = (*phase + rates.chain_step_m).rem_euclid(path.length());
                    let spacing = path.length() / buckets.len() as f32;
                    let cap = rates.bucket_capacity;
                    let per_tick = |len: f32| ((cap as f32 * rates.chain_step_m / len * 1.25).ceil() as u32).max(1);
                    let dump_limit = if target.is_some() { u32::MAX } else { OUTPUT_SPAWN_VOXELS_PER_TICK as u32 };
                    let (scoop_rate, dump_rate) = (per_tick(path.scoop_length()), per_tick(2.0 * path.z).min(dump_limit));
                    // Free intake cells, read once per tick and only when a bucket needs them.
                    let mut loose: Option<(Vec<u32>, usize)> = None;
                    let mut next_free = 0;
                    let mut flights = 0;
                    for (k, bucket) in buckets.iter_mut().enumerate() {
                        let s = *phase + k as f32 * spacing;
                        let at = transform.to_world(path.point(s));
                        if path.scooping(s) && bucket.total < cap {
                            let mut quota = scoop_rate.min(cap - bucket.total);
                            // Matter handed in by a machine facing this elevator goes first.
                            while quota > 0 {
                                let Some(m) = feed.pop_front() else { break };
                                bucket.push(m);
                                quota -= 1;
                            }
                            let (cells, next) = loose.get_or_insert_with(|| {
                                let mut found = Vec::new();
                                intake.matching(world, granular, &mut found);
                                (found, 0)
                            });
                            while quota > 0 && *next < cells.len() {
                                let c = intake.cells[cells[*next] as usize];
                                *next += 1;
                                let m = world.get(c);
                                if !granular(m) {
                                    continue;
                                }
                                world.set(c, AIR);
                                bucket.push(m);
                                quota -= 1;
                                if flights < MAX_FLIGHTS_PER_MACHINE {
                                    world.fly_to(c, at - Vec3::splat(0.5), m, 3);
                                    flights += 1;
                                }
                            }
                        }
                        if path.discharging(s) && bucket.total > 0 && (target.is_some() || output_tick) {
                            let mut quota = (dump_rate.min(bucket.total) as usize).min(room);
                            while quota > 0 {
                                let Some(m) = bucket.pop() else { break };
                                quota -= 1;
                                room -= 1;
                                match target {
                                    Some(j) => {
                                        deliveries.push((j, m));
                                        feed_room[j] -= 1;
                                    }
                                    None => {
                                        let c = port.cells[free[next_free] as usize];
                                        next_free += 1;
                                        world.set(c, m);
                                        if flights < MAX_FLIGHTS_PER_MACHINE {
                                            world.fly_into(at - Vec3::splat(0.5), c, m, 4);
                                            flights += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (State::Compressor { input, output, progress }, _) => {
                    *progress = progress.saturating_add(factor(MachineKind::Compressor) as u32);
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
                        } else {
                            // An idle or blocked compressor cannot bank extra future work.
                            *progress %= 3;
                            break;
                        }
                    }
                }
                (State::Rocket(rocket), Function::Rocket(layout)) => {
                    let id = machine.id;
                    let flights_before = rocket.flights;
                    earned += rocket.step(
                        layout,
                        world,
                        tick,
                        rates.voxel_m,
                        machine.placement.origin,
                        &quota_requirements,
                        &self.compressed_for,
                        &self.campaign.offers,
                        &self.campaign.selected_offers,
                        |c| occupied.get(&c) == Some(&id),
                        &mut scratch,
                    );
                    quota_returned |= rocket.flights > flights_before;
                }
                _ => {}
            }
        }
        self.credits += earned;
        if quota_returned {
            let next_quota = self.campaign.quota.saturating_add(1);
            self.campaign.deliver_selected(self.tick);
            self.campaign.refresh_offers(next_quota);
        }
        for (j, m) in deliveries {
            if let State::Elevator { feed, .. } = &mut self.machines[j].state {
                feed.push_back(m);
            }
        }
        for (index, cells) in casings {
            let machine = &mut self.machines[index];
            let occupied = Arc::make_mut(&mut self.occupied);
            let mut bricks: HashSet<IVec3> = machine.bricks.iter().copied().collect();
            let before = bricks.len();
            for c in cells {
                if !occupied.contains_key(&c) && world.get(c) == AIR {
                    world.set(c, self.palette.hull);
                    occupied.insert(c, machine.id);
                    bricks.insert(Occupancy::address(c).0);
                }
            }
            if bricks.len() != before {
                machine.bricks = Arc::from(bricks.into_iter().collect::<Vec<_>>());
            }
        }
        self.sync_belt_visuals(world);
        self.stats = MachineStats { processed, deferred: active - processed, tick_ms: started.elapsed().as_secs_f32() * 1000.0 };
    }
}

/// Auger ticks from bore layer `layer` up through the rig to its spout.
fn lift_ticks(rates: &Rates, layer: usize) -> u64 {
    (((layer as f32 + 0.5) * rates.voxel_m + BLOCK_M) / AUGER_LIFT_SPEED * TICK_HZ).ceil() as u64
}

/// How much of its nominal grinding power a drill rig delivers at `origin` (world voxels).
fn drill_efficiency(world: &World, origin: Vec3) -> f32 {
    let g = world.gravity_at(origin + Vec3::splat(0.5)).length();
    world.body().traction(g)
}

/// Drill rig dig step: suck loose matter and grind rock at the digging front, layer after
/// layer while grinding power lasts. At most `room` grains are taken; each goes to `dug` with
/// its layer. A finished layer's wall band goes to `casing`: the caller turns it into structure,
/// so the shaft walls hold and the ground around does not pour in.
#[allow(clippy::too_many_arguments)]
fn drill_dig(
    world: &mut World,
    occupied: &Occupancy,
    owner: u32,
    rates: &Rates,
    work_gain: f32,
    bore: &DrillBore,
    room: usize,
    work: &mut f32,
    dug: &mut Vec<(MaterialId, usize)>,
    casing: &mut Vec<IVec3>,
    depth: &mut usize,
    front: &mut usize,
    layer: &mut Vec<(IVec3, bool)>,
    status: &mut DrillStatus,
) {
    *status = DrillStatus::Bottom;
    *work += work_gain;
    let limit = room.min(rates.suction_per_tick);
    let mut thrown = 0;
    let mut layers = 0;
    let mut blocked = None;
    'layers: while *front < bore.layers && layers < DRILL_LAYERS_PER_TICK {
        let origin = bore.transform.to_world(Vec3::new(0.0, -(*front as f32) * rates.voxel_m, 0.0));
        let direction = -(bore.transform.rotation * Vec3::Y);
        let remaining = (bore.layers - *front) as f32;
        let margin = BLOCK_M * std::f32::consts::FRAC_1_SQRT_2 / rates.voxel_m + 2.0;
        if world.path_world_interval(origin, direction, remaining, margin).is_none() {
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
                    world.set(c, AIR);
                    dug.push((m, *front));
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
                    let velocity = bore.transform.rotation * Vec3::Y * DRILL_CHIP_SPEED_M_S;
                    fracture_with_impulse(world, c, velocity);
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
}

#[cfg(test)]
mod drill_save_size_tests {
    use super::*;
    use vi_world::test_util::small_world;

    #[test]
    fn restored_launch_models_rebuild_ownership_at_source_size() {
        let mut world = small_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().radius() + 10.0);
        let rocket = Placement::new(MachineKind::Rocket, origin, Quat::IDENTITY);
        machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
        let mut saved = machines.save_state();
        let pad = saved.machines.iter_mut().find(|m| m.fixed).unwrap();
        pad.placement.length_m = 10.0;
        // Old saves only reserved cells belonging to the reduced models.
        saved.occupancy.clear();
        let credits = saved.credits;
        machines.restore_state(&mut world, saved);
        assert_eq!(machines.credits, credits);
        assert_eq!(machines.machines.iter().find(|m| m.fixed).unwrap().placement.length_m, PAD_PLATFORM_M);
        let x = Xform::new(&rocket, machines.rates.voxel_m);
        for point in [Vec3::new(0.0, 15.5, 0.0), Vec3::new(7.0, -0.5, 0.0)] {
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
            for old_scale in [PREVIOUS_DRILL_MODEL_SCALE, 1.0] {
                let mut saved_old = saved_new.clone();
                let size = drill_size(old_scale);
                let full = x.obb(Vec3::new(-size.x * 0.5, 0.0, -size.z * 0.5), Vec3::new(size.x * 0.5, size.y, size.z * 0.5));
                let bricks: HashSet<_> = obb_cells(&full).into_iter().map(|cell| Occupancy::address(cell).0).collect();
                saved_old.machines[0].bricks = bricks.into_iter().collect();
                machines.restore_state(&mut world, saved_old);
                assert_eq!(machines.drill_placements().next().unwrap().3, old_scale);
                let old_front = placement.origin + placement.rotation * Vec3::Z * ((size.z * 0.5 + BLOCK_M * 0.5) / machines.rates.voxel_m);
                assert!(machines.output_block(id).unwrap().0.distance(old_front) < 1e-3);
            }
            machines.restore_state(&mut world, saved_new);
            assert_eq!(machines.drill_placements().next().unwrap().3, DRILL_MODEL_SCALE);
        }
    }
}
