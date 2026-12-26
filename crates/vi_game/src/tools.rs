use std::collections::BTreeMap;

use glam::{IVec3, Quat, Vec3};
use vi_core::{MaterialId, MaterialRegistry, OrientedCapsule, AIR};
use vi_machines::{
    blast_energy_j, explode_energy, rotate_local, BoreSpec, BuildSurface, ImpactEvent, CampaignProgress, LineSpec, MachineKind, MachineSystem, Miner, PlaceError, ProgressionConfig, RotateAxis,
};
use vi_world::{RayHit, VoxelWorld};

use crate::tool_model::{self, Basis};
use crate::build::{aim_building, line_aligned_to, line_to, supports_row, yaw_only, BuildMode, BuildPlan, LineStart};
use crate::build_pose::BUILD_REACH_M;
use crate::build_pose::{grid_steps_m, lift_on_grid, snap_to_grid, HeldPose, ManualPose, FOUNDATION_ROTATE_STEP_DEG};

/// Hand drill power: cubic metres of hardness-1 rock per second.
const HAND_DRILL_POWER_M3: f32 = 1.25;
/// Hardest rock the hand drill can break; iron-nickel and cheese need a drill rig.
pub const HAND_DRILL_MAX_HARDNESS: f32 = 7.0;
/// Maximum material hardness by tool level, including the hardest natural ores.
fn mining_hardness(level: u8) -> f32 {
    vi_machines::progression::MINING_HARDNESS[(level.clamp(1, 4) - 1) as usize]
}
/// Radius of the drill's working spot per level I..IV, metres; like the vacuum's zone, it
/// widens with upgrades independently of the removal rate.
const DRILL_RADIUS_M: [f32; 4] = [0.3, 0.4, 0.5, 0.6];
/// How deep past the contact point the bit reaches in one tick, metres.
const DRILL_DEPTH_M: f32 = 0.25;
/// Bounds the per-tick drilling cost at any level: voxels removed and individual grains thrown.
const DRILL_MAX_VOXELS_PER_TICK: usize = 96;
const DRILL_MAX_GRAINS_PER_TICK: usize = 48;
/// Pickaxe: the same rock limit as the hand drill.
const PICKAXE_RADIUS_M: f32 = 0.3;
/// Chip launch speeds, m/s. A pickaxe blow throws sand like a footstep in sand, only about twice
/// as hard (a step averages 0.33 m/s); upgrades never change it, only the weight of the blow.
const PICKAXE_CHIP_SPEED_M_S: f32 = 0.7;
/// Pickaxe head radius per level, relative to [`PICKAXE_RADIUS_M`].
const PICKAXE_RADIUS_SCALE: [f32; 4] = [0.55, 0.7, 0.85, 1.0];
const HAND_DRILL_CHIP_SPEED_M_S: f32 = 2.0;
/// One pickaxe blow: strike immediately and recover at the shovel's digging cadence.
/// Upgrades change the blow, not the fixed tick rate.
const PICKAXE_CYCLE_TICKS: u32 = SHOVEL_CYCLE_TICKS;
/// Tool id of the pickaxe in impact events.
const PICKAXE_TOOL_ID: u8 = 1;
/// One shovelful: thrust into the pile, scoop, lift. Matter is taken only during the scoop
/// ticks (a fraction of the cycle) at a boosted rate, so the average stays the shovel's intake.
/// Equals the "Kopka" clip (0.467 s at 30 Hz), so the dig plays at the authored speed.
const SHOVEL_CYCLE_TICKS: u32 = 14;
/// Pouring keeps its own cadence, ticks per portion.
const SHOVEL_POUR_TICKS: u32 = 10;
const SHOVEL_RELEASE_TICK: u32 = 4;
/// One coherent vacuum portion every half-second at the fixed 30 Hz simulation rate.
const VACUUM_EJECT_TICKS: u32 = 15;
const SHOVEL_SCOOP_TICKS: std::ops::Range<u32> = 4..8;
/// Suction beams: radius at the nozzle (m), growth per metre of range, reach (m), intake and
/// outflow (mВі/s), speed of blown grains (m/s) and edge of the blown ball (voxels).
const VACUUM_BEAM: BeamSpec = BeamSpec { nozzle_m: 0.25, spread: 0.1, reach_m: 3.0, m3_s: 0.3, eject_m_s: 4.0 };
/// The shovel scoops and pours loose matter in discrete swings.
const SHOVEL_BEAM: BeamSpec = BeamSpec { nozzle_m: 0.2, spread: 0.0, reach_m: 2.2, m3_s: 0.06, eject_m_s: 1.5 };
/// Vacuum reach per level I..IV, metres; only the vacuum grows its reach with upgrades.
const VACUUM_REACH_M: [f32; 4] = [3.0, 4.0, 5.0, 6.0];
const VACUUM_RADIUS_M: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
const SHOVEL_RADIUS_M: [f32; 4] = [0.2, 0.3, 0.4, 0.75];
/// Fixed reach of the pickaxe and the hand drill, metres, close to the vacuum's base reach.
const PICKAXE_REACH_M: f32 = 3.0;
/// Depth below the surface the suction zone reaches, metres.
const VACUUM_PILE_DEPTH_M: f32 = 1.0;
/// Speed of grains streaming into the nozzle, m/s.
const VACUUM_GRAIN_SPEED_M_S: f32 = 5.0;
/// Cosmetic intake flights per tick, independent of the amount of material collected.
const VACUUM_PARTICLES_PER_TICK: usize = 4;
/// Maximum number of carried voxels deposited by a tool in one simulation tick.
const TOOL_UNLOAD_VOXELS_PER_TICK: usize = 16;
/// Blown grains leave this far in front of the eye, past the held tool, metres.
const VACUUM_EJECT_OFFSET_M: f32 = 0.7;
/// Backpack volume, mВі.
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
/// A throw plays for this many ticks (about 0.45 s); the stick leaves the hand at the release tick,
/// which is half way: the body's throw animation reaches full reach there (`THROW_RELEASE`).
pub const THROW_TICKS: u32 = 14;
pub const THROW_RELEASE_TICK: u32 = THROW_TICKS / 2;
/// How far ahead of the eye the aim point lies when nothing is in sight, metres.
const AIM_FAR_M: f32 = 6.0;
/// Shown when a click aims at nothing: buildings stand on the ground or on a foundation.
const IN_AIR_MESSAGE: &str = "Cannot build in the air: aim at the ground or a foundation";
/// How far past the build reach the sampled ground extends, metres.
const BUILD_SURFACE_MARGIN_M: f32 = 5.0;
/// Rotation steps for building, degrees.
pub const ROTATE_STEP_DEG: f32 = 15.0;
pub const ROTATE_FINE_STEP_DEG: f32 = 5.0;
const SIM_HZ: f32 = 30.0;

/// The sphere and player use the same single capsule as the movement physics.
fn vacuum_ball_clears_player(center: Vec3, ball_radius: f32, capsule: OrientedCapsule) -> bool {
    let axis = capsule.axis.normalize_or_zero();
    let along = (center - capsule.center).dot(axis).clamp(-capsule.half_segment, capsule.half_segment);
    let closest = capsule.center + axis * along;
    center.distance_squared(closest) > (ball_radius + capsule.radius + 0.25).powi(2)
}

/// Chips leave the contacted face, with a slight lift even when mining a vertical wall.
fn chip_velocity(world: &VoxelWorld, hit: &RayHit, look: Vec3, speed_m_s: f32) -> Vec3 {
    let outward = hit.normal.as_vec3().normalize_or(-look.normalize_or(Vec3::Y));
    (outward + world.up_at(hit.point) * 0.35).normalize_or(outward) * speed_m_s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RailTool { Track, Support, Corner, Turnaround, Cart }

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Tool {
    /// Nothing in the hands; selected by X or by pressing the active slot key again.
    Empty,
    /// Hold LMB: bores a wide spot of rock into loose sand; never makes chunks.
    HandDrill,
    /// Hold LMB: pulls loose matter along the view direction into the backpack.
    /// Hold RMB: ejects one coherent portion every half second.
    Vacuum,
    /// Hold LMB: swings that crack rock; chunks break off and sand spills from the cracks.
    Pickaxe,
    /// Click LMB: completes one scoop onto the blade; hold RMB: pours the portion out.
    Shovel,
    /// LMB throws a stick of dynamite that blows up when its fuse burns out.
    Dynamite,
    Build(MachineKind),
    Rail(RailTool),
    LightCube,
    /// Final combined hand drill and vacuum: left click bores and collects, right ejects.
    DrillVacuum,
}

impl Tool {
    /// Every selectable tool: [`Self::TOOLS`] then [`Self::BUILDINGS`]; tests sweep it.
    #[cfg(test)]
    pub const HOTBAR: [Tool; 8] = [
        Tool::Pickaxe,
        Tool::HandDrill,
        Tool::DrillVacuum,
        Tool::Shovel,
        Tool::Vacuum,
        Tool::Dynamite,
        Tool::Build(MachineKind::Platform),
        Tool::Build(MachineKind::Drill),
    ];

    pub fn label(self) -> &'static str {
        match self {
            Tool::Empty => "Empty hands",
            Tool::HandDrill => "Hand drill",
            Tool::DrillVacuum => "Drill vacuum",
            Tool::Vacuum => "Vacuum",
            Tool::Pickaxe => "Pickaxe",
            Tool::Shovel => "Shovel",
            Tool::Dynamite => "Dynamite",
            Tool::LightCube => "Light cube",
            Tool::Build(kind) => kind.display_name(),
            Tool::Rail(kind) => match kind {
                RailTool::Track => "Рельс", RailTool::Support => "Опора",
                RailTool::Corner => "Поворот 90°", RailTool::Turnaround => "Разворот",
                RailTool::Cart => "Вагонетка",
            },
        }
    }

}

/// Radius of the ball of cells that defines the smoothed ground around an aim point, voxels.
const SURFACE_PROBE: i32 = 7;

/// No solid voxel lies on the segment from `from` to `to`, sampled every half voxel.
/// Loose grains count as open: the tool mouth may sit in a pile it is about to take.
fn open_path(world: &VoxelWorld, from: Vec3, to: Vec3) -> bool {
    let steps = ((to - from).length() * 2.0).ceil().max(1.0) as i32;
    let mut previous = None;
    for i in 0..=steps {
        let cell = from.lerp(to, i as f32 / steps as f32).floor().as_ivec3();
        if previous == Some(cell) { continue; }
        let m = world.get(cell);
        if m != AIR && !world.materials().is_granular(m) { return false; }
        previous = Some(cell);
    }
    true
}

/// Smooth plane through the ground around `hit`, ignoring the voxel staircase: the plane's
/// normal points away from the centre of mass of the solid cells in a ball, its height follows
/// from the solid fraction. Returns the point where the line of sight crosses that plane and the
/// plane's normal, so the aim point glides instead of jumping from voxel to voxel.
/// NOTE: the single source of the ground plane for both the dig ring and the aimed tool model;
/// a per-face normal there flips between voxel faces on stepped ground.
pub(crate) fn smooth_surface(world: &VoxelWorld, hit: &RayHit, eye: Vec3, look: Vec3) -> (Vec3, Vec3) {
    let r = SURFACE_PROBE;
    let mut total = 0u32;
    let mut solid = 0u32;
    let mut sum = Vec3::ZERO;
    for z in -r..=r {
        for y in -r..=r {
            for x in -r..=r {
                let o = IVec3::new(x, y, z);
                if o.length_squared() > r * r {
                    continue;
                }
                total += 1;
                if world.get(hit.cell + o) != AIR {
                    solid += 1;
                    sum += o.as_vec3();
                }
            }
        }
    }
    let fallback = hit.normal.as_vec3();
    if solid == 0 || total == 0 {
        return (hit.point, fallback);
    }
    let centroid = sum / solid as f32;
    let mut normal = if centroid.length() > 0.05 { -centroid.normalize() } else { fallback };
    if normal.dot(look) >= 0.0 {
        normal = fallback;
    }
    // Solid fraction of a ball cut by a plane `u` radii from its centre: 0.5 - 0.75u + 0.25u^3.
    let fraction = solid as f32 / total as f32;
    let (mut lo, mut hi) = (-1.0f32, 1.0f32);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if 0.5 - 0.75 * mid + 0.25 * mid.powi(3) > fraction { lo = mid } else { hi = mid }
    }
    let plane_point = hit.cell.as_vec3() + Vec3::splat(0.5) - normal * (0.5 * (lo + hi) * r as f32);
    let denom = look.dot(normal);
    if denom.abs() > 0.05 {
        let t = (plane_point - eye).dot(normal) / denom;
        if t > 0.0 && (t - hit.distance).abs() < 4.0 {
            return (eye + look * t, normal);
        }
    }
    (hit.point - normal * (hit.point - plane_point).dot(normal), normal)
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
    /// Cosmetic endpoints travel with the actual entity through retain/reorder.
    /// Not part of its simulation hash or a collision input.
    previous_pose: Option<(Vec3,Quat)>,
    /// Tumble while flying, axis times rad/s.
    spin: Vec3,
    /// Ticks left.
    pub fuse: u32,
    /// Resting on a surface.
    pub stuck: bool,
    /// Level I..IV when thrown; sizes the bundle and fixes its charge.
    pub level: u8,
    /// Energy relative to the first level's stick, fixed at the throw.
    pub energy_scale: f32,
}

impl Dynamite {
    pub(crate) fn visual_pose(&self, alpha: f32) -> (Vec3,Quat) {
        let t=alpha.clamp(0.0,1.0);
        self.previous_pose.map_or((self.position,self.rotation), |(position,rotation)| {
            (position.lerp(self.position,t),rotation.slerp(self.rotation,t))
        })
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LightCube {
    pub position: Vec3,
    // Per-entity presentation state; old save/wire/hash representation stays exact.
    #[serde(skip)]
    previous_position: Option<Vec3>,
    velocity: Vec3,
    pub stuck: bool,
    pub level: u8,
    #[serde(default = "full_light_cube_lifetime_ticks")]
    remaining_ticks: u32,
}

impl LightCube {
    pub(crate) fn new(position: Vec3, velocity: Vec3, level: u8) -> Self {
        Self { position, previous_position: None, velocity, stuck: false, level, remaining_ticks: full_light_cube_lifetime_ticks() }
    }

    pub(crate) fn visual_position(&self, alpha: f32) -> Vec3 {
        self.previous_position.map_or(self.position, |p| p.lerp(self.position,alpha.clamp(0.0,1.0)))
    }

    pub fn remaining_seconds(&self) -> f32 {
        self.remaining_ticks as f32 / crate::game::SIM_HZ
    }
}

pub const LIGHT_CUBE_BRIGHTNESS: [u8; 4] = [4, 7, 10, 13];
pub const LIGHT_CUBE_LIFETIME_SECONDS: f32 = 180.0;

const fn full_light_cube_lifetime_ticks() -> u32 {
    (LIGHT_CUBE_LIFETIME_SECONDS * crate::game::SIM_HZ) as u32
}

/// Mouse state relevant to tools for one simulation tick.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ToolInput {
    /// Oriented whole-block volume selected with F, independent of the selected tool.
    pub remove: Option<u32>,
    pub primary: bool,
    pub secondary: bool,
    /// Primary went down since the last tick.
    pub primary_pressed: bool,
    pub secondary_pressed: bool,
    /// E went down: take the aimed rock fragment in hand, or put the carried one down.
    pub carry: bool,
    /// Frame of the tool in the player's hand, from the suit model; `None` for scripted ticks.
    pub anchor: Option<Basis>,
    /// The single player movement capsule for initial ejected-sphere placement.
    /// `None` means the player has no physical collider (flight mode or scripted tool use).
    /// TickCommand carries the authoritative capsule once, not as duplicate tool input.
    #[serde(skip)]
    pub player_capsule: Option<OrientedCapsule>,
}

/// Physical parameters of a suction tool, SI units.
#[derive(Clone, Copy)]
struct BeamSpec {
    nozzle_m: f32,
    spread: f32,
    reach_m: f32,
    m3_s: f32,
    eject_m_s: f32,
}

/// [`BeamSpec`] converted to voxels for the current voxel size.
#[derive(Clone, Copy)]
struct Beam {
    /// Beam radius at the nozzle, voxels.
    nozzle: f32,
    /// Radius growth per voxel of range.
    spread: f32,
    reach: f32,
    /// Voxels pulled or blown per tick; fractions carry over.
    per_tick: f32,
    eject_m_s: f32,
}

impl Beam {
    fn new(spec: BeamSpec, voxel_m: f32) -> Self {
        Self {
            nozzle: spec.nozzle_m / voxel_m,
            spread: spec.spread,
            reach: spec.reach_m / voxel_m,
            per_tick: spec.m3_s / voxel_m.powi(3) / SIM_HZ,
            eject_m_s: spec.eject_m_s,
        }
    }
}

/// Tool sizes converted to voxels for the current voxel size.
#[derive(Clone)]
struct Sizes {
    /// Radius of the drill's working spot, voxels.
    drill_radius: f32,
    drill_depth: f32,
    pickaxe_radius: i32,
    vacuum: Beam,
    shovel: Beam,
    vacuum_pile_depth: f32,
    /// Voxels a streaming grain covers per tick.
    vacuum_grain_speed: f32,
    vacuum_eject_offset: f32,
    backpack: u32,
    explosion_radius: f32,
    dynamite_hand: f32,
    dynamite_fuse_ticks: u32,
}

/// Cadence and fractional voxel remainder of one tool's output.
#[derive(Clone, Default)]
struct EjectionCycle {
    cooldown: u32,
    fraction: f32,
}

/// Where and on what a rock/shovel tool last made contact; read by the visual effects only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToolContact {
    /// World voxels.
    pub point: Vec3,
    /// Outward unit normal of the touched surface.
    pub normal: Vec3,
    pub material: MaterialId,
}

/// Player inventory, active tool and build settings.
#[derive(Clone)]
pub struct Toolbelt {
    pub tool: Tool,
    pub drone: crate::drone::Drone,
    pub light_cubes: Vec<LightCube>,
    pub backpack: BTreeMap<MaterialId, u32>,
    /// Resource the vacuum and the shovel pour out (Alt + wheel); the first one in the
    /// backpack while this is unset or has run out.
    selected: Option<MaterialId>,
    /// Pouring this tick: the dig-area marker is hidden.
    blowing: bool,
    /// Player rotation applied on top of the gravity-aligned default, machine-local.
    pub adjust: Quat,
    /// Hold Ctrl to align construction to a grid.
    pub grid_align: bool,
    /// Frozen hologram and height offset of the building being placed.
    pub pose: ManualPose,
    /// Single building per click, or a row between two clicks (R).
    pub build_mode: BuildMode,
    /// First building of the row being laid out, set by the first click in row mode.
    pub line_start: Option<LineStart>,
    pub rail_start: Option<vi_machines::rail::RailEndpoint>,
    pub rail_mode: vi_machines::rail_geometry::RailMode,
    /// Averaged ground around the player, sampled when building turned on and kept until it turns
    /// off; the hologram is judged against it instead of the voxel grid.
    surface: Option<BuildSurface>,
    /// Legacy save/recording flag for a construction selection. Window state belongs to Game.
    pub build_menu: bool,
    hand_drill: Miner,
    /// Work units (hardness · voxels) of one pickaxe blow.
    pickaxe_energy: f32,
    /// Rock fragment in hand; it stays in the world's list (so its mass and drawing carry on)
    /// but this belt sets its pose every tick.
    held_fragment: Option<u64>,
    /// Tool that was in hand when a fragment was lifted; the hands are `Tool::Empty` meanwhile
    /// (no tool model, no building ghost, no working tool) and it returns when the piece is put down.
    stowed_tool: Option<Tool>,
    /// Pickaxe blows struck so far; seeds the crack pattern of each blow.
    pub(crate) blows: u32,
    /// Ticks into the current shovelful; it runs to its end once started.
    swing: Option<u32>,
    /// Hammer recovery survives switching tools, just like the ejection cooldowns.
    pickaxe_cooldown: u32,
    /// Ticks into the throw in progress; the stick appears at `THROW_RELEASE_TICK`.
    throw: Option<u32>,
    throw_tool: Option<Tool>,
    sizes: Sizes,
    /// Voxel edge, metres.
    voxel_m: f32,
    vacuum_carry: f32,
    /// Independent from intake and from the other tool; releasing or switching cannot bypass it.
    vacuum_eject: EjectionCycle,
    shovel_pour: Option<u32>,
    shovel_pour_queued: bool,
    /// Sticks thrown and not yet blown up.
    pub dynamites: Vec<Dynamite>,
    pub blast_count: u64,
    /// Detonations in the current tick, independent of the UI/audio counters.
    pub(crate) blast_events: Vec<(Vec3, f32)>,
    /// Velocity change from material actually ejected this tick, metres per second.
    pub(crate) recoil_m_s: Vec3,
    pub tool_contact_count: u64,
    pub tool_contact_kind: Tool,
    /// Point, outward normal and material of the latest tool contact (for effects only).
    pub last_tool_contact: Option<ToolContact>,
    pub suit_hit_count: u64,
    pub suit_hit_energy: f32,
    pub last_blast: Option<(Vec3, f32)>,
    cooldown: u32,
    voxel_size_m: f32,
    /// Latest notable event for the HUD.
    pub message: Option<String>,
    #[cfg(any(debug_assertions, test))]
    pub(crate) debug_results: Vec<String>,
    campaign: CampaignProgress,
    dynamite_energy_scale: f32,
    shovel_capacity: u32,
    /// Voxels pulled out of the world and still flying to a tool; they count on arrival only.
    pending: Vec<Pending>,
    /// Backpack space promised to the voxels in transit, per material.
    reserved: BTreeMap<MaterialId, u32>,
    shovel_reserved: u32,
    /// The portion lying on the shovel blade.
    pub shovel_load: BTreeMap<MaterialId, u32>,
    /// Voxels let go of by a tool that wait for a free cell to fall from.
    loose: Vec<(Vec3, MaterialId)>,
    /// Working end of the held tool and the direction to the aim point, world voxels.
    muzzle: (Vec3, Vec3),
    /// Surface point under the crosshair and its distance from the eye, voxels; centre of the
    /// zone the vacuum and shovel work in.
    aim: Option<(Vec3, f32)>,
    /// Point the tool works at: the surface under the crosshair, or a far point along the view.
    aim_target: Vec3,
}

/// How far a rock fragment can be taken from, voxels.
pub fn carry_reach_voxels() -> f32 {
    CARRY_REACH_M * vi_core::units::VOXELS_PER_METRE
}

/// Reach for taking a fragment in hand, metres.
const CARRY_REACH_M: f32 = 3.0;
/// Gap between the eye and the near edge of a carried fragment, metres.
const CARRY_GAP_M: f32 = 0.9;
/// Speed a put-down fragment leaves the hands with, m/s.
const CARRY_THROW_M_S: f32 = 1.5;
/// Fragments with more voxels than this are too heavy to lift.
pub const CARRY_MAX_VOXELS: u32 = 1200;

/// What a rock tool is aimed at.
#[derive(Clone, Copy, Debug)]
enum RockTarget {
    Ground(RayHit),
    Fragment(vi_physics::fragments::FragmentHit),
}

/// A voxel flying from the world to a hand tool.
#[derive(Clone, Copy, Debug)]
struct Pending {
    material: MaterialId,
    age: u16,
    duration: u16,
    to_shovel: bool,
}

/// Where the player carries material that a building panel moves in or out. The vacuum has no
/// store of its own: whatever it sucks up lands in the backpack, so both share one slot.
#[cfg(any(debug_assertions, test, vi_eos))]
/// Controls copied into the authoritative tick, serializable for recordings and multiplayer.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct ControlsRecord {
    pub tool: Tool,
    pub selected: Option<MaterialId>,
    pub adjust: Quat,
    pub grid_align: bool,
    pub pose: ManualPose,
    pub build_mode: BuildMode,
    pub build_menu: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum CarrySlot {
    #[default]
    Backpack,
    Shovel,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) enum InventoryAction {
    Research { project: vi_machines::research::ResearchProject, expected_level: u8 },
    Analyze { material: MaterialId },
    DroneFilter { material: MaterialId, allowed: bool },
    DroneTake { material: MaterialId, count: u32 },
    RemoveRail { id: u32 },
    RemoveRailCart { id: u32 },
    RemoveTurnaround { endpoint: vi_machines::rail::RailEndpoint },
    Machine { id: u32, material: MaterialId, count: u32, to_machine: bool, slot: CarrySlot },
    Rocket { cell: IVec3, material: MaterialId, count: u32, slot: CarrySlot },
    ControlRig { id: u32, turn: i8, drive: i8, dig: bool },
    ControlExcavator { id: u32, turn: i8, drive: i8, vertical: i8 },
    GrantAll { target: Option<u32> },
    AddRailDepotCart { endpoint: vi_machines::rail::RailEndpoint },
    TakeRailDepotCart { endpoint: vi_machines::rail::RailEndpoint, id: u32 },
    #[cfg(any(debug_assertions, test))]
    Debug(crate::debug_console::WorldCommand),
}

impl Toolbelt {
    /// Feeds the tool state that decides future ticks (inventory, transit, charges, cooldowns)
    /// into `h`. HUD-only fields (aim, hologram, messages) are excluded on purpose.
    pub(crate) fn hash_state(&self, h: &mut vi_core::determinism::StateHasher, hash_pickaxe_cooldown: bool, hash_drill_work: bool) {
        let v3 = |h: &mut vi_core::determinism::StateHasher, v: Vec3| h.write_f32s(&v.to_array());
        h.write_bytes(format!("{:?}", self.tool).as_bytes());
        self.drone.hash_state(h);
        h.write_bytes(&bincode::serialize(&self.light_cubes).unwrap_or_default());
        for map in [&self.backpack, &self.shovel_load, &self.reserved] {
            h.write_u64(map.len() as u64);
            for (&m, &n) in map { h.write_u32(m as u32); h.write_u32(n); }
        }
        h.write_u32(self.shovel_reserved);
        h.write_u64(self.pending.len() as u64);
        for p in &self.pending {
            h.write_u32(p.material as u32); h.write_u32(p.age as u32);
            h.write_u32(p.duration as u32); h.write_bool(p.to_shovel);
        }
        h.write_u64(self.loose.len() as u64);
        for &(p, m) in &self.loose { v3(h, p); h.write_u32(m as u32); }
        h.write_u64(self.dynamites.len() as u64);
        for d in &self.dynamites {
            v3(h, d.position); v3(h, d.velocity); h.write_f32s(&d.rotation.to_array()); v3(h, d.spin);
            h.write_u32(d.fuse); h.write_bool(d.stuck); h.write_u32(d.level as u32); h.write_f32(d.energy_scale);
        }
        h.write_u64(self.blast_count);
        h.write_u64(self.suit_hit_count);
        h.write_f32(self.suit_hit_energy);
        h.write_u32(self.cooldown);
        h.write_u32(self.swing.map_or(u32::MAX, |s| s));
        if hash_pickaxe_cooldown { h.write_u32(self.pickaxe_cooldown); }
        if hash_drill_work { h.write_f32(self.hand_drill.work_balance()); }
        h.write_u32(self.throw.map_or(u32::MAX, |s| s));
        h.write_bytes(format!("{:?}", self.throw_tool).as_bytes());
        h.write_f32(self.vacuum_carry);
        h.write_u32(self.vacuum_eject.cooldown);
        h.write_f32(self.vacuum_eject.fraction);
        // Keep the retired shovel ejection counter's idle representation for old replays.
        h.write_u32(0);
        h.write_f32(0.0);
        h.write_bool(self.blowing);
        if self.shovel_pour.is_some() || self.shovel_pour_queued {
            h.write_u32(self.shovel_pour.unwrap_or(u32::MAX));
            h.write_bool(self.shovel_pour_queued);
        }
    }

    pub(crate) fn apply_inventory_action(&mut self, action: InventoryAction, machines: &mut MachineSystem, world: &mut VoxelWorld) {
        #[cfg(any(debug_assertions, test))]
        if let InventoryAction::Debug(command) = action {
            if let crate::debug_console::WorldCommand::SpawnLight(position) = command {
                let result = if position.is_finite() && world.in_bounds(position.floor().as_ivec3()) && self.light_cubes.len() < 64 {
                    self.light_cubes.push(LightCube::new(position, Vec3::ZERO, self.campaign.light_cube.clamp(1, 4)));
                    "Фонарь создан".into()
                } else {
                    "Не удалось создать фонарь".into()
                };
                self.debug_results.push(result);
                return;
            }
            self.debug_results.push(command.apply(machines, world));
            return;
        }
        self.transfer_inventory(action, machines, world.materials());
    }

    pub(crate) fn transfer_inventory(&mut self, action: InventoryAction, machines: &mut MachineSystem, materials: &MaterialRegistry) {
        match action {
            InventoryAction::GrantAll { .. } => {} // Handled by the multiplayer actor batch.
            #[cfg(any(debug_assertions, test))]
            InventoryAction::Debug(_) => unreachable!("debug commands require mutable world access"),
            InventoryAction::DroneFilter { material, allowed } => {
                if !materials.is_granular(material) { return; }
                if self.campaign.research.drone > 0 {
                    self.drone.initialize_filters(materials);
                }
                if allowed { self.drone.allowed.insert(material); } else { self.drone.allowed.remove(&material); }
            }
            InventoryAction::DroneTake { material, count } => {
                self.take_drone_cargo(material, count);
            }
            InventoryAction::Analyze { material } => {
                if material == AIR || materials.is_machine(material) { return; }
                let name = &materials.get(material).name;
                let mut campaign = machines.campaign().clone();
                if campaign.research.analyzed.contains(name) { return; }
                let slot = if self.carried(CarrySlot::Backpack, material) > 0 { CarrySlot::Backpack } else { CarrySlot::Shovel };
                if self.carried(slot, material) == 0 { return; }
                self.remove_carried(slot, material, 1);
                campaign.research.analyzed.push(name.clone());
                *campaign.research.spent.entry(material).or_default() += 1;
                machines.set_campaign(campaign.clone());
                self.campaign = campaign;
                self.message = Some(format!("Образец изучен — {}", materials.get(material).display_name));
            }
            InventoryAction::Research { project, expected_level } => {
                let mut campaign = machines.campaign().clone();
                // A stale click must never buy a different tier at a different price.
                if campaign.research_level(project) != expected_level { return; }
                let mut inventory = self.backpack.clone();
                for (&material, &count) in &self.shovel_load {
                    let entry = inventory.entry(material).or_default();
                    *entry = entry.saturating_add(count);
                }
                let cost = campaign.research_cost(project).ok().and_then(|(name, count)| materials.id(name).map(|id| (id, count)));
                match campaign.research_purchase(project, &mut inventory, materials) {
                    Ok(()) => {
                        if let Some((id, count)) = cost {
                            let from_backpack = self.carried(CarrySlot::Backpack, id).min(count);
                            self.remove_carried(CarrySlot::Backpack, id, from_backpack);
                            self.remove_carried(CarrySlot::Shovel, id, count - from_backpack);
                        }
                        machines.set_campaign(campaign.clone());
                        self.campaign = campaign;
                        self.message = Some("Исследование завершено".into());
                    }
                    Err(error) => {
                        use vi_machines::research::ResearchError;
                        let message = match error {
                            ResearchError::Locked => "Сначала изучите предыдущий проект",
                            ResearchError::Complete => "Уже изучено до максимального уровня",
                            ResearchError::MissingMaterial => "Материал недоступен",
                            ResearchError::InsufficientMaterials => "Не хватает материалов",
                            ResearchError::Undiscovered => "Сначала изучите образец",
                        };
                        self.message = Some(message.into());
                    }
                }
            }
            InventoryAction::ControlRig { id, turn, drive, dig } => {
                machines.control_rig(id, vi_machines::RigControl { turn, drive, dig, vertical: 0 });
            }
            InventoryAction::ControlExcavator { id, turn, drive, vertical } => {
                machines.control_rig(id, vi_machines::RigControl { turn, drive, vertical, dig: true });
            }
            InventoryAction::AddRailDepotCart { endpoint } => {
                self.message = Some(match machines.add_rail_depot_cart(endpoint) {
                    Ok(()) => "Вагонетка добавлена в депо".into(),
                    Err(error) => crate::rail_build::error_label(error).into(),
                });
            }
            InventoryAction::TakeRailDepotCart { endpoint, id } => {
                self.message = Some(match machines.take_rail_depot_cart(endpoint, id) {
                    Ok(()) => "Вагонетка забрана из депо".into(),
                    Err(error) => crate::rail_build::error_label(error).into(),
                });
            }
            InventoryAction::RemoveRailCart { id } => {
                self.message = Some(match machines.remove_rail_cart(id) {
                    Ok(()) => { self.rail_start = None; "Вагонетка убрана".into() }
                    Err(error) => format!("Вагонетка не убрана. {}", crate::rail_build::error_label(error)),
                });
            }
            InventoryAction::RemoveTurnaround { endpoint } => {
                self.message = Some(match machines.remove_turnaround(endpoint) {
                    Ok(()) => { self.rail_start = None; "Разворот убран".into() }
                    Err(error) => format!("Разворот не убран. {}", crate::rail_build::error_label(error)),
                });
            }
            InventoryAction::RemoveRail { id } => {
                self.message = Some(match machines.remove_rail(id) {
                    Ok(()) => { self.rail_start = None; "Рельс убран".into() }
                    Err(error) => format!("Рельс не убран. {}", crate::rail_build::error_label(error)),
                });
            }
            InventoryAction::Machine { id, material, count, to_machine, slot } if to_machine => {
                let available = self.carried(slot, material).min(count);
                let moved = machines.inventory_add(id, material, available, materials);
                self.remove_carried(slot, material, moved);
            }
            InventoryAction::Machine { id, material, count, slot, .. } => {
                let room = self.carry_room(slot, material);
                let moved = machines.inventory_take(id, material, count.min(room));
                self.add_carried(slot, material, moved);
            }
            InventoryAction::Rocket { cell, material, count, slot } => {
                if material == AIR || materials.is_machine(material) { return; }
                let available = self.carried(slot, material).min(count);
                let moved = machines.load_rocket_at(materials, cell, material, available);
                self.remove_carried(slot, material, moved);
            }
        }
    }

    pub(crate) fn step_drone(&mut self, world: &mut VoxelWorld, eye: Vec3, look: Vec3, dt: f32) {
        if self.campaign.research.drone > 0 {
            self.drone.initialize_filters(world.materials());
            if self.drone.tick(world, eye, look, dt, self.campaign.research.suction, self.campaign.research.storage, self.campaign.research.drill) {
                let materials: Vec<_> = self.drone.inventory.keys().copied().collect();
                for material in materials {
                    self.take_drone_cargo(material, u32::MAX);
                }
                self.drone.finish_delivery();
            }
        }
    }

    fn take_drone_cargo(&mut self, material: MaterialId, count: u32) {
        let stored = self.drone.inventory.get(&material).copied().unwrap_or(0);
        // A delivery may contain several materials before the vacuum learns to collect
        // mixed loads. Keep any cargo that exceeds the backpack's per-material capacity.
        let moved = stored.min(count).min(self.backpack_room(material));
        if moved > 0 {
            self.add_carried(CarrySlot::Backpack, material, moved);
            if moved == stored {
                self.drone.inventory.remove(&material);
            } else {
                self.drone.inventory.insert(material, stored - moved);
            }
        }
    }

    /// Whether a panel may offer `slot`. The backpack is always there; the shovel once handed
    /// out, and only while it is a hand tool or still holds something to take back.
    pub fn carry_slot_available(&self, slot: CarrySlot) -> bool {
        match slot {
            CarrySlot::Backpack => true,
            CarrySlot::Shovel => self.campaign.shovel > 0 && (self.campaign.vacuum == 0 || self.shovel_total() > 0),
        }
    }

    /// Contents of `slot`, voxels per material (compressed units count as one each).
    pub fn carry_contents(&self, slot: CarrySlot) -> &BTreeMap<MaterialId, u32> {
        match slot {
            CarrySlot::Backpack => &self.backpack,
            CarrySlot::Shovel => &self.shovel_load,
        }
    }

    /// Fill scale of a bar in `slot`: per material for the backpack, whole blade for the shovel.
    pub fn carry_capacity(&self, slot: CarrySlot) -> u32 {
        match slot {
            CarrySlot::Backpack => self.sizes.backpack,
            CarrySlot::Shovel => self.shovel_capacity,
        }
    }

    fn carried(&self, slot: CarrySlot, material: MaterialId) -> u32 {
        self.carry_contents(slot).get(&material).copied().unwrap_or(0)
    }

    fn remove_carried(&mut self, slot: CarrySlot, material: MaterialId, count: u32) {
        let store = match slot { CarrySlot::Backpack => &mut self.backpack, CarrySlot::Shovel => &mut self.shovel_load };
        if let Some(n) = store.get_mut(&material) {
            *n -= count.min(*n);
            if *n == 0 { store.remove(&material); }
        }
    }

    fn add_carried(&mut self, slot: CarrySlot, material: MaterialId, count: u32) {
        if count == 0 { return; }
        let store = match slot { CarrySlot::Backpack => &mut self.backpack, CarrySlot::Shovel => &mut self.shovel_load };
        *store.entry(material).or_default() += count;
    }

    /// How many voxels of `material` `slot` can still take: tool capacity minus what it holds and
    /// what is promised to voxels in flight, and the single-resource rule of the early tools.
    fn carry_room(&self, slot: CarrySlot, material: MaterialId) -> u32 {
        match slot {
            CarrySlot::Backpack => {
                let locked = self.backpack.keys().next().copied().or_else(|| self.reserved.keys().next().copied());
                if self.campaign.backpack == 0 && locked.is_some_and(|m| m != material) { return 0; }
                self.backpack_room(material)
            }
            CarrySlot::Shovel => {
                // A shovel that stopped being a hand tool only hands its load back.
                if self.campaign.shovel == 0 || self.campaign.vacuum > 0 { return 0; }
                let locked = self.shovel_load.keys().next().copied().or_else(|| self.pending.iter().find(|p| p.to_shovel).map(|p| p.material));
                if locked.is_some_and(|m| m != material) { return 0; }
                self.shovel_capacity.saturating_sub(self.shovel_total().saturating_add(self.shovel_reserved))
            }
        }
    }

    fn backpack_room(&self, material: MaterialId) -> u32 {
        let used = self.carried(CarrySlot::Backpack, material)
            .saturating_add(self.reserved.get(&material).copied().unwrap_or(0));
        self.sizes.backpack.saturating_sub(used)
    }

    /// Effects have canonical identities: speculative/replayed counters must
    /// never reach the sound or particle trackers and trigger the same event twice.
    pub(crate) fn copy_confirmed_effects_from(&mut self, source: &Self) {
        self.blast_count = source.blast_count;
        self.last_blast = source.last_blast;
        self.tool_contact_count = source.tool_contact_count;
        self.tool_contact_kind = source.tool_contact_kind;
        self.last_tool_contact = source.last_tool_contact;
        self.suit_hit_count = source.suit_hit_count;
        self.suit_hit_energy = source.suit_hit_energy;
        self.message = source.message.clone();
        #[cfg(any(debug_assertions, test))]
        { self.debug_results = source.debug_results.clone(); }
    }

    /// Copy current player choices without overwriting inventory or in-flight tool state.
    pub fn copy_controls_from(&mut self, source: &Self) {
        self.select(source.tool);
        self.selected = source.selected;
        self.adjust = source.adjust;
        self.grid_align = source.grid_align;
        self.pose = source.pose;
        self.build_mode = source.build_mode;
        self.rail_mode = source.rail_mode;
    }

    #[cfg(any(debug_assertions, test, vi_eos))]
    /// The controls that enter an authoritative tick, for recordings and multiplayer.
    pub(crate) fn controls_record(&self) -> ControlsRecord {
        ControlsRecord {
            tool: self.tool, selected: self.selected, adjust: self.adjust, grid_align: self.grid_align,
            pose: self.pose, build_mode: self.build_mode, build_menu: self.build_menu,
        }
    }

    #[cfg(any(debug_assertions, test, vi_eos))]
    /// A toolbelt holding only the serialized controls; ticks copy just these (see `copy_controls_from`).
    pub(crate) fn from_controls_record(record: &ControlsRecord) -> Self {
        let mut belt = Self::new();
        belt.tool = record.tool;
        belt.selected = record.selected;
        belt.adjust = record.adjust;
        belt.grid_align = record.grid_align;
        belt.pose = record.pose;
        belt.build_mode = record.build_mode;
        belt.build_menu = record.build_menu;
        belt
    }

    /// Progression is copied from the authoritative machine simulation, never from UI actions.
    pub(crate) fn campaign(&self) -> &CampaignProgress {
        &self.campaign
    }

    /// Progression is world-owned. This digest only helps prediction detect
    /// that its derived local capabilities/offer set must be refreshed.
    pub(crate) fn hash_network_progression(&self, h: &mut vi_core::determinism::StateHasher) {
        let c = &self.campaign;
        for level in [c.shovel, c.pickaxe, c.vacuum, c.drill, c.backpack, c.dynamite,
            c.jetpack, c.light_cube, c.research.drone, c.research.suction,
            c.research.storage, c.research.drill] { h.write_u8(level); }
        h.write_bool(c.drill_vacuum);
        for kind in MachineKind::ALL { h.write_u8(c.building_level(kind)); }
        h.write_u64(c.research.analyzed.len() as u64);
        for name in &c.research.analyzed { h.write_bytes(name.as_bytes()); }
        h.write_u32(c.quota);
        h.write_u32(c.credit_progress.pending);
    }

    pub fn sync_campaign(&mut self, campaign: CampaignProgress, _strength: [f32; 4], backpack: [u32; 4], shovel_capacity: [u32; 4], explosive_energy: [f32; 4]) {
        self.campaign = campaign;
        let tier = |level: u8| (level.clamp(1, 4) - 1) as usize;
        // Levels widen the head and drive it deeper (more work per blow); the impact stays the same.
        // A heavier head per level: more rock per blow; the chip speed stays the same.
        self.pickaxe_energy = vi_machines::progression::SHOVEL_PORTIONS[tier(self.campaign.pickaxe)] as f32 * 0.001 / self.voxel_m.powi(3);
        self.sizes.pickaxe_radius = (PICKAXE_RADIUS_M * PICKAXE_RADIUS_SCALE[tier(self.campaign.pickaxe)] / self.voxel_m).round().max(1.0) as i32;
        if self.campaign.drill > 0 {
            self.hand_drill.power = vi_machines::progression::VACUUM_RATES[tier(self.campaign.drill)] as f32 * 0.001 / self.voxel_m.powi(3);
            self.hand_drill.max_hardness = mining_hardness(self.campaign.drill);
            self.sizes.drill_radius = DRILL_RADIUS_M[tier(self.campaign.drill)] / self.voxel_m;
        }
        let shovel_tier = tier(self.campaign.shovel);
        let portion = vi_machines::progression::SHOVEL_PORTIONS[shovel_tier];
        self.sizes.shovel.per_tick = portion as f32 / SHOVEL_POUR_TICKS as f32;
        self.sizes.shovel.nozzle = SHOVEL_RADIUS_M[shovel_tier] / self.voxel_m;
        if self.campaign.vacuum > 0 {
            let vacuum_tier = tier(self.campaign.vacuum);
            self.sizes.vacuum.per_tick = vi_machines::progression::VACUUM_RATES[vacuum_tier] as f32 * 0.001 / self.voxel_m.powi(3) / SIM_HZ;
            self.sizes.vacuum.reach = VACUUM_REACH_M[vacuum_tier] / self.voxel_m;
            self.sizes.vacuum.nozzle = VACUUM_RADIUS_M[vacuum_tier] / self.voxel_m;
        }
        let vacuum_capacity = vi_machines::progression::VACUUM_CAPACITIES[tier(self.campaign.vacuum)];
        self.sizes.backpack = if self.campaign.backpack > 0 {
            (vacuum_capacity as u64 * backpack[tier(self.campaign.backpack)] as u64 / backpack[0].max(1) as u64).min(u32::MAX as u64) as u32
        } else { vacuum_capacity };
        self.dynamite_energy_scale = if self.campaign.dynamite > 0 { explosive_energy[tier(self.campaign.dynamite)] } else { 0.0 };
        self.shovel_capacity = shovel_capacity[tier(self.campaign.shovel)];
        let hand = self.tool_bar();
        if self.tool != Tool::Empty && !matches!(self.tool, Tool::Build(_) | Tool::Rail(_)) && !hand.contains(&self.tool) {
            self.tool = hand.first().copied().unwrap_or(Tool::Empty);
        }
    }

    fn sync_default(&mut self) {
        let cfg = ProgressionConfig::load_default().expect("assets/progression.ron");
        self.sync_campaign(CampaignProgress::default(), cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
    }

    /// Hand tools the player has been given. Each is its own item: a new tool joins the bar
    /// beside the others and never replaces one.
    pub fn tool_bar(&self) -> Vec<Tool> {
        [
            (self.campaign.shovel > 0, Tool::Shovel),
            (self.campaign.vacuum > 0, Tool::Vacuum),
            (self.campaign.pickaxe > 0, Tool::Pickaxe),
            (self.campaign.drill > 0, Tool::HandDrill),
            (self.campaign.drill_vacuum && self.campaign.drill >= 4 && self.campaign.vacuum >= 4, Tool::DrillVacuum),
            (self.campaign.dynamite > 0, Tool::Dynamite),
            (self.campaign.light_cube > 0, Tool::LightCube),
        ].into_iter().filter_map(|(unlocked, tool)| unlocked.then_some(tool)).collect()
    }

    pub fn build_tools(&self) -> impl Iterator<Item = Tool> + '_ {
        vi_machines::BUILDING_ORDER.into_iter().filter(|&kind| self.campaign.unlocked(kind)).map(Tool::Build)
            .chain([RailTool::Track, RailTool::Support, RailTool::Corner, RailTool::Cart].into_iter().map(Tool::Rail))
    }

    pub fn new() -> Self {
        let voxel_size_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let vox = |m: f32| (m / voxel_size_m).round().max(1.0) as i32;
        let per_voxel = |m3: f32| m3 / voxel_size_m.powi(3);
        let vacuum = Beam::new(VACUUM_BEAM, voxel_size_m);
        let shovel = Beam::new(SHOVEL_BEAM, voxel_size_m);
        let mut belt = Self {
            tool: Tool::Shovel,
            drone: Default::default(),
            light_cubes: Vec::new(),
            backpack: BTreeMap::new(),
            selected: None,
            blowing: false,
            adjust: Quat::IDENTITY,
            grid_align: false,
            pose: ManualPose::default(),
            build_mode: BuildMode::Single,
            line_start: None,
            rail_start: None,
            rail_mode: vi_machines::rail_geometry::RailMode::Auto,
            surface: None,
            build_menu: false,
            hand_drill: Miner::new(per_voxel(HAND_DRILL_POWER_M3), HAND_DRILL_MAX_HARDNESS),
            pickaxe_energy: 0.0,
            held_fragment: None,
            stowed_tool: None,
            blows: 0,
            swing: None,
            pickaxe_cooldown: 0,
            throw: None,
            throw_tool: None,
            sizes: Sizes {
                drill_radius: DRILL_RADIUS_M[0] / voxel_size_m,
                drill_depth: DRILL_DEPTH_M / voxel_size_m,
                pickaxe_radius: vox(PICKAXE_RADIUS_M),
                vacuum,
                shovel,
                vacuum_pile_depth: VACUUM_PILE_DEPTH_M / voxel_size_m,
                vacuum_grain_speed: VACUUM_GRAIN_SPEED_M_S / voxel_size_m / SIM_HZ,
                vacuum_eject_offset: VACUUM_EJECT_OFFSET_M / voxel_size_m,
                backpack: per_voxel(BACKPACK_M3) as u32,
                explosion_radius: EXPLOSION_RADIUS_M / voxel_size_m,
                dynamite_hand: DYNAMITE_HAND_M / voxel_size_m,
                dynamite_fuse_ticks: (DYNAMITE_FUSE_S * SIM_HZ) as u32,
            },
            voxel_m: voxel_size_m,
            vacuum_carry: 0.0,
            vacuum_eject: EjectionCycle::default(),
            shovel_pour: None,
            shovel_pour_queued: false,
            dynamites: Vec::new(),
            blast_count: 0,
            blast_events: Vec::new(),
            recoil_m_s: Vec3::ZERO,
            tool_contact_count: 0,
            tool_contact_kind: Tool::Empty,
            last_tool_contact: None,
            suit_hit_count: 0,
            suit_hit_energy: 0.0,
            last_blast: None,
                cooldown: 0,
            voxel_size_m,
            message: None,
            #[cfg(any(debug_assertions, test))]
            debug_results: Vec::new(),
            campaign: CampaignProgress::default(),
            dynamite_energy_scale: 0.0,
            shovel_capacity: 100,
            pending: Vec::new(),
            reserved: BTreeMap::new(),
            shovel_reserved: 0,
            shovel_load: BTreeMap::new(),
            loose: Vec::new(),
            muzzle: (Vec3::ZERO, Vec3::Z),
            aim: None,
            aim_target: Vec3::ZERO,
        };
        belt.sync_default();
        belt
    }

    pub fn backpack_total(&self) -> u32 {
        self.backpack.values().sum()
    }

    /// Limit for each resource separately, voxels.
    pub fn backpack_capacity(&self) -> u32 {
        self.sizes.backpack
    }

    /// Resource the vacuum and the shovel pour out: the chosen one if the backpack still holds it,
    /// otherwise the first.
    pub fn selected_material(&self) -> Option<MaterialId> {
        self.selected.filter(|m| self.backpack.contains_key(m)).or_else(|| self.backpack.keys().next().copied())
    }

    /// Selects a resource in the backpack interface for the next pour.
    pub fn select_material(&mut self, material: MaterialId) {
        if self.backpack.contains_key(&material) {
            self.selected = Some(material);
        }
    }

    /// Alt + wheel: moves the pour selection by `steps` through the backpack's resources.
    pub fn cycle_resource(&mut self, steps: i32) {
        let n = self.backpack.len() as i32;
        if n == 0 {
            return;
        }
        let current = self.selected_material().and_then(|m| self.backpack.keys().position(|&k| k == m)).unwrap_or(0) as i32;
        self.selected = self.backpack.keys().nth((current + steps).rem_euclid(n) as usize).copied();
    }

    /// The tool pours a selected resource (Alt + wheel picks it).
    pub fn pours(&self) -> bool {
        matches!(self.tool, Tool::Vacuum | Tool::Shovel | Tool::DrillVacuum)
    }

    /// Progress of the current blow or shovelful, 0..1, with `alpha` the elapsed fraction of the
    /// current tick; `None` while the tool rests.
    pub fn swing_phase(&self, alpha: f32) -> Option<f32> {
        let (tick, cycle) = match self.tool {
            Tool::Pickaxe if self.pickaxe_cooldown > 0 =>
                (PICKAXE_CYCLE_TICKS.saturating_sub(self.pickaxe_cooldown), PICKAXE_CYCLE_TICKS),
            Tool::Shovel => (self.swing?, SHOVEL_CYCLE_TICKS),
            _ => return None,
        };
        Some(((tick as f32 + alpha) / cycle as f32).min(1.0))
    }

    /// Smooth shovel extension, peaking when the portion leaves the blade.
    pub fn shovel_thrust(&self) -> f32 {
        let Some(tick) = self.shovel_pour.filter(|_| self.tool == Tool::Shovel) else {
            return 0.0;
        };
        let ratio = if tick <= SHOVEL_RELEASE_TICK {
            tick as f32 / SHOVEL_RELEASE_TICK as f32
        } else {
            (SHOVEL_POUR_TICKS - tick) as f32 / (SHOVEL_POUR_TICKS - SHOVEL_RELEASE_TICK) as f32
        };
        ratio * ratio * (3.0 - 2.0 * ratio)
    }

    /// Progress of the throw in progress, 0..1, with `alpha` the elapsed fraction of the current
    /// tick; `None` while nothing is being thrown.
    pub fn throw_phase(&self, alpha: f32) -> Option<f32> {
        self.throw.map(|t| ((t as f32 + alpha) / THROW_TICKS as f32).min(1.0))
    }

    /// Steps the throw by one tick: the stick is made on the release tick, the throw ends at its
    /// last tick. Dropping the tool in between cancels it.
    fn step_throw(&mut self, world: &VoxelWorld, eye: Vec3, look: Vec3) {
        if self.throw_tool != Some(self.tool) {
            self.throw = None;
            self.throw_tool = None;
        }
        let Some(t) = self.throw else { return };
        let t = t + 1;
        self.throw = (t < THROW_TICKS).then_some(t);
        if self.throw.is_none() { self.throw_tool = None; }
        if t == THROW_RELEASE_TICK {
            if self.tool == Tool::LightCube { self.throw_light_cube(world, eye, look); }
            else { self.throw_dynamite(world, eye, look); }
        }
    }

    /// Steps the swing by one tick: starts a cycle when `held`, restarts it while still held and
    /// ends it otherwise. A started cycle is always played to the end.
    fn advance_swing(&mut self, held: bool, cycle: u32) {
        self.swing = match self.swing {
            None => held.then_some(0),
            Some(t) if t + 1 >= cycle => held.then_some(0),
            Some(t) => Some(t + 1),
        };
    }

    /// Radius, voxels, of the area the dig or suction tool takes under the crosshair. `None` while
    /// pouring, with another tool, or without a surface in reach.
    pub fn dig_radius(&self, hit: Option<&RayHit>) -> Option<f32> {
        let hit = hit?;
        match self.tool {
            Tool::HandDrill if self.in_reach(hit.distance) => Some(self.sizes.drill_radius + 0.5),
            Tool::DrillVacuum if !self.blowing => {
                let beam = self.beam();
                (hit.distance <= beam.reach).then(|| (beam.nozzle + beam.spread * hit.distance + 0.5)
                    .max(if self.in_reach(hit.distance) { self.sizes.drill_radius + 0.5 } else { 0.0 }))
            },
            Tool::Pickaxe if self.in_reach(hit.distance) => Some(self.sizes.pickaxe_radius as f32 + 0.5),
            Tool::Vacuum | Tool::Shovel if !self.blowing => {
                let beam = self.beam();
                (hit.distance <= beam.reach).then(|| beam.nozzle + beam.spread * hit.distance + 0.5)
            }
            _ => None,
        }
    }

    /// Dig area as a disc lying on the smoothed ground: (centre, normal, radius), voxels.
    pub fn dig_marker(&self, world: &VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<(Vec3, Vec3, f32)> {
        let radius = if self.tool == Tool::DrillVacuum && !self.blowing {
            let h = hit?;
            if self.in_reach(h.distance) && world.materials().get(world.get(h.cell)).state == vi_core::MaterialState::Solid {
                self.sizes.drill_radius + 0.5
            } else {
                let beam = self.beam();
                if h.distance > beam.reach { return None; }
                beam.nozzle + beam.spread * h.distance + 0.5
            }
        } else { self.dig_radius(hit)? };
        let (center, normal) = smooth_surface(world, hit?, eye, look);
        Some((center, normal, radius))
    }

    fn in_reach(&self, distance: f32) -> bool {
        distance <= PICKAXE_REACH_M / self.voxel_m
    }

    /// Surface under the crosshair within the selected hand tool's working reach. Ground uses the
    /// same smoothed plane as the dig ring (`smooth_surface`), so the aimed tool lies like the ring.
    pub fn working_surface(&self, world: &VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<(Vec3, Vec3)> {
        let ground = |h: RayHit| smooth_surface(world, &h, eye, look);
        match self.tool {
            Tool::Shovel => hit.filter(|h| h.distance <= self.beam().reach).copied().map(ground),
            Tool::HandDrill | Tool::DrillVacuum | Tool::Pickaxe => match self.rock_target(world, hit, eye, look)? {
                RockTarget::Ground(h) => Some(ground(h)),
                RockTarget::Fragment(h) => Some((h.point, h.normal)),
            },
            _ => None,
        }
    }

    /// Cosmetic target selection follows the real mining path, not the
    /// vacuum cone or an unrelated building hit. Does not mutate tool state.
    pub(crate) fn viewmodel_work_surface(&self, world: &VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<(Vec3, Vec3)> {
        let terrain = hit.filter(|h| world.get(h.cell) != AIR);
        match self.tool {
            Tool::Shovel => {
                let h = terrain.filter(|h| h.distance <= self.beam().reach && world.materials().is_granular(world.get(h.cell)))?;
                Some(smooth_surface(world, h, eye, look))
            }
            Tool::HandDrill | Tool::DrillVacuum | Tool::Pickaxe => match self.rock_target(world, terrain, eye, look)? {
                RockTarget::Ground(h) if self.tool != Tool::DrillVacuum
                    || world.materials().get(world.get(h.cell)).state == vi_core::MaterialState::Solid =>
                    Some(smooth_surface(world, &h, eye, look)),
                RockTarget::Fragment(h) => Some((h.point, h.normal)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Point the held tool works at (world voxels), as of the last tick.
    pub fn aim_target(&self) -> Vec3 {
        self.aim_target
    }

    fn beam(&self) -> Beam {
        if self.tool == Tool::Shovel { self.sizes.shovel } else { self.sizes.vacuum }
    }

    /// Selects the neighbour `steps` slots away on the current bar (mouse wheel).
    pub fn cycle(&mut self, steps: i32) {
        let bar = self.tool_bar();
        let n = bar.len() as i32;
        if n == 0 { self.select(Tool::Empty); return; }
        let tool = match bar.iter().position(|&t| t == self.tool) {
            Some(i) => bar[(i as i32 + steps).rem_euclid(n) as usize],
            None => bar[if steps >= 0 { 0 } else { bar.len() - 1 }],
        };
        self.select(tool);
    }

    /// Number key `slot` (0-based) of the hand tool bar; pressing the held slot again empties
    /// the hands.
    pub fn select_slot(&mut self, slot: usize) {
        let bar = self.tool_bar();
        let Some(&tool) = bar.get(slot) else { return };
        self.select(if self.tool == tool { Tool::Empty } else { tool });
    }

    /// Validate both UI and replay selections against the current campaign.
    pub fn select(&mut self, tool: Tool) {
        if self.tool == tool { return; }
        let building = matches!(tool, Tool::Build(_) | Tool::Rail(_));
        if building {
            if !self.build_tools().any(|entry| entry == tool) { return; }
        } else if tool != Tool::Empty && !self.tool_bar().contains(&tool) {
            return;
        }
        self.rail_start = None;
        self.line_start = None;
        self.pose.reset();
        self.build_menu = building;
        if self.tool == Tool::Shovel && (self.shovel_pour.is_some() || self.shovel_pour_queued) {
            self.shovel_pour = None;
            self.shovel_pour_queued = false;
            self.blowing = false;
        }
        self.tool = tool;
    }

    /// Capture the heading at actual UI selection, not on a later render or
    /// simulation tick. The drill cuts along -Z; other buildings face +Z.
    pub(crate) fn capture_build_heading(&mut self, up: Vec3, forward: Vec3) {
        self.pose.heading = match self.tool {
            Tool::Build(kind) => {
                let forward = if kind == MachineKind::TunnelDrill { -forward } else { forward };
                Some(vi_machines::gravity_rotation(up, forward, crate::build::YAW_STEP_DEG.to_radians()))
            }
            Tool::Rail(RailTool::Support) => {
                let flat = (forward - up * forward.dot(up)).try_normalize().unwrap_or_else(|| up.any_orthonormal_vector());
                Some(vi_machines::basis_rotation(up, flat))
            }
            _ => None,
        };
    }

    pub(crate) fn rail_mode_label(&self) -> &'static str {
        use vi_machines::rail_geometry::RailMode;
        match self.rail_mode {
            RailMode::Auto => "авто",
            RailMode::Straight => "прямая",
            RailMode::Corner => "поворот",
        }
    }

    /// R: one building per click, or a row between two clicks. Half-made rows are dropped.
    /// `false` when the selected building has no choice to make.
    pub fn toggle_build_mode(&mut self) -> bool {
        if self.tool == Tool::Rail(RailTool::Track) {
            use vi_machines::rail_geometry::RailMode;
            self.rail_mode = match self.rail_mode { RailMode::Auto => RailMode::Straight, RailMode::Straight | RailMode::Corner => RailMode::Auto };
            self.message = Some(format!("Рельс · {}", self.rail_mode_label()));
            return true;
        }
        let Tool::Build(kind) = self.tool else { return false };
        if !supports_row(kind) {
            return false;
        }
        self.build_mode = self.build_mode.toggled();
        self.line_start = None;
        self.message = Some(format!("Build mode: {}", self.build_mode.label()));
        true
    }

    /// The selected building can be laid in a row.
    pub fn supports_modes(&self) -> bool {
        matches!(self.tool, Tool::Rail(RailTool::Track)) || matches!(self.tool, Tool::Build(kind) if supports_row(kind))
    }

    /// Rows are laid out in this mode for the selected building.
    fn row_mode(&self, kind: MachineKind) -> bool {
        self.build_mode == BuildMode::Row && supports_row(kind)
    }

    /// The default placement length for the selected building.
    fn length_m(&self, kind: MachineKind) -> f32 {
        kind.default_length_m()
    }

    /// Averaged ground used by the hologram checks; `None` until building has been on for a tick.
    pub fn surface(&self) -> Option<&BuildSurface> {
        self.surface.as_ref()
    }

    /// Samples the ground when building turns on and again only when the player walks so far that
    /// the aim leaves the sampled ball; it is dropped as soon as building turns off.
    fn refresh_surface(&mut self, world: &VoxelWorld, machines: &MachineSystem, eye: Vec3, hit: Option<&RayHit>) {
        if !matches!(self.tool, Tool::Build(_)) {
            self.surface = None;
            return;
        }
        let aim = hit.map_or(eye, |hit| hit.point);
        if self.surface.is_some_and(|surface| surface.covers(eye) && surface.covers(aim)) {
            return;
        }
        // The ball reaches a little beyond the farthest point the player can aim at.
        let radius = (BUILD_REACH_M + BUILD_SURFACE_MARGIN_M) / self.voxel_m;
        self.surface = machines.sample_build_surface(world, eye, radius);
    }

    /// Fraction of the backpack's per-material limit used by its fullest resource, 0..1.
    pub fn backpack_fill(&self) -> f32 {
        self.backpack.values().copied().max().unwrap_or(0) as f32 / self.sizes.backpack.max(1) as f32
    }

    /// Rotate around local gravity only; old saved pitch and roll are discarded.
    pub fn rotate(&mut self, axis: RotateAxis, direction: f32, fine: bool, on_grid: bool) {
        self.adjust = yaw_only(self.adjust);
        if axis != RotateAxis::Yaw { return; }
        let foundation = self.tool == Tool::Build(MachineKind::Platform);
        let step = match (foundation, on_grid, fine) {
            (_, _, true) => ROTATE_FINE_STEP_DEG,
            (true, _, false) => FOUNDATION_ROTATE_STEP_DEG,
            (false, true, false) => 90.0,
            (false, false, false) => ROTATE_STEP_DEG,
        };
        let angle = direction * step.to_radians();
        self.adjust = rotate_local(self.adjust, RotateAxis::Yaw, angle);
        self.pose.turn_held(angle);
    }

    /// Back to the gravity-aligned default orientation.
    pub fn reset_rotation(&mut self) {
        self.adjust = Quat::IDENTITY;
        self.pose.drill_steps = 0;
    }

    pub fn tilt_drill(&mut self, steps: i32) {
        self.pose.drill_steps = i32::from(self.pose.drill_steps).saturating_add(steps).clamp(-9, 9) as i8;
    }

    pub fn drill_degrees(&self) -> f32 {
        45.0 + 5.0 * f32::from(self.pose.drill_steps.clamp(-9, 9))
    }

    /// Player rotation as (yaw, pitch, roll) degrees, for the HUD.
    pub fn adjust_degrees(&self) -> Vec3 {
        let (yaw, pitch, roll) = yaw_only(self.adjust).to_euler(glam::EulerRot::YXZ);
        Vec3::new(yaw, pitch, roll) * (180.0 / std::f32::consts::PI)
    }

    /// Row the build tool would make now: from the dragged-out first block towards the
    /// crosshair, or the single block under the crosshair.
    pub fn build_line(&self, world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<LineSpec> {
        self.build_plan(world, machines, hit, eye, look).map(|plan| plan.line)
    }

    /// A grid under the current aim can align the whole row after the drag has started.
    /// This is a preview calculation: the original free anchor remains available on aim-away.
    ///
    /// Order: raycast hit (given), aim point and local vertical, grid or building snap,
    /// rotation, autolift, manual offset. Clearance is judged by the caller on the result.
    pub fn build_plan(&self, world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<BuildPlan> {
        let Tool::Build(kind) = self.tool else { return None };
        hit?;
        let length_m = self.length_m(kind);
        let mut aim = aim_building(world, kind, length_m, hit, eye, look, self.pose.heading, self.adjust);
        let mut snapped_to_building = false;
        if self.grid_align {
            let (horizontal, vertical) = grid_steps_m(kind);
            let (horizontal, vertical) = (horizontal / self.voxel_m, vertical / self.voxel_m);
            // The grid belongs to the surface, not to the building: only a started row turns it.
            let grid = vi_machines::gravity_rotation(world.up_at(aim.origin), Vec3::Z, std::f32::consts::FRAC_PI_2);
            let started = self.line_start.filter(|start| start.kind == kind);
            let frame = started.map_or(grid, |start| start.rotation);
            let local = frame.inverse() * (aim.origin - world.center());
            aim.origin = world.center() + frame * snap_to_grid(local, horizontal, vertical);
            aim.rotation = started.map_or(grid * yaw_only(self.adjust), |start| start.rotation);
            aim.grid_aligned = true;
        }
        if kind == MachineKind::Platform {
            if let Some(slot) = hit.and_then(|h| machines.platform_aim(world, h.cell, h.point, h.normal)) {
                aim.origin = slot.origin;
                aim.rotation = slot.rotation;
                aim.grid_aligned = true;
                snapped_to_building = true;
            }
        }

        let line = match self.line_start.filter(|start| start.kind == kind && supports_row(kind)) {
            Some(start) if aim.grid_aligned => line_aligned_to(start, length_m, aim),
            Some(start) => line_to(start, length_m, eye, look),
            None => LineSpec {
                kind,
                origin: aim.origin,
                rotation: aim.rotation,
                step: IVec3::ZERO,
                count: 1,
                height_m: length_m,
            },
        };
        let mut line = line;
        let held = self.pose.held.filter(|_| self.line_start.is_none());
        if let Some(held) = held {
            line.origin = held.origin;
            line.rotation = held.rotation;
        }
        // Resting on a building or fixed by hand, the height is the player's call. Foundations are
        // never lifted: they level the ground and reach it with their legs.
        let autolift = held.is_none() && !snapped_to_building && !matches!(kind, MachineKind::Platform | MachineKind::TunnelDrill);
        let mut lift_m = 0.0;
        if autolift {
            lift_m = self.lift_for(world, machines, &line);
            if self.grid_align {
                lift_m = lift_on_grid(lift_m, grid_steps_m(kind).1);
            }
            line.origin += line.rotation * Vec3::Y * (lift_m / self.voxel_m);
        }
        if held.is_none() && self.pose.height_m != 0.0 {
            line.origin += line.rotation * Vec3::Y * (self.pose.height_m / self.voxel_m);
        }
        if kind == MachineKind::TunnelDrill {
            // Pivot about the lower cutting edge. The rest of the hull extends back into air.
            line.rotation *= Quat::from_rotation_x(-self.drill_degrees().to_radians());
            line.origin += line.rotation * Vec3::Z * (kind.size_m(length_m).z * 0.5 / self.voxel_m);
        }
        let in_air = held.is_none() && hit.is_none();
        Some(BuildPlan {
            line,
            grid_aligned: aim.grid_aligned,
            snapped_to_building,
            lift_m,
            #[cfg(test)]
            autolift,
            held: held.is_some(),
            in_air,
        })
    }

    /// Lift against the local ground: a regional average can cross cliffs and float above it.
    fn lift_for(&self, world: &VoxelWorld, machines: &MachineSystem, line: &LineSpec) -> f32 {
        machines.line_lift_m(world, line)
    }

    /// H: freeze the hologram at the pose it shows now, or release it.
    pub fn toggle_hold(&mut self, shown: Option<&BuildPlan>) {
        let Some(plan) = shown else { return };
        let mut held = HeldPose { origin: plan.line.origin, rotation: plan.line.rotation };
        if plan.line.kind == MachineKind::TunnelDrill {
            // Store the entrance frame so yaw and inclination still pivot about the same point.
            held.origin -= held.rotation * Vec3::Z * (plan.line.kind.size_m(plan.line.height_m).z * 0.5 / self.voxel_m);
            held.rotation *= Quat::from_rotation_x(self.drill_degrees().to_radians());
        }
        self.pose.toggle_hold(held);
        self.pose.kind = Some(plan.line.kind);
        self.message = Some(match (self.pose.is_held(), plan.line.kind) {
            (false, _) => "Hologram released",
            (true, MachineKind::Platform) => "Hologram held: arrows move it",
            _ => "Hologram held: arrows move it, Page Up/Down change its height",
        }.into());
    }

    /// Page Up / Page Down; `fine` (Ctrl) halves the step.
    pub fn nudge_height(&mut self, direction: f32, fine: bool) {
        if let Tool::Build(kind) = self.tool {
            if kind == MachineKind::Platform { return; }
            if direction > 0.0 {
                self.message = Some("Buildings stand on the ground or a foundation and cannot be raised".into());
                return;
            }
            self.pose.kind = Some(kind);
            self.pose.nudge_height(direction, fine, self.voxel_m);
        }
    }

    /// Arrow keys on a held hologram, towards `direction` in world space. `false` if not held.
    pub fn nudge_held(&mut self, direction: Vec3) -> bool {
        matches!(self.tool, Tool::Build(_)) && self.pose.nudge_horizontal(direction, self.voxel_m)
    }

    /// Build tool for one tick. A click builds one building; in row mode the first click picks the
    /// row's first building and the second one its end. RMB cancels.

    #[allow(clippy::too_many_arguments)]
    fn build(&mut self, world: &mut VoxelWorld, machines: &mut MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, input: ToolInput, kind: MachineKind) {
        if self.line_start.is_some_and(|start| start.kind != kind) {
            self.line_start = None;
        }
        if input.secondary_pressed && self.line_start.take().is_some() {
            self.message = Some("Row cancelled".into());
            return;
        }

        if !input.primary_pressed {
            return;
        }
        let Some(plan) = self.build_plan(world, machines, hit, eye, look) else { return };
        if plan.in_air {
            self.message = Some(IN_AIR_MESSAGE.into());
            return;
        }
        if self.row_mode(kind) && self.line_start.is_none() {
            self.line_start = Some(LineStart { kind, origin: plan.line.origin, rotation: plan.line.rotation });
            self.message = Some("Row start set: aim at the last building and click. RMB cancels".into());
            return;
        }
        self.line_start = None;
        let spec = plan.line;
        // The plan already clears local voxels; place exactly the previewed collider.
        let (built, refused) = machines.place_line_exact(world, &spec);
        self.report_build(kind, built.len(), refused);
    }

    fn report_build(&mut self, kind: MachineKind, built: usize, refused: Option<PlaceError>) {
        let why = |e: PlaceError| match e {
            PlaceError::OutOfWorld => "outside the build limit",
            PlaceError::Overlap => "overlaps a building",
            PlaceError::TooMuchTerrain => "more than 30% of it would sink into the terrain",
            PlaceError::TooMuchAir => "more than half of its base would hang in the air",
            PlaceError::Locked => "building is locked: research it at the research table",
            PlaceError::InsufficientCredits => "not enough credits",
            PlaceError::NoFoundation => "no solid rock or foundation beneath the foundation",
            PlaceError::OnFoundation => "drills stand on the moon's surface, not on a foundation",
        };
        let name = kind.display_name();
        self.message = Some(match (built, refused) {
            (0, Some(e)) => format!("Cannot build here: {}", why(e)),
            (1, None) => format!("Built {name}"),
            (n, None) => format!("Built {n} x {name}"),
            (n, Some(e)) => format!("Built {n} x {name}; the rest {}", why(e)),
        });
    }

    /// Applies the active tool for one simulation tick (`dt` seconds).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        world: &mut VoxelWorld,
        machines: &mut MachineSystem,
        hit: Option<RayHit>,
        eye: Vec3,
        look: Vec3,
        input: ToolInput,
        dt: f32,
    ) {
        self.apply_tick(world, machines, hit, eye, look, input, dt, true);
    }

    /// A disconnected actor no longer supplies input or collision shapes.
    /// Preserve its inventory/cargo, release held world matter at its current
    /// position and continue already launched objects and pending intake.
    /// Never finish a not-yet-released throw or produce another swing.
    pub(crate) fn step_disconnected(&mut self, world: &mut VoxelWorld, machines: &mut MachineSystem, dt: f32) {
        self.blast_events.clear();
        self.recoil_m_s = Vec3::ZERO;
        if let Some(id) = self.held_fragment.take() {
            if let Some(fragment) = world.fragments_mut().iter_mut().find(|f| f.id == id) {
                fragment.held = false;
                fragment.wake();
            }
            world.touch_fragments();
            self.restore_stowed();
        }
        self.swing = None;
        self.shovel_pour = None;
        self.shovel_pour_queued = false;
        self.throw = None;
        self.throw_tool = None;
        self.blowing = false;
        self.vacuum_carry = 0.0;
        self.step_dynamite(world, machines, dt);
        self.step_light_cubes(world, machines, dt);
        self.advance_pending();
        self.retry_loose(world);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_tick(
        &mut self,
        world: &mut VoxelWorld,
        machines: &mut MachineSystem,
        hit: Option<RayHit>,
        eye: Vec3,
        look: Vec3,
        input: ToolInput,
        dt: f32,
        advance_light_cubes: bool,
    ) {
        self.blast_events.clear();
        self.recoil_m_s = Vec3::ZERO;
        self.update_carry(world, eye, look, input.carry);
        self.cooldown = self.cooldown.saturating_sub(1);
        self.pickaxe_cooldown = self.pickaxe_cooldown.saturating_sub(1);
        self.vacuum_eject.cooldown = self.vacuum_eject.cooldown.saturating_sub(1);
        // Thrown sticks burn down whatever the player holds now.
        self.step_dynamite(world, machines, dt);
        if advance_light_cubes {
            self.step_light_cubes(world, machines, dt);
        }
        // After the sticks move, so a new one is not stepped on the tick it appears.
        self.step_throw(world, eye, look);
        self.advance_pending();
        self.retry_loose(world);
        if self.tool != Tool::Shovel {
            self.shovel_pour = None;
            self.shovel_pour_queued = false;
        }
        let pouring = self.shovel_pour.is_some() || (!input.primary && (input.secondary || input.secondary_pressed));
        self.update_muzzle(world, hit.as_ref(), eye, look, input.anchor, pouring);
        self.refresh_surface(world, machines, eye, hit.as_ref());
        if let Some(id) = input.remove {
            self.line_start = None;
            if machines.remove_by_id_with_salvage(world, id, &mut self.backpack) {
                self.message = Some("Постройка убрана".into());
            } else {
                self.message = Some("Сначала выгрузите ресурсы из постройки и вагонеток".into());
            }
            return;
        }
        if !matches!(self.tool, Tool::Build(_)) {
            self.line_start = None;
        }
        if !matches!(self.tool, Tool::Rail(RailTool::Track | RailTool::Corner)) {
            self.rail_start = None;
        }
        if self.tool != Tool::Build(MachineKind::Platform) {
        }

        if self.pose.kind.is_some() && self.tool != Tool::Build(self.pose.kind.unwrap_or(MachineKind::Platform)) {
            self.pose.reset();
        }
        if !self.pours() {
            self.blowing = false;
        }
        if self.tool != Tool::Shovel {
            self.swing = None;
        }
        if self.tool != Tool::Shovel && !self.intake_available() && (input.primary || (!input.secondary && !input.secondary_pressed)) {
            // Finish arrivals, but do not start another scoop or run a full vacuum.
            self.swing = None;
            self.blowing = false;
            self.vacuum_carry = 0.0;
            return;
        }
        match self.tool {
            Tool::DrillVacuum => {
                let beam = self.beam();
                let secondary = input.secondary || input.secondary_pressed;
                self.blowing = !input.primary && secondary;
                if input.primary {
                    self.drill_vacuum(world, hit.as_ref(), eye, look, dt);
                } else if secondary {
                    self.blow(world, beam, false, input.player_capsule);
                } else { self.vacuum_carry = 0.0; }
                return;
            }
            Tool::Vacuum => {
                let beam = self.beam();
                // A click shorter than a tick arrives as a press with the button already up.
                let secondary = input.secondary || input.secondary_pressed;
                self.blowing = !input.primary && secondary;
                if input.primary {
                    self.collect(world, beam, false);
                } else if secondary {
                    self.blow(world, beam, false, input.player_capsule);
                } else {
                    self.vacuum_carry = 0.0;
                }
                return;
            }
            Tool::Shovel => {
                let mut beam = self.beam();
                if input.secondary_pressed && (self.swing.is_some() || self.shovel_pour.is_some()
                    || self.shovel_total() > 0 || self.shovel_reserved > 0)
                {
                    self.shovel_pour_queued = true;
                }
                if let Some(tick) = self.shovel_pour {
                    let tick = tick + 1;
                    self.shovel_pour = (tick < SHOVEL_POUR_TICKS).then_some(tick);
                    if tick == SHOVEL_RELEASE_TICK {
                        let up = world.up_at(self.muzzle.0);
                        let tangent = (look - up * look.dot(up)).normalize_or(up.any_orthonormal_vector());
                        // Keep the actual release low even if the player aims into the ground.
                        self.muzzle.1 = (tangent + up * 0.1).normalize_or_zero();
                        self.blow(world, beam, true, input.player_capsule);
                    }
                }
                let wants_pour = self.shovel_pour_queued || input.secondary;
                if self.shovel_pour.is_none() && self.swing.is_none() && wants_pour && self.shovel_total() > 0 {
                    self.shovel_pour = Some(0);
                    self.shovel_pour_queued = false;
                }
                self.blowing = self.shovel_pour.is_some();
                if self.blowing {
                    return;
                }
                // A click commits the whole scoop, including grains still flying to the blade.
                let can_scoop = self.intake_available();
                let start_scoop = !wants_pour && can_scoop && (input.primary || input.primary_pressed);
                self.advance_swing(start_scoop, SHOVEL_CYCLE_TICKS);
                if self.swing.is_none() && self.shovel_reserved == 0 && self.shovel_total() == 0 {
                    self.shovel_pour_queued = false;
                }
                if self.swing.is_some_and(|t| SHOVEL_SCOOP_TICKS.contains(&t)) {
                    let tick = self.swing.unwrap() - SHOVEL_SCOOP_TICKS.start;
                    let ticks = SHOVEL_SCOOP_TICKS.len() as u32;
                    let portion = vi_machines::progression::SHOVEL_PORTIONS[(self.campaign.shovel.clamp(1, 4) - 1) as usize];
                    beam.per_tick = ((tick + 1) * portion / ticks - tick * portion / ticks) as f32;
                    self.vacuum_carry = 0.0;
                    self.collect(world, beam, true);
                } else {
                    self.vacuum_carry = 0.0;
                }
                return;
            }
            Tool::Pickaxe => {
                if self.pickaxe_cooldown == 0 && (input.primary || input.primary_pressed) {
                    self.pickaxe_cooldown = PICKAXE_CYCLE_TICKS;
                    self.pickaxe_blow(world, hit.as_ref(), eye, look);
                }
                return;
            }
            Tool::Dynamite => {
                // A click starts the throw; a click during one is ignored.
                if input.primary_pressed && self.cooldown == 0 && self.throw.is_none() {
                    if self.dynamites.len() >= DYNAMITE_MAX {
                        self.message = Some(format!("{DYNAMITE_MAX} sticks are already burning"));
                    } else {
                        self.throw = Some(0);
                        self.throw_tool = Some(Tool::Dynamite);
                    }
                }
                return;
            }
            Tool::LightCube => {
                if input.primary_pressed && self.cooldown == 0 && self.throw.is_none() {
                    if self.light_cubes.len() >= 64 { self.message = Some("Too many light cubes".into()); }
                    else { self.throw = Some(0); self.throw_tool = Some(Tool::LightCube); }
                }
                return;
            }
            Tool::Rail(kind) => {
                crate::rail_build::apply(self, world, machines, hit.as_ref(), eye, look, input, kind);
                return;
            }
            // Building needs no hit: blocks can go up in the air.
            Tool::Build(kind) => {
                self.build(world, machines, hit.as_ref(), eye, look, input, kind);
                return;
            }
            _ => {}
        }
        if self.tool == Tool::HandDrill && input.primary {
            self.drill(world, hit.as_ref(), eye, look, dt);
        }
    }

    /// Fragment in hand, if any.
    pub fn held_fragment(&self) -> Option<u64> {
        self.held_fragment
    }

    /// E: takes the aimed fragment or puts the carried one down; otherwise keeps the carried one
    /// in front of the eye. Runs before the tool so the hands are never empty-handed in mid-air.
    fn update_carry(&mut self, world: &mut VoxelWorld, eye: Vec3, look: Vec3, toggle: bool) {
        let look = look.normalize_or(Vec3::Z);
        if let Some(id) = self.held_fragment {
            let Some(index) = world.fragment_index(id) else {
                self.held_fragment = None;
                self.restore_stowed();
                return;
            };
            let voxel_m = world.body().voxel_m();
            let f = &mut world.fragments_mut()[index];
            if self.tool != Tool::Empty {
                // A tool was chosen while carrying: the piece is let go where it is.
                f.held = false;
                f.wake();
                f.velocity = Vec3::ZERO;
                self.held_fragment = None;
                self.stowed_tool = None;
            } else if toggle {
                f.held = false;
                f.wake();
                f.velocity = look * (CARRY_THROW_M_S / voxel_m);
                self.held_fragment = None;
                self.restore_stowed();
            } else {
                // The near edge stays a fixed gap from the eye, whatever the piece's size.
                f.position = eye + look * (CARRY_GAP_M / voxel_m + f.shape.radius);
                f.previous = (f.position, f.rotation);
                f.velocity = Vec3::ZERO;
                f.angular_velocity = Vec3::ZERO;
            }
            world.touch_fragments();
            return;
        }
        if !toggle { return; }
        let Some(hit) = vi_physics::fragments::raycast_fragments(world, eye, look, carry_reach_voxels()) else { return };
        let f = &mut world.fragments_mut()[hit.index];
        if f.shape.count > CARRY_MAX_VOXELS {
            self.message = Some("Too heavy to lift".into());
            return;
        }
        f.held = true;
        f.sleeping = false;
        self.held_fragment = Some(hit.id);
        // Both hands are on the rock: the tool or building tool is put away.
        if self.tool != Tool::Empty { self.stowed_tool = Some(self.tool); }
        self.tool = Tool::Empty;
        self.swing = None;
        self.blowing = false;
        self.vacuum_carry = 0.0;
        self.line_start = None;
        self.rail_start = None;
        self.pose.reset();
        world.touch_fragments();
    }

    fn restore_stowed(&mut self) {
        if let Some(tool) = self.stowed_tool.take() {
            if self.tool == Tool::Empty { self.tool = tool; }
        }
    }

    /// Nearest target of a rock tool within reach: the static world or a loose fragment.
    fn rock_target(&self, world: &VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<RockTarget> {
        let reach = PICKAXE_REACH_M / self.voxel_m;
        let ground = hit.filter(|h| self.in_reach(h.distance)).copied();
        let limit = ground.map_or(reach, |h| h.distance);
        if let Some(f) = vi_physics::fragments::raycast_fragments(world, eye, look, limit) {
            return Some(RockTarget::Fragment(f));
        }
        ground.map(RockTarget::Ground)
    }

    /// One pickaxe blow at the impact tick of the swing: cracks the rock, breaks off chunks and
    /// spills sand from the cracks, see `vi_physics::fracture`.
    fn pickaxe_blow(&mut self, world: &mut VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3) {
        let Some(target) = self.rock_target(world, hit, eye, look) else { return };
        self.tool_contact_count += 1;
        self.tool_contact_kind = Tool::Pickaxe;
        self.blows = self.blows.wrapping_add(1);
        let (cell, point, normal) = match target {
            RockTarget::Ground(h) => (h.cell, h.point, h.normal.as_vec3()),
            RockTarget::Fragment(f) => (f.point.floor().as_ivec3(), f.point, f.normal),
        };
        let material = match target {
            RockTarget::Ground(h) => h.material,
            RockTarget::Fragment(_) => world.get(cell),
        };
        self.last_tool_contact = Some(ToolContact { point, normal, material });
        let event = ImpactEvent {
            cell,
            point,
            direction: (-normal * 0.6 + look.normalize_or(Vec3::NEG_Y) * 0.4).normalize_or(look),
            energy: self.pickaxe_energy,
            radius: self.sizes.pickaxe_radius as f32,
            tool: PICKAXE_TOOL_ID,
            seed: self.blows,
            max_hardness: mining_hardness(self.campaign.pickaxe),
            chip_speed_m_s: PICKAXE_CHIP_SPEED_M_S,
        };
        let out = match target {
            RockTarget::Ground(_) => vi_machines::pick(world, &event),
            RockTarget::Fragment(f) => vi_physics::fracture::split_fragment(world, f.index, &event, Default::default()),
        };
        if out.too_hard && out.broken() == 0 && out.fragments.is_empty() {
            self.message = Some("Too hard for the pickaxe: upgrade your tool".into());
        }
    }

    /// One tick of the hand drill: bores the wide spot under the crosshair into sand.
    fn drill(&mut self, world: &mut VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3, dt: f32) {
        let Some(target) = self.rock_target(world, hit, eye, look) else { return };
        match target {
            RockTarget::Ground(hit) => {
                let spec = BoreSpec {
                    radius: self.sizes.drill_radius,
                    depth: self.sizes.drill_depth,
                    max_voxels: DRILL_MAX_VOXELS_PER_TICK,
                    max_grains: DRILL_MAX_GRAINS_PER_TICK,
                    chip_speed_m_s: HAND_DRILL_CHIP_SPEED_M_S,
                };
                let axis = (hit.point - eye).normalize_or(look);
                let out = self.hand_drill.bore(world, eye, hit.point, axis, &spec, dt);
                if out.too_hard && out.broken == 0 {
                    self.message = Some("Too hard for the hand drill: upgrade your tool".into());
                }
            }
            RockTarget::Fragment(f) => {
                // A loose rock under the bit is ground with the drill's work for this tick.
                let event = ImpactEvent {
                    cell: f.point.floor().as_ivec3(),
                    point: f.point,
                    direction: look.normalize_or(Vec3::NEG_Y),
                    energy: self.hand_drill.power * dt,
                    radius: self.sizes.drill_radius,
                    tool: 2,
                    seed: self.blows,
                    max_hardness: self.hand_drill.max_hardness,
                    chip_speed_m_s: HAND_DRILL_CHIP_SPEED_M_S,
                };
                vi_physics::fracture::grind_fragment(world, f.index, &event);
            }
        }
    }

    /// Drill and vacuum in one bounded operation. Solid cuttings go directly
    /// to reserved intake cargo; loose terrain uses the unchanged vacuum path.
    fn drill_vacuum(&mut self, world: &mut VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3, dt: f32) {
        let beam = self.beam();
        let target = self.rock_target(world, hit, eye, look);
        if !matches!(target, Some(RockTarget::Ground(h))
            if world.materials().get(world.get(h.cell)).state == vi_core::MaterialState::Solid)
            && !matches!(target, Some(RockTarget::Fragment(_))) {
            self.collect(world, beam, false);
            return;
        }
        self.vacuum_carry += beam.per_tick;
        let budget = (self.vacuum_carry as usize).min(DRILL_MAX_VOXELS_PER_TICK);
        if budget == 0 { return; }
        let Some(target) = target else { return };
        let mut captured = Vec::new();
        match target {
            RockTarget::Ground(h) => {
                let product = world.materials().get(world.get(h.cell)).fracture_product;
                if self.carry_room(CarrySlot::Backpack, product) == 0 {
                    self.vacuum_carry = 0.0;
                    self.message = Some("No room for cuttings in the backpack".into());
                    return;
                }
                // Plan per-resource reservations before removing any voxel, then
                // commit them only for the cuttings the drill actually removed.
                let backpack = &self.backpack;
                let reserved = &self.reserved;
                let capacity = self.sizes.backpack;
                let mixed = self.campaign.backpack > 0;
                let mut locked = backpack.keys().next().copied().or_else(|| reserved.keys().next().copied());
                let mut planned = BTreeMap::<MaterialId, u32>::new();
                let accepts = |material: MaterialId| {
                    let used = backpack.get(&material).copied().unwrap_or(0)
                        .saturating_add(reserved.get(&material).copied().unwrap_or(0))
                        .saturating_add(planned.get(&material).copied().unwrap_or(0));
                    if used >= capacity || (!mixed && locked.is_some_and(|m| m != material)) { return false; }
                    if !mixed { locked = Some(material); }
                    *planned.entry(material).or_default() += 1;
                    true
                };
                let spec = BoreSpec { radius: self.sizes.drill_radius, depth: self.sizes.drill_depth,
                    max_voxels: budget, max_grains: DRILL_MAX_GRAINS_PER_TICK, chip_speed_m_s: HAND_DRILL_CHIP_SPEED_M_S };
                let (out, cuttings) = self.hand_drill.bore_to_intake(world, eye, h.point,
                    (h.point - eye).normalize_or(look), &spec, dt, accepts);
                for (cell, material) in cuttings {
                    if self.reserve(material, false) {
                        captured.push((cell.as_vec3() + Vec3::splat(0.5), material));
                    } else {
                        // Defensive fallback: retain the exact cuttings on the moon.
                        world.set(cell, material);
                    }
                }
                if out.too_hard && out.broken == 0 { self.message = Some("Too hard for the drill vacuum".into()); }
                else if captured.is_empty() && planned.is_empty() { self.message = Some("No room for cuttings in the backpack".into()); }
            }
            RockTarget::Fragment(f) => {
                // Respect the fragment grinder's usual strength and work. Limit
                // its crush energy to the capacity for its actual fracture product.
                let Some(fragment) = world.fragments().get(f.index) else { self.vacuum_carry = 0.0; return; };
                let material = fragment.shape.cells.iter().copied().find(|&m| m != AIR).unwrap_or(AIR);
                let source = world.materials().get(material);
                let product = source.fracture_product;
                let room = self.carry_room(CarrySlot::Backpack, product).min(budget as u32);
                if room != 0 && world.materials().is_granular(product) {
                    let event = ImpactEvent { cell: f.point.floor().as_ivec3(), point: f.point,
                        direction: look.normalize_or(Vec3::NEG_Y),
                        energy: (self.hand_drill.power * dt).min(room as f32 * source.hardness.max(0.05)),
                        radius: self.sizes.drill_radius, tool: 2, seed: self.blows,
                        max_hardness: self.hand_drill.max_hardness, chip_speed_m_s: HAND_DRILL_CHIP_SPEED_M_S };
                    let out = vi_physics::fracture::grind_fragment(world, f.index, &event);
                    if out.too_hard { self.message = Some("Too hard for the drill vacuum".into()); }
                    let radius = self.sizes.drill_radius + self.sizes.drill_depth + 1.0;
                    captured = world.catch_grains_matching(budget, |position, material| {
                        position.distance_squared(f.point) <= radius * radius && self.reserve(material, false)
                    });
                }
            }
        }
        let count = captured.len();
        let stride = count.div_ceil(VACUUM_PARTICLES_PER_TICK).max(1);
        let origin = self.muzzle.0;
        for (i, (from, material)) in captured.into_iter().enumerate() {
            let duration = ((origin - from).length() / self.sizes.vacuum_grain_speed).ceil().clamp(2.0, 24.0) as u16;
            self.pending.push(Pending { material, age: 0, duration, to_shovel: false });
            if i % stride == 0 { world.fly_intake(from - Vec3::splat(0.5), origin - Vec3::splat(0.5), material, duration); }
        }
        self.vacuum_carry = (self.vacuum_carry - count as f32).min(1.0);
    }

    /// Working end of the held tool this tick: its position (voxels) and the direction to the
    /// aim point. The position follows the tool model, swing included; without a model frame
    /// (scripted ticks) the tool is taken to sit just ahead of the eye.
    fn update_muzzle(&mut self, world: &VoxelWorld, hit: Option<&RayHit>, eye: Vec3, look: Vec3, anchor: Option<Basis>, pouring: bool) {
        let look = look.normalize_or(Vec3::Z);
        let ahead = eye + look * self.sizes.vacuum_eject_offset;
        let position = match anchor {
            Some(basis) => basis.point(tool_model::working_point(self.tool, self.tool_level(self.tool))),
            None => ahead,
        };
        // Crouching can sink the tool model into the ground; a mouth inside rock would stop the
        // beam at its first slice, so the tool then works from just ahead of the eye.
        let usable = |p: Vec3| open_path(world, eye, p) && (!pouring || world.get(p.floor().as_ivec3()) == AIR);
        // A blocked shovel blade may not teleport its cargo to the eye.
        // Intake and the vacuum retain the existing obstruction fallback.
        let position = if pouring && anchor.is_some() && self.tool == Tool::Shovel {
            position
        } else if usable(position) {
            position
        } else if usable(ahead) {
            ahead
        } else {
            eye
        };
        let aim = hit.map_or(eye + look * (AIM_FAR_M / self.voxel_m), |h| h.point);
        let mut direction = (aim - position).normalize_or(look);
        if direction.dot(look) < 0.2 {
            direction = look;
        }
        self.muzzle = (position, direction);
        self.aim = hit.map(|h| (h.point, h.distance));
        self.aim_target = aim;
    }

    /// Level I..IV of a hand tool.
    pub fn tool_level(&self, tool: Tool) -> u8 {
        let level = match tool {
            Tool::Shovel => self.campaign.shovel,
            Tool::Pickaxe => self.campaign.pickaxe,
            Tool::Vacuum => self.campaign.vacuum,
            Tool::HandDrill => self.campaign.drill,
            Tool::DrillVacuum => 4,
            Tool::Dynamite => self.campaign.dynamite,
            Tool::LightCube => self.campaign.light_cube,
            _ => 1,
        };
        level.clamp(1, 4)
    }

    /// Level I..IV of the backpack, 0 before the vacuum hands it out.
    pub fn backpack_level(&self) -> u8 {
        self.campaign.backpack
    }

    /// Whether the vacuum has been handed out; its intake lands in the backpack.
    pub fn vacuum_unlocked(&self) -> bool {
        self.campaign.vacuum > 0
    }

    /// Voxels on the shovel blade.
    pub fn shovel_total(&self) -> u32 {
        self.shovel_load.values().sum()
    }

    /// Voxels the shovel holds or is about to receive.
    pub fn shovel_capacity(&self) -> u32 {
        self.shovel_capacity
    }

    /// The blade holds matter or has some on its way: the loaded pose starts with the scoop, not
    /// when the last grain lands.
    pub fn shovel_loaded(&self) -> bool {
        self.shovel_total() > 0 || self.shovel_reserved > 0 || self.pending.iter().any(|p| p.to_shovel)
    }

    /// Material that dominates the blade's portion and how full the blade is, 0..1.
    pub fn shovel_payload(&self) -> Option<(MaterialId, f32)> {
        let (&material, _) = self.shovel_load.iter().max_by_key(|(_, &n)| n)?;
        Some((material, self.shovel_total() as f32 / self.shovel_capacity.max(1) as f32))
    }

    /// Includes matter in flight, so a promised final voxel already stops the motor.
    pub fn blowing(&self) -> bool { self.blowing }

    pub fn intake_available(&self) -> bool {
        match self.tool {
            Tool::Shovel => self.shovel_total() + self.shovel_reserved < self.shovel_capacity,
            // The combined tool checks room for the actual fracture product, not
            // the selected pour material (which can be an unrelated full slot).
            Tool::DrillVacuum => self.campaign.drill_vacuum && (self.campaign.backpack > 0
                || self.selected_material().or_else(|| self.reserved.keys().next().copied()).is_none_or(|m| self.has_room(m, false))),
            Tool::Vacuum => {
                let material = self.selected_material().or_else(|| self.reserved.keys().next().copied());
                material.is_none_or(|m| self.has_room(m, false))
            }
            _ => true,
        }
    }

    /// Room left for one more voxel of `material` in the tool that is collecting.
    fn has_room(&self, material: MaterialId, to_shovel: bool) -> bool {
        if to_shovel {
            let locked = self.shovel_load.keys().next().copied().or_else(|| self.pending.iter().find(|p| p.to_shovel).map(|p| p.material));
            locked.is_none_or(|m| m == material)
                && self.shovel_total() + self.shovel_reserved < self.shovel_capacity
        } else {
            let held = self.backpack.get(&material).copied().unwrap_or(0) + self.reserved.get(&material).copied().unwrap_or(0);
            let locked = self.backpack.keys().next().copied().or_else(|| self.reserved.keys().next().copied());
            (self.campaign.backpack > 0 || locked.is_none_or(|m| m == material)) && held < self.sizes.backpack
        }
    }

    /// Promises room for a voxel that is about to fly to the tool.
    fn reserve(&mut self, material: MaterialId, to_shovel: bool) -> bool {
        if !self.has_room(material, to_shovel) {
            return false;
        }
        if to_shovel {
            self.shovel_reserved += 1;
        } else {
            *self.reserved.entry(material).or_insert(0) += 1;
        }
        true
    }

    /// Ages the voxels in transit; those that arrive are credited to the tool now.
    fn advance_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let Self { pending, backpack, reserved, shovel_load, shovel_reserved, .. } = self;
        pending.retain_mut(|p| {
            p.age += 1;
            if p.age < p.duration {
                return true;
            }
            if p.to_shovel {
                *shovel_load.entry(p.material).or_insert(0) += 1;
                *shovel_reserved = shovel_reserved.saturating_sub(1);
            } else {
                *backpack.entry(p.material).or_insert(0) += 1;
                if let Some(count) = reserved.get_mut(&p.material) {
                    *count -= 1;
                    if *count == 0 {
                        reserved.remove(&p.material);
                    }
                }
            }
            false
        });
    }

    /// A save cannot retain the transient visual intake queue. Deliver all
    /// already-reserved cargo exactly once; the cells were removed before flight.
    pub(crate) fn finish_intake_for_save(&mut self) {
        for p in &mut self.pending { p.age = p.duration.saturating_sub(1); }
        self.advance_pending();
    }

    /// Releases up to a bounded batch of queued voxels; occupied spawn cells stay queued.
    fn retry_loose(&mut self, world: &mut VoxelWorld) {
        if self.loose.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.loose);
        let batch_len = pending.len().min(TOOL_UNLOAD_VOXELS_PER_TICK);
        let batch: Vec<_> = pending.drain(..batch_len).collect();
        let launches = batch.iter().map(|&(position, material)| {
            (position.floor().as_ivec3(), material, Vec3::ZERO)
        }).collect::<Vec<_>>();
        let launched = world.launch_grains(launches);
        for ((position, material), launched) in batch.into_iter().zip(launched) {
            if !launched {
                pending.push((position, material));
            }
        }
        self.loose = pending;
    }

    /// Pulls loose matter through a narrow cone from the tool towards the aim point, best-aligned
    /// and nearest grains first, a few per tick so the pile is eaten gradually. Rock in the
    /// beam's path blocks it. Each voxel leaves the grid at once but only reaches the tool when
    /// it has flown there; a sample of them is drawn as flying cubes.
    fn collect(&mut self, world: &mut VoxelWorld, beam: Beam, to_shovel: bool) {
        let (origin, muzzle_look) = self.muzzle;
        let surface = self.aim.filter(|&(_, distance)| distance <= beam.reach);
        // A shovel still only cuts its marked surface. The vacuum can also
        // gather genuinely free airborne material without a terrain hit.
        if to_shovel && surface.is_none() { return; }
        self.vacuum_carry += beam.per_tick;
        let budget = self.vacuum_carry as usize;
        if budget == 0 { return; }
        let mut full = false;
        let axis = muzzle_look.normalize_or_zero();
        let mut captured = if !to_shovel && axis != Vec3::ZERO {
            world.catch_airborne_intake(budget, |world, position| {
                let offset = position - origin;
                let along = offset.dot(axis);
                if along < 0.0 || along > beam.reach { return false; }
                let radius = beam.nozzle + beam.spread * along + 0.5;
                (offset - axis * along).length_squared() <= radius * radius && open_path(world, origin, position)
            }, |material| {
                let ok = self.reserve(material, false);
                full |= !ok;
                ok
            })
        } else { Vec::new() };
        let remaining = budget.saturating_sub(captured.len());
        let mut surface_look = axis;
        if remaining > 0 {
            if let Some((aim,distance)) = surface {
                // Same radius as the dig marker, so the ring shows exactly what is taken.
                let radius = beam.nozzle + beam.spread * distance + 0.5;
                // The surface zone is a column along the line of sight: the ring
                // and one pile depth below, so a pile is eaten from the top down.
                let look = (aim - origin).normalize_or_zero();
                surface_look = look;
                if look != Vec3::ZERO {
                    // Prefer the centre of the narrower tier-IV cut before widening it.
                    let deep_cut = to_shovel && self.campaign.shovel >= 4;
                    let depth = if deep_cut { 1.5 / self.voxel_m } else { self.sizes.vacuum_pile_depth };
                    let radial_weight = if deep_cut { 3.0 } else { 1.5 };
                    let reach = radius.max(depth).ceil() as i32;
                    let centre = aim.floor().as_ivec3();
                    // (score, cell, material): lower scores are taken first.
                    let mut candidates: Vec<(f32, IVec3, MaterialId)> = Vec::new();
                    for dx in -reach..=reach {
                        for dy in -reach..=reach {
                            for dz in -reach..=reach {
                                let cell = centre + IVec3::new(dx, dy, dz);
                                let to_aim = cell.as_vec3() + Vec3::splat(0.5) - aim;
                                let along = to_aim.dot(look);
                                let perp = (to_aim - look * along).length();
                                if perp > radius || along < -radius || along > depth { continue; }
                                let m = world.get(cell);
                                if world.materials().is_granular(m) {
                                    // A material that is full does not use up the budget of the others.
                                    if self.has_room(m, to_shovel) { candidates.push((along + radial_weight * perp, cell, m)); }
                                    else { full = true; }
                                }
                            }
                        }
                    }
                    let by_score = |x: &(f32, IVec3, MaterialId), y: &(f32, IVec3, MaterialId)| {
                        x.0.total_cmp(&y.0).then_with(|| (x.1.x, x.1.y, x.1.z).cmp(&(y.1.x, y.1.y, y.1.z)))
                    };
                    // A slice edge can list a cell twice only through float noise; sort by cell to drop repeats.
                    candidates.sort_by_key(|c| (c.1.x, c.1.y, c.1.z));
                    candidates.dedup_by_key(|c| c.1);
                    if candidates.len() > remaining {
                        candidates.select_nth_unstable_by(remaining, by_score);
                        candidates.truncate(remaining);
                    }
                    candidates.sort_by(by_score);
                    for (_, cell, material) in candidates {
                        if !self.reserve(material, to_shovel) { full = true; continue; }
                        world.set(cell, AIR);
                        captured.push((cell.as_vec3() + Vec3::splat(0.5), material));
                    }
                }
            }
        }
        // Existing intake rate and visual budget are shared by all captured
        // loose material: transferring real airborne grains does not spawn
        // another unbounded shower of cosmetic cubes.
        let taken = captured.len();
        let flight_stride = taken.div_ceil(VACUUM_PARTICLES_PER_TICK).max(1);
        let last_taken = captured.last().copied();
        for (i,(from, material)) in captured.into_iter().enumerate() {
            let duration = ((origin - from).length() / self.sizes.vacuum_grain_speed).ceil().clamp(2.0, 24.0) as u16;
            self.pending.push(Pending { material, age: 0, duration, to_shovel });
            if i % flight_stride == 0 {
                world.fly_intake(from - Vec3::splat(0.5), origin - Vec3::splat(0.5), material, duration);
            }
        }
        if to_shovel && taken > 0 {
            self.tool_contact_count += 1;
            self.tool_contact_kind = Tool::Shovel;
            if let Some((point, material)) = last_taken {
                self.last_tool_contact = Some(ToolContact { point, normal: -surface_look, material });
            }
        }
        if full && taken == 0 {
            self.message = Some(if to_shovel {
                "Shovel full: pour it out [RMB]".to_string()
            } else {
                "Storage full or different resource: empty it [RMB] or upgrade the backpack".to_string()
            });
        }
        // Don't bank suction while nothing is in the beam.
        self.vacuum_carry = (self.vacuum_carry - taken as f32).min(1.0);
    }

    /// Release one coherent portion. The shovel calls this only on its release tick.
    fn blow(&mut self, world: &mut VoxelWorld, beam: Beam, from_shovel: bool,
        player_capsule: Option<OrientedCapsule>) {
        if !from_shovel && self.vacuum_eject.cooldown > 0 { return; }
        let volume = if from_shovel {
            vi_machines::progression::SHOVEL_PORTIONS[(self.campaign.shovel.clamp(1, 4) - 1) as usize] as f32
        } else {
            self.vacuum_eject.fraction + beam.per_tick * VACUUM_EJECT_TICKS as f32
        };
        let (origin, look) = self.muzzle;
        let look = look.normalize_or_zero();
        let nozzle = origin.floor().as_ivec3();
        let material = if from_shovel { self.shovel_load.keys().next().copied() } else { self.selected_material() };
        let Some(material) = material else {
            self.vacuum_carry = 0.0;
            return;
        };
        // Dense cargo is handled by inventory panels; ejecting it as a loose grain would
        // allow ordinary mining to turn three units of mass into one.
        if world.materials().compressed_from(material).is_some() {
            self.vacuum_carry = 0.0;
            self.message = Some("Move compressed cargo through a machine or rocket panel".into());
            return;
        }
        if look == Vec3::ZERO || (!from_shovel && world.get(nozzle) != AIR) {
            self.vacuum_carry = 0.0;
            return;
        }
        let source = if from_shovel { &self.shovel_load } else { &self.backpack };
        let available = source.get(&material).copied().unwrap_or(0) as usize;
        let need = (volume as usize).min(available);
        if need == 0 { return; }
        // One physical body and one rendered voxel shell until its first collision.
        let count = need.min(u32::MAX as usize) as u32;
        let radius = world.sand_ball_radius(count);
        // A shovel carries the portion on top of its blade, not inside the
        // player's camera. Raise the sphere by its radius so its bottom meets
        // the blade; the vacuum starts forward of its actual muzzle.
        let up = world.up_at(origin);
        let start = if from_shovel { origin + up * (radius + 0.5) } else { origin + look * (radius + 0.5) };
        let mut blown = 0;
        let step = 0.5;
        let max_forward = radius + 0.5 * vi_core::units::VOXELS_PER_METRE;
        for i in 0..=(max_forward / step).ceil() as u32 {
            let center = start + look * (i as f32 * step);
            // Never spawn through a wall or relocate to the player's eye.
            if !open_path(world, origin, center) { break; }
            if player_capsule.is_some_and(|capsule| !vacuum_ball_clears_player(center, radius, capsule)) { continue; }
            if world.launch_sand_ball(center, material, count, look * beam.eject_m_s) {
                blown = count;
                break;
            }
        }
        // If the blade/nozzle has no room, leave every grain in the tool.
        let source = if from_shovel { &mut self.shovel_load } else { &mut self.backpack };
        if let Some(count) = source.get_mut(&material) {
            *count -= blown;
            if *count == 0 { source.remove(&material); }
        }
        if from_shovel {
            if blown > 0 {
                self.tool_contact_count += 1;
                self.tool_contact_kind = Tool::Shovel;
                self.last_tool_contact = None;
            }
        } else {
            // Blocked or empty launches never bank whole portions for a later burst.
            self.vacuum_eject.cooldown = VACUUM_EJECT_TICKS;
            if blown > 0 {
                self.vacuum_eject.fraction = volume.fract();
            }
        }
        self.recoil_m_s = -look * (0.15 / SIM_HZ) * (blown as f32 / beam.per_tick.max(1.0)).min(1.0);
    }

    fn throw_light_cube(&mut self, world: &VoxelWorld, eye: Vec3, look: Vec3) {
        let look = look.normalize_or(world.up_at(eye));
        let hand = eye + look * self.sizes.dynamite_hand;
        let position = if world.get(hand.floor().as_ivec3()) == AIR { hand } else { eye };
        let velocity = (look + world.up_at(eye) * 0.25).normalize() * (DYNAMITE_THROW_M_S / self.voxel_m);
        self.light_cubes.push(LightCube::new(position, velocity, self.campaign.light_cube.clamp(1, 4)));
        self.cooldown = COOLDOWN_TICKS;
    }

    fn step_light_cubes(&mut self, world: &VoxelWorld, machines: &MachineSystem, dt: f32) {
        let voxel_m = self.voxel_m;
        self.light_cubes.retain_mut(|cube| {
            cube.previous_position = Some(cube.position);
            cube.remaining_ticks = cube.remaining_ticks.saturating_sub(1);
            if cube.remaining_ticks == 0 { return false; }
            if cube.stuck { return true; }
            cube.velocity += world.gravity_at(cube.position) / voxel_m * dt;
            let travel = cube.velocity * dt;
            let distance = travel.length();
            if distance <= f32::EPSILON { return true; }
            let direction = travel / distance;
            let ground = vi_world::raycast(world, cube.position, direction, distance);
            let model = machines.raycast_model(cube.position, direction, distance);
            let hit = match (ground, model) {
                (Some(a), Some(b)) => Some(if a.distance < b.distance { a } else { b }),
                (a, b) => a.or(b),
            };
            if let Some(hit) = hit {
                cube.position += direction * (hit.distance - 0.15 / voxel_m).max(0.0);
                cube.velocity = Vec3::ZERO;
                cube.stuck = true;
                true
            } else {
                cube.position += travel;
                world.in_bounds(cube.position.floor().as_ivec3())
            }
        });
    }

    /// Throws a stick from the hand along `look`. Facing a wall at point-blank range drops it at
    /// the eye instead, so it never starts inside rock.
    fn throw_dynamite(&mut self, world: &VoxelWorld, eye: Vec3, look: Vec3) {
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
            previous_pose: None,
            spin: look.cross(up).normalize_or(Vec3::X) * 9.0,
            fuse: self.sizes.dynamite_fuse_ticks,
            stuck: false,
            level: self.tool_level(Tool::Dynamite),
            energy_scale: if self.dynamite_energy_scale > 0.0 { self.dynamite_energy_scale } else { 1.0 },
        });
        self.cooldown = COOLDOWN_TICKS;
    }

    /// Moves thrown sticks one tick and blows up those whose fuse ran out.
    fn step_dynamite(&mut self, world: &mut VoxelWorld, _machines: &MachineSystem, dt: f32) {
        if self.dynamites.is_empty() {
            return;
        }
        let voxel_m = self.voxel_m;
        let mut blasts = Vec::new();
        self.dynamites.retain_mut(|d| {
            d.previous_pose = Some((d.position,d.rotation));
            d.fuse = d.fuse.saturating_sub(1);
            if d.fuse == 0 {
                blasts.push((d.position.floor().as_ivec3(), d.energy_scale));
                return false;
            }
            let g = world.gravity_at(d.position);
            if d.stuck {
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
        for (cell, scale) in blasts {
            let energy_j = blast_energy_j(self.sizes.explosion_radius * voxel_m) * scale;
            let n = explode_energy(world, cell, energy_j, EXPLOSIVE_MAX_HARDNESS);
            self.blast_events.push((cell.as_vec3() + Vec3::splat(0.5), energy_j));
            self.blast_count += 1;
            self.last_blast = Some((cell.as_vec3(), energy_j));
            self.message = Some(format!("Dynamite shattered {n} resources"));
        }
    }

    /// Mass the player carries, kg: backpack, shovel portion and the voxels flying to a tool or
    /// waiting to fall; none of it is in the world's grid.
    pub fn backpack_mass_kg(&self, world: &VoxelWorld) -> f64 {
        let voxel = (self.voxel_size_m as f64).powi(3);
        let kg = |m: MaterialId, n: u32| vi_moon::MassProfile::kg(voxel * n as f64, world.materials().get(m).density);
        let held: f64 = self.backpack.iter().chain(self.shovel_load.iter()).map(|(&m, &n)| kg(m, n)).sum();
        let flying: f64 = self.pending.iter().map(|p| kg(p.material, 1)).sum();
        let loose: f64 = self.loose.iter().map(|&(_, m)| kg(m, 1)).sum();
        held + flying + loose
    }

}

/// Fills empty cells in a ball with `material`.
#[cfg(any(debug_assertions, test))]
pub fn spawn_blob(world: &mut VoxelWorld, center: IVec3, radius: i32, material: MaterialId) {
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

#[cfg(test)]
mod tests {
    use vi_world::test_util::moon_world;

    use super::*;

    #[test]
    fn tunnel_drill_pivots_at_the_surface_and_preserves_pitch_in_controls() {
        let mut world = moon_world(256);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = full_kit();
        let kind = MachineKind::TunnelDrill;
        tools.select(Tool::Build(kind));
        let (eye, down) = stand(&world);
        let look = (down - Vec3::Z * 0.3).normalize();
        let hit = vi_world::raycast(&world, eye, look, 50.0).unwrap();
        tools.capture_build_heading(world.up_at(eye), look);
        let plan = |belt: &Toolbelt| belt.build_plan(&world, &machines, Some(&hit), eye, look).unwrap();
        let initial = plan(&tools);
        assert!((initial.line.rotation * Vec3::NEG_Z).z < -0.5);
        let camera_turned = tools.build_plan(&world, &machines, Some(&hit), eye, Vec3::X).unwrap();
        assert!(camera_turned.line.rotation.dot(initial.line.rotation).abs() > 0.99999);
        assert_eq!(machines.check_line_exact(&world, &initial.line), Ok(()));
        tools.toggle_hold(Some(&initial));
        for (steps, expected) in [(0, 45.0_f32), (1, 50.0), (-100, 0.0), (100, 90.0)] {
            tools.tilt_drill(steps);
            let replay = Toolbelt::from_controls_record(&tools.controls_record());
            let line = plan(&replay).line;
            let back = line.rotation * Vec3::Z;
            assert!((back.dot(world.up_at(hit.point)) - expected.to_radians().sin()).abs() < 1e-5);
            let edge = line.origin - back * (kind.size_m(0.0).z * 0.5 / tools.voxel_m);
            assert!(edge.distance(hit.point) < 0.001);
        }
        tools.reset_rotation();
        assert_eq!(tools.drill_degrees(), 45.0);
        machines.grant_everything();
        let (ids, refused) = machines.place_line_exact_with_access(&mut world, &initial.line, false);
        assert_eq!(refused, None);
        let pose = machines.rig_pose(ids[0]).unwrap();
        assert_eq!(pose.origin, initial.line.origin);
        assert!(pose.rotation.dot(initial.line.rotation).abs() > 0.99999);
        assert!(machines.rail_ports().is_empty());
    }

    #[test]
    fn construction_preview_requires_a_surface_hit() {
        let world = moon_world(96);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = full_kit();
        tools.select(Tool::Build(MachineKind::Drill));
        let (eye, look) = stand(&world);
        assert!(tools.build_plan(&world, &machines, None, eye, look).is_none());
        let hit = aim_at(&world, eye, look, 10.0);
        assert!(tools.build_plan(&world, &machines, hit.as_ref(), eye, look).is_some());
    }

    #[test]
    fn cached_regional_surface_does_not_change_autolift() {
        let world = moon_world(96);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let (eye, _) = stand(&world);
        let mut tools = Toolbelt::new();
        tools.surface = machines.sample_build_surface(&world, eye, 250.0);
        assert!(tools.surface.is_some());
        let mut differs_from_average = false;
        for offset in [-20.0, 0.0, 20.0] {
            let line = LineSpec {
                kind: MachineKind::Container,
                origin: eye + Vec3::Y * offset,
                rotation: Quat::IDENTITY,
                step: IVec3::ZERO,
                count: 1,
                height_m: MachineKind::Container.default_length_m(),
            };
            let exact = machines.line_lift_m(&world, &line);
            differs_from_average |= (machines.line_lift_flat(tools.surface().unwrap(), &line) - exact).abs() > 0.01;
            assert_eq!(tools.lift_for(&world, &machines, &line), exact,
                "a regional average must not move the collider away from local terrain");
            if exact > 0.0 {
                let mut raised = line;
                raised.origin += Vec3::Y * (exact / tools.voxel_m);
                assert_eq!(machines.line_lift_m(&world, &raised), 0.0, "lift must clear the ground");
                raised.origin -= Vec3::Y * (vi_machines::AUTOLIFT_MARGIN_M * 2.0 / tools.voxel_m);
                assert!(machines.line_lift_m(&world, &raised) > 0.0, "lift must stay close to the highest contact");
            }
        }
        assert!(differs_from_average, "fixture must reproduce the regional averaging error");
    }

    /// Eye a metre above the surface along +Y, and the down direction there.
    fn stand(world: &VoxelWorld) -> (Vec3, Vec3) {
        let r = world.generator().surface_radius(Vec3::Y) + 1.0 / vi_core::units::WORLD_VOXEL_SIZE_M;
        let eye = world.center() + Vec3::Y * r;
        (eye, -world.up_at(eye))
    }

    /// Surface hit `distance` voxels from `eye` along `look`, as the crosshair would report it.
    fn aim_at(world: &VoxelWorld, eye: Vec3, look: Vec3, distance: f32) -> Option<RayHit> {
        let point = eye + look * distance;
        let cell = point.floor().as_ivec3();
        Some(RayHit { cell, normal: IVec3::NEG_X, point, distance, material: world.get(cell) })
    }

    fn blow(primary: bool, secondary: bool) -> ToolInput {
        ToolInput { primary, secondary, ..Default::default() }
    }

    /// Every tool and building at level IV.
    fn full_kit() -> Toolbelt {
        let mut tools = Toolbelt::new();
        let mut campaign = CampaignProgress { shovel: 4, pickaxe: 4, vacuum: 4, drill: 4, backpack: 4, dynamite: 4, ..Default::default() };
        campaign.buildings.extend(MachineKind::ALL);
        let cfg = vi_machines::ProgressionConfig::load_default().unwrap();
        tools.sync_campaign(campaign, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
        tools
    }

    #[test]
    fn research_spends_material_across_backpack_and_shovel_once() {
        use vi_machines::research::ResearchProject;
        let world = vi_world::test_util::small_world(96);
        let materials = world.materials();
        let material = materials.require("regolith").unwrap();
        let mut machines = MachineSystem::new(materials).unwrap();
        let mut tools = Toolbelt::new();
        tools.backpack.insert(material, 40);
        tools.shovel_load.insert(material, 70);
        let mut campaign = machines.campaign().clone();
        campaign.research.analyzed.push("regolith".into());
        machines.set_campaign(campaign);
        let action = InventoryAction::Research { project: ResearchProject::Building(vi_machines::BUILDING_ORDER[0]), expected_level: 0 };
        tools.transfer_inventory(action, &mut machines, materials);
        assert_eq!(machines.campaign().building_level(vi_machines::BUILDING_ORDER[0]), 1);
        assert_eq!(tools.backpack.get(&material), None);
        assert_eq!(tools.shovel_load.get(&material), Some(&10));
        tools.transfer_inventory(action, &mut machines, materials);
        assert_eq!(machines.campaign().building_level(vi_machines::BUILDING_ORDER[0]), 1);
        assert_eq!(tools.shovel_load.get(&material), Some(&10));
    }

    #[test]
    fn sample_analysis_consumes_one_and_unlocks_its_research() {
        use vi_machines::research::ResearchProject;
        let world = vi_world::test_util::small_world(96);
        let materials = world.materials();
        let material = materials.require("regolith").unwrap();
        let mut machines = MachineSystem::new(materials).unwrap();
        let mut tools = Toolbelt::new();
        tools.shovel_load.insert(material, 101);
        let research = InventoryAction::Research { project: ResearchProject::Building(vi_machines::BUILDING_ORDER[0]), expected_level: 0 };
        tools.transfer_inventory(research, &mut machines, materials);
        assert_eq!(tools.shovel_load[&material], 101);
        tools.transfer_inventory(InventoryAction::Analyze { material }, &mut machines, materials);
        assert_eq!(tools.shovel_load[&material], 100);
        tools.transfer_inventory(InventoryAction::Analyze { material }, &mut machines, materials);
        assert_eq!(tools.shovel_load[&material], 100);
        tools.transfer_inventory(research, &mut machines, materials);
        assert!(machines.campaign().unlocked(vi_machines::BUILDING_ORDER[0]));
        assert!(tools.shovel_load.is_empty());
        assert_eq!(machines.campaign().research.spent.get(&material), Some(&101));
    }

    #[test]
    fn drone_filter_and_inventory_transfers_keep_the_remaining_cargo() {
        let world = vi_world::test_util::small_world(96);
        let materials = world.materials();
        let material = materials.require("regolith").unwrap();
        let mut machines = MachineSystem::new(materials).unwrap();
        let mut tools = Toolbelt::new();
        tools.drone.inventory.insert(material, 12);
        tools.transfer_inventory(InventoryAction::DroneFilter { material, allowed: true }, &mut machines, materials);
        assert!(tools.drone.allowed.contains(&material));
        tools.transfer_inventory(InventoryAction::DroneTake { material, count: 5 }, &mut machines, materials);
        assert_eq!(tools.backpack.get(&material), Some(&5));
        assert_eq!(tools.drone.inventory.get(&material), Some(&7));
        tools.transfer_inventory(InventoryAction::DroneFilter { material, allowed: false }, &mut machines, materials);
        assert!(!tools.drone.allowed.contains(&material));
    }

    #[test]
    fn first_drone_research_starts_collecting_and_allows_disabling_every_filter() {
        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0))
            .floor().as_ivec3();
        let sand = world.materials().require("regolith").unwrap();
        let mut tools = Toolbelt::new();
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let eye = cell.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 20.0;
        tools.transfer_inventory(
            InventoryAction::Research { project: vi_machines::research::ResearchProject::Drone, expected_level: 0 },
            &mut machines,
            world.materials(),
        );
        assert_eq!(tools.campaign.research.suction, 0);
        assert_eq!(crate::drone::Drone::capacity(tools.campaign.research.storage), 500);
        assert!(world.set(cell, sand));
        for _ in 0..120 {
            tools.step_drone(&mut world, eye, Vec3::Z, 1.0 / SIM_HZ);
        }
        assert_eq!(world.get(cell), AIR);
        assert_eq!(tools.drone.inventory.get(&sand), Some(&1));
        assert!(world.materials().iter().filter(|m| world.materials().is_granular(m.id))
            .all(|m| tools.drone.allowed.contains(&m.id)));
        for material in tools.drone.allowed.clone() {
            tools.transfer_inventory(InventoryAction::DroneFilter { material, allowed: false }, &mut machines, world.materials());
        }
        tools.drone = serde_json::from_slice(&serde_json::to_vec(&tools.drone).unwrap()).unwrap();
        tools.step_drone(&mut world, eye, Vec3::Z, 1.0 / SIM_HZ);
        assert!(tools.drone.allowed.is_empty());
    }

    #[test]
    fn drone_delivers_full_and_distant_loads_and_preserves_overflow() {
        let mut world = vi_world::test_util::small_world(512);
        let eye = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 120.0);
        let sand = world.materials().require("regolith").unwrap();
        let gravel = world.materials().require("breccia_rubble").unwrap();
        let mut tools = Toolbelt::new();
        tools.campaign.research.drone = 1;
        tools.backpack.insert(sand, tools.sizes.backpack - 100);
        tools.drone.inventory.insert(sand, 450);
        tools.drone.inventory.insert(gravel, 50);
        tools.drone.position = Some(eye + Vec3::X * 50.0);
        tools.step_drone(&mut world, eye, Vec3::Z, 1.0 / SIM_HZ);
        assert_eq!(tools.drone.inventory.get(&sand), Some(&450), "delivery requires arrival");
        for _ in 0..30 {
            tools.step_drone(&mut world, eye, Vec3::Z, 1.0 / SIM_HZ);
        }
        assert_eq!(tools.backpack.get(&sand), Some(&tools.sizes.backpack));
        assert_eq!(tools.backpack.get(&gravel), Some(&50));
        assert_eq!(tools.drone.inventory.get(&sand), Some(&350));
        tools.remove_carried(CarrySlot::Backpack, sand, 350);
        tools.step_drone(&mut world, eye, Vec3::Z, 1.0 / SIM_HZ);
        assert!(tools.drone.inventory.is_empty());

        tools.drone.inventory.insert(gravel, 1);
        tools.drone.position = Some(eye + Vec3::X * (41.0 * vi_core::units::VOXELS_PER_METRE));
        for _ in 0..150 {
            tools.step_drone(&mut world, eye, Vec3::Z, 1.0 / SIM_HZ);
        }
        assert_eq!(tools.backpack.get(&gravel), Some(&51));
        assert!(tools.drone.inventory.is_empty());
    }

    #[test]
    fn aimed_tools_lie_on_the_ring_plane_without_flips_on_stairs() {
        let mut world = vi_world::test_util::small_world(96);
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let rock = world.materials().require("breccia").unwrap();
        // Stairs rising along +X: steps two voxels wide and one voxel high, a ~27° slope.
        for x in -20i32..=20 { for z in -20..=20 { for y in -14..=x.div_euclid(2) {
            world.set(base + IVec3::new(x, y, z), rock);
        } } }
        let slope = Vec3::new(-1.0, 2.0, 0.0).normalize();
        let eye = base.as_vec3() + Vec3::new(0.5, 7.0, 0.5);
        let mut tools = full_kit();
        let mut faces = std::collections::BTreeSet::new();
        for tool in [Tool::Shovel, Tool::HandDrill, Tool::Pickaxe] {
            tools.tool = tool;
            let mut first: Option<Vec3> = None;
            for step in -6..=6 {
                // Small aim moves that sweep the crosshair across several treads and risers.
                let look = Vec3::new(0.12 * step as f32, -1.0, 0.03 * step as f32).normalize();
                let hit = vi_world::raycast(&world, eye, look, 30.0).expect("stairs under the eye");
                faces.insert(hit.normal.to_array());
                let (_, ring, _) = tools.dig_marker(&world, Some(&hit), eye, look).expect("ring in reach");
                let (_, normal) = tools.working_surface(&world, Some(&hit), eye, look).expect("tool in reach");
                assert!(normal.abs_diff_eq(ring, 1e-6), "{tool:?}: tool normal {normal} must equal ring normal {ring}");
                assert!(normal.dot(slope) > 0.95, "{tool:?}: normal {normal} must follow the stair slope");
                let first = *first.get_or_insert(normal);
                assert!(normal.dot(first) > 0.97, "{tool:?}: normal flipped from {first} to {normal}");
            }
        }
        assert!(faces.len() > 1, "fixture must hit both treads and risers");
    }

    #[test]
    fn throwable_pose_endpoints_survive_reordering_without_changing_save_or_hash() {
        #[derive(serde::Serialize)]
        struct LegacyCube { position: Vec3, velocity: Vec3, stuck: bool, level: u8, remaining_ticks: u32 }
        let mut tools = Toolbelt::new();
        let mut first=LightCube::new(Vec3::X*4.0,Vec3::X,1);
        assert_eq!(first.visual_position(0.0),first.position,"newly spawned object starts at its actual pose");
        first.previous_position=Some(Vec3::X*2.0);
        let mut second=LightCube::new(Vec3::Y*8.0,Vec3::Y,2);
        second.previous_position=Some(Vec3::Y*6.0);
        let legacy=LegacyCube{position:second.position,velocity:second.velocity,stuck:second.stuck,level:second.level,remaining_ticks:second.remaining_ticks};
        let bytes=bincode::serialize(&legacy).unwrap();
        assert_eq!(bincode::serialize(&second).unwrap(),bytes,"presentation state must not enter save/hash/wire bytes");
        let restored:LightCube=bincode::deserialize(&bytes).unwrap();
        assert_eq!(restored.visual_position(0.0),restored.position,"loaded object must not interpolate from zero");
        tools.light_cubes.extend([first,second]);
        tools.light_cubes.swap_remove(0);
        assert_eq!(tools.light_cubes[0].visual_position(0.5),Vec3::Y*7.0);
        let d = Dynamite { position:Vec3::Z*5.0,velocity:Vec3::Z,rotation:Quat::from_rotation_x(1.0),
            previous_pose:Some((Vec3::Z*3.0,Quat::IDENTITY)),spin:Vec3::X,fuse:60,stuck:false,level:1,energy_scale:1.0 };
        let (p,r)=d.visual_pose(0.5);
        assert_eq!(p,Vec3::Z*4.0);
        assert!(r.abs_diff_eq(Quat::from_rotation_x(0.5),1e-5));
        assert_eq!(d.visual_pose(2.0).0,d.position);
        tools.dynamites.push(d);
        let hash=|belt:&Toolbelt| { let mut h=vi_core::determinism::StateHasher::new();belt.hash_state(&mut h,true,true);h.finish() };
        let before=hash(&tools);
        tools.light_cubes[0].previous_position=None;
        tools.dynamites[0].previous_pose=None;
        assert_eq!(hash(&tools),before,"cosmetic interpolation cannot change canonical hash");
    }

    #[test]
    fn light_cube_sticks_to_the_surface_and_keeps_its_thrown_level() {
        assert!(LIGHT_CUBE_BRIGHTNESS.windows(2).all(|levels| levels[1] > levels[0]));
        let mut world = vi_world::test_util::small_world(96);
        let position = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0);
        let wall_x = position.x.floor() as i32 + 5;
        let rock = world.materials().require("breccia").unwrap();
        for y in -5..=5 { for z in -5..=5 {
            world.set(IVec3::new(wall_x, position.y.floor() as i32 + y, position.z.floor() as i32 + z), rock);
        } }
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = Toolbelt::new();
        tools.light_cubes.push(LightCube::new(position, Vec3::X * 20.0, 3));
        for _ in 0..20 { tools.step_light_cubes(&world, &machines, 0.05); }
        assert!(tools.light_cubes[0].stuck);
        assert_eq!(tools.light_cubes[0].level, 3);
        let stuck_at = tools.light_cubes[0].position;
        tools.step_light_cubes(&world, &machines, 1.0);
        assert_eq!(tools.light_cubes[0].position, stuck_at);
    }

    #[test]
    fn light_cube_expires_after_180_simulation_seconds() {
        let world = vi_world::test_util::small_world(96);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = Toolbelt::new();
        let mut cube = LightCube::new(world.center(), Vec3::ZERO, 1);
        cube.stuck = true;
        assert_eq!(cube.remaining_seconds(), 180.0);
        tools.light_cubes.push(cube);
        let dt = 1.0 / crate::game::SIM_HZ;
        for _ in 1..full_light_cube_lifetime_ticks() {
            tools.step_light_cubes(&world, &machines, dt);
        }
        assert_eq!(tools.light_cubes[0].remaining_seconds(), dt);
        tools.step_light_cubes(&world, &machines, dt);
        assert!(tools.light_cubes.is_empty());
    }

    #[test]
    fn light_cube_lifetime_does_not_advance_without_a_simulation_tick() {
        let mut world = vi_world::test_util::small_world(96);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = Toolbelt::new();
        let eye = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0);
        let mut cube = LightCube::new(eye, Vec3::ZERO, 1);
        cube.stuck = true;
        tools.light_cubes.push(cube);
        let dt = 1.0 / SIM_HZ;
        let initial = tools.light_cubes[0].remaining_seconds();
        tools.apply_tick(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), dt, false);
        assert_eq!(tools.light_cubes[0].remaining_seconds(), initial);
        tools.apply_tick(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), dt, true);
        assert!(tools.light_cubes[0].remaining_seconds() < initial);
    }

    #[test]
    fn light_cube_is_thrown_on_release_and_does_not_become_dynamite_on_switch() {
        let mut world = vi_world::test_util::small_world(96);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let eye = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0);
        let mut tools = full_kit();
        tools.tool = Tool::LightCube;
        tools.campaign.light_cube = 4;
        tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput { primary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
        for _ in 0..THROW_RELEASE_TICK { tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ); }
        assert_eq!(tools.light_cubes.len(), 1);
        assert_eq!(tools.light_cubes[0].level, 4);
        assert_eq!(tools.light_cubes[0].remaining_seconds(), LIGHT_CUBE_LIFETIME_SECONDS);
        tools.throw = Some(0);
        tools.throw_tool = Some(Tool::LightCube);
        tools.tool = Tool::Dynamite;
        for _ in 0..THROW_RELEASE_TICK { tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ); }
        assert!(tools.dynamites.is_empty());
    }

    #[test]
    fn inventory_transfers_respect_capacity_reservations_and_keep_remainder() {
        let mut world = vi_world::test_util::small_world(128);
        let materials = world.materials().clone();
        let loose = materials.require("regolith").unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let origin = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 10.0);
        let id = machines.place(&mut world, vi_machines::Placement::new(MachineKind::Compressor, origin, Quat::IDENTITY)).unwrap();
        assert_eq!(machines.inventory_add(id, loose, 8, &materials), 8);
        let mut tools = full_kit();
        tools.sizes.backpack = 5;
        tools.backpack.insert(loose, 2);
        tools.reserved.insert(loose, 2);
        tools.transfer_inventory(InventoryAction::Machine { id, material: loose, count: 100, to_machine: false, slot: CarrySlot::Backpack }, &mut machines, &materials);
        assert_eq!(tools.backpack[&loose], 3);
        let cell = (origin + Vec3::Y * 10.0).floor().as_ivec3();
        assert_eq!(machines.inventory_at(cell).unwrap().input[&loose], 7);
        tools.transfer_inventory(InventoryAction::Machine { id, material: loose, count: 2, to_machine: true, slot: CarrySlot::Backpack }, &mut machines, &materials);
        assert_eq!(tools.backpack[&loose], 1);
        assert_eq!(machines.inventory_at(cell).unwrap().input[&loose], 9);
    }

    #[test]
    fn demolition_action_salvages_the_loaded_excavator_into_full_backpack() {
        let mut config=vi_world::test_util::load_config(96);
        config.margin_voxels=520;
        let mut world=VoxelWorld::generate(&config,vi_world::test_util::load_materials()).unwrap().0;
        let sand=world.materials().require("regolith").unwrap();
        let mut machines=MachineSystem::new(world.materials()).unwrap();
        let origin=world.center()+Vec3::Y*140.0;
        let kind=MachineKind::MiniExcavator;
        let id=machines.place(&mut world,vi_machines::Placement::new(kind,origin,Quat::IDENTITY)).unwrap();
        let scale=kind.excavator_scale();
        let pose=machines.rig_pose(id).unwrap();
        let rim=(origin+Vec3::new(0.0,(5.94-6.70+0.30)*scale,-pose.radius_m)/world.body().voxel_m()).floor().as_ivec3();
        assert!(world.set(rim,sand));
        for _ in 0..60 {
            machines.control_rig(id,vi_machines::RigControl::default());
            machines.tick(&mut world);
            if world.get(rim)==AIR {break;}
        }
        assert_eq!(world.get(rim),AIR);
        let mut tools=full_kit();
        tools.sizes.backpack=1;
        tools.backpack.insert(sand,1);
        let eye=origin+Vec3::Y*15.0;
        tools.apply(&mut world,&mut machines,None,eye,Vec3::X,ToolInput {remove:Some(id),..Default::default()},1.0/SIM_HZ);
        assert!(machines.rig_pose(id).is_none());
        assert_eq!(tools.backpack[&sand],2);
        assert_eq!(tools.backpack_room(sand),0);
        tools.apply(&mut world,&mut machines,None,eye,Vec3::X,ToolInput {remove:Some(id),..Default::default()},1.0/SIM_HZ);
        assert_eq!(tools.backpack[&sand],2);
    }

    #[test]
    fn drill_vacuum_mines_into_reserved_inventory_and_stops_when_full() {
        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        let product = world.materials().get(rock).fracture_product;
        world.set(cell, rock); world.set(cell+IVec3::X, rock);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = full_kit();
        tools.select(Tool::DrillVacuum);
        assert_ne!(tools.tool, Tool::DrillVacuum);
        tools.campaign.grant(vi_machines::progression::Reward::DrillVacuum);
        tools.select(Tool::DrillVacuum);
        assert_eq!(tools.tool, Tool::DrillVacuum);
        tools.sizes.backpack=1;
        let point = cell.as_vec3() + Vec3::new(0.5, 1.0, 0.5);
        let hit = RayHit { cell, normal: IVec3::Y, point, distance: 1.0, material: rock };
        tools.apply(&mut world, &mut machines, Some(hit), point+Vec3::Y, Vec3::NEG_Y,
            ToolInput { primary:true, ..Default::default() }, 1.0/SIM_HZ);
        assert_eq!(tools.reserved.get(&product), Some(&1));
        assert_eq!(world.grain_count(), 0);
        assert_eq!(world.get(cell), AIR);
        assert_eq!(world.get(cell+IVec3::X), rock);
        tools.finish_intake_for_save();
        assert_eq!(tools.backpack.get(&product), Some(&1));
        assert!(tools.reserved.is_empty());
        let next = RayHit { cell:cell+IVec3::X, point:point+Vec3::X, ..hit };
        tools.apply(&mut world, &mut machines, Some(next), next.point+Vec3::Y, Vec3::NEG_Y,
            ToolInput { primary:true, ..Default::default() }, 1.0/SIM_HZ);
        assert_eq!(world.get(next.cell), rock);
    }

    #[test]
    fn hand_tools_kick_real_chips_and_hammer_hits_immediately() {
        for tool in [Tool::Pickaxe, Tool::HandDrill] {
            let mut world = vi_world::test_util::small_world(96);
            let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
            let rock = world.materials().require("anorthosite").unwrap();
            world.set(cell, rock);
            let point = cell.as_vec3() + Vec3::new(0.5, 1.0, 0.5);
            let hit = RayHit { cell, normal: IVec3::Y, point, distance: 1.0, material: rock };
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let mut tools = full_kit();
            tools.tool = tool;
            tools.apply(&mut world, &mut machines, Some(hit), point + Vec3::Y, -Vec3::Y,
                ToolInput { primary: tool == Tool::HandDrill, primary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
            if tool == Tool::Pickaxe {
                assert_eq!(tools.tool_contact_count, 1);
                assert_eq!(tools.tool_contact_kind, Tool::Pickaxe);
            }
            assert_eq!(world.get(cell), AIR, "{tool:?} must remove the broken voxel");
            assert_eq!(world.grain_count(), 1, "{tool:?} must preserve its material in flight");
            let (mass, energy, momentum) = world.debris_kinetics();
            let speed = if tool == Tool::Pickaxe { PICKAXE_CHIP_SPEED_M_S } else { HAND_DRILL_CHIP_SPEED_M_S } as f64;
            assert!((energy - 0.5 * mass * speed.powi(2)).abs() < 1e-5);
            assert!((momentum - mass * speed).abs() < 1e-5);
            for _ in 0..PICKAXE_CYCLE_TICKS {
                tools.apply(&mut world, &mut machines, Some(hit), point + Vec3::Y, -Vec3::Y, ToolInput::default(), 1.0 / SIM_HZ);
            }
            assert_eq!(world.grain_count(), 1, "releasing the tool must not repeat a hit");
        }
    }

    #[test]
    fn hammer_reach_is_fixed_and_only_the_vacuum_reach_grows() {
        let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let mut tools = full_kit();
        for (level, metres) in VACUUM_REACH_M.iter().enumerate() {
            let cfg = vi_machines::ProgressionConfig::load_default().unwrap();
            let mut campaign = tools.campaign.clone();
            campaign.vacuum = level as u8 + 1;
            campaign.shovel = level as u8 + 1;
            tools.sync_campaign(campaign, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
            assert!((tools.sizes.vacuum.reach - metres / voxel_m).abs() < 1e-3);
            assert!((tools.sizes.shovel.reach - SHOVEL_BEAM.reach_m / voxel_m).abs() < 1e-3, "the shovel reach never grows");
        }

        let mut world = vi_world::test_util::small_world(96);
        let cell = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        world.set(cell, rock);
        let point = cell.as_vec3() + Vec3::new(0.5, 1.0, 0.5);
        let far = (PICKAXE_REACH_M + 0.5) / voxel_m;
        let hit = RayHit { cell, normal: IVec3::Y, point, distance: far, material: rock };
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        tools.tool = Tool::Pickaxe;
        assert!(tools.dig_radius(Some(&hit)).is_none(), "no dig marker out of hammer reach");
        for tick in 0..PICKAXE_CYCLE_TICKS {
            tools.apply(&mut world, &mut machines, Some(hit), point + Vec3::Y * far, -Vec3::Y,
                ToolInput { primary: tick == 0, ..Default::default() }, 1.0 / SIM_HZ);
        }
        assert_eq!(world.get(cell), rock, "the hammer must not hit past its reach");
    }

    #[test]
    fn a_single_right_click_pours_one_ball() {
        for tool in [Tool::Vacuum, Tool::Shovel] {
            let mut world = moon_world(1200);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let regolith = world.materials().require("regolith").unwrap();
            let (eye, _) = stand(&world);
            let mut tools = full_kit();
            tools.tool = tool;

            if tool == Tool::Shovel {
                tools.shovel_load.insert(regolith, 100);
            } else {
                tools.backpack.insert(regolith, 1000);
            }
            let before = tools.backpack_total() + tools.shovel_total();
            // The click is shorter than a tick: the button is already up when the tick runs.
            let click = ToolInput { secondary_pressed: true, ..Default::default() };
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
            if tool == Tool::Shovel {
                for _ in 0..SHOVEL_RELEASE_TICK {
                    tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
                }
            }
            let left = tools.backpack_total() + tools.shovel_total();
            assert!(left < before, "{tool:?}: one click must pour");
            assert_eq!(world.grain_count() as u32, before - left, "{tool:?}: poured grains fly, none invented");
        }
    }

    #[test]
    fn vacuum_pours_when_model_mouth_is_inside_a_pile() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let material = world.materials().require("regolith").unwrap();
        assert!(world.materials().is_granular(material));
        let (eye, _) = stand(&world);
        let mouth = (eye + Vec3::X * 12.0).floor().as_ivec3();
        world.set(mouth, material);
        let anchor = Basis { origin: mouth.as_vec3() + Vec3::splat(0.5), right: Vec3::ZERO, up: Vec3::ZERO, forward: Vec3::ZERO };
        let mut tools = full_kit();
        tools.tool = Tool::Vacuum;

        tools.backpack.insert(material, 1000);
        tools.apply(&mut world, &mut machines, None, eye, Vec3::X,
            ToolInput { secondary_pressed: true, anchor: Some(anchor), ..Default::default() }, 1.0 / SIM_HZ);
        let emitted = 1000 - tools.backpack_total();
        assert!(emitted > 0, "a mouth inside loose material must fall back to open space");
        assert_eq!(world.grain_count() as u32, emitted);
        assert_eq!(world.get(mouth), material);
    }

    #[test]
    fn tools_aimed_at_rocket_eject_without_loading_cargo() {
        for tool in [Tool::Vacuum, Tool::Shovel] {
            let mut world = moon_world(640);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let origin = world.center() + Vec3::Y * world.generator().surface_radius(Vec3::Y);
            machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
            let material = world.materials().require("regolith").unwrap();
            let eye = origin + Vec3::new(0.0, 15.0, 25.0);
            let mut hit = machines.raycast_model(eye, -Vec3::Z, 60.0).unwrap();
            hit.distance = 1.0;
            let mut tools = full_kit();
            tools.tool = tool;
            if tool == Tool::Vacuum { tools.backpack.insert(material, 100); }
            else { tools.shovel_load.insert(material, 100); }
            tools.apply(&mut world, &mut machines, Some(hit), eye, -Vec3::Z, blow(false, true), 1.0 / SIM_HZ);
            if tool == Tool::Shovel {
                for _ in 0..SHOVEL_RELEASE_TICK {
                    tools.apply(&mut world, &mut machines, Some(hit), eye, -Vec3::Z, ToolInput::default(), 1.0 / SIM_HZ);
                }
            }
            assert!(tools.backpack_total() + tools.shovel_total() < 100);
            assert!(machines.rocket_contents().is_empty(), "tool ejection bypassed the UI");
        }
    }

    /// Fills the cube of cells ahead of the player with `material`.
    fn pile(world: &mut VoxelWorld, origin: IVec3, material: MaterialId) -> Vec<IVec3> {
        let mut cells = Vec::new();
        for x in 0..8 {
            for y in -3..=3 {
                for z in -3..=3 {
                    let cell = origin + IVec3::new(x, y, z);
                    assert_eq!(world.get(cell), AIR);
                    world.set(cell, material);
                    cells.push(cell);
                }
            }
        }
        cells
    }

    #[test]
    fn rocket_inventory_action_transfers_only_accepted_cargo() {
        let mut world = moon_world(640);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = world.center() + Vec3::Y * world.generator().surface_radius(Vec3::Y);
        machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
        let loose = world.materials().require("regolith").unwrap();
        let dense = world.materials().compressed(loose).unwrap();
        let cell = (origin + Vec3::Y * 15.0).floor().as_ivec3();
        let mut tools = full_kit();
        tools.backpack.insert(dense, 10);
        tools.backpack.insert(loose, 4);
        tools.transfer_inventory(InventoryAction::Rocket { cell, material: loose, count: 4, slot: CarrySlot::Backpack }, &mut machines, world.materials());
        assert_eq!(machines.rocket_contents().get(&loose), Some(&4));
        let action = InventoryAction::Rocket { cell, material: dense, count: 100, slot: CarrySlot::Backpack };
        tools.transfer_inventory(action, &mut machines, world.materials());
        assert_eq!(machines.rocket_contents().get(&dense), Some(&10));
        assert_eq!(tools.backpack.get(&dense), None);
        tools.transfer_inventory(action, &mut machines, world.materials());
        assert_eq!(machines.rocket_contents().get(&dense), Some(&10), "repeating an empty transfer cannot duplicate cargo");
        assert_eq!(tools.backpack.get(&loose), None);
    }

    /// Places a container on small ground; returns its id and a cell inside it.
    fn place_container(world: &mut VoxelWorld, machines: &mut MachineSystem) -> (u32, IVec3) {
        let origin = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 10.0);
        let id = machines.place(world, vi_machines::Placement::new(MachineKind::Container, origin, Quat::IDENTITY)).unwrap();
        (id, (origin + Vec3::Y * 10.0).floor().as_ivec3())
    }

    fn stored(machines: &MachineSystem, cell: IVec3, material: MaterialId) -> u32 {
        machines.inventory_at(cell).unwrap().input.get(&material).copied().unwrap_or(0)
    }

    #[test]
    fn shovel_moves_material_both_ways_within_its_capacity_without_losing_any() {
        let mut world = vi_world::test_util::small_world(128);
        let materials = world.materials().clone();
        let regolith = materials.require("regolith").unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let (id, cell) = place_container(&mut world, &mut machines);
        let mut tools = full_kit();
        tools.campaign.vacuum = 0;
        tools.shovel_capacity = 50;
        tools.shovel_load.insert(regolith, 40);
        let put = |count| InventoryAction::Machine { id, material: regolith, count, to_machine: true, slot: CarrySlot::Shovel };
        let take = |count| InventoryAction::Machine { id, material: regolith, count, to_machine: false, slot: CarrySlot::Shovel };

        tools.transfer_inventory(put(30), &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, regolith)), (10, 30));
        // Voxels already promised to the blade count against its capacity.
        tools.shovel_reserved = 25;
        tools.transfer_inventory(take(u32::MAX), &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, regolith)), (25, 15), "only the free 15 fit");
        assert_eq!(tools.backpack_total(), 0, "the backpack is untouched");
        tools.shovel_reserved = 0;
        tools.transfer_inventory(put(u32::MAX), &mut machines, &materials);
        assert!(tools.shovel_load.is_empty());
        assert_eq!(stored(&machines, cell, regolith), 40);
        tools.transfer_inventory(put(5), &mut machines, &materials);
        assert_eq!(stored(&machines, cell, regolith), 40, "an empty shovel gives nothing");
        // Take everything back: nothing may be dropped or invented.
        tools.transfer_inventory(take(100), &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, regolith)), (40, 0));
        tools.shovel_load.clear();
        tools.shovel_load.insert(regolith, 50);
        machines.inventory_add(id, regolith, 7, &materials);
        tools.transfer_inventory(take(7), &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, regolith)), (50, 7), "a full blade takes nothing");
    }

    #[test]
    fn shovel_keeps_a_single_resource_and_never_mixes_with_the_backpack() {
        let mut world = vi_world::test_util::small_world(128);
        let materials = world.materials().clone();
        let regolith = materials.require("regolith").unwrap();
        let rock = materials.require("anorthosite").unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let (id, cell) = place_container(&mut world, &mut machines);
        assert_eq!(machines.inventory_add(id, rock, 6, &materials), 6);
        let mut tools = full_kit();
        tools.campaign.vacuum = 0;
        tools.shovel_load.insert(regolith, 4);
        let take = |material| InventoryAction::Machine { id, material, count: 10, to_machine: false, slot: CarrySlot::Shovel };
        tools.transfer_inventory(take(rock), &mut machines, &materials);
        assert_eq!(stored(&machines, cell, rock), 6, "a different resource stays in the building");
        assert_eq!(tools.shovel_load.keys().copied().collect::<Vec<_>>(), vec![regolith]);
        // The same material pending on the blade locks it as well.
        tools.shovel_load.clear();
        tools.pending.push(Pending { material: regolith, age: 0, duration: 5, to_shovel: true });
        tools.transfer_inventory(take(rock), &mut machines, &materials);
        assert_eq!(stored(&machines, cell, rock), 6);
        tools.pending.clear();
        tools.transfer_inventory(take(rock), &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, rock)), (6, 0));
        assert!(tools.backpack.is_empty());
    }

    #[test]
    fn a_shovel_that_gave_way_to_the_vacuum_can_only_hand_its_load_back() {
        let mut world = vi_world::test_util::small_world(128);
        let materials = world.materials().clone();
        let regolith = materials.require("regolith").unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let (id, cell) = place_container(&mut world, &mut machines);
        let mut tools = full_kit();
        assert!(tools.carry_slot_available(CarrySlot::Backpack));
        assert!(!tools.carry_slot_available(CarrySlot::Shovel), "an empty shovel is not offered next to the vacuum");
        tools.shovel_load.insert(regolith, 8);
        assert!(tools.carry_slot_available(CarrySlot::Shovel), "a leftover load can still be unloaded");
        let action = |to_machine| InventoryAction::Machine { id, material: regolith, count: 100, to_machine, slot: CarrySlot::Shovel };
        tools.transfer_inventory(action(false), &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, regolith)), (8, 0), "nothing is loaded onto an unusable shovel");
        tools.transfer_inventory(action(true), &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, regolith)), (0, 8));
        assert!(!tools.carry_slot_available(CarrySlot::Shovel));
        let mut early = Toolbelt::new();
        assert!(early.carry_slot_available(CarrySlot::Shovel), "the start kit has the shovel");
        early.campaign.shovel = 0;
        assert!(!early.carry_slot_available(CarrySlot::Shovel));
    }

    #[test]
    fn compressed_cargo_moves_through_the_shovel_panel_but_is_never_poured() {
        let mut world = moon_world(640);
        let materials = world.materials().clone();
        let loose = materials.require("regolith").unwrap();
        let dense = materials.compressed(loose).unwrap();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let (id, cell) = place_container(&mut world, &mut machines);
        assert_eq!(machines.inventory_add(id, dense, 4, &materials), 4);
        let mut tools = full_kit();
        tools.campaign.vacuum = 0;
        tools.tool = Tool::Shovel;
        let take = InventoryAction::Machine { id, material: dense, count: 100, to_machine: false, slot: CarrySlot::Shovel };
        tools.transfer_inventory(take, &mut machines, &materials);
        assert_eq!((tools.shovel_load.get(&dense).copied(), stored(&machines, cell, dense)), (Some(4), 0));
        let (eye, _) = stand(&world);
        tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput { secondary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
        for _ in 0..SHOVEL_RELEASE_TICK {
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
        }
        assert_eq!(tools.shovel_load.get(&dense), Some(&4), "pouring would turn three units of mass into one");
        assert_eq!(world.grain_count(), 0);
        let put = InventoryAction::Machine { id, material: dense, count: 100, to_machine: true, slot: CarrySlot::Shovel };
        tools.transfer_inventory(put, &mut machines, &materials);
        assert_eq!((tools.shovel_total(), stored(&machines, cell, dense)), (0, 4));
    }

    #[test]
    fn shovel_loads_the_rocket_and_the_compressor_only_with_accepted_cargo() {
        let mut world = moon_world(640);
        let materials = world.materials().clone();
        let mut machines = MachineSystem::new(&materials).unwrap();
        let origin = world.center() + Vec3::Y * world.generator().surface_radius(Vec3::Y);
        machines.place_launch_site(&mut world, origin, Quat::IDENTITY).unwrap();
        let loose = materials.require("regolith").unwrap();
        let cell = (origin + Vec3::Y * 15.0).floor().as_ivec3();
        let mut tools = full_kit();
        tools.campaign.vacuum = 0;
        tools.shovel_load.insert(loose, 8);
        let action = InventoryAction::Rocket { cell, material: loose, count: u32::MAX, slot: CarrySlot::Shovel };
        tools.transfer_inventory(action, &mut machines, &materials);
        assert_eq!(machines.rocket_contents().get(&loose), Some(&8));
        assert_eq!(tools.shovel_load.get(&loose), None);
        tools.transfer_inventory(action, &mut machines, &materials);
        assert_eq!(machines.rocket_contents().get(&loose), Some(&8));
        assert!(tools.backpack.is_empty());
    }

    #[test]
    fn pickaxe_sand_flies_like_footsteps_and_upgrades_only_grow_the_blow() {
        // About twice a footstep's mean grain speed (0.33 m/s), far below dynamite-like throws.
        assert!((0.5..=0.8).contains(&PICKAXE_CHIP_SPEED_M_S));
        let cfg = vi_machines::ProgressionConfig::load_default().unwrap();
        let mut tools = Toolbelt::new();
        let mut radii = Vec::new();
        let mut powers = Vec::new();
        for level in 1..=4u8 {
            let campaign = CampaignProgress { pickaxe: level, ..Default::default() };
            tools.sync_campaign(campaign, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
            radii.push(tools.sizes.pickaxe_radius);
            powers.push(tools.pickaxe_energy);
        }
        assert!(radii.windows(2).all(|w| w[1] >= w[0]) && radii[3] > radii[0], "the voxelized head must not shrink: {radii:?}");
        assert!(powers.windows(2).all(|w| w[1] > w[0]), "blows must carry more energy with the level");
        assert_eq!(radii[3], (PICKAXE_RADIUS_M / tools.voxel_m).round() as i32, "level IV keeps today's head");
    }

    #[test]
    fn vacuum_captures_visible_airborne_loose_matter_without_surface_aim() {
        let mut world=vi_world::test_util::small_world(96);
        let sand=world.materials().require("regolith").unwrap();
        let rubble=world.materials().require("anorthosite_sand").unwrap();
        let rock=world.materials().require("breccia").unwrap();
        let eye=(world.center()+Vec3::Y*(world.generator().surface_radius(Vec3::Y)+40.0)).floor()+Vec3::splat(0.5);
        let mut machines=MachineSystem::new(world.materials()).unwrap();
        let visible=[eye+Vec3::X*10.0,eye+Vec3::X*12.0,eye+Vec3::X*14.0,eye+Vec3::X*16.0];
        let rejected=[eye+Vec3::X*35.0,eye+Vec3::X*20.0+Vec3::Z*40.0,eye+Vec3::X*100.0,eye-Vec3::X*5.0];
        let all:Vec<_>=visible.into_iter().chain(rejected).map(|p|(p,Vec3::Y,sand)).collect();
        world.import_grains(&all);
        let wall=(eye+Vec3::X*25.0).floor().as_ivec3();assert!(world.set(wall,rock));
        let ball=eye+Vec3::X*18.0+Vec3::Z*3.0;
        assert!(world.launch_sand_ball(ball,rubble,8,Vec3::ZERO));
        let mut tools=full_kit();tools.tool=Tool::Vacuum;tools.sizes.backpack=4;
        tools.backpack.insert(sand,1);
        let before=world.grain_count();
        tools.apply(&mut world,&mut machines,None,eye,Vec3::X,blow(true,false),1.0/SIM_HZ);
        assert_eq!(tools.pending.len(),7,"four coherent units and three independent grains fit");
        assert_eq!(tools.reserved.get(&sand),Some(&3));assert_eq!(tools.reserved.get(&rubble),Some(&4));
        assert_eq!(tools.backpack_total(),1,"no credit before actual intake arrival");
        assert_eq!(world.grain_count()+tools.pending.len(),before);
        assert_eq!(world.export_sand_balls()[0].3,4);
        let remaining=world.export_individual_grains();
        assert!(remaining.iter().any(|g|g.0==visible[3]));
        for p in rejected {assert!(remaining.iter().any(|g|g.0==p),"blocked/outside/rear/out-of-range grain removed: {p:?}");}
        assert!((1..=VACUUM_PARTICLES_PER_TICK).contains(&world.flights().iter().filter(|f| f.tag==vi_world::FLIGHT_TAG_INTAKE).count()));
        for _ in 0..30 {tools.advance_pending();}
        assert_eq!(tools.backpack.get(&sand),Some(&4));assert_eq!(tools.backpack.get(&rubble),Some(&4));
        assert!(tools.pending.is_empty()&&tools.reserved.is_empty());
        assert_eq!(world.grain_count()+tools.backpack_total() as usize,before+1);
    }

    #[test]
    fn airborne_and_surface_intake_share_one_budget_and_shovel_stays_surface_only() {
        let mut world=vi_world::test_util::small_world(96);
        let sand=world.materials().require("regolith").unwrap();
        let eye=(world.center()+Vec3::Y*(world.generator().surface_radius(Vec3::Y)+40.0)).floor()+Vec3::splat(0.5);
        let cells=[(eye+Vec3::X*20.0).floor().as_ivec3(),(eye+Vec3::X*21.0).floor().as_ivec3(),(eye+Vec3::X*22.0).floor().as_ivec3()];
        for c in cells {world.set(c,sand);}
        world.import_grains(&[(eye+Vec3::X*10.0,Vec3::ZERO,sand),(eye+Vec3::X*11.0,Vec3::ZERO,sand)]);
        let mut tools=full_kit();tools.tool=Tool::Vacuum;tools.muzzle=(eye,Vec3::X);tools.aim=Some((cells[0].as_vec3()+Vec3::splat(0.5),20.0));
        let mut beam=tools.sizes.vacuum;beam.per_tick=3.0;
        tools.collect(&mut world,beam,false);
        assert_eq!(tools.pending.len(),3);assert_eq!(world.grain_count(),0);
        assert_eq!(cells.iter().filter(|&&c|world.get(c)==AIR).count(),1);
        world.import_grains(&[(eye+Vec3::X*10.0,Vec3::ZERO,sand)]);
        tools.tool=Tool::Shovel;tools.aim=None;tools.collect(&mut world,beam,true);
        assert_eq!(world.grain_count(),1);
        tools.tool=Tool::DrillVacuum;tools.campaign.drill_vacuum=true;
        let mut machines=MachineSystem::new(world.materials()).unwrap();
        tools.apply(&mut world,&mut machines,None,eye,Vec3::X,blow(true,false),1.0/SIM_HZ);
        assert_eq!(world.grain_count(),0,"combined drill's loose-air fallback must capture too");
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
        let eye = eye + Vec3::Y * 40.0;
        let look = Vec3::X;
        let origin = eye.floor().as_ivec3() + IVec3::X * 15;
        let cells = pile(&mut world, origin, regolith);
        let mut tools = full_kit();
        tools.muzzle = (eye + look * 2.0, look);
        tools.aim = Some((origin.as_vec3() + Vec3::new(4.0, 0.5, 0.5), 19.0));
        let per_tick = tools.sizes.vacuum.per_tick as u32;
        assert!(per_tick > 4);
        let mut peak = 0;
        let mut times = Vec::new();
        let mut taken = 0u32;
        for tick in 0..ticks {
            // Keep a full pile in the beam to exercise sustained maximum intake.
            for &cell in &cells {
                world.set(cell, regolith);
            }
            let started = std::time::Instant::now();
            world.advance_flights();
            tools.advance_pending();
            let before = world.flights().len();
            let room = tools.backpack_capacity() - tools.backpack_total() - tools.pending.len() as u32;
            tools.collect(&mut world, tools.sizes.vacuum, false);
            times.push(started.elapsed().as_secs_f64() * 1000.0);
            let spawned = world.flights().len() - before;
            let expect = per_tick.min(room);
            if expect > 0 {
                assert!((1..=4).contains(&spawned), "tick {tick}: {spawned} particles");
            }
            let removed = cells.iter().filter(|&&cell| world.get(cell) == AIR).count() as u32;
            assert_eq!(removed, expect, "material accounting changed");
            taken += removed;
            // Flying voxels are neither lost nor credited early.
            assert_eq!(tools.backpack_total() + tools.pending.len() as u32, taken);
            peak = peak.max(world.flights().len());
        }
        assert!(peak <= 4 * 24, "particles accumulated: {peak}");
        times.sort_by(f64::total_cmp);
        eprintln!("vacuum {ticks} ticks (tool only, no renderer): collected {taken}, peak visual particles {peak}; p50 {:.3} ms, p99 {:.3} ms, max {:.3} ms",
            times[times.len() / 2], times[times.len() * 99 / 100], times[times.len() - 1]);
    }

    #[test]
    fn a_sparse_stream_stays_visible_and_arrives_after_its_flight() {
        let mut world = moon_world(1200);
        let regolith = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let eye = eye + Vec3::Y * 40.0;
        let mut tools = full_kit();
        tools.muzzle = (eye, Vec3::X);
        let origin = eye.floor().as_ivec3() + IVec3::X * 15;
        world.set(origin, regolith);
        tools.aim = Some((origin.as_vec3() + Vec3::splat(0.5), 15.0));
        tools.collect(&mut world, tools.sizes.vacuum, false);
        assert_eq!(world.get(origin), AIR);
        assert_eq!(tools.backpack_total(), 0, "credited before arrival");
        assert_eq!(world.flights().len(), 1, "a sparse stream must stay visible");
        for _ in 0..30 {
            tools.advance_pending();
        }
        assert_eq!(tools.backpack.get(&regolith), Some(&1));
        assert!(tools.pending.is_empty());
    }

    #[test]
    fn released_vacuum_flights_arrive_even_after_switching_tools() {
        for switch_tool in [false, true] {
            let mut world = moon_world(1200);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let regolith = world.materials().require("regolith").unwrap();
            let (eye, _) = stand(&world);
            let eye = eye + Vec3::Y * 40.0;
            let cells = pile(&mut world, eye.floor().as_ivec3() + IVec3::X * 40, regolith);
            let total = cells.len() as u32;
            let mut tools = full_kit();
            tools.tool = Tool::Vacuum;
            for _ in 0..3 {
                world.advance_flights();
                let hit = aim_at(&world, eye, Vec3::X, 40.0);
                tools.apply(&mut world, &mut machines, hit, eye, Vec3::X, blow(true, false), 1.0 / SIM_HZ);
            }
            let remaining = cells.iter().filter(|&&c| world.get(c) == regolith).count() as u32;
            let flying = tools.pending.len() as u32;
            assert!(flying > 0);
            assert_eq!(tools.backpack_total() + flying + remaining, total);
            if switch_tool { tools.tool = Tool::Pickaxe; }
            world.advance_flights();
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
            assert!(!tools.pending.is_empty(), "flight ended prematurely");
            assert!(world.flights().iter().any(|f| f.tag == vi_world::FLIGHT_TAG_INTAKE));
            for _ in 0..30 {
                world.advance_flights();
                tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
                assert_eq!(world.grain_count(), 0, "in-flight matter spawned as debris");
            }
            assert!(tools.pending.is_empty() && tools.reserved.is_empty());
            assert_eq!(tools.backpack_total() + remaining, total);
        }
    }

    #[test]
    fn full_tools_do_not_start_but_can_still_empty() {
        let mut world = moon_world(1200);
        let material = world.materials().require("regolith").unwrap();
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let (eye, _) = stand(&world);
        for tool in [Tool::Shovel, Tool::Vacuum] {
            let mut tools = full_kit();
            tools.tool = tool;

            if tool == Tool::Shovel { tools.shovel_load.insert(material, tools.shovel_capacity()); }
            else { tools.backpack.insert(material, tools.backpack_capacity()); }
            assert!(!tools.intake_available());
            let before = tools.shovel_total() + tools.backpack_total();
            for _ in 0..60 {
                tools.apply(&mut world, &mut machines, None, eye, Vec3::X,
                    ToolInput { primary: true, primary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
                assert!(tools.swing.is_none());
                assert!(tools.pending.is_empty());
            }
            assert_eq!(tools.shovel_total() + tools.backpack_total(), before);
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X,
                ToolInput { secondary: true, secondary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
            if tool == Tool::Shovel {
                for _ in 0..SHOVEL_RELEASE_TICK {
                    tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
                }
            }
            assert!(tools.shovel_total() + tools.backpack_total() < before);
            assert!(tools.intake_available());
        }
    }

    #[test]
    fn collecting_tools_lock_the_first_resource_including_inflight_matter() {
        let mut tools = Toolbelt::new();
        let a: MaterialId = 1;
        let b: MaterialId = 2;
        // An arriving grain must lock the tool before it lands.
        tools.pending.push(Pending { material: a, age: 0, duration: 2, to_shovel: true });
        tools.shovel_reserved = 1;
        assert!(tools.has_room(a, true));
        assert!(!tools.has_room(b, true));
        tools.advance_pending();
        tools.advance_pending();
        assert!(!tools.has_room(b, true));
        tools.shovel_load.clear();
        assert!(tools.has_room(b, true));
        assert!(tools.reserve(a, false));
        assert!(!tools.has_room(b, false));
        tools.campaign.backpack = 1;
        assert!(tools.has_room(b, false));
        tools.campaign.backpack = 0;
        tools.reserved.clear();
        assert!(tools.has_room(b, false));
    }

    #[test]
    fn a_swing_collects_the_requested_fraction_from_a_large_pile() {
        let cfg = ProgressionConfig::load_default().unwrap();
        for tier in 0..4 {
            let mut world = moon_world(1200);
            let material = world.materials().require("regolith").unwrap();
            let (eye, _) = stand(&world);
            let mut tools = Toolbelt::new();
            tools.sync_campaign(CampaignProgress { shovel: tier + 1, ..Default::default() }, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
            tools.muzzle = (eye, Vec3::X);
            let origin = eye.floor().as_ivec3();
            tools.aim = Some(((origin + IVec3::new(3, 0, 0)).as_vec3() + Vec3::new(0.0, 0.5, 0.5), 10.0));
            tools.muzzle.0 = origin.as_vec3() + Vec3::splat(0.5);
            for x in -20..=22 { for y in -20..=20 { for z in -20..=20 {
                world.set(origin + IVec3::new(x, y, z), AIR);
            } } }
            for x in 3..22 { for y in -14..=14 { for z in -14..=14 {
                world.set(origin + IVec3::new(x, y, z), material);
            } } }
            let initial = 19 * 29 * 29;
            let portion = vi_machines::progression::SHOVEL_PORTIONS[tier as usize];
            let ticks = SHOVEL_SCOOP_TICKS.len() as u32;
            for tick in 0..ticks {
                let mut beam = tools.sizes.shovel;
                beam.per_tick = ((tick + 1) * portion / ticks - tick * portion / ticks) as f32;
                tools.vacuum_carry = 0.0;
                tools.collect(&mut world, beam, true);
                tools.advance_pending();
            }
            for _ in 0..24 { tools.advance_pending(); }
            assert_eq!(tools.shovel_total(), portion, "level {}", tier + 1);
            if tier == 3 {
                assert_eq!(tools.sizes.shovel.nozzle * tools.voxel_m, 0.75);
                assert_eq!(world.get(origin + IVec3::new(13, 0, 0)), AIR);
                assert_eq!(world.get(origin + IVec3::new(3, 8, 0)), material);
            }
            assert!(tools.tool_contact_count > 0, "real scooping must emit contact sounds");
            assert_eq!(tools.tool_contact_kind, Tool::Shovel);
            let mut remaining = 0;
            for x in 3..22 { for y in -14..=14 { for z in -14..=14 {
                remaining += u32::from(world.get(origin + IVec3::new(x, y, z)) == material);
            } } }
            assert_eq!(remaining + tools.shovel_total(), initial);
        }
    }

    #[test]
    fn collection_levels_match_requested_progression() {
        let cfg = ProgressionConfig::load_default().unwrap();
        let mut tools = Toolbelt::new();
        for tier in 0..4 {
            let campaign = CampaignProgress { shovel: tier + 1, vacuum: tier + 1, ..Default::default() };
            tools.sync_campaign(campaign, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
            let portion = vi_machines::progression::SHOVEL_PORTIONS[tier as usize];
            let ticks = SHOVEL_SCOOP_TICKS.len() as u32;
            let collected: u32 = (0..ticks).map(|t| (t + 1) * portion / ticks - t * portion / ticks).sum();
            assert_eq!(collected, [100, 200, 400, 800][tier as usize]);
            assert_eq!(tools.backpack_capacity(), [3200, 6400, 12800, 25600][tier as usize]);
            assert!((tools.sizes.vacuum.per_tick * SIM_HZ - [400.0, 800.0, 1200.0, 2400.0][tier as usize]).abs() < 0.01);
            assert!((tools.sizes.shovel.nozzle * tools.voxel_m - SHOVEL_RADIUS_M[tier as usize]).abs() < 0.001);
            assert!((tools.sizes.vacuum.nozzle * tools.voxel_m - VACUUM_RADIUS_M[tier as usize]).abs() < 0.001);
        }
    }

    #[test]
    fn pickaxe_blow_cracks_rock_and_every_voxel_is_chunk_or_sand() {
        let mut world = vi_world::test_util::small_world(160);
        let top = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        for x in -10..=10 { for y in -14..=0 { for z in -10..=10 { world.set(top + IVec3::new(x, y, z), rock); } } }
        let mut tools = Toolbelt::new();
        let cfg = ProgressionConfig::load_default().unwrap();
        tools.sync_campaign(CampaignProgress { pickaxe: 4, ..Default::default() }, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
        tools.tool = Tool::Pickaxe;
        let eye = top.as_vec3() + Vec3::new(0.5, 6.0, 0.5);
        let hit = vi_world::raycast(&world, eye, Vec3::NEG_Y, 20.0).expect("rock below");
        let before = world.fracture_ledger();
        tools.pickaxe_blow(&mut world, Some(&hit), eye, Vec3::NEG_Y);
        let after = world.fracture_ledger();
        assert!(after.granular_kg > before.granular_kg, "sand leaves the crack");
        assert!(world.grain_count() > 0 || world.fragment_count() > 0);
        assert_eq!(world.get(hit.cell), AIR, "the spot under the pick is crushed");
    }

    #[test]
    fn upgraded_tools_reach_hard_ores() {
        let cfg = ProgressionConfig::load_default().unwrap();
        let mut tools = Toolbelt::new();
        for level in 1..=4 {
            tools.sync_campaign(CampaignProgress { pickaxe: level, drill: level, ..Default::default() }, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
            assert_eq!(tools.hand_drill.max_hardness, mining_hardness(level));
        }
        let world = vi_world::test_util::small_world(32);
        for name in ["olivine_ore", "chromite_ore", "meteoritic_iron"] {
            let id = world.materials().require(name).unwrap();
            let hardness = world.materials().get(id).hardness;
            assert!(hardness > mining_hardness(1));
            assert!(hardness <= mining_hardness(4));
        }
    }

    #[test]
    fn e_takes_a_fragment_in_hand_and_puts_it_down_again() {
        let mut world = vi_world::test_util::small_world(160);
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0)).floor().as_ivec3();
        let rock = world.materials().require("basalt").unwrap();
        let cells: Vec<_> = (0..27).map(|i| base + IVec3::new(i % 3, i / 3 % 3, i / 9)).collect();
        for &c in &cells { world.set(c, rock); }
        let id = world.detach_fragment(&cells, Vec3::ZERO, Vec3::ZERO).unwrap();
        world.fragments_mut()[0].sleeping = true;
        let mass = world.fragments()[0].shape.mass_kg;
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let mut tools = Toolbelt::new();
        let eye = base.as_vec3() + Vec3::new(1.5, 1.5, -6.0);
        let take = ToolInput { carry: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, take, 1.0 / SIM_HZ);
        assert_eq!(tools.held_fragment(), Some(id));
        assert!(world.fragments()[0].held && !world.fragments()[0].sleeping);
        // It follows the eye while carried.
        let moved = eye + Vec3::new(5.0, 0.0, 0.0);
        tools.apply(&mut world, &mut machines, None, moved, Vec3::Z, ToolInput::default(), 1.0 / SIM_HZ);
        assert!((world.fragments()[0].position.x - moved.x).abs() < 0.01);
        let carried_kg: f64 = world.debris_cargo().iter().map(|c| c.mass_kg).sum();
        assert!((carried_kg - mass).abs() < 1e-6 * mass, "a carried piece still counts as mass");
        tools.apply(&mut world, &mut machines, None, moved, Vec3::Z, take, 1.0 / SIM_HZ);
        assert_eq!(tools.held_fragment(), None);
        let f = &world.fragments()[0];
        assert!(!f.held && f.velocity.z > 0.0, "put down with a gentle push forwards");
    }

    #[test]
    fn lifting_a_fragment_puts_the_tool_or_building_tool_away_and_putting_it_down_brings_it_back() {
        for stowed in [Tool::Pickaxe, Tool::Build(MachineKind::Platform)] {
            let mut world = vi_world::test_util::small_world(160);
            let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0)).floor().as_ivec3();
            let rock = world.materials().require("basalt").unwrap();
            let cells: Vec<_> = (0..27).map(|i| base + IVec3::new(i % 3, i / 3 % 3, i / 9)).collect();
            for &c in &cells { world.set(c, rock); }
            let id = world.detach_fragment(&cells, Vec3::ZERO, Vec3::ZERO).unwrap();
            world.fragments_mut()[0].sleeping = true;
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let mut tools = Toolbelt::new();
            tools.tool = stowed;
            let eye = base.as_vec3() + Vec3::new(1.5, 1.5, -6.0);
            let take = ToolInput { carry: true, ..Default::default() };
            tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, take, 1.0 / SIM_HZ);
            assert_eq!(tools.held_fragment(), Some(id));
            assert_eq!(tools.tool, Tool::Empty, "the hands hold only the rock");
            tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, take, 1.0 / SIM_HZ);
            assert_eq!(tools.held_fragment(), None);
            assert_eq!(tools.tool, stowed, "the tool returns when the rock is put down");
            // Choosing another tool while carrying lets the rock go instead.
            tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, take, 1.0 / SIM_HZ);
            assert_eq!(tools.held_fragment(), Some(id));
            tools.tool = Tool::Shovel;
            tools.apply(&mut world, &mut machines, None, eye, Vec3::Z, ToolInput::default(), 1.0 / SIM_HZ);
            assert_eq!(tools.held_fragment(), None);
            assert_eq!(tools.tool, Tool::Shovel);
            assert!(!world.fragments()[0].held);
        }
    }

    #[test]
    fn backpack_limit_is_per_material_and_counts_reserved_space() {
        let mut world = moon_world(1200);
        let regolith = world.materials().require("regolith").unwrap();
        let basalt = world.materials().require("basalt_gravel").unwrap();
        let (eye, _) = stand(&world);
        let eye = eye + Vec3::Y * 40.0;
        let mut tools = full_kit();
        tools.sizes.backpack = 100;
        tools.muzzle = (eye, Vec3::X);
        tools.backpack.insert(regolith, 100);
        let origin = eye.floor().as_ivec3() + IVec3::X * 10;
        tools.aim = Some((origin.as_vec3() + Vec3::splat(0.5), 10.0));
        world.set(origin, regolith);
        world.set(origin + IVec3::Y, basalt);
        tools.collect(&mut world, tools.sizes.vacuum, false);
        assert_eq!(world.get(origin), regolith, "a full material must stay in the world");
        assert_eq!(world.get(origin + IVec3::Y), AIR, "another material is not blocked");
        // Space promised to flying voxels is not offered twice.
        tools.backpack.insert(basalt, 99);
        world.set(origin + IVec3::Y * 2, basalt);
        world.set(origin + IVec3::Y * 3, basalt);
        tools.collect(&mut world, tools.sizes.vacuum, false);
        let promised = tools.backpack.get(&basalt).copied().unwrap_or(0) + tools.reserved.get(&basalt).copied().unwrap_or(0);
        assert!(promised <= 100, "{promised} voxels promised into a 100 voxel limit");
    }

    #[test]
    fn shovel_ejects_from_the_blade_and_keeps_cargo_if_the_blade_is_blocked() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let regolith = world.materials().require("regolith").unwrap();
        let rock = world.materials().require("anorthosite").unwrap();
        let (eye, _) = stand(&world);
        let eye = eye + Vec3::Y * 100.0;
        let blade = eye + Vec3::new(12.0, -6.0, 5.0);
        let mut tools = full_kit();
        tools.tool = Tool::Shovel;
        tools.shovel_load.insert(regolith, 100);
        let mut anchor = Basis { origin: blade, right: Vec3::X, up: Vec3::Y, forward: Vec3::Z };
        anchor.origin -= anchor.point(tool_model::working_point(Tool::Shovel, tools.tool_level(Tool::Shovel))) - blade;
        let click = ToolInput { secondary_pressed: true, anchor: Some(anchor), ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
        let held_pose = ToolInput { anchor: Some(anchor), ..Default::default() };
        for _ in 0..SHOVEL_RELEASE_TICK {
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, held_pose, 1.0 / SIM_HZ);
        }
        assert_eq!(tools.shovel_total(), 0);
        let balls = world.export_sand_balls();
        assert_eq!(balls.len(), 1);
        assert_eq!(tools.tool_contact_count, 1);
        assert_eq!(tools.tool_contact_kind, Tool::Shovel);
        let expected = blade + world.up_at(blade) * (world.sand_ball_radius(100) + 0.5);
        assert!(balls[0].0.abs_diff_eq(expected, 1e-4));
        for _ in 0..SHOVEL_POUR_TICKS {
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, ToolInput::default(), 1.0 / SIM_HZ);
        }
        world.set(blade.floor().as_ivec3(), rock);
        tools.shovel_load.insert(regolith, 100);
        tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
        for _ in 0..SHOVEL_RELEASE_TICK {
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, held_pose, 1.0 / SIM_HZ);
        }
        assert_eq!(tools.shovel_total(), 100, "blocked blade must not eject from the camera");
        assert_eq!(world.sand_ball_count(), 1);
        assert_eq!(tools.tool_contact_count, 1);
    }

    #[test]
    fn shovel_buffers_a_press_through_the_scoop_and_the_pour() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let material = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let eye = eye + Vec3::Y * 100.0;
        let mut tools = Toolbelt::new();
        let portion = vi_machines::progression::SHOVEL_PORTIONS[0];
        tools.shovel_capacity = portion * 4;
        tools.shovel_load.insert(material, portion * 3);
        let look = (Vec3::X - Vec3::Y).normalize();
        tools.apply(&mut world, &mut machines, None, eye, look,
            ToolInput { primary_pressed: true, ..Default::default() }, 1.0 / SIM_HZ);
        assert_eq!(tools.swing, Some(0));
        let click = ToolInput { secondary_pressed: true, ..Default::default() };
        let advance = |tools: &mut Toolbelt, world: &mut VoxelWorld, machines: &mut MachineSystem, input| {
            tools.apply(world, machines, None, eye, look, input, 1.0 / SIM_HZ);
        };
        advance(&mut tools, &mut world, &mut machines, click);
        for _ in 0..SHOVEL_CYCLE_TICKS {
            advance(&mut tools, &mut world, &mut machines, ToolInput::default());
        }
        assert_eq!(tools.shovel_pour, Some(0));
        advance(&mut tools, &mut world, &mut machines, click);
        for _ in 1..SHOVEL_RELEASE_TICK {
            assert_eq!(world.sand_ball_count(), 0, "release must wait for the thrust");
            advance(&mut tools, &mut world, &mut machines, ToolInput::default());
        }
        assert_eq!(tools.shovel_thrust(), 1.0);
        assert_eq!(world.sand_ball_count(), 1);
        let velocity = world.export_sand_balls()[0].1.normalize();
        assert!(velocity.dot(Vec3::X) > 0.9 && velocity.dot(Vec3::Y).abs() < 0.2);
        for _ in 0..SHOVEL_POUR_TICKS {
            advance(&mut tools, &mut world, &mut machines, ToolInput::default());
        }
        assert_eq!(world.sand_ball_count(), 2);
        assert_eq!(tools.shovel_total(), portion);
        advance(&mut tools, &mut world, &mut machines, click);
        tools.select(Tool::Empty);
        tools.select(Tool::Shovel);
        for _ in 0..SHOVEL_POUR_TICKS * 2 {
            advance(&mut tools, &mut world, &mut machines, ToolInput::default());
        }
        assert_eq!(world.sand_ball_count(), 2, "switching tools cancels the queued pour");
        assert_eq!(tools.shovel_total(), portion);
        assert_eq!(tools.shovel_thrust(), 0.0);
    }

    #[test]
    fn ejection_cadence_and_volume_follow_every_tool_level() {
        let cfg = ProgressionConfig::load_default().unwrap();
        for tool in [Tool::Vacuum, Tool::Shovel] {
            for tier in 1..=4 {
                let mut world = moon_world(1200);
                let mut machines = MachineSystem::new(world.materials()).unwrap();
                let material = world.materials().require("regolith").unwrap();
                let (eye, _) = stand(&world);
                let eye = eye + Vec3::Y * 100.0;
                let mut tools = full_kit();
                tools.sync_campaign(CampaignProgress { vacuum: tier, shovel: tier, ..Default::default() }, cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
                tools.tool = tool;
                let initial = 20_000;
                if tool == Tool::Vacuum { tools.backpack.insert(material, initial); }
                else { tools.shovel_load.insert(material, initial); }
                let interval = if tool == Tool::Vacuum { VACUUM_EJECT_TICKS } else { SHOVEL_POUR_TICKS };
                let portion = if tool == Tool::Vacuum { vi_machines::progression::VACUUM_RATES[tier as usize - 1] * VACUUM_EJECT_TICKS / SIM_HZ as u32 }
                    else { vi_machines::progression::SHOVEL_PORTIONS[tier as usize - 1] };
                let release = if tool == Tool::Shovel { SHOVEL_RELEASE_TICK } else { 0 };
                for tick in 0..interval * 3 {
                    tools.apply(&mut world, &mut machines, None, eye, Vec3::X, blow(false, true), 1.0 / SIM_HZ);
                    let launches = if tick < release { 0 } else { (tick - release) / interval + 1 };
                    let expected = launches * portion;
                    assert_eq!(initial - tools.backpack_total() - tools.shovel_total(), expected, "{tool:?}, level {tier}, tick {tick}");
                    assert_eq!(world.grain_count() as u32, expected);
                    let balls = world.export_sand_balls();
                    assert_eq!(balls.len() as u32, launches);
                    assert!(balls.iter().all(|ball| ball.3 == portion));
                    let speed = if tool == Tool::Vacuum { VACUUM_BEAM.eject_m_s }
                        else { SHOVEL_BEAM.eject_m_s };
                    if let Some(ball) = balls.last() {
                        assert!((ball.1.length() * tools.voxel_m - speed).abs() < 1e-4);
                    }
                    if tick % interval == release { assert!(tools.recoil_m_s.x < 0.0); }
                    else { assert_eq!(tools.recoil_m_s, Vec3::ZERO); }
                }
            }
        }
    }

    #[test]
    fn ejection_clicks_and_tool_switches_do_not_bypass_cadence() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let material = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let eye = eye + Vec3::Y * 100.0;
        let mut tools = full_kit();
        tools.tool = Tool::Vacuum;
        tools.backpack.insert(material, 10_000);
        let click = ToolInput { secondary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
        let emitted = world.grain_count();
        for tick in 1..VACUUM_EJECT_TICKS {
            tools.tool = if tick % 2 == 0 { Tool::Vacuum } else { Tool::Empty };
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
            assert_eq!(world.grain_count(), emitted);
        }
        tools.tool = Tool::Vacuum;
        tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
        assert_eq!(world.grain_count(), emitted * 2);
    }

    #[test]
    fn ejection_preserves_fraction_and_partial_inventory() {
        let mut world = moon_world(1200);
        let material = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let mut tools = full_kit();
        tools.tool = Tool::Vacuum;
        tools.muzzle = (eye + Vec3::Y * 100.0, Vec3::X);
        tools.backpack.insert(material, 100);
        let mut beam = tools.sizes.vacuum;
        beam.per_tick = 10.5 / VACUUM_EJECT_TICKS as f32;
        for expected in [10, 21, 31, 42] {
            tools.vacuum_eject.cooldown = 0;
            tools.blow(&mut world, beam, false, None);
            assert_eq!(world.grain_count(), expected);
        }
        tools.vacuum_eject.cooldown = 0;
        tools.backpack.insert(material, 3);
        let before = world.grain_count();
        tools.blow(&mut world, beam, false, None);
        assert_eq!(world.grain_count() - before, 3);
        assert_eq!(tools.backpack_total(), 0);
    }

    #[test]
    fn blowing_moves_backpack_into_flying_grains_without_creating_matter() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let regolith = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let level = world.up_at(eye).any_orthonormal_vector();
        let mut tools = full_kit();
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
    fn a_short_shovel_click_finishes_the_scoop_and_keeps_flying_matter() {
        for primary in [false, true] {
            let mut world = moon_world(1200);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let regolith = world.materials().require("regolith").unwrap();
            let (eye, _) = stand(&world);
            let look = world.up_at(eye).any_orthonormal_vector();
            let cells = pile(&mut world, (eye + look * 20.0).floor().as_ivec3(), regolith);
            let mut tools = Toolbelt::new();
            let click = ToolInput { primary, primary_pressed: true, ..Default::default() };
            let hit = aim_at(&world, eye, look, 20.0);
            tools.apply(&mut world, &mut machines, hit, eye, look, click, 1.0 / SIM_HZ);
            let mut saw_pending = false;
            for _ in 0..SHOVEL_CYCLE_TICKS + 30 {
                let hit = aim_at(&world, eye, look, 20.0);
                tools.apply(&mut world, &mut machines, hit, eye, look, ToolInput::default(), 1.0 / SIM_HZ);
                saw_pending |= !tools.pending.is_empty();
                assert_eq!(world.grain_count(), 0, "releasing the shovel dropped matter");
            }
            assert!(saw_pending, "the click never scooped matter");
            assert!(tools.shovel_total() > 0);
            assert!(tools.pending.is_empty());
            assert!(tools.swing.is_none(), "one click repeated the swing");
            let left = cells.iter().filter(|&&c| world.get(c) == regolith).count() as u32;
            assert_eq!(tools.shovel_total() + left, cells.len() as u32);
        }
    }

    #[test]
    fn shovel_keeps_its_load_when_switching_tools() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let regolith = world.materials().require("regolith").unwrap();
        let (eye, _) = stand(&world);
        let level = world.up_at(eye).any_orthonormal_vector();
        let origin = (eye + level * 20.0).floor().as_ivec3();
        let cells = pile(&mut world, origin, regolith);
        let total = cells.len() as u32;
        let mut tools = Toolbelt::new();
        assert_eq!(tools.tool, Tool::Shovel);
        let capacity = tools.shovel_capacity();
        assert_eq!(capacity, 100);
        // Hold LMB through several shovelfuls: the blade never takes more than one portion.
        for _ in 0..SHOVEL_CYCLE_TICKS * 3 {
            let hit = aim_at(&world, eye, level, 20.0);
            tools.apply(&mut world, &mut machines, hit, eye, level, blow(true, false), 1.0 / SIM_HZ);
            assert!(tools.shovel_total() + tools.shovel_reserved <= capacity);
        }
        for _ in 0..SHOVEL_CYCLE_TICKS + 30 {
            tools.apply(&mut world, &mut machines, None, eye, level, blow(false, false), 1.0 / SIM_HZ);
        }
        let left = cells.iter().filter(|&&c| world.get(c) == regolith).count() as u32;
        assert_eq!(tools.shovel_total() + left + world.grain_count() as u32, total, "shovel intake lost matter");
        assert!(tools.shovel_total() > 0 && tools.shovel_total() <= capacity);
        assert!(tools.backpack.is_empty(), "the shovel must not fill the backpack");
        // RMB pours it out as debris.
        let held = tools.shovel_total();
        let grains = world.grain_count();
        for _ in 0..40 {
            tools.apply(&mut world, &mut machines, None, eye, level, blow(false, true), 1.0 / SIM_HZ);
        }
        assert!(tools.shovel_total() < held);
        assert_eq!(held - tools.shovel_total(), (world.grain_count() - grains) as u32);
        // Switching tools keeps what is left on the blade.
        let rest = tools.shovel_total();
        if rest == 0 {
            tools.shovel_load.insert(regolith, 5);
        }
        let rest = tools.shovel_total();
        let grains_before_drop = world.grain_count();
        tools.tool = Tool::Pickaxe;
        tools.apply(&mut world, &mut machines, None, eye, level, ToolInput::default(), 1.0 / SIM_HZ);
        assert_eq!(tools.shovel_total(), rest, "tool change must preserve the shovel load");
        assert_eq!(world.grain_count(), grains_before_drop, "tool change must not spill shovel contents");
    }

    #[test]
    fn thrown_dynamite_lands_and_blows_up_after_its_fuse() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let (eye, down) = stand(&world);
        let look = (down + down.any_orthonormal_vector()).normalize();
        let mut tools = full_kit();
        tools.tool = Tool::Dynamite;
        let throw = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        tools.apply(&mut world, &mut machines, None, eye, look, throw, 1.0 / SIM_HZ);
        assert!(tools.dynamites.is_empty(), "the stick waits for the release");
        for _ in 0..THROW_RELEASE_TICK {
            tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / SIM_HZ);
        }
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
    fn the_stick_appears_exactly_on_the_release_tick_and_a_click_during_the_throw_adds_none() {
        let mut world = moon_world(1200);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let (eye, down) = stand(&world);
        let look = (down + down.any_orthonormal_vector()).normalize();
        let mut tools = full_kit();
        tools.tool = Tool::Dynamite;
        let click = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        let mut sticks = Vec::new();
        let mut phases = Vec::new();
        // Click on every tick for the whole throw, and for a while after it.
        for tick in 0..THROW_TICKS + COOLDOWN_TICKS {
            tools.apply(&mut world, &mut machines, None, eye, look, click, 1.0 / SIM_HZ);
            sticks.push(tools.dynamites.len());
            phases.push(tools.throw_phase(0.0));
            if tick < THROW_RELEASE_TICK {
                assert!(tools.dynamites.is_empty(), "tick {tick}: a stick before the release");
            }
        }
        // Tick 0 is the click, the stick is made on tick THROW_RELEASE_TICK and no second one follows
        // while the throw plays, nor during the cooldown that follows it.
        assert_eq!(sticks[THROW_RELEASE_TICK as usize - 1], 0);
        assert_eq!(sticks[THROW_RELEASE_TICK as usize], 1);
        assert!(sticks[..THROW_TICKS as usize].iter().all(|&n| n <= 1), "second stick during the throw: {sticks:?}");
        assert_eq!(phases[THROW_RELEASE_TICK as usize], Some(crate::body_rig::THROW_RELEASE), "the body's release phase is the stick's tick");
        assert_eq!(phases[THROW_TICKS as usize], None, "the throw ends after its last tick");
        // Once it ended and the cooldown has run out, the next click starts the next throw.
        for _ in 0..COOLDOWN_TICKS + 1 {
            tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / SIM_HZ);
        }
        tools.apply(&mut world, &mut machines, None, eye, look, click, 1.0 / SIM_HZ);
        assert!(tools.throw.is_some());
        // Switching tools in the middle cancels it: no stick appears.
        let before = tools.dynamites.len();
        tools.tool = Tool::Pickaxe;
        for _ in 0..THROW_TICKS {
            tools.apply(&mut world, &mut machines, None, eye, look, ToolInput::default(), 1.0 / SIM_HZ);
        }
        assert_eq!(tools.dynamites.len(), before, "a cancelled throw leaves no stick");
        assert!(tools.throw.is_none());
    }

    #[test]
    fn throw_ticks_agree_with_the_bodys_release_phase() {
        assert_eq!(THROW_RELEASE_TICK as f32 / THROW_TICKS as f32, crate::body_rig::THROW_RELEASE);
        let seconds = THROW_TICKS as f32 / SIM_HZ;
        assert!((seconds - crate::body_rig::THROW_DURATION_S).abs() < 0.04, "throw lasts {seconds} s");
    }

    #[test]
    fn a_stick_keeps_the_charge_of_the_level_it_was_thrown_at() {
        let broken = |level: u8| {
            let mut world = moon_world(1200);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let (eye, down) = stand(&world);
            let mut tools = full_kit();
            tools.tool = Tool::Dynamite;
            tools.campaign.dynamite = level;
            let cfg = vi_machines::ProgressionConfig::load_default().unwrap();
            tools.dynamite_energy_scale = cfg.dynamite_energy[level as usize - 1];
            let throw = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
            tools.apply(&mut world, &mut machines, None, eye, down, throw, 1.0 / SIM_HZ);
            for _ in 0..THROW_RELEASE_TICK {
                tools.apply(&mut world, &mut machines, None, eye, down, ToolInput::default(), 1.0 / SIM_HZ);
            }
            assert_eq!(tools.dynamites[0].level, level);
            // Upgrading after the throw must not change the stick in the air.
            tools.dynamite_energy_scale = 1.0;
            tools.campaign.dynamite = 1;
            for _ in 0..tools.sizes.dynamite_fuse_ticks {
                tools.apply(&mut world, &mut machines, None, eye, down, ToolInput::default(), 1.0 / SIM_HZ);
            }
            let (_, kinetic, _) = world.debris_kinetics();
            kinetic
        };
        let (one, eight) = (broken(1), broken(4));
        assert!((eight / one - 8.0).abs() < 0.5, "energy ratio {}", eight / one);
    }

    #[test]
    fn a_swing_runs_to_its_end_and_restarts_only_while_held() {
        let mut tools = Toolbelt::new();
        tools.tool = Tool::Shovel;
        assert_eq!(tools.swing_phase(0.0), None);
        tools.advance_swing(true, SHOVEL_CYCLE_TICKS);
        tools.advance_swing(false, SHOVEL_CYCLE_TICKS);
        assert_eq!(tools.swing, Some(1), "releasing the button does not cut the scoop short");
        for _ in 0..SHOVEL_CYCLE_TICKS - 2 {
            tools.advance_swing(false, SHOVEL_CYCLE_TICKS);
        }
        assert_eq!(tools.swing, Some(SHOVEL_CYCLE_TICKS - 1));
        tools.advance_swing(true, SHOVEL_CYCLE_TICKS);
        assert_eq!(tools.swing, Some(0), "held: the next scoop starts");
    }

    #[test]
    fn hammer_click_and_tool_switch_cannot_bypass_recovery() {
        assert_eq!(PICKAXE_CYCLE_TICKS, SHOVEL_CYCLE_TICKS);
        assert_eq!(PICKAXE_CYCLE_TICKS, 14);
        let cfg = vi_machines::ProgressionConfig::load_default().unwrap();
        for level in 1..=4u8 {
            let mut world = vi_world::test_util::small_world(96);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let mut tools = Toolbelt::new();
            tools.sync_campaign(CampaignProgress { pickaxe: level, shovel: level, ..Default::default() },
                cfg.tool_strength, cfg.backpack_capacity_voxels, cfg.shovel_capacity_voxels, cfg.dynamite_energy);
            let (eye, _) = stand(&world);
            tools.tool = Tool::Pickaxe;
            let click = ToolInput { primary_pressed: true, ..Default::default() };
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
            assert_eq!(tools.swing_phase(0.0), Some(0.0), "level {level}: even a miss immediately starts recovery");
            for tick in 1..PICKAXE_CYCLE_TICKS {
                tools.tool = if tick % 2 == 0 { Tool::Pickaxe } else { Tool::Empty };
                tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
                assert_eq!(tools.pickaxe_cooldown, PICKAXE_CYCLE_TICKS - tick, "level {level}: tick {tick}");
            }
            tools.tool = Tool::Pickaxe;
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, click, 1.0 / SIM_HZ);
            assert_eq!(tools.swing_phase(0.0), Some(0.0));
            let held = ToolInput { primary: true, ..Default::default() };
            for tick in 1..PICKAXE_CYCLE_TICKS {
                tools.apply(&mut world, &mut machines, None, eye, Vec3::X, held, 1.0 / SIM_HZ);
                assert_eq!(tools.pickaxe_cooldown, PICKAXE_CYCLE_TICKS - tick);
                assert!((tools.swing_phase(0.0).unwrap() - tick as f32 / PICKAXE_CYCLE_TICKS as f32).abs() < 0.001);
            }
            tools.apply(&mut world, &mut machines, None, eye, Vec3::X, held, 1.0 / SIM_HZ);
            assert_eq!(tools.pickaxe_cooldown, PICKAXE_CYCLE_TICKS, "level {level}: held input repeats at shovel cadence");
            assert_eq!(tools.swing_phase(0.0), Some(0.0));
        }
    }

    #[test]
    fn the_player_starts_with_shovel_hammer_and_no_buildings() {
        let tools = Toolbelt::new();
        assert_eq!(tools.tool_bar(), vec![Tool::Shovel, Tool::Pickaxe, Tool::LightCube]);
        assert_eq!(tools.build_tools().collect::<Vec<_>>(), vec![
            Tool::Rail(RailTool::Track),
            Tool::Rail(RailTool::Support),
            Tool::Rail(RailTool::Corner),
            Tool::Rail(RailTool::Cart),
        ], "rail tools are available before an unlock card");
        let mut tools = tools;
        tools.select(Tool::Build(MachineKind::Excavator));
        assert_eq!(tools.tool, Tool::Shovel, "locked selection is ignored");
    }

    #[test]
    fn wheel_and_keys_select_hand_tools_and_cancel_construction() {
        let mut tools = full_kit();
        let hand = tools.tool_bar();
        assert_eq!(hand, vec![Tool::Shovel, Tool::Vacuum, Tool::Pickaxe, Tool::HandDrill, Tool::Dynamite, Tool::LightCube]);
        tools.tool = Tool::HandDrill;
        tools.cycle(1);
        assert_eq!(tools.tool, Tool::Dynamite);
        tools.cycle(1);
        assert_eq!(tools.tool, Tool::LightCube);
        tools.cycle(1);
        assert_eq!(tools.tool, Tool::Shovel, "the tool bar wraps without reaching buildings");
        tools.select(Tool::Rail(RailTool::Track));
        assert_eq!(tools.tool_bar(), hand);
        tools.cycle(1);
        assert_eq!(tools.tool, Tool::Shovel);
        assert!(!tools.build_menu);
        tools.select_slot(0);
        assert_eq!(tools.tool, Tool::Empty);
    }

    #[test]
    fn new_buildings_have_prices_and_cross_the_tick_boundary_without_switching_bars() {
        let mut ui = full_kit();
        let mut sim = full_kit();
        let config = ProgressionConfig::load_default().unwrap();
        for kind in [MachineKind::Excavator, MachineKind::MiniExcavator, MachineKind::TunnelDrill, MachineKind::Crusher, MachineKind::Collector] {
            let tool = Tool::Build(kind);
            assert!(config.building_price(kind).is_some_and(|price| price.is_finite() && price > 0.0));
            assert_eq!(ui.build_tools().filter(|&entry| entry == tool).count(), 1);
            ui.select(tool);
            sim.copy_controls_from(&ui);
            assert_eq!(sim.tool, tool);
            assert!(!sim.tool_bar().contains(&tool));
            ui.select_slot(0);
            sim.copy_controls_from(&ui);
            assert_eq!(sim.tool, Tool::Shovel);
            assert!(!sim.build_menu);
        }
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

    #[test]
    fn the_shovel_swing_lasts_as_long_as_the_dig_clip() {
        let swing_s = SHOVEL_CYCLE_TICKS as f32 / SIM_HZ;
        assert!((swing_s - crate::body_rig::DIG_CLIP_S).abs() < 0.5 / SIM_HZ, "swing {swing_s} s vs clip");
        assert!(SHOVEL_SCOOP_TICKS.end <= SHOVEL_CYCLE_TICKS);
    }
}
