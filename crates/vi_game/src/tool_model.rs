//! Voxel models of the hand tools and of thrown dynamite.
//!
//! A model is a short list of plain boxes sized in world voxels (2.5 cm), drawn by the object
//! pass. Model axes: x right, y up, z forward along the tool, origin in the palm of the right
//! glove. NOTE: no two parts may share a face plane facing the same way over a common area, or
//! the depth test flickers between them (z-fighting); details stick out by a fraction of a voxel.

use glam::{Mat3, Quat, Vec3};
use vi_core::MaterialRegistry;
use vi_machines::Reward;
use vi_render::ObjectInstance;

use crate::meteors::Meteor;
use crate::tools::{Dynamite, Tool};

/// Material slot of a model part, resolved through [`ToolPalette`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paint {
    Frame,
    Dark,
    Light,
    Metal,
    Trim,
    Accent,
    Glow,
    Green,
    Stick,
    Paper,
    Spark,
    /// The material carried on the blade.
    Payload,
}

/// One box of a model, model voxels.
#[derive(Clone, Copy, Debug)]
struct Part {
    min: [f32; 3],
    max: [f32; 3],
    paint: Paint,
    /// Turns with the drill bit about the axis through [`BIT_AXIS`].
    spins: bool,
}

const fn part(min: [f32; 3], max: [f32; 3], paint: Paint) -> Part {
    Part { min, max, paint, spins: false }
}

const fn spinning(min: [f32; 3], max: [f32; 3], paint: Paint) -> Part {
    Part { min, max, paint, spins: true }
}

/// Drill bit axis in the x/y plane, model voxels.
const BIT_AXIS: [f32; 2] = [0.0, 2.0];
/// Bit speed while drilling, rad/s.
const BIT_RATE: f32 = 40.0;
/// Upward tilt of a held tool, radians.
const HELD_PITCH: f32 = 0.08;
/// Compact tools should be a little wider than the hammer, not several times its size.
const COMPACT_TOOL_SCALE: f32 = 0.3;

const GRIP: Part = part([-1.0, -4.0, -1.0], [1.0, 0.0, 1.0], Paint::Trim);

/// Tool levels run I..IV; anything outside is clamped.
fn tier(level: u8) -> usize {
    (level.clamp(1, 4) - 1) as usize
}

/// Drill: the body and the bit stay put, higher levels add reinforcement and modules.
fn drill_parts(level: u8) -> Vec<Part> {
    let mut parts = vec![
        GRIP,
        part([-2.0, 0.0, -4.0], [2.0, 4.0, 5.0], Paint::Frame),
        part([-1.5, 4.0, -3.0], [1.5, 5.0, 3.0], Paint::Dark),
        part([-0.5, 5.0, -1.0], [0.5, 5.3, 0.0], Paint::Glow),
        part([-1.5, 0.5, -6.0], [1.5, 3.5, -4.0], Paint::Accent),
        part([-1.5, 0.5, 5.0], [1.5, 3.5, 7.0], Paint::Metal),
        spinning([-0.5, 1.5, 7.0], [0.5, 2.5, 15.0], Paint::Metal),
        spinning([-1.0, 1.3, 8.0], [1.0, 2.7, 9.0], Paint::Dark),
        spinning([-0.7, 1.0, 10.5], [0.7, 3.0, 11.5], Paint::Dark),
        spinning([-1.0, 1.3, 13.0], [1.0, 2.7, 14.0], Paint::Dark),
    ];
    if level >= 2 {
        parts.push(part([-2.4, 0.5, -2.0], [-2.0, 3.5, 3.5], Paint::Metal));
        parts.push(part([2.0, 0.5, -2.0], [2.4, 3.5, 3.5], Paint::Metal));
        parts.push(part([-1.0, 5.0, 1.0], [1.0, 5.6, 3.0], Paint::Metal));
    }
    if level >= 3 {
        parts.push(part([-2.0, 0.2, 5.2], [2.0, 3.8, 6.2], Paint::Frame));
        parts.push(part([-1.2, 1.0, -9.0], [1.2, 3.0, -6.0], Paint::Dark));
    }
    if level >= 4 {
        parts.push(part([-1.0, 5.6, -3.0], [-0.6, 6.4, 0.5], Paint::Glow));
        parts.push(part([0.6, 5.6, -3.0], [1.0, 6.4, 0.5], Paint::Glow));
        parts.push(spinning([-0.4, 1.6, 15.0], [0.4, 2.4, 18.0], Paint::Metal));
    }
    parts
}

/// Mouth of the vacuum nozzle along the model's z axis, per level.
const VACUUM_TIP_Z: [f32; 4] = [13.0, 13.0, 15.0, 17.0];
/// Half width of the glowing mouth, per level.
const VACUUM_MOUTH_HALF: [f32; 4] = [1.5, 1.5, 2.0, 2.4];

/// Vacuum gun; the fill window and the nozzle glow are added by [`held_parts`]. Higher levels
/// bolt on reservoirs and a longer, flared nozzle.
fn vacuum_parts(level: u8) -> Vec<Part> {
    let mut parts = vec![
        GRIP,
        part([-2.5, 0.0, -5.0], [2.5, 5.0, 3.0], Paint::Light),
        part([-0.5, 5.0, -3.0], [0.5, 6.0, 1.0], Paint::Trim),
        part([-2.6, 0.4, -4.4], [2.6, 0.6, 2.4], Paint::Dark),
        part([-1.5, 1.0, 3.0], [1.5, 4.0, 11.0], Paint::Dark),
        part([-2.5, 0.0, 11.0], [2.5, 5.0, 13.0], Paint::Frame),
    ];
    if level >= 2 {
        parts.push(part([-4.6, 0.5, -4.0], [-2.5, 4.5, 1.0], Paint::Metal));
        parts.push(part([-4.4, 4.5, -3.5], [-2.7, 5.0, 0.5], Paint::Accent));
    }
    if level >= 3 {
        parts.push(part([-1.8, 6.0, -4.0], [1.8, 8.2, 1.5], Paint::Light));
        parts.push(part([-1.9, 7.0, -3.0], [1.9, 7.4, 0.5], Paint::Accent));
        parts.push(part([-2.0, 0.5, 13.0], [2.0, 4.5, 15.0], Paint::Frame));
    }
    if level >= 4 {
        parts.push(part([-4.4, 0.5, 1.5], [-2.5, 4.0, 3.0], Paint::Metal));
        parts.push(part([-3.0, -0.5, 15.0], [3.0, 5.5, 17.0], Paint::Dark));
    }
    parts
}

/// Upright hammer: the handle rises from the fist, the head's striking faces point
/// forward/back along Z so the forward face swings down onto the rock. The head grows with the
/// level; the handle stays in the palm.
const HAMMER_SCALE: f32 = 0.35;

fn hammer_head(level: u8) -> (f32, f32) {
    let k = tier(level) as f32;
    (3.0 + 0.6 * k, 8.5 + 0.9 * k)
}

fn hammer_parts(level: u8) -> Vec<Part> {
    let hw = 1.5 + 0.4 * tier(level) as f32;
    let (hz, top) = hammer_head(level);
    let mut parts = vec![
        part([-0.65, -3.0, -0.65], [0.65, 1.0, 0.65], Paint::Trim),
        part([-0.5, 1.0, -0.5], [0.5, 4.0, 0.5], Paint::Trim),
        part([-1.0, -3.5, -1.0], [1.0, -2.5, 1.0], Paint::Dark),
        part([-hw, 4.0, -hz], [hw, top, hz], Paint::Metal),
        part([-(hw - 0.5), 4.5, -hz - 0.3], [hw - 0.5, top - 0.5, -hz], Paint::Dark),
        part([-(hw - 0.5), 4.5, hz], [hw - 0.5, top - 0.5, hz + 0.3], Paint::Dark),
    ];
    if level >= 2 {
        parts.push(part([-1.0, 2.4, -1.0], [1.0, 3.6, 1.0], Paint::Accent));
    }
    if level >= 3 {
        parts.push(part([-0.8, top, -0.8], [0.8, top + 1.5, 0.8], Paint::Metal));
        parts.push(part([-hw - 0.25, 4.4, -hz + 0.6], [-hw, top - 0.4, hz - 0.6], Paint::Accent));
        parts.push(part([hw, 4.4, -hz + 0.6], [hw + 0.25, top - 0.4, hz - 0.6], Paint::Accent));
    }
    if level >= 4 {
        parts.push(part([-(hw - 1.0), 5.0, -hz - 0.55], [hw - 1.0, top - 1.5, -hz - 0.3], Paint::Glow));
        parts.push(part([-(hw - 1.0), 5.0, hz + 0.3], [hw - 1.0, top - 1.5, hz + 0.55], Paint::Glow));
    }
    // The 10 cm world grid is too coarse as a one-to-one scale for hand-tool details.
    // Scale around the palm so the grip stays attached to the hand at every level.
    for p in &mut parts {
        for axis in 0..3 { p.min[axis] *= HAMMER_SCALE; p.max[axis] *= HAMMER_SCALE; }
    }
    parts
}

/// Blade extents of the shovel (half width, far end along z), per level.
const SHOVEL_BLADE: [(f32, f32); 4] = [(2.5, 15.0), (3.2, 16.5), (3.9, 18.0), (4.6, 19.5)];

/// Shovel: a long handle and a flat blade out front that widens and lengthens with the level.
fn shovel_parts(level: u8) -> Vec<Part> {
    let (hw, far) = SHOVEL_BLADE[tier(level)];
    let mut parts = vec![
        GRIP,
        part([-0.5, 0.0, -4.0], [0.5, 1.0, 9.0], Paint::Trim),
        part([-1.0, -1.0, -4.5], [1.0, 1.5, -2.5], Paint::Dark),
        part([-hw, -0.5, 9.0], [hw, 0.5, far], Paint::Metal),
        part([-(hw - 0.1), 0.5, 9.0], [hw - 0.1, 1.5, 9.5], Paint::Dark),
    ];
    if level >= 2 {
        parts.push(part([-hw, 0.5, 9.5], [-hw + 0.5, 1.2, far - 1.0], Paint::Dark));
        parts.push(part([hw - 0.5, 0.5, 9.5], [hw, 1.2, far - 1.0], Paint::Dark));
    }
    if level >= 3 {
        parts.push(part([-0.4, -1.0, 9.5], [0.4, -0.5, far - 1.0], Paint::Accent));
    }
    if level >= 4 {
        parts.push(part([-hw + 0.4, 0.5, far - 0.5], [hw - 0.4, 0.8, far], Paint::Glow));
    }
    parts
}

/// Centre of the blade's top face, where a scooped portion sits, model voxels.
fn shovel_blade_centre(level: u8) -> Vec3 {
    let (_, far) = SHOVEL_BLADE[tier(level)];
    Vec3::new(0.0, 0.5, (9.0 + far) * 0.5)
}

/// Offsets (x, z) of the sticks in a bundle: one, a pair, a square, a ring of eight.
fn bundle(level: u8) -> Vec<(f32, f32)> {
    match tier(level) {
        0 => vec![(0.0, 0.0)],
        1 => vec![(-1.2, 0.0), (1.2, 0.0)],
        2 => vec![(-1.2, -1.2), (1.2, -1.2), (-1.2, 1.2), (1.2, 1.2)],
        _ => (0..9).filter(|&i| i != 4).map(|i| ((i % 3) as f32 * 2.3 - 2.3, (i / 3) as f32 * 2.3 - 2.3)).collect(),
    }
}

/// Half width of the tie band round a bundle, model voxels.
fn bundle_reach(level: u8) -> f32 {
    bundle(level).iter().fold(0.0f32, |m, &(x, z)| m.max(x.abs()).max(z.abs())) + 1.3
}

/// Held bundle, upright in the fist; a tie band holds the larger ones together.
fn dynamite_parts(level: u8) -> Vec<Part> {
    let mut parts = Vec::new();
    for (x, z) in bundle(level) {
        let o = |a: [f32; 3], b: [f32; 3], paint| part([a[0] + x, a[1], a[2] + z], [b[0] + x, b[1], b[2] + z], paint);
        parts.push(o([-1.0, -2.0, -1.0], [1.0, 7.0, 1.0], Paint::Stick));
        parts.push(o([-1.1, 0.0, -1.1], [1.1, 1.0, 1.1], Paint::Paper));
        parts.push(o([-1.1, 4.0, -1.1], [1.1, 5.0, 1.1], Paint::Paper));
        parts.push(o([-0.25, 7.0, -0.25], [0.25, 8.5, 0.25], Paint::Paper));
    }
    if level >= 2 {
        let reach = bundle_reach(level);
        parts.push(part([-reach, 2.0, -reach], [reach, 3.0, reach], Paint::Trim));
    }
    parts
}

/// Size of a dynamite bundle lying or flying in the world relative to the authored model; the
/// bundle in the hand keeps the authored size.
const WORLD_DYNAMITE_SCALE: f32 = 0.5;

/// Thrown bundle, centred on its position, at world size.
fn thrown_parts(level: u8) -> Vec<Part> {
    let mut parts = thrown_parts_authored(level);
    for part in &mut parts {
        for axis in 0..3 {
            part.min[axis] *= WORLD_DYNAMITE_SCALE;
            part.max[axis] *= WORLD_DYNAMITE_SCALE;
        }
    }
    parts
}

/// Thrown bundle at the authored size.
fn thrown_parts_authored(level: u8) -> Vec<Part> {
    let mut parts = Vec::new();
    for (x, z) in bundle(level) {
        let o = |a: [f32; 3], b: [f32; 3], paint| part([a[0] + x, a[1], a[2] + z], [b[0] + x, b[1], b[2] + z], paint);
        parts.push(o([-1.0, -4.5, -1.0], [1.0, 4.5, 1.0], Paint::Stick));
        parts.push(o([-1.1, -2.5, -1.1], [1.1, -1.5, 1.1], Paint::Paper));
        parts.push(o([-1.1, 1.5, -1.1], [1.1, 2.5, 1.1], Paint::Paper));
        parts.push(o([-0.25, 4.5, -0.25], [0.25, 6.0, 0.25], Paint::Paper));
    }
    if level >= 2 {
        let reach = bundle_reach(level);
        parts.push(part([-reach, -0.5, -reach], [reach, 0.5, reach], Paint::Trim));
    }
    parts
}

/// Builder gun; its stripe and lens colour are added by [`held_parts`].
const BUILDER: &[Part] = &[
    GRIP,
    part([-2.0, 0.0, -4.0], [2.0, 4.0, 4.0], Paint::Light),
    part([-1.5, 0.5, 4.0], [1.5, 3.5, 7.0], Paint::Dark),
    part([-1.0, -2.0, -3.0], [1.0, 0.0, -1.0], Paint::Dark),
];

/// Material ids for tool parts.
#[derive(Clone, Copy, Debug)]
pub struct ToolPalette {
    frame: u32,
    dark: u32,
    light: u32,
    metal: u32,
    rock: u32,
    crust: u32,
    trim: u32,
    accent: u32,
    glow: u32,
    green: u32,
    stick: u32,
    paper: u32,
    spark: u32,
    marker: u32,
    rail_error: u32,
}

/// What the right hand holds this frame.
#[derive(Clone, Copy, Debug)]
pub struct HeldTool {
    pub tool: Tool,
    /// Backpack fill, 0..1, shown on the vacuum's window.
    pub fill: f32,
    /// LMB or RMB is down: the drill spins, the vacuum nozzle glows.
    pub working: bool,
    /// Seconds since start.
    pub time: f32,
    /// Progress 0..1 of a hammer blow or a shovelful in progress.
    pub swing: Option<f32>,
    /// Frame-smoothed presentation pose; simulation anchors use the authoritative phase.
    pub visual_swing: Option<SwingPose>,
    /// Level I..IV of the tool, which sizes its model.
    pub level: u8,
    /// Material and fill (0..1) of the portion lying on the shovel blade.
    pub payload: Option<(u32, f32)>,
}

/// Where the working hand goes during a swing, relative to its resting place.
#[derive(Clone, Copy, Debug, Default)]
pub struct SwingPose {
    /// Wrist offset along the body's up axis, metres.
    pub lift: f32,
    /// Wrist offset forward, metres.
    pub reach: f32,
    /// Extra upward tilt of the tool, radians.
    pub pitch: f32,
}

impl SwingPose {
    /// Exponential damping gives the same response at any frame rate and no overshoot.
    pub fn approach(self, target: Self, dt: f32) -> Self {
        let blend = 1.0 - (-30.0 * dt.max(0.0)).exp();
        Self {
            lift: self.lift + (target.lift - self.lift) * blend,
            reach: self.reach + (target.reach - self.reach) * blend,
            pitch: self.pitch + (target.pitch - self.pitch) * blend,
        }
    }
}

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp_pose(a: SwingPose, b: SwingPose, t: f32) -> SwingPose {
    let t = ease(t);
    SwingPose { lift: a.lift + (b.lift - a.lift) * t, reach: a.reach + (b.reach - a.reach) * t, pitch: a.pitch + (b.pitch - a.pitch) * t }
}

/// Hand pose of `tool` at `phase` (0..1) of its cycle. The hammer is raised slowly, comes down
/// fast and lands at phase 0.5; the shovel is thrust forward and down, drawn up through the
/// pile (phase 0.3 to 0.55), then lifted and brought back.
pub fn swing_pose(tool: Tool, phase: f32) -> SwingPose {
    let rest = SwingPose::default();
    let keys: &[(f32, SwingPose)] = match tool {
        Tool::Pickaxe => &[
            (0.0, rest),
            (0.42, SwingPose { lift: 0.30, reach: -0.06, pitch: 0.45 }),
            (0.5, SwingPose { lift: -0.06, reach: 0.14, pitch: -1.25 }),
            (0.62, SwingPose { lift: -0.06, reach: 0.14, pitch: -1.25 }),
            (1.0, rest),
        ],
        Tool::Shovel => &[
            (0.0, rest),
            (0.3, SwingPose { lift: -0.10, reach: 0.20, pitch: -0.65 }),
            (0.55, SwingPose { lift: 0.04, reach: 0.08, pitch: 0.25 }),
            (0.8, SwingPose { lift: 0.14, reach: 0.04, pitch: 0.45 }),
            (1.0, rest),
        ],
        _ => return rest,
    };
    let phase = phase.clamp(0.0, 1.0);
    for pair in keys.windows(2) {
        let ((t0, a), (t1, b)) = (pair[0], pair[1]);
        if phase <= t1 {
            return lerp_pose(a, b, (phase - t0) / (t1 - t0));
        }
    }
    rest
}

/// Model-space point of the working end: the nozzle mouth of the vacuum, the middle of the
/// shovel blade. Other tools work where they strike, so the palm stands in for them.
pub fn working_point(tool: Tool, level: u8) -> Vec3 {
    let point = match tool {
        Tool::Vacuum => Vec3::new(0.0, 2.5, VACUUM_TIP_Z[tier(level)]),
        Tool::Shovel => shovel_blade_centre(level),
        _ => Vec3::ZERO,
    };
    if matches!(tool, Tool::Vacuum | Tool::HandDrill) { point * COMPACT_TOOL_SCALE } else { point }
}

/// The tool's own frame given the frame of the hand holding it: the held tilt plus the swing's.
pub fn held_basis(hand: Basis, tool: Tool, swing: Option<f32>) -> Basis {
    let swing = swing.map_or(0.0, |phase| swing_pose(tool, phase).pitch);
    hand.pitched(HELD_PITCH + swing)
}

/// Radius of the visible vacuum opening, in world voxels, at the actual model scale.
pub fn vacuum_mouth_radius(level: u8) -> f32 {
    VACUUM_MOUTH_HALF[tier(level)] * COMPACT_TOOL_SCALE
}

pub fn held_mouth(hand: Basis, held: HeldTool) -> (Vec3, Vec3) {
    let basis = held.visual_swing.map_or_else(|| held_basis(hand, held.tool, held.swing), |p| hand.pitched(HELD_PITCH + p.pitch));
    (basis.point(working_point(held.tool, held.level)), basis.forward)
}

/// Placement of a model in the world.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Basis {
    /// World voxel coordinates of the model origin.
    pub origin: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
}

impl Basis {
    /// World voxel position of a model-space point.
    pub fn point(&self, local: Vec3) -> Vec3 {
        self.origin + self.right * local.x + self.up * local.y + self.forward * local.z
    }

    /// The same basis turned up about its right axis by `angle` radians.
    pub fn pitched(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self { up: self.up * c - self.forward * s, forward: self.forward * c + self.up * s, ..self }
    }

    fn rotation(&self) -> Quat {
        Quat::from_mat3(&Mat3::from_cols(self.right, self.up, -self.forward))
    }
}

impl ToolPalette {
    pub fn new(materials: &MaterialRegistry) -> Self {
        let id = |name: &str, fallback: u32| materials.id(name).map_or(fallback, u32::from);
        let dark = id("machine_dark", 0);
        let accent = id("player_accent", dark);
        let spark_fallback = id("spark", accent);
        Self {
            frame: id("machine_frame", dark),
            dark,
            light: id("machine_light", dark),
            metal: id("tool_metal", dark),
            rock: id("asteroid_rock", dark),
            crust: id("asteroid_rock_dark", dark),
            trim: id("player_trim", dark),
            accent,
            glow: id("glow", dark),
            green: id("light_cube_green", id("glow", dark)),
            stick: id("dynamite", accent),
            paper: id("dynamite_paper", dark),
            spark: id("spark", accent),
            marker: id("tool_marker", accent),
            rail_error: id("rail_error", spark_fallback),
        }
    }

    fn material(&self, paint: Paint) -> u32 {
        match paint {
            Paint::Frame => self.frame,
            Paint::Dark => self.dark,
            Paint::Light => self.light,
            Paint::Metal => self.metal,
            Paint::Trim => self.trim,
            Paint::Accent => self.accent,
            Paint::Glow => self.glow,
            Paint::Green => self.green,
            Paint::Stick => self.stick,
            Paint::Paper => self.paper,
            Paint::Spark => self.spark,
            Paint::Payload => self.dark,
        }
    }

    /// Small, recognisable equipment models placed on the launch deck.
    pub fn append_reward(&self, out: &mut Vec<ObjectInstance>, reward: Reward, level: u8, position: Vec3, rotation: Quat) {
        let tool = match reward {
            Reward::Shovel => Some(Tool::Shovel), Reward::Pickaxe => Some(Tool::Pickaxe),
            Reward::Vacuum => Some(Tool::Vacuum), Reward::Drill => Some(Tool::HandDrill),
            Reward::Dynamite => Some(Tool::Dynamite), Reward::LightCube => Some(Tool::LightCube), _ => None,
        };
        let parts = if let Some(tool) = tool {
            held_parts(HeldTool { tool, fill: 0.0, working: false, time: 0.0, swing: None, visual_swing: None, level, payload: None })
        } else if reward == Reward::Jetpack {
            vec![part([-2.0, -2.0, -0.7], [2.0, 2.0, 0.7], Paint::Dark),
                part([-2.5, -2.5, -1.0], [-0.8, 2.5, 1.0], Paint::Metal),
                part([0.8, -2.5, -1.0], [2.5, 2.5, 1.0], Paint::Metal),
                part([-2.3, -3.0, -0.8], [-1.0, -2.5, 0.8], Paint::Glow),
                part([1.0, -3.0, -0.8], [2.3, -2.5, 0.8], Paint::Glow)]
        } else {
            vec![part([-2.0, -2.6, -0.8], [2.0, 2.6, 0.8], Paint::Dark),
                part([-1.6, 2.6, -0.6], [1.6, 3.0, 0.6], Paint::Trim),
                part([-2.6, -1.8, -0.7], [-2.0, 1.8, 0.7], Paint::Accent),
                part([2.0, -1.8, -0.7], [2.6, 1.8, 0.7], Paint::Accent),
                part([-1.0, -1.5, 0.8], [1.0, 1.5, 1.0], Paint::Glow)]
        };
        let min = parts.iter().fold(Vec3::splat(f32::INFINITY), |a, p| a.min(Vec3::from_array(p.min)));
        let max = parts.iter().fold(Vec3::splat(f32::NEG_INFINITY), |a, p| a.max(Vec3::from_array(p.max)));
        let center = (min + max) * 0.5;
        let scale = 4.0 / (max - min).max_element().max(1.0);
        for p in parts {
            let lo = Vec3::from_array(p.min);
            let hi = Vec3::from_array(p.max);
            out.push(ObjectInstance { center: (position + rotation * ((lo + hi) * 0.5 - center) * scale).to_array(),
                half_extents: ((hi - lo) * (scale * 0.5)).to_array(), rotation: rotation.to_array(), material: self.material(p.paint), block: 0.0 });
        }
    }

    /// Appends the tool held in the right hand.
    pub fn append_held(&self, out: &mut Vec<ObjectInstance>, basis: Basis, held: HeldTool) {
        let basis = if let Some(pose) = held.visual_swing { basis.pitched(HELD_PITCH + pose.pitch) } else { held_basis(basis, held.tool, held.swing) };
        self.append_posed(out, basis, held);
    }

    /// First-person hammer, with its striking face following the swing around the target.
    pub fn append_aimed_hammer(&self, out: &mut Vec<ObjectInstance>, surface: Basis, held: HeldTool) {
        let motion = held.swing.map(|p| swing_pose(Tool::Pickaxe, p)).unwrap_or_default();
        let impact = swing_pose(Tool::Pickaxe, 0.5);
        let pitch = -std::f32::consts::FRAC_PI_2 + motion.pitch - impact.pitch;
        let mut basis = surface.pitched(pitch);
        let (depth, height) = hammer_head(held.level);
        let face = Vec3::new(0.0, (4.0 + height) * 0.5, depth + 0.3) * HAMMER_SCALE;
        let lift = (motion.lift - impact.lift).max(0.0);
        let point = surface.origin + surface.up * ((0.05 + lift) * vi_core::units::VOXELS_PER_METRE);
        basis.origin += point - basis.point(face);
        self.append_posed(out, basis, held);
    }

    fn append_posed(&self, out: &mut Vec<ObjectInstance>, basis: Basis, held: HeldTool) {
        let spin = if held.working { held.time * BIT_RATE } else { 0.0 };
        let payload = held.payload.map_or(self.dark, |(material, _)| material);
        for p in held_parts(held) {
            self.push(out, &basis, &p, spin, payload);
        }
    }

    /// Appends the dig-area marker: a ring and rings of dots lying flat on the ground plane
    /// at `center` (voxels) with the given `normal`, hovering just above it.
    /// Materials of the refused-rail ghost: red route, hot offence, cyan arrows, yellow arcs.
    pub fn rail_ghost_materials(&self) -> crate::rail_ghost::GhostMaterials {
        crate::rail_ghost::GhostMaterials { ghost: self.rail_error, hot: self.spark, arrow: self.glow, arc: self.marker }
    }

    pub fn append_dig_marker(&self, out: &mut Vec<ObjectInstance>, center: Vec3, normal: Vec3, radius: f32) {
        const SEGMENTS: usize = 48;
        const HOVER: f32 = 0.35;
        let up = normal.normalize_or(Vec3::Y);
        let across = up.any_orthonormal_vector();
        let along = up.cross(across);
        let origin = center + up * HOVER;
        let mut flat = |at: f32, radial: Vec3, half: Vec3| {
            let tangent = up.cross(radial);
            let rotation = Quat::from_mat3(&Mat3::from_cols(tangent, up, radial));
            out.push(ObjectInstance {
                center: (origin + radial * at).to_array(),
                block: -1.0, // Dedicated overlay, excluded from normal object passes.
                half_extents: half.to_array(),
                material: self.marker,
                rotation: rotation.to_array(),
            });
        };
        let direction = |angle: f32| across * angle.cos() + along * angle.sin();
        let half_chord = std::f32::consts::PI * radius / SEGMENTS as f32 * 1.1;
        for i in 0..SEGMENTS {
            let angle = std::f32::consts::TAU * i as f32 / SEGMENTS as f32;
            flat(radius, direction(angle), Vec3::new(half_chord, 0.05, 0.22));
        }
        // Dots on concentric rings, each ring turned half a step from the last.
        for (ring, (scale, max_count)) in [(0.38, 5usize), (0.72, 10)].into_iter().enumerate() {
            // Keep dots separated on small areas instead of overlapping into wedges.
            let count = ((std::f32::consts::TAU * radius * scale / 2.5) as usize).min(max_count);
            if count < 3 { continue; }
            for i in 0..count {
                let angle = std::f32::consts::TAU * (i as f32 + 0.5 * ring as f32) / count as f32;
                flat(radius * scale, direction(angle), Vec3::new(0.35, 0.05, 0.35));
            }
        }
        flat(0.0, across, Vec3::new(0.35, 0.05, 0.35));
    }

    /// Appends thrown sticks; the fuse blinks faster in its last second.
    pub fn append_dynamite(&self, out: &mut Vec<ObjectInstance>, sticks: &[Dynamite]) {
        for d in sticks {
            let model = thrown_parts(d.level);
            let basis = Basis {
                origin: d.position,
                right: d.rotation * Vec3::X,
                up: d.rotation * Vec3::Y,
                forward: d.rotation * Vec3::NEG_Z,
            };
            for p in &model {
                self.push(out, &basis, p, 0.0, self.dark);
            }
            let blink = if d.fuse < 30 { 2 } else { 6 };
            if (d.fuse / blink) % 2 == 0 {
                let s = WORLD_DYNAMITE_SCALE;
                self.push(out, &basis, &part([-0.6 * s, 6.0 * s, -0.6 * s], [0.6 * s, 7.2 * s, 0.6 * s], Paint::Spark), 0.0, self.dark);
            }
        }
    }

    /// Jagged rock blocks for the meteors in flight.
    pub fn append_meteors(&self, out: &mut Vec<ObjectInstance>, meteors: &[Meteor]) {
        for meteor in meteors {
            self.append_rock(out, meteor.position, meteor.radius_m);
            self.append_meteor_beacon(out, meteor.position, meteor.direction(), meteor.radius_m);
        }
    }

    /// A cool glowing streak behind the rock and a small cross-shaped glint around it, so the
    /// fall catches the eye like a shooting star. Nothing burns: no flame colours, no debris.
    fn append_meteor_beacon(&self, out: &mut Vec<ObjectInstance>, position: Vec3, direction: Vec3, radius_m: f32) {
        // The glint stays readable at range: never thinner than a small block of the sky.
        let r = radius_m.max(0.5) * vi_core::units::VOXELS_PER_METRE;
        for half in [Vec3::new(2.4, 0.18, 0.18), Vec3::new(0.18, 2.4, 0.18), Vec3::new(0.18, 0.18, 2.4)] {
            out.push(ObjectInstance {
                center: position.to_array(),
                half_extents: (half * r).to_array(),
                material: self.glow,
                block: 0.0,
                rotation: Quat::IDENTITY.to_array(),
            });
        }
        const TAIL_SEGMENTS: u32 = 8;
        for i in 1..=TAIL_SEGMENTS {
            let fade = 1.0 - i as f32 / (TAIL_SEGMENTS + 1) as f32;
            out.push(ObjectInstance {
                center: (position - direction * (i as f32 * 1.6 * r)).to_array(),
                half_extents: Vec3::splat(0.45 * r * fade).to_array(),
                material: self.glow,
                block: 0.0,
                rotation: Quat::IDENTITY.to_array(),
            });
        }
    }

    pub fn append_beacon(&self, out: &mut Vec<ObjectInstance>, position: Vec3, up: Vec3, seconds: f32) {
        let rotation = Quat::from_rotation_arc(Vec3::Y, up.normalize_or(Vec3::Y));
        let scale = 0.30 * vi_core::units::VOXELS_PER_METRE / 6.0;
        let basis = Basis { origin: position - rotation * Vec3::Y * (3.0 * scale),
            right: rotation * Vec3::X, up: rotation * Vec3::Y, forward: rotation * -Vec3::Z };
        for mut piece in beacon_parts(-seconds, seconds <= 15.0) {
            for axis in 0..3 {
                piece.min[axis] *= scale;
                piece.max[axis] *= scale;
            }
            self.push(out, &basis, &piece, 0.0, 0);
        }
    }

    pub fn append_rock(&self, out: &mut Vec<ObjectInstance>, position: Vec3, radius_m: f32) {
        let r = radius_m * vi_core::units::VOXELS_PER_METRE;
        for (offset, half, material) in [
            (Vec3::ZERO, Vec3::new(0.8, 0.7, 0.8), self.rock),
            (Vec3::new(0.2, 0.0, 0.0), Vec3::new(0.8, 0.45, 0.5), self.crust),
            (Vec3::new(-0.1, 0.2, 0.1), Vec3::new(0.5, 0.8, 0.55), self.crust),
            (Vec3::new(0.35, 0.3, -0.3), Vec3::new(0.3, 0.3, 0.3), self.rock),
        ] {
            out.push(ObjectInstance {
                center: (position + offset * r).to_array(),
                half_extents: (half * r).to_array(),
                material,
                block: 0.0,
                rotation: Quat::IDENTITY.to_array(),
            });
        }
    }

    fn push(&self, out: &mut Vec<ObjectInstance>, basis: &Basis, p: &Part, spin: f32, payload: u32) {
        let (min, max) = (Vec3::from_array(p.min), Vec3::from_array(p.max));
        let half = (max - min) * 0.5;
        let mut c = (min + max) * 0.5;
        let mut rotation = basis.rotation();
        if p.spins && spin != 0.0 {
            let (s, cs) = spin.sin_cos();
            let (ax, ay) = (BIT_AXIS[0] * COMPACT_TOOL_SCALE, BIT_AXIS[1] * COMPACT_TOOL_SCALE);
            let (dx, dy) = (c.x - ax, c.y - ay);
            c.x = ax + dx * cs - dy * s;
            c.y = ay + dx * s + dy * cs;
            rotation *= Quat::from_rotation_z(spin);
        }
        out.push(ObjectInstance {
            center: (basis.origin + basis.right * c.x + basis.up * c.y + basis.forward * c.z).to_array(),
            block: 0.0,
            half_extents: half.to_array(),
            material: if p.paint == Paint::Payload { payload } else { self.material(p.paint) },
            rotation: rotation.to_array(),
        });
    }
}

/// Three illuminated bands chase upward. Keep the world light steady between
/// warning flashes so the light field does not need rebuilding every frame.
pub fn beacon_dim(seconds: f32) -> bool {
    seconds <= 15.0 && seconds.rem_euclid(1.0) < 0.25
}

fn beacon_parts(time: f32, warning: bool) -> [Part; 7] {
    let band = |i: usize| {
        let y = 0.95 + i as f32 * 1.44;
        let phase = (time * 0.75 - i as f32 / 3.0).rem_euclid(1.0);
        let paint = if warning && beacon_dim(-time) { Paint::Dark }
            else if phase < 0.33 { if warning { Paint::Spark } else { Paint::Glow } }
            else { Paint::Green };
        part([-2.47, y, -2.47], [2.47, y + 1.14, 2.47], paint)
    };
    [
        part([-3.0, 0.0, -3.0], [3.0, 0.76, 3.0], Paint::Frame),
        part([-2.27, 0.76, -2.27], [2.27, 5.24, 2.27], Paint::Dark),
        band(0), band(1), band(2),
        part([-3.0, 5.24, -3.0], [3.0, 5.84, 3.0], Paint::Metal),
        part([-1.45, 5.84, -1.45], [1.45, 6.0, 1.45], if warning { Paint::Spark } else { Paint::Green }),
    ]
}

/// Parts of the held tool in model voxels, including the ones that show its state.
fn held_parts(held: HeldTool) -> Vec<Part> {
    let level = held.level.clamp(1, 4);
    let mut parts = match held.tool {
        Tool::Empty => Vec::new(),
        Tool::HandDrill => drill_parts(level),
        Tool::Pickaxe => hammer_parts(level),
        Tool::Shovel => {
            let mut parts = shovel_parts(level);
            if let Some((_, fill)) = held.payload {
                // A heap of the scooped material on the blade, sized by how full the blade is.
                let (hw, far) = SHOVEL_BLADE[tier(level)];
                let height = 0.4 + 2.2 * fill.clamp(0.0, 1.0);
                parts.push(part([-(hw - 0.6), 0.5, 10.0], [hw - 0.6, 0.5 + height, far - 1.2], Paint::Payload));
            }
            parts
        }
        Tool::Vacuum => {
            let mut parts = vacuum_parts(level);
            let top = 0.5 + 4.0 * held.fill.clamp(0.0, 1.0);
            if top > 0.6 {
                parts.push(part([2.5, 0.5, -4.0], [2.7, top, 2.0], Paint::Glow));
            }
            if held.working {
                let (tip, half) = (VACUUM_TIP_Z[tier(level)], VACUUM_MOUTH_HALF[tier(level)]);
                parts.push(part([-half, 1.0, tip], [half, 4.0, tip + 0.3], Paint::Glow));
            }
            parts
        }
        Tool::Dynamite => {
            let mut parts = dynamite_parts(level);
            // The lit fuse flickers.
            if (held.time * 12.0).sin() > -0.3 {
                parts.push(part([-0.5, 8.5, -0.5], [0.5, 9.5, 0.5], Paint::Spark));
            }
            parts
        }
        Tool::LightCube => beacon_parts(held.time, false).to_vec(),
        Tool::Build(_) | Tool::Rail(_) => {
            let (stripe, lens) = match held.tool {
                _ => (Paint::Frame, Paint::Glow),
            };
            let mut parts = BUILDER.to_vec();
            parts.push(part([-2.1, 3.0, -4.1], [2.1, 4.1, 1.0], stripe));
            parts.push(part([-1.0, 1.0, 7.0], [1.0, 3.0, 7.5], lens));
            parts
        }
    };
    if matches!(held.tool, Tool::Vacuum | Tool::HandDrill | Tool::Dynamite | Tool::LightCube | Tool::Build(_) | Tool::Rail(_)) {
        for part in &mut parts {
            for axis in 0..3 {
                part.min[axis] *= COMPACT_TOOL_SCALE;
                part.max[axis] *= COMPACT_TOOL_SCALE;
            }
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_smoothing_is_frame_rate_independent_and_recovers_without_a_snap() {
        let target = swing_pose(Tool::Pickaxe, 0.5);
        let run = |fps: u32| {
            let mut pose = SwingPose::default();
            for _ in 0..fps { pose = pose.approach(target, 1.0 / fps as f32); }
            for _ in 0..fps / 10 { pose = pose.approach(SwingPose::default(), 1.0 / fps as f32); }
            pose
        };
        let (slow, fast) = (run(30), run(240));
        assert!((slow.pitch - fast.pitch).abs() < 1e-5);
        assert!((slow.lift - fast.lift).abs() < 1e-5);
        let recovering = target.approach(SwingPose::default(), 1.0 / 240.0);
        assert!(recovering.pitch.abs() > 0.0 && recovering.pitch.abs() < target.pitch.abs());
        assert!((recovering.pitch - target.pitch).abs() < 0.15);
    }

    fn palette() -> ToolPalette {
        let world = vi_world::test_util::small_world(64);
        ToolPalette::new(world.materials())
    }

    /// Two parts whose faces lie in one plane, face the same way and overlap would z-fight.
    fn coplanar_face(a: &Part, b: &Part) -> Option<(usize, bool)> {
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let overlap = |k: usize| a.max[k].min(b.max[k]) - a.min[k].max(b.min[k]) > 1e-4;
            if !(overlap(u) && overlap(v)) {
                continue;
            }
            if (a.min[axis] - b.min[axis]).abs() < 1e-4 {
                return Some((axis, false));
            }
            if (a.max[axis] - b.max[axis]).abs() < 1e-4 {
                return Some((axis, true));
            }
        }
        None
    }

    #[test]
    fn beacon_chases_and_only_flashes_during_the_last_fifteen_seconds() {
        assert!(!beacon_dim(16.1));
        assert!(beacon_dim(14.1));
        assert!(!beacon_dim(14.6));
        let a = beacon_parts(0.0, false);
        let b = beacon_parts(0.5, false);
        assert!(a.iter().zip(b).any(|(x, y)| x.paint != y.paint));
        assert!(beacon_parts(-14.1, true)[2..5].iter().all(|p| p.paint == Paint::Dark));
    }

    #[test]
    fn no_two_parts_share_a_visible_face_plane() {
        let mut models: Vec<(String, Vec<Part>)> = Vec::new();
        for level in 1..=4 {
            for &tool in &Tool::HOTBAR {
                let held = HeldTool { tool, fill: 1.0, working: true, time: 0.0, swing: None, visual_swing: None, level, payload: Some((0, 1.0)) };
                models.push((format!("{tool:?} {level}"), held_parts(held)));
            }
            let mut thrown = thrown_parts(level);
            thrown.push(part([-0.6, 6.0, -0.6], [0.6, 7.2, 0.6], Paint::Spark));
            models.push((format!("thrown dynamite {level}"), thrown));
        }
        for (name, parts) in &models {
            for (i, a) in parts.iter().enumerate() {
                for b in &parts[i + 1..] {
                    if let Some((axis, positive)) = coplanar_face(a, b) {
                        panic!("{name}: {a:?} and {b:?} share a face on axis {axis} (max side: {positive})");
                    }
                }
            }
        }
    }

    #[test]
    fn every_hotbar_tool_has_a_model() {
        let palette = palette();
        let basis = Basis { origin: Vec3::ZERO, right: Vec3::X, up: Vec3::Y, forward: Vec3::Z };
        for level in 1..=4 {
            for tool in Tool::HOTBAR {
                let mut out = Vec::new();
                palette.append_held(&mut out, basis, HeldTool { tool, fill: 0.5, working: false, time: 1.0, swing: None, visual_swing: None, level, payload: None });
                assert!(out.len() >= 4, "{tool:?} {level} has {} parts", out.len());
                // Small enough to sit in a hand: within 1 m of the palm.
                for o in &out {
                    assert!(Vec3::from_array(o.center).length() < 24.0, "{tool:?} {level} part at {:?}", o.center);
                }
            }
        }
    }

    fn extent(parts: &[Part]) -> Vec3 {
        let min = parts.iter().fold(Vec3::splat(f32::INFINITY), |a, p| a.min(Vec3::from_array(p.min)));
        let max = parts.iter().fold(Vec3::splat(f32::NEG_INFINITY), |a, p| a.max(Vec3::from_array(p.max)));
        max - min
    }

    #[test]
    fn dynamite_is_half_size_in_the_world_and_full_size_in_the_hand() {
        for level in 1..=4u8 {
            let world = extent(&thrown_parts(level));
            let authored = extent(&thrown_parts_authored(level));
            assert!((world - authored * 0.5).abs().max_element() < 1e-4, "level {level}: world {world:?} vs authored {authored:?}");
            // At time 0.4 the fuse spark is off, so only the bundle itself is measured.
            let held = held_parts(HeldTool { tool: Tool::Dynamite, fill: 0.0, working: false, time: 0.4, swing: None, visual_swing: None, level, payload: None });
            let expected = extent(&dynamite_parts(level)) * COMPACT_TOOL_SCALE;
            assert!((extent(&held) - expected).abs().max_element() < 1e-4, "level {level}: hand {:?} vs {expected:?}", extent(&held));
        }
    }

    #[test]
    fn levels_grow_the_working_part_and_keep_the_palm_grip() {
        let size = |tool: Tool, level: u8| {
            let parts = held_parts(HeldTool { tool, fill: 0.0, working: false, time: 0.0, swing: None, visual_swing: None, level, payload: None });
            parts.iter().map(|p| {
                let d = Vec3::from_array(p.max) - Vec3::from_array(p.min);
                d.x * d.y * d.z
            }).sum::<f32>()
        };
        for tool in [Tool::Shovel, Tool::Pickaxe, Tool::HandDrill, Tool::Vacuum, Tool::Dynamite] {
            for level in 1..4 {
                assert!(size(tool, level + 1) > size(tool, level), "{tool:?} level {} is not bigger than {level}", level + 1);
            }
        }
        // The handle stays in the palm: the part count never loses the first part.
        for level in 1..=4 {
            assert_eq!(held_parts(HeldTool { tool: Tool::Shovel, fill: 0.0, working: false, time: 0.0, swing: None, visual_swing: None, level, payload: None })[0].min, GRIP.min);
        }
        assert!(working_point(Tool::Vacuum, 4).z > working_point(Tool::Vacuum, 1).z);
        assert!(working_point(Tool::Shovel, 4).z > working_point(Tool::Shovel, 1).z);
    }

    #[test]
    fn drill_bit_orientation_matches_its_rotation_about_the_shaft() {
        let palette = palette();
        let basis = Basis { origin: Vec3::ZERO, right: Vec3::X, up: Vec3::Y, forward: Vec3::NEG_Z };
        let mut out = Vec::new();
        let angle = std::f32::consts::FRAC_PI_2;
        palette.append_held(&mut out, basis, HeldTool { tool: Tool::HandDrill, fill: 0.0, working: true, time: angle / BIT_RATE, swing: None, visual_swing: None, level: 1, payload: None });
        let i = drill_parts(1).iter().position(|p| p.spins).unwrap();
        let rotation = Quat::from_array(out[i].rotation);
        let tilted = basis.pitched(HELD_PITCH);
        assert!((rotation * Vec3::X - tilted.up).length() < 1e-4);
        assert!((rotation * Vec3::Z + tilted.forward).length() < 1e-4);
    }

    #[test]
    fn spinning_bit_stays_on_its_axis() {
        let palette = palette();
        let basis = Basis { origin: Vec3::ZERO, right: Vec3::X, up: Vec3::Y, forward: Vec3::Z };
        let bit = |time: f32| {
            let mut out = Vec::new();
            palette.append_held(&mut out, basis, HeldTool { tool: Tool::HandDrill, fill: 0.0, working: true, time, swing: None, visual_swing: None, level: 1, payload: None });
            // The bit core is the first spinning part.
            let i = drill_parts(1).iter().position(|p| p.spins).unwrap();
            Vec3::from_array(out[i].center)
        };
        let a = bit(0.0);
        let b = bit(0.37);
        assert!((a - b).length() < 1e-3, "{a} vs {b}");
    }
}
