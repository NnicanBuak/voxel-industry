//! Voxel models of the hand tools and of thrown dynamite.
//!
//! A model is a short list of plain boxes sized in world voxels (2.5 cm), drawn by the object
//! pass. Model axes: x right, y up, z forward along the tool, origin in the palm of the right
//! glove. NOTE: no two parts may share a face plane facing the same way over a common area, or
//! the depth test flickers between them (z-fighting); details stick out by a fraction of a voxel.

use glam::{Mat3, Quat, Vec3};
use vi_core::MaterialRegistry;
use vi_machines::MachineKind;
use vi_render::ObjectInstance;

use crate::tools::{Asteroid, Dynamite, Tool, ASTEROID_RADIUS_M};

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
    Stick,
    Paper,
    Spark,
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

const GRIP: Part = part([-1.0, -4.0, -1.0], [1.0, 0.0, 1.0], Paint::Trim);

const DRILL: &[Part] = &[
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

/// Vacuum gun; the fill window and the nozzle glow are added by [`append_held`].
const VACUUM: &[Part] = &[
    GRIP,
    part([-2.5, 0.0, -5.0], [2.5, 5.0, 3.0], Paint::Light),
    part([-0.5, 5.0, -3.0], [0.5, 6.0, 1.0], Paint::Trim),
    part([-2.6, 0.4, -4.4], [2.6, 0.6, 2.4], Paint::Dark),
    part([-1.5, 1.0, 3.0], [1.5, 4.0, 11.0], Paint::Dark),
    part([-2.5, 0.0, 11.0], [2.5, 5.0, 13.0], Paint::Frame),
];

/// Upright hammer: the handle rises from the fist, the head's striking faces point
/// forward/back along Z so the forward face swings down onto the rock.
const HAMMER: &[Part] = &[
    part([-0.65, -3.0, -0.65], [0.65, 1.0, 0.65], Paint::Trim),
    part([-0.5, 1.0, -0.5], [0.5, 11.0, 0.5], Paint::Trim),
    part([-1.0, -3.5, -1.0], [1.0, -2.5, 1.0], Paint::Dark),
    part([-1.5, 11.0, -3.0], [1.5, 15.5, 3.0], Paint::Metal),
    part([-1.0, 11.5, -3.3], [1.0, 15.0, -3.0], Paint::Dark),
    part([-1.0, 11.5, 3.0], [1.0, 15.0, 3.3], Paint::Dark),
];

/// Shovel: a long handle and a flat blade out front.
const SHOVEL: &[Part] = &[
    GRIP,
    part([-0.5, 0.0, -4.0], [0.5, 1.0, 9.0], Paint::Trim),
    part([-1.0, -1.0, -4.5], [1.0, 1.5, -2.5], Paint::Dark),
    part([-2.5, -0.5, 9.0], [2.5, 0.5, 15.0], Paint::Metal),
    part([-2.4, 0.5, 9.0], [2.4, 1.5, 9.5], Paint::Dark),
];

/// Held stick, upright in the fist.
const DYNAMITE: &[Part] = &[
    part([-1.0, -2.0, -1.0], [1.0, 7.0, 1.0], Paint::Stick),
    part([-1.1, 0.0, -1.1], [1.1, 1.0, 1.1], Paint::Paper),
    part([-1.1, 4.0, -1.1], [1.1, 5.0, 1.1], Paint::Paper),
    part([-0.25, 7.0, -0.25], [0.25, 8.5, 0.25], Paint::Paper),
];

/// Thrown stick, centred on its position.
const THROWN: &[Part] = &[
    part([-1.0, -4.5, -1.0], [1.0, 4.5, 1.0], Paint::Stick),
    part([-1.1, -2.5, -1.1], [1.1, -1.5, 1.1], Paint::Paper),
    part([-1.1, 1.5, -1.1], [1.1, 2.5, 1.1], Paint::Paper),
    part([-0.25, 4.5, -0.25], [0.25, 6.0, 0.25], Paint::Paper),
];

/// Builder gun; its stripe and lens colour are added by [`append_held`].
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
    stick: u32,
    paper: u32,
    spark: u32,
    marker: u32,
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
        Tool::Hammer => &[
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

/// Placement of a model in the world.
#[derive(Clone, Copy, Debug)]
pub struct Basis {
    /// World voxel coordinates of the model origin.
    pub origin: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
}

impl Basis {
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
            stick: id("dynamite", accent),
            paper: id("dynamite_paper", dark),
            spark: id("spark", accent),
            marker: id("tool_marker", accent),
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
            Paint::Stick => self.stick,
            Paint::Paper => self.paper,
            Paint::Spark => self.spark,
        }
    }

    /// Appends the tool held in the right hand.
    pub fn append_held(&self, out: &mut Vec<ObjectInstance>, basis: Basis, held: HeldTool) {
        let swing = held.swing.map_or(0.0, |phase| swing_pose(held.tool, phase).pitch);
        let basis = basis.pitched(HELD_PITCH + swing);
        let spin = if held.working { held.time * BIT_RATE } else { 0.0 };
        for p in held_parts(held) {
            self.push(out, &basis, &p, spin);
        }
    }

    /// Appends the dig-area marker: a ring and rings of dots lying flat on the ground plane
    /// at `center` (voxels) with the given `normal`, hovering just above it.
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
                block: 0.0,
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
        for (ring, (scale, count)) in [(0.38, 7usize), (0.72, 14)].into_iter().enumerate() {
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
            let basis = Basis {
                origin: d.position,
                right: d.rotation * Vec3::X,
                up: d.rotation * Vec3::Y,
                forward: d.rotation * Vec3::NEG_Z,
            };
            for p in THROWN {
                self.push(out, &basis, p, 0.0);
            }
            let blink = if d.fuse < 30 { 2 } else { 6 };
            if (d.fuse / blink) % 2 == 0 {
                self.push(out, &basis, &part([-0.6, 6.0, -0.6], [0.6, 7.2, 0.6], Paint::Spark), 0.0);
            }
        }
    }

    pub fn append_asteroids(&self, out: &mut Vec<ObjectInstance>, asteroids: &[Asteroid]) {
        let r = ASTEROID_RADIUS_M * vi_core::units::VOXELS_PER_METRE;
        for asteroid in asteroids {
            // Interlocking rock blocks form a jagged silhouette.
            for (offset, half, material) in [
                (Vec3::ZERO, Vec3::new(0.8, 0.7, 0.8), self.rock),
                (Vec3::new(0.2, 0.0, 0.0), Vec3::new(0.8, 0.45, 0.5), self.crust),
                (Vec3::new(-0.1, 0.2, 0.1), Vec3::new(0.5, 0.8, 0.55), self.crust),
                (Vec3::new(0.35, 0.3, -0.3), Vec3::new(0.3, 0.3, 0.3), self.rock),
            ] {
                out.push(ObjectInstance {
                    center: (asteroid.position + offset * r).to_array(),
                    half_extents: (half * r).to_array(),
                    material,
                    block: 0.0,
                    rotation: Quat::IDENTITY.to_array(),
                });
            }
        }
    }

    fn push(&self, out: &mut Vec<ObjectInstance>, basis: &Basis, p: &Part, spin: f32) {
        let (min, max) = (Vec3::from_array(p.min), Vec3::from_array(p.max));
        let half = (max - min) * 0.5;
        let mut c = (min + max) * 0.5;
        let mut rotation = basis.rotation();
        if p.spins && spin != 0.0 {
            let (s, cs) = spin.sin_cos();
            let (ax, ay) = (BIT_AXIS[0], BIT_AXIS[1]);
            let (dx, dy) = (c.x - ax, c.y - ay);
            c.x = ax + dx * cs - dy * s;
            c.y = ay + dx * s + dy * cs;
            rotation *= Quat::from_rotation_z(spin);
        }
        out.push(ObjectInstance {
            center: (basis.origin + basis.right * c.x + basis.up * c.y + basis.forward * c.z).to_array(),
            block: 0.0,
            half_extents: half.to_array(),
            material: self.material(p.paint),
            rotation: rotation.to_array(),
        });
    }
}

/// Parts of the held tool in model voxels, including the ones that show its state.
fn held_parts(held: HeldTool) -> Vec<Part> {
    let mut extra: Vec<Part> = Vec::new();
    let model = match held.tool {
        Tool::Empty => return Vec::new(),
        Tool::HandDrill => DRILL,
        Tool::Hammer => HAMMER,
        Tool::Shovel => SHOVEL,
        Tool::Vacuum => {
            let top = 0.5 + 4.0 * held.fill.clamp(0.0, 1.0);
            if top > 0.6 {
                extra.push(part([2.5, 0.5, -4.0], [2.7, top, 2.0], Paint::Glow));
            }
            if held.working {
                extra.push(part([-1.5, 1.0, 13.0], [1.5, 4.0, 13.3], Paint::Glow));
            }
            VACUUM
        }
        Tool::Dynamite => {
            // The lit fuse flickers.
            if (held.time * 12.0).sin() > -0.3 {
                extra.push(part([-0.5, 8.5, -0.5], [0.5, 9.5, 0.5], Paint::Spark));
            }
            DYNAMITE
        }
        Tool::Asteroid => {
            extra.push(part([-1.0, 4.2, -2.0], [1.0, 4.5, 0.0], Paint::Accent));
            BUILDER
        }
        Tool::Build(_) => {
            let (stripe, lens) = match held.tool {
                Tool::Build(MachineKind::Conveyor) => (Paint::Dark, Paint::Glow),
                _ => (Paint::Frame, Paint::Glow),
            };
            extra.push(part([-2.1, 3.0, -4.1], [2.1, 4.1, 1.0], stripe));
            extra.push(part([-1.0, 1.0, 7.0], [1.0, 3.0, 7.5], lens));
            BUILDER
        }
    };
    model.iter().copied().chain(extra).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn no_two_parts_share_a_visible_face_plane() {
        let mut models: Vec<(String, Vec<Part>)> = Tool::HOTBAR
            .iter()
            .map(|&tool| (format!("{tool:?}"), held_parts(HeldTool { tool, fill: 1.0, working: true, time: 0.0, swing: None })))
            .collect();
        let mut thrown = THROWN.to_vec();
        thrown.push(part([-0.6, 6.0, -0.6], [0.6, 7.2, 0.6], Paint::Spark));
        models.push(("thrown dynamite".into(), thrown));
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
        for tool in Tool::HOTBAR {
            let mut out = Vec::new();
            palette.append_held(&mut out, basis, HeldTool { tool, fill: 0.5, working: true, time: 1.0, swing: None });
            assert!(out.len() >= 4, "{tool:?} has {} parts", out.len());
            // Small enough to sit in a hand: within 0.5 m of the palm.
            for o in &out {
                assert!(Vec3::from_array(o.center).length() < 20.0, "{tool:?} part at {:?}", o.center);
            }
        }
    }

    #[test]
    fn spinning_bit_stays_on_its_axis() {
        let palette = palette();
        let basis = Basis { origin: Vec3::ZERO, right: Vec3::X, up: Vec3::Y, forward: Vec3::Z };
        let bit = |time: f32| {
            let mut out = Vec::new();
            palette.append_held(&mut out, basis, HeldTool { tool: Tool::HandDrill, fill: 0.0, working: true, time, swing: None });
            // The bit core is the first spinning part.
            let i = DRILL.iter().position(|p| p.spins).unwrap();
            Vec3::from_array(out[i].center)
        };
        let a = bit(0.0);
        let b = bit(0.37);
        assert!((a - b).length() < 1e-3, "{a} vs {b}");
    }
}
