//! First-person view of the player's suit.
//!
//! The camera sits inside the helmet, drawn by the final composite pass. Looking down shows the
//! collar, chest, belt and boots, and two forearms with gloves hang in the lower corners of the
//! view. Legs and boots are built on the collision boxes of [`Player`], so what the player sees is
//! exactly what blocks sand. Everything is drawn by the object pass as oriented boxes.

use glam::{Mat3, Quat, Vec3};
use vi_core::units::VOXELS_PER_METRE as VPM;
use vi_core::{CollisionShape, MaterialRegistry, OrientedBox};
use vi_physics::Player;
use vi_render::ObjectInstance;
use vi_world::World;

use crate::tool_model::{swing_pose, Basis, HeldTool, ToolPalette};
use crate::tools::Tool;

/// Edge of the seam grid drawn on suit faces, voxels (10 cm), which gives the voxel-art look.
const SEAM: f32 = 4.0;
/// Seam grid for small parts, which would otherwise be cut up by it.
const NO_SEAM: f32 = 0.0;

/// Material ids for the suit parts.
#[derive(Clone, Copy, Debug)]
pub struct PlayerModel {
    suit: u32,
    trim: u32,
    sole: u32,
    accent: u32,
    light: u32,
    tools: ToolPalette,
}

/// Animation inputs besides the player itself.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelPose {
    /// Seconds since start; drives the idle breathing sway.
    pub time: f32,
    /// 0..1 blend towards the tool-use arm pose.
    pub work: f32,
    /// Tool in the right hand.
    pub held: Option<HeldTool>,
    /// Backpack level I..IV on the back; 0 when none has been handed out.
    pub backpack: u8,
}

/// Top and bottom edge of the chest front, body-local metres (x right, y up, z forward). The front
/// is vertical and stays behind the eye (z 0.20) and ahead of nothing but the thighs, so looking
/// down does not hide the legs behind the torso.
const CHEST_TOP: Vec3 = Vec3::new(0.0, 1.47, 0.10);
const CHEST_BOTTOM: Vec3 = Vec3::new(0.0, 0.80, 0.10);

/// Outward normal of the chest front, pointing forward.
fn chest_normal() -> Vec3 {
    let along = (CHEST_BOTTOM - CHEST_TOP).normalize();
    Vec3::new(0.0, along.z, -along.y).normalize()
}

/// Player-aligned axes with a metre-based local coordinate system.
struct Frame {
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    /// Vertical scale of the body, 1 standing; below 1 while crouched.
    squash: f32,
}

impl Frame {
    /// Local metres (x right, y up, z forward) to world voxels.
    fn point(&self, p: Vec3) -> Vec3 {
        self.origin + (self.right * p.x + self.up * p.y * self.squash + self.forward * p.z) * VPM
    }

    /// Distance in metres between two local points after squashing.
    fn length(&self, a: Vec3, b: Vec3) -> f32 {
        (self.point(a) - self.point(b)).length() / VPM
    }

    fn rotation(&self) -> Quat {
        Quat::from_mat3(&Mat3::from_cols(self.right, self.up, -self.forward))
    }
}

impl PlayerModel {
    pub fn new(materials: &MaterialRegistry) -> Self {
        let id = |name: &str, fallback: u32| materials.id(name).map_or(fallback, u32::from);
        let suit = id("player_suit", 0);
        let sole = id("machine_dark", suit);
        Self {
            suit,
            trim: id("player_trim", sole),
            sole,
            accent: id("player_accent", suit),
            light: id("glow", suit),
            tools: ToolPalette::new(materials),
        }
    }

    /// Appends the visible parts of the suit.
    pub fn append(&self, out: &mut Vec<ObjectInstance>, player: &Player, world: &World, pose: ModelPose) {
        let (frame, _) = self.body_frame(player, world);
        self.torso(out, &frame);
        self.backpack(out, &frame, pose.backpack);
        self.arms(out, &frame, player, pose);
        // Shapes 1..3 are the legs, 3..5 the boots.
        for (index, shape) in player.collision_shapes(world)[1..].iter().enumerate() {
            if let CollisionShape::Box(shape) = shape {
                self.limb(out, shape, index < 2);
            }
        }
    }

    /// Chest, belt and pelvis, all in one vertical plane behind the camera: looking down shows
    /// the legs and boots, not a slab of torso.
    fn torso(&self, out: &mut Vec<ObjectInstance>, f: &Frame) {
        let rot = f.rotation();
        let mut put = |center: Vec3, half: Vec3, material: u32, block: f32| {
            out.push(ObjectInstance {
                center: f.point(center).to_array(),
                block,
                half_extents: (half * VPM).to_array(),
                material,
                rotation: rot.to_array(),
            });
        };
        // Pelvis; its front lines up with the chest front.
        put(Vec3::new(0.0, 0.745, -0.02), Vec3::new(0.25, 0.065 * f.squash, 0.12), self.suit, SEAM);
        let mut slab = |t: (f32, f32), half_x: f32, thickness: f32, lift: f32, x: f32, material: u32, block: f32| {
            let (top, bottom) = (CHEST_TOP, CHEST_BOTTOM);
            let (from, to) = (top.lerp(bottom, t.0), top.lerp(bottom, t.1));
            let normal = chest_normal();
            let center = (from + to) * 0.5 + normal * (lift - thickness) + Vec3::X * x;
            out.push(ObjectInstance {
                center: f.point(center).to_array(),
                block,
                half_extents: Vec3::new(half_x * VPM, f.length(to, from) * 0.5 * VPM, thickness * VPM).to_array(),
                material,
                rotation: segment_rotation(f, top, bottom).to_array(),
            });
        };
        // Chest shell, then the control panel with a status light and two switches.
        slab((0.0, 0.93), 0.25, 0.10, 0.0, 0.0, self.suit, SEAM);
        slab((0.16, 0.50), 0.14, 0.012, 0.012, 0.0, self.sole, NO_SEAM);
        slab((0.20, 0.26), 0.025, 0.006, 0.02, -0.07, self.light, NO_SEAM);
        slab((0.36, 0.42), 0.03, 0.006, 0.02, 0.02, self.accent, NO_SEAM);
        slab((0.36, 0.42), 0.03, 0.006, 0.02, 0.09, self.trim, NO_SEAM);
        // Belt with a red patch on the left hip.
        slab((0.93, 1.0), 0.265, 0.10, 0.012, 0.0, self.trim, NO_SEAM);
        slab((0.93, 1.0), 0.045, 0.01, 0.026, -0.19, self.accent, NO_SEAM);
    }

    /// Frame of the arm of `side` (-1 left, 1 right) and its joints in that frame's metres:
    /// shoulder, elbow, wrist and the hand. Shared by the drawing and by [`Self::hand_basis`], so
    /// the tool the simulation works with sits exactly where the model shows it.
    fn arm_geometry(f: &Frame, player: &Player, pose: ModelPose, side: f32) -> (Frame, Vec3, Vec3, Vec3, Vec3) {
        let stride = player.walk_phase.sin() * player.walk_amount;
        let bob = (player.walk_phase * 2.0).sin() * player.walk_amount;
        let breathe = (pose.time * 1.7).sin() * 0.004;
        // Hammer and shovel work in slow swings: no drill shake, the swing moves the hand instead.
        let swings = pose.held.is_some_and(|h| matches!(h.tool, Tool::Hammer | Tool::Shovel));
        let work = if swings { 0.0 } else { pose.work };
        let hand = pose.held.and_then(|h| h.visual_swing.or_else(|| h.swing.map(|phase| swing_pose(h.tool, phase)))).unwrap_or_default();
        let shake = (pose.time * 52.0).sin() * 0.006 * work;
        let reach = 0.10 * work + hand.reach;
        let (sin, cos) = player.pitch.sin_cos();
        let up = f.up * cos - f.forward * sin;
        let forward = f.forward * cos + f.up * sin;
        // Opposite arms swing opposite ways; the left arm follows the right leg.
        let swing = stride * side * 0.05;
        // The arm frame is not squashed: its points are squashed with the body here instead.
        let squash = f.squash;
        let shoulder = Vec3::new(side * 0.33, 1.34 * squash, 0.04);
        // Keep the shoulder fixed while rotating the entire arm and held tool.
        let arm_frame = Frame {
            origin: f.point(Vec3::new(side * 0.33, 1.34, 0.04))
                - (f.right * shoulder.x + up * shoulder.y + forward * shoulder.z) * VPM,
            right: f.right,
            up,
            forward,
            squash: 1.0,
        };
        let elbow = Vec3::new(side * 0.31, 1.05 * squash + breathe + bob * 0.006, 0.24 - swing * 0.4 + reach * 0.3);
        let wrist = Vec3::new(
            side * 0.25,
            1.24 * squash + breathe + bob * 0.012 + 0.04 * work + shake + hand.lift,
            0.60 + swing + reach,
        );
        let hand = wrist + (wrist - elbow).normalize() * 0.075;
        (arm_frame, shoulder, elbow, wrist, hand)
    }

    /// Frame of the right palm, where the tool is gripped.
    pub fn hand_basis(&self, player: &Player, world: &World, pose: ModelPose) -> Basis {
        let (f, ..) = self.body_frame(player, world);
        let (arm, _, _, _, hand) = Self::arm_geometry(&f, player, pose, 1.0);
        Basis { origin: arm.point(hand), right: arm.right, up: arm.up, forward: arm.forward }
    }

    fn body_frame(&self, player: &Player, world: &World) -> (Frame, Vec3) {
        let up = player.up(world);
        let mut forward = player.heading - up * player.heading.dot(up);
        if forward.length_squared() < 1e-8 {
            forward = up.any_orthonormal_vector();
        }
        let forward = forward.normalize();
        (Frame { origin: player.feet, right: forward.cross(up).normalize(), up, forward, squash: player.crouch_scale() }, up)
    }

    /// Backpack behind the shoulders; it grows with its level.
    fn backpack(&self, out: &mut Vec<ObjectInstance>, f: &Frame, level: u8) {
        if level == 0 {
            return;
        }
        let k = (level.clamp(1, 4) - 1) as f32;
        let rot = f.rotation();
        let mut put = |center: Vec3, half: Vec3, material: u32| {
            out.push(ObjectInstance {
                center: f.point(center).to_array(),
                block: NO_SEAM,
                half_extents: (half * VPM).to_array(),
                material,
                rotation: rot.to_array(),
            });
        };
        let (hw, hh, hd) = (0.20 + 0.03 * k, 0.26 + 0.05 * k, 0.07 + 0.025 * k);
        put(Vec3::new(0.0, 1.12, -0.12 - hd), Vec3::new(hw, hh, hd), self.sole);
        put(Vec3::new(0.0, 1.12 + hh, -0.12 - hd), Vec3::new(hw * 0.8, 0.02, hd * 0.8), self.trim);
        if level >= 2 {
            put(Vec3::new(-hw - 0.05, 1.05, -0.12 - hd), Vec3::new(0.05, hh * 0.7, hd * 0.8), self.accent);
            put(Vec3::new(hw + 0.05, 1.05, -0.12 - hd), Vec3::new(0.05, hh * 0.7, hd * 0.8), self.accent);
        }
        if level >= 3 {
            put(Vec3::new(0.0, 0.80, -0.12 - hd), Vec3::new(hw * 0.9, 0.06, hd * 1.1), self.suit);
        }
        if level >= 4 {
            put(Vec3::new(0.0, 1.12, -0.14 - 2.0 * hd), Vec3::new(hw * 0.5, hh * 0.6, 0.012), self.light);
        }
    }

    /// Both arms turn with the look pitch about their shoulders, preserving the walk cycle,
    /// breathing sway and tool-use pose. The right hand holds the tool.
    fn arms(&self, out: &mut Vec<ObjectInstance>, f: &Frame, player: &Player, pose: ModelPose) {
        for side in [-1.0_f32, 1.0] {
            let (arm_frame, shoulder, elbow, wrist, hand) = Self::arm_geometry(f, player, pose, side);
            let f = &arm_frame;
            self.segment(out, f, shoulder, elbow, 0.062, self.suit);
            // Red stripe on the lower upper arm and a trim band at the elbow.
            self.segment_part(out, f, shoulder, elbow, (0.55, 0.72), 0.068, self.accent);
            self.segment_part(out, f, shoulder, elbow, (0.92, 1.0), 0.066, self.trim);
            self.segment(out, f, elbow, wrist, 0.056, self.suit);
            self.segment_part(out, f, elbow, wrist, (0.78, 1.0), 0.062, self.trim);
            self.glove(out, f, wrist, hand);
            if let (1.0, Some(held)) = (side, pose.held) {
                let basis = Basis { origin: f.point(hand), right: f.right, up: f.up, forward: f.forward };
                self.tools.append_held(out, basis, held);
            }
        }
    }

    fn glove(&self, out: &mut Vec<ObjectInstance>, f: &Frame, wrist: Vec3, hand: Vec3) {
        self.segment(out, f, wrist, hand, 0.05, self.trim);
        // Fingers: a flat block ahead of the palm.
        let tip = hand + (hand - wrist).normalize() * 0.045;
        let hand_dir = (hand - wrist).normalize();
        let mid = (hand + tip) * 0.5;
        let rot = segment_rotation(f, hand, tip);
        out.push(ObjectInstance {
            center: f.point(mid).to_array(),
            block: NO_SEAM,
            half_extents: Vec3::new(0.046 * VPM, 0.025 * VPM, 0.03 * VPM).to_array(),
            material: self.sole,
            rotation: rot.to_array(),
        });
        // Thumb on the inner side of the hand.
        let side = -wrist.x.signum();
        let thumb = f.point(hand - hand_dir * 0.02 + Vec3::new(side * 0.05, 0.0, 0.0));
        out.push(ObjectInstance {
            center: thumb.to_array(),
            block: NO_SEAM,
            half_extents: Vec3::new(0.02 * VPM, 0.025 * VPM, 0.03 * VPM).to_array(),
            material: self.trim,
            rotation: f.rotation().to_array(),
        });
    }

    /// Box between two body-local points with a square cross section of half width `half`.
    fn segment(&self, out: &mut Vec<ObjectInstance>, f: &Frame, a: Vec3, b: Vec3, half: f32, material: u32) {
        self.segment_part(out, f, a, b, (0.0, 1.0), half, material);
    }

    /// Slice `span` (fractions along a to b) of a segment, for stripes and bands.
    #[allow(clippy::too_many_arguments)]
    fn segment_part(
        &self,
        out: &mut Vec<ObjectInstance>,
        f: &Frame,
        a: Vec3,
        b: Vec3,
        span: (f32, f32),
        half: f32,
        material: u32,
    ) {
        let (from, to) = (a.lerp(b, span.0), a.lerp(b, span.1));
        out.push(ObjectInstance {
            center: f.point((from + to) * 0.5).to_array(),
            block: if material == self.suit { SEAM } else { NO_SEAM },
            half_extents: Vec3::new(half * VPM, f.length(to, from) * 0.5 * VPM, half * VPM).to_array(),
            material,
            rotation: segment_rotation(f, from, to).to_array(),
        });
    }

    /// Leg or boot built on one collision box: the box itself sets position, tilt and size.
    fn limb(&self, out: &mut Vec<ObjectInstance>, shape: &OrientedBox, is_leg: bool) {
        let rot = Quat::from_mat3(&Mat3::from_cols(shape.axes[0], shape.axes[1], shape.axes[2]));
        let half = shape.half / VPM;
        let mut put = |center: Vec3, size: Vec3, material: u32, block: f32| {
            let c = shape.center + (shape.axes[0] * center.x + shape.axes[1] * center.y + shape.axes[2] * center.z) * VPM;
            out.push(ObjectInstance {
                center: c.to_array(),
                block,
                half_extents: (size * VPM).to_array(),
                material,
                rotation: rot.to_array(),
            });
        };
        if is_leg {
            // Leg: thigh, knee band, shin. Local +z is backwards. Squashes with the crouch.
            let k = half.y / 0.28;
            put(Vec3::new(0.0, 0.14 * k, 0.0), Vec3::new(half.x, 0.14 * k, half.z), self.suit, SEAM);
            put(Vec3::new(0.0, 0.0, 0.0), Vec3::new(half.x + 0.008, 0.03 * k, half.z + 0.008), self.trim, NO_SEAM);
            put(Vec3::new(0.0, -0.155 * k, 0.0), Vec3::new(half.x - 0.015, 0.125 * k, half.z - 0.015), self.suit, SEAM);
        } else {
            // Boot: sole, upper, ankle band and a red toe stripe.
            put(Vec3::new(0.0, -half.y + 0.02, 0.0), Vec3::new(half.x, 0.02, half.z), self.sole, NO_SEAM);
            put(Vec3::new(0.0, 0.02, 0.0), Vec3::new(half.x - 0.01, half.y - 0.025, half.z - 0.01), self.suit, SEAM);
            put(Vec3::new(0.0, half.y - 0.03, 0.06), Vec3::new(half.x, 0.03, 0.13), self.trim, NO_SEAM);
            put(Vec3::new(0.0, half.y - 0.03, -half.z + 0.05), Vec3::new(0.09, 0.012, 0.04), self.accent, NO_SEAM);
        }
    }
}

/// Orientation whose y axis runs from `b` to `a` (body-local metres), x kept close to "right".
fn segment_rotation(f: &Frame, a: Vec3, b: Vec3) -> Quat {
    let y = (f.point(a) - f.point(b)).normalize_or(f.up);
    let x = (f.right - y * f.right.dot(y)).normalize_or(f.right);
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
}

#[cfg(test)]
mod tests {
    use vi_physics::{PlayerConfig, PlayerInput};
    use vi_world::test_util::small_world;

    use super::*;
    use crate::tools::Tool;

    #[test]
    fn arms_and_tool_rotate_about_fixed_shoulders_with_look_pitch() {
        let world = small_world(640);
        let mut player = Player::new(Vec3::ZERO, Vec3::NEG_Z, PlayerConfig::default());
        let model = PlayerModel::new(world.materials());
        let rotation = Quat::from_rotation_z(0.7) * Quat::from_rotation_y(0.4);
        let frame = Frame {
            origin: Vec3::splat(100.0),
            right: rotation * Vec3::X,
            up: rotation * Vec3::Y,
            forward: rotation * Vec3::NEG_Z,
            squash: 1.0,
        };
        for work in [0.0, 1.0] {
            player.walk_phase = 1.2;
            player.walk_amount = work;
            let pose = ModelPose {
                time: 0.8,
                work,
                backpack: 1,
                held: Some(HeldTool { tool: Tool::HandDrill, fill: 0.0, working: work > 0.5, time: 0.8, swing: None, visual_swing: None, level: 1, payload: None }),
            };
            player.pitch = 0.0;
            let mut bare_arms = Vec::new();
            model.arms(&mut bare_arms, &frame, &player, ModelPose { held: None, ..pose });
            let left_parts = bare_arms.len() / 2;
            let mut neutral = Vec::new();
            model.arms(&mut neutral, &frame, &player, pose);
            for pitch in [-1.55, -0.6, 0.6, 1.55] {
                player.pitch = pitch;
                let mut tilted = Vec::new();
                model.arms(&mut tilted, &frame, &player, pose);
                assert_eq!(tilted.len(), neutral.len());
                let turn = Quat::from_axis_angle(frame.right, pitch);
                for (i, (before, after)) in neutral.iter().zip(&tilted).enumerate() {
                    let side = if i < left_parts { -1.0 } else { 1.0 };
                    let shoulder = frame.point(Vec3::new(side * 0.33, 1.34, 0.04));
                    let expected = shoulder + turn * (Vec3::from_array(before.center) - shoulder);
                    assert!(Vec3::from_array(after.center).distance(expected) < 0.001, "part {i}, pitch {pitch}");
                    let expected_rotation = turn * Quat::from_array(before.rotation);
                    assert!(expected_rotation.dot(Quat::from_array(after.rotation)).abs() > 0.99999);
                    assert!(Vec3::from_array(before.half_extents).distance(Vec3::from_array(after.half_extents)) < 0.001);
                    assert_eq!(before.material, after.material);
                }
            }
        }
    }

    /// Nothing may surround the camera: a box containing the eye would flicker or fill the view.
    #[test]
    fn no_part_touches_the_eye_in_any_pose() {
        let world = small_world(640);
        let dir = Vec3::new(0.05, 1.0, 0.08).normalize();
        let feet = world.center() + dir * (world.generator().surface_radius(dir) + 1.0);
        let mut player = Player::new(feet, Vec3::Z, PlayerConfig::default());
        let model = PlayerModel::new(world.materials());
        let poses = [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (4.0, 1.0, 1.0), (2.3, 0.5, 1.0)];
        let poses = poses.into_iter().chain((0..Tool::HOTBAR.len()).map(|i| (i as f32, 1.0, 1.0)));
        let poses = poses.flat_map(|pose| {
            // Preserve the neutral pose's 15 cm reserve; raised tools must still clear the
            // eye by 5 cm, well beyond the renderer's 0.05-voxel near plane.
            [(-0.1, 0.15), (-1.55, 0.05), (-0.8, 0.05), (0.0, 0.15), (0.8, 0.05), (1.55, 0.05)]
                .map(|(pitch, margin)| (pose, pitch, margin))
        });
        let poses: Vec<_> = poses.collect();
        for _ in 0..60 {
            player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
        }
        assert!(player.grounded);
        // Standing first, then settled into a crouch.
        let cases = poses.iter().map(|&pose| (pose, false)).chain(poses.iter().map(|&pose| (pose, true)));
        for (((phase, walk, work), pitch, margin_m), crouched) in cases {
            if crouched && !player.is_crouching() {
                for _ in 0..60 {
                    player.update(&world, &PlayerInput { crouch: true, ..Default::default() }, 1.0 / 60.0);
                }
                assert!(player.is_crouching() && player.crouch_scale() < 0.7);
            }
            player.pitch = pitch;
            player.walk_phase = phase;
            player.walk_amount = walk;
            let mut parts = Vec::new();
            let held = Some(HeldTool { tool: Tool::HOTBAR[(phase as usize) % Tool::HOTBAR.len()], fill: 1.0, working: work > 0.5, time: 3.0, swing: None, visual_swing: None, level: 4, payload: None });
            model.append(&mut parts, &player, &world, ModelPose { time: 3.0, work, held, backpack: 4 });
            assert!(parts.len() > 20, "suit is missing parts: {}", parts.len());
            let eye = player.eye(&world);
            for (i, part) in parts.iter().enumerate() {
                let rot = Quat::from_array(part.rotation);
                let local = rot.conjugate() * (eye - Vec3::from_array(part.center));
                let half = Vec3::from_array(part.half_extents);
                // Squashed torso brings the chest 3 cm closer to the eye; the 15 cm reserve
                // is a standing-pose target.
                let margin = if crouched { f32::min(margin_m, 0.10) } else { margin_m } * VPM;
                assert!(
                    local.abs().cmpge(half + Vec3::splat(margin)).any(),
                    "part {i} at {:?} is within {margin} voxels of the eye (pose {phase}/{walk}/{work}, pitch {pitch}), local {local:?}, half {half:?}",
                    part.center
                );
            }
        }
    }
}
