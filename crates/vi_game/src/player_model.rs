//! The player's body model and the position of the held item in first-person view.
//! The helmet is drawn separately.

use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use vi_core::units::VOXELS_PER_METRE as VPM;
use vi_core::MaterialRegistry;
use vi_physics::Player;
use vi_render::{ModelAsset, ModelInstance};
use vi_world::World;

use crate::body_rig::{BodyPose, Clip};
use crate::tool_model::{swing_pose, Basis, HeldTool};
use crate::tools::Tool;

const BODY_GLB: &[u8] = include_bytes!("../../../assets/models/human.glb");
const SHOVEL_GLB: &[u8] = include_bytes!("../../../assets/models/shovel.glb");
const DRILL_GLB: &[u8] = include_bytes!("../../../assets/models/hand_drill.glb");
const VACUUM_GLB: &[u8] = include_bytes!("../../../assets/models/vacuum.glb");
/// Standing height of the source model, metres. Scaled to the player's collision height.
const BODY_HEIGHT_M: f32 = 1.85;

/// Share of the head turn taken by the neck bone; the head bone takes the rest.
const NECK_SHARE: f32 = 0.4;

/// Skinned body of the player with clips for idle, running and tool work.
#[derive(Clone)]
pub struct PlayerModel {
    body: Arc<ModelAsset>,
    clips: [usize; Clip::ALL.len()],
    head: usize,
    neck: usize,
    hand_r: usize,
    hand_l: usize,
    tools: Arc<HandTools>,
}

/// Glossy models of the tools drawn in the hand of the third-person body.
struct HandTools {
    shovel: Arc<ModelAsset>,
    drill: Arc<ModelAsset>,
    /// The drill file also carries a stray shovel; its root is collapsed.
    drill_stray: Vec<usize>,
    vacuum: Arc<ModelAsset>,
}

/// How a tool sits in the hands, in tool space. The tool's `axis` is turned onto a direction
/// taken from the animated hands and its `side` onto the horizontal or vertical; `grip` is the
/// tool point that lies in the right palm.
struct Grip {
    axis: Vec3,
    side: Vec3,
    grip: Vec3,
}

const SHOVEL_GRIP: Grip = Grip { axis: Vec3::Y, side: Vec3::Z, grip: Vec3::new(0.0, 0.60, 0.0) };
const DRILL_GRIP: Grip = Grip { axis: Vec3::Y, side: Vec3::X, grip: Vec3::new(0.0, 0.10, 0.0) };
const VACUUM_GRIP: Grip = Grip { axis: Vec3::Z, side: Vec3::Y, grip: Vec3::new(0.0, 0.10, 0.0) };

/// Frame whose first axis is `axis` and whose second is `side` made perpendicular to it.
fn frame(axis: Vec3, side: Vec3) -> glam::Mat3 {
    let x = axis.normalize();
    let y = (side - x * side.dot(x)).normalize_or(x.any_orthonormal_vector());
    glam::Mat3::from_cols(x, y, x.cross(y))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModelPose {
    pub time: f32,
    pub work: f32,
    pub held: Option<HeldTool>,
}

struct Frame {
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    squash: f32,
}

impl Frame {
    fn point(&self, p: Vec3) -> Vec3 {
        self.origin + (self.right * p.x + self.up * p.y * self.squash + self.forward * p.z) * VPM
    }
}

impl PlayerModel {
    pub fn new(_materials: &MaterialRegistry) -> Result<Self> {
        let mut body = ModelAsset::from_slice(BODY_GLB)?;
        crate::svt::attach(&mut body, "human");
        let mut clips = [0; Clip::ALL.len()];
        for (slot, clip) in clips.iter_mut().zip(Clip::ALL) {
            *slot = body.animation_index(clip.name()).ok_or_else(|| anyhow::anyhow!("player body model has no clip {}", clip.name()))?;
        }
        let head = body.node_index("head.x").ok_or_else(|| anyhow::anyhow!("player body model has no head bone"))?;
        let neck = body.node_index("neck.x").ok_or_else(|| anyhow::anyhow!("player body model has no neck bone"))?;
        let hand_r = body.node_index("hand.r").ok_or_else(|| anyhow::anyhow!("player body model has no right hand bone"))?;
        let hand_l = body.node_index("hand.l").ok_or_else(|| anyhow::anyhow!("player body model has no left hand bone"))?;
        let load = |bytes: &[u8], name: &str| -> Result<ModelAsset> {
            let mut asset = ModelAsset::from_slice(bytes)?;
            crate::svt::attach(&mut asset, name);
            Ok(asset)
        };
        let drill = load(DRILL_GLB, "hand_drill")?;
        let drill_stray = drill.node_index("Лопата.002").into_iter().collect();
        let tools = HandTools { shovel: Arc::new(load(SHOVEL_GLB, "shovel")?), drill: Arc::new(drill), drill_stray, vacuum: Arc::new(load(VACUUM_GLB, "vacuum")?) };
        Ok(Self { body: Arc::new(body), clips, head, neck, hand_r, hand_l, tools: Arc::new(tools) })
    }

    fn clip_index(&self, clip: Clip) -> usize {
        self.clips[Clip::ALL.iter().position(|&c| c == clip).unwrap_or(0)]
    }

    /// Body standing on the player's feet and facing the rig's torso direction, playing the
    /// rig's clip. Crouching squashes it vertically like the first-person hands.
    pub fn body_instance(&self, player: &Player, world: &World, pose: &BodyPose, shadow_only: bool) -> ModelInstance {
        let (frame, _) = self.body_frame(player, world);
        let tilted_up = player.body_up(world);
        let forward = (pose.torso - tilted_up * pose.torso.dot(tilted_up)).normalize_or(frame.forward);
        let scale = player.config.height / BODY_HEIGHT_M * VPM;
        // glTF faces +Z with +X on the character's left.
        let left = -frame.right;
        let transform = Mat4::from_cols(
            (left * scale).extend(0.0),
            (tilted_up * scale * frame.squash).extend(0.0),
            (forward * scale).extend(0.0),
            frame.origin.extend(1.0),
        );
        // Model space: +Y up, +Z forward, +X left. Looking up turns the head about -X.
        let turn = |share: f32| Quat::from_rotation_y(pose.head_yaw * share) * Quat::from_rotation_x(-pose.head_pitch * share);
        let tweak = vi_render::PoseTweak {
            blend: pose.fade.map(|(clip, time, weight)| vi_render::ClipBlend { clip: self.clip_index(clip), time, weight }),
            turns: vec![(self.neck, turn(NECK_SHARE)), (self.head, turn(1.0 - NECK_SHARE))],
            hidden: vec![],
        };
        ModelInstance {
            asset: self.body.clone(), transform, animation: Some(self.clip_index(pose.clip)), time: pose.time,
            looping: pose.clip != Clip::ShovelDig, shadow_only, layer: vi_render::ModelLayer::Player,
            lod: vi_render::ModelLodPolicy::MeshOnly, pose_tweak: Some(Arc::new(tweak)),
        }
    }

    /// Model-space positions of the right and left palms in the body's current pose, and the
    /// body instance they belong to.
    fn hands(&self, body: &ModelInstance) -> (Mat4, Vec3, Vec3, Vec3) {
        let pose = body.asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref());
        let right = pose[self.hand_r];
        // The bone's Y axis runs along the hand towards the fingers.
        (body.transform, right.w_axis.truncate(), pose[self.hand_l].w_axis.truncate(), right.y_axis.truncate().normalize())
    }

    /// Whether the tool is drawn as its own model in the third-person hand.
    pub fn has_hand_model(tool: Tool) -> bool {
        matches!(tool, Tool::Shovel | Tool::HandDrill | Tool::Vacuum)
    }

    /// Tool model held in the hands of `body`, following the body's clip. `None` for tools drawn as boxes.
    pub fn tool_instance(&self, body: &ModelInstance, pose: &BodyPose, tool: Tool, shadow_only: bool) -> Option<ModelInstance> {
        let (to_world, right, left, finger) = self.hands(body);
        let (asset, grip, clip, hidden, axis_dir, side_dir) = match tool {
            // Blade-to-top runs from the left hand to the right; the blade lies flat.
            Tool::Shovel => (&self.tools.shovel, &SHOVEL_GRIP, match pose.clip {
                Clip::ShovelIdle => Some("Anim_Lopata_Idle"),
                Clip::ShovelRun => Some("Anim_Lopata_Run"),
                Clip::ShovelDig => Some("Anim_Lopata_Kopka"),
                _ => None,
            }, vec![], right - left, Vec3::Y),
            // The bit points where the fingers point; the crossbar stays horizontal.
            Tool::HandDrill => (&self.tools.drill, &DRILL_GRIP, (pose.clip == Clip::DrillWork).then_some("Anim_Drill_Work"), self.tools.drill_stray.clone(), finger, Vec3::X),
            Tool::Vacuum => (&self.tools.vacuum, &VACUUM_GRIP, None, vec![], finger, Vec3::Y),
            _ => return None,
        };
        let world = frame(axis_dir, side_dir);
        let local = frame(grip.axis, grip.side);
        let rotation = world * local.transpose();
        let matrix = Mat4::from_cols(
            rotation.x_axis.extend(0.0), rotation.y_axis.extend(0.0), rotation.z_axis.extend(0.0),
            (right - rotation * grip.grip).extend(1.0),
        );
        let animation = clip.and_then(|name| asset.animation_index(name));
        Some(ModelInstance {
            asset: asset.clone(), transform: to_world * matrix, animation, time: pose.time, looping: pose.clip != Clip::ShovelDig,
            shadow_only, layer: vi_render::ModelLayer::Player, lod: vi_render::ModelLodPolicy::MeshOnly,
            pose_tweak: (!hidden.is_empty()).then(|| Arc::new(vi_render::PoseTweak { hidden, ..Default::default() })),
        })
    }

    /// Frame of the right palm for tools drawn as boxes, taken from the animated body.
    pub fn body_hand_basis(&self, body: &ModelInstance) -> Basis {
        let (to_world, right, _, finger) = self.hands(body);
        let f = frame(finger, Vec3::Y);
        // Box models: z along the tool, y up, x right.
        let (forward, up, side) = (to_world.transform_vector3(f.x_axis), to_world.transform_vector3(f.y_axis), to_world.transform_vector3(f.z_axis));
        Basis { origin: to_world.transform_point3(right), right: side.normalize(), up: up.normalize(), forward: forward.normalize() }
    }

    fn arm_geometry(f: &Frame, player: &Player, pose: ModelPose, side: f32) -> (Frame, Vec3, Vec3, Vec3, Vec3) {
        let stride = player.walk_phase.sin() * player.walk_amount;
        let bob = (player.walk_phase * 2.0).sin() * player.walk_amount;
        let breathe = (pose.time * 1.7).sin() * 0.004;
        // Hammer and shovel work in slow swings: no drill shake, the swing moves the hand instead.
        let swings = pose.held.is_some_and(|h| matches!(h.tool, Tool::Pickaxe | Tool::Shovel));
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
        let height_offset = player.config.height - 1.8;
        let shoulder_y = 1.34 + height_offset;
        let shoulder = Vec3::new(side * 0.33, shoulder_y * squash, 0.04);
        // Keep the shoulder fixed while rotating the entire arm and held tool.
        let arm_frame = Frame {
            origin: f.point(Vec3::new(side * 0.33, shoulder_y, 0.04))
                - (f.right * shoulder.x + up * shoulder.y + forward * shoulder.z) * VPM,
            right: f.right,
            up,
            forward,
            squash: 1.0,
        };
        let elbow = Vec3::new(side * 0.31, (1.05 + height_offset) * squash + breathe + bob * 0.006, 0.24 - swing * 0.4 + reach * 0.3);
        let wrist = Vec3::new(
            side * 0.25,
            (1.24 + height_offset) * squash + breathe + bob * 0.012 + 0.04 * work + shake + hand.lift,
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

}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_render::{ClipBlend, PoseTweak};

    fn asset() -> ModelAsset {
        ModelAsset::from_slice(BODY_GLB).unwrap()
    }

    #[test]
    fn body_model_has_every_clip_and_head_bones() {
        let asset = asset();
        for clip in Clip::ALL {
            assert!(asset.animation_index(clip.name()).is_some(), "missing clip {}", clip.name());
        }
        assert!(asset.node_index("head.x").is_some() && asset.node_index("neck.x").is_some());
    }

    #[test]
    fn head_turn_rotates_the_head_bone_about_the_vertical_axis() {
        let asset = asset();
        let idle = asset.animation_index(Clip::Idle.name());
        let head = asset.node_index("head.x").unwrap();
        let plain = asset.pose_with(idle, 0.1, true, None)[head];
        let tweak = PoseTweak { blend: None, turns: vec![(head, Quat::from_rotation_y(70f32.to_radians()))], hidden: vec![] };
        let turned = asset.pose_with(idle, 0.1, true, Some(&tweak))[head];
        let (a, b) = (plain.transform_vector3(Vec3::Z), turned.transform_vector3(Vec3::Z));
        let angle = a.dot(b).clamp(-1.0, 1.0).acos().to_degrees();
        assert!((angle - 70.0).abs() < 1.0, "head turned {angle} degrees");
        // The bone pivot stays where the animation put it.
        assert!(plain.w_axis.truncate().distance(turned.w_axis.truncate()) < 1e-4);
    }

    #[test]
    fn crossfade_moves_between_two_clips() {
        let asset = asset();
        let idle = asset.animation_index(Clip::Idle.name());
        let run = asset.animation_index(Clip::Run.name()).unwrap();
        let foot = asset.node_index("foot.l").unwrap();
        let at = |w: f32| asset.pose_with(idle, 0.0, true, Some(&PoseTweak { blend: Some(ClipBlend { clip: run, time: 0.3, weight: w }), turns: vec![], hidden: vec![] }))[foot].w_axis.truncate();
        assert!(at(0.0).distance(asset.pose(idle, 0.0, true)[foot].w_axis.truncate()) < 1e-5);
        assert!(at(1.0).distance(asset.pose(Some(run), 0.3, true)[foot].w_axis.truncate()) < 1e-4);
        assert!(at(0.0).distance(at(1.0)) > 1e-3, "clips should differ at the foot");
    }
}

