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
        let transform = Self::body_transform(&frame, player.body_up(world), pose.torso, player.config.height);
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

    /// Orthonormal body frame (scaled uniformly, squashed along its own up axis). The side axis
    /// comes from the torso, not the view: a head turn must not shear the body.
    fn body_transform(frame: &Frame, tilted_up: Vec3, torso: Vec3, height: f32) -> Mat4 {
        let forward = (torso - tilted_up * torso.dot(tilted_up)).normalize_or(frame.forward - tilted_up * frame.forward.dot(tilted_up)).normalize_or(tilted_up.any_orthonormal_vector());
        // glTF faces +Z with +X on the character's left.
        let left = tilted_up.cross(forward).normalize_or(-frame.right);
        let scale = height / BODY_HEIGHT_M * VPM;
        Mat4::from_cols((left * scale).extend(0.0), (tilted_up * scale * frame.squash).extend(0.0), (forward * scale).extend(0.0), frame.origin.extend(1.0))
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
    fn head_turns_keep_bone_lengths_and_scale() {
        let asset = asset();
        let clip = asset.animation_index(Clip::Run.name());
        let (head, neck) = (asset.node_index("head.x").unwrap(), asset.node_index("neck.x").unwrap());
        let (hand, foot) = (asset.node_index("hand.r").unwrap(), asset.node_index("foot.l").unwrap());
        let plain = asset.pose_with(clip, 0.2, true, None);
        let axis_lengths = |m: Mat4| [m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length()];
        for yaw in [-70.0f32, -35.0, 0.0, 35.0, 70.0] {
            for pitch in [-32.0f32, 0.0, 68.0] {
                let turn = |share: f32| Quat::from_rotation_y(yaw.to_radians() * share) * Quat::from_rotation_x(-pitch.to_radians() * share);
                let tweak = PoseTweak { blend: None, turns: vec![(neck, turn(0.4)), (head, turn(0.6))], hidden: vec![] };
                let turned = asset.pose_with(clip, 0.2, true, Some(&tweak));
                let pos = |p: &[Mat4], n: usize| p[n].w_axis.truncate();
                let d = |p: &[Mat4]| pos(p, head).distance(pos(p, neck));
                assert!((d(&plain) - d(&turned)).abs() < 1e-4 * d(&plain).max(1.0), "neck length changed at {yaw}/{pitch}");
                // Everything outside the head chain stays put.
                assert!(pos(&plain, hand).distance(pos(&turned, hand)) < 1e-5 && pos(&plain, foot).distance(pos(&turned, foot)) < 1e-5);
                for n in [head, neck] {
                    let (a, b) = (axis_lengths(plain[n]), axis_lengths(turned[n]));
                    for k in 0..3 {
                        assert!((a[k] - b[k]).abs() < 1e-4 * a[k].max(1e-3), "bone {n} scale changed: {a:?} vs {b:?}");
                    }
                    assert!(turned[n].determinant().is_finite() && turned[n].determinant().abs() > 1e-9);
                }
            }
        }
    }

    #[test]
    fn body_transform_is_a_pure_scaled_rotation_whatever_the_view() {
        let up = Vec3::Y;
        let frame = Frame { origin: Vec3::ZERO, right: Vec3::X, up, forward: Vec3::Z, squash: 1.0 };
        let tilted = (Vec3::Y + Vec3::X * 0.5).normalize();
        for torso in [Vec3::Z, Vec3::X, -Vec3::Z, (Vec3::X + Vec3::Z).normalize()] {
            for u in [up, tilted] {
                let m = PlayerModel::body_transform(&frame, u, torso, 1.8);
                let (x, y, z) = (m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate());
                assert!(x.dot(y).abs() < 1e-3 && y.dot(z).abs() < 1e-3 && x.dot(z).abs() < 1e-3, "sheared body");
                assert!((x.length() - y.length()).abs() < 1e-3 && (y.length() - z.length()).abs() < 1e-3);
                assert!(x.cross(y).dot(z) > 0.0, "mirrored body");
            }
        }
    }

    /// Farthest bound corner of the tool from the right palm and the grip's distance to the palm.
    fn tool_reach(tool: Tool, clip: Clip, time: f32) -> (f32, f32) {
        let materials = MaterialRegistry::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/materials.ron")).unwrap();
        let model = PlayerModel::new(&materials).unwrap();
        let pose = BodyPose { torso: Vec3::Z, head_yaw: 0.0, head_pitch: 0.0, clip, time, fade: None };
        let body = ModelInstance {
            asset: model.body.clone(), transform: Mat4::IDENTITY, animation: Some(model.clip_index(clip)), time, looping: true, shadow_only: false,
            layer: vi_render::ModelLayer::Player, lod: vi_render::ModelLodPolicy::MeshOnly, pose_tweak: None,
        };
        let inst = model.tool_instance(&body, &pose, tool, false).expect("tool model");
        let (min, max) = inst.asset.bounds().unwrap();
        let (_, right, ..) = model.hands(&body);
        let reach = (0..8)
            .map(|k| Vec3::new(if k & 1 == 0 { min.x } else { max.x }, if k & 2 == 0 { min.y } else { max.y }, if k & 4 == 0 { min.z } else { max.z }))
            .map(|c| inst.transform.transform_point3(c).distance(right))
            .fold(0.0, f32::max);
        let grip = match tool { Tool::Shovel => SHOVEL_GRIP.grip, Tool::HandDrill => DRILL_GRIP.grip, _ => VACUUM_GRIP.grip };
        (reach, inst.transform.transform_point3(grip).distance(right))
    }

    #[test]
    fn hand_tools_stay_in_the_palm_and_close_to_the_body() {
        for (tool, clip) in [(Tool::Shovel, Clip::ShovelIdle), (Tool::Shovel, Clip::ShovelRun), (Tool::Shovel, Clip::ShovelDig), (Tool::HandDrill, Clip::DrillWork), (Tool::Vacuum, Clip::Idle), (Tool::Vacuum, Clip::Run)] {
            for time in [0.0, 0.3, 0.7] {
                let (reach, grip) = tool_reach(tool, clip, time);
                eprintln!("{tool:?} {clip:?} t={time}: reach {reach:.2} m, grip off palm {grip:.3} m");
                assert!(grip < 0.05, "{tool:?} grip {grip} m from the palm");
                assert!(reach < 1.0, "{tool:?} reaches {reach} m from the palm");
            }
        }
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

