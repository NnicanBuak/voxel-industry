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
        Ok(Self { body: Arc::new(body), clips, head, neck })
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
        };
        ModelInstance {
            asset: self.body.clone(), transform, animation: Some(self.clip_index(pose.clip)), time: pose.time,
            looping: pose.clip != Clip::ShovelDig, shadow_only, layer: vi_render::ModelLayer::Player,
            lod: vi_render::ModelLodPolicy::MeshOnly, pose_tweak: Some(Arc::new(tweak)),
        }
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
        let tweak = PoseTweak { blend: None, turns: vec![(head, Quat::from_rotation_y(70f32.to_radians()))] };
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
        let at = |w: f32| asset.pose_with(idle, 0.0, true, Some(&PoseTweak { blend: Some(ClipBlend { clip: run, time: 0.3, weight: w }), turns: vec![] }))[foot].w_axis.truncate();
        assert!(at(0.0).distance(asset.pose(idle, 0.0, true)[foot].w_axis.truncate()) < 1e-5);
        assert!(at(1.0).distance(asset.pose(Some(run), 0.3, true)[foot].w_axis.truncate()) < 1e-4);
        assert!(at(0.0).distance(at(1.0)) > 1e-3, "clips should differ at the foot");
    }
}
