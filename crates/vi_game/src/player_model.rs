//! The player's body model and the position of the held item in first-person view.
//! The helmet is drawn separately.

use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Vec3};
use vi_core::units::VOXELS_PER_METRE as VPM;
use vi_core::MaterialRegistry;
use vi_physics::Player;
use vi_render::{ModelAsset, ModelInstance};
use vi_world::World;

use crate::tool_model::{swing_pose, Basis, HeldTool};
use crate::tools::Tool;

const BODY_GLB: &[u8] = include_bytes!("../../../assets/models/human.glb");
/// Standing height of the source model, metres. Scaled to the player's collision height.
const BODY_HEIGHT_M: f32 = 1.85;

/// Skinned body of the player. The asset has a single idle clip, so walking slides in that pose.
#[derive(Clone)]
pub struct PlayerModel {
    body: Arc<ModelAsset>,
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
        anyhow::ensure!(!body.animations.is_empty(), "player body model has no idle clip");
        Ok(Self { body: Arc::new(body) })
    }

    /// Body standing on the player's feet and facing their heading, looping its idle clip on
    /// game `time` (seconds). Crouching squashes it vertically like the first-person hands.
    pub fn body_instance(&self, player: &Player, world: &World, time: f32, shadow_only: bool) -> ModelInstance {
        let (frame, up) = self.body_frame(player, world);
        let (sin, cos) = player.jet_dash_pitch().sin_cos();
        let forward = frame.forward * cos + up * sin;
        let tilted_up = up * cos - frame.forward * sin;
        let scale = player.config.height / BODY_HEIGHT_M * VPM;
        // glTF faces +Z with +X on the character's left.
        let left = -frame.right;
        let transform = Mat4::from_cols(
            (left * scale).extend(0.0),
            (tilted_up * scale * frame.squash).extend(0.0),
            (forward * scale).extend(0.0),
            frame.origin.extend(1.0),
        );
        ModelInstance { asset: self.body.clone(), transform, animation: Some(0), time, looping: true, shadow_only, layer: vi_render::ModelLayer::Player, lod: vi_render::ModelLodPolicy::MeshOnly }
    }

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
