//! First landing and resource sales. Persist the step, so reloading never restarts a lesson.
use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::units::VOXELS_PER_METRE as VPM;
use vi_render::{ModelAsset, ModelInstance, ModelLayer};

const TOUCHDOWN_S: f32 = 8.0;
const CAPSULE_OPEN_S: f32 = 0.5;
pub const CAPSULE_FLOOR_M: f32 = 0.103;
pub const LANDING_END_S: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step { Descent, FindResource, Inspector, Shovel, Gather, Deliver, Rocket, Upgrade, Complete }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tutorial {
    pub step: Step,
    pub elapsed: f32,
}

impl Default for Tutorial {
    fn default() -> Self { Self { step: Step::Complete, elapsed: 0.0 } }
}

impl Tutorial {
    pub fn start() -> Self { Self { step: Step::Descent, ..Self::default() } }
    pub fn enter(&mut self, step: Step) { self.step = step; self.elapsed = 0.0; }

    pub fn descent_height(&self) -> Option<f32> {
        (self.step == Step::Descent).then(|| {
            let progress = (self.elapsed / TOUCHDOWN_S).clamp(0.0, 1.0);
            (1.0 - progress).powi(2) * 35.0 * VPM
        })
    }

    pub fn capsule_has_landed(&self) -> bool {
        self.step != Step::Descent || self.elapsed >= TOUCHDOWN_S
    }

    pub fn capsule_openness(&self) -> f32 {
        ((self.elapsed - TOUCHDOWN_S) / CAPSULE_OPEN_S).clamp(0.0, 1.0)
    }

    pub fn capsule_exit_progress(&self) -> f32 {
        let start = TOUCHDOWN_S + CAPSULE_OPEN_S;
        ((self.elapsed - start) / (LANDING_END_S - start)).clamp(0.0, 1.0)
    }
}

/// A cosmetic multiplayer arrival is independent of the solo lesson. Only a
/// completed local arrival is published as the existing authoritative landing bit.
#[derive(Clone, Debug)]
pub(crate) struct MultiplayerLanding {
    pub actor: usize,
    pub elapsed: f32,
    pub initial_arrivals: Vec<bool>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EntryPose {
    pub origin: Vec3,
    pub rotation: Quat,
    pub openness: f32,
    pub trail: f32,
    pub brake: f32,
    pub trail_dir: Vec3,
}

impl MultiplayerLanding {
    pub fn actor_elapsed(&self, actor: usize) -> f32 {
        (self.elapsed - actor as f32).clamp(-3.0, LANDING_END_S)
    }

    pub fn local_elapsed(&self) -> Option<f32> {
        (self.initial_arrivals.get(self.actor).copied().unwrap_or(false)
            && self.actor_elapsed(self.actor) < LANDING_END_S).then(|| self.actor_elapsed(self.actor))
    }
}

/// The pads are a 2-by-2 arrangement. Radially outward approaches keep the
/// separate capsules from intersecting before they line up over their own decks.
pub(crate) fn entry_pose(origin: Vec3, rotation: Quat, actor: usize, elapsed: f32) -> EntryPose {
    let t = elapsed.max(0.0);
    let progress = (t / TOUCHDOWN_S).clamp(0.0, 1.0);
    let remaining = 1.0 - progress;
    let local_out = Vec3::new(if actor & 1 == 0 { -1.0 } else { 1.0 }, 0.0,
        if actor & 2 == 0 { -1.0 } else { 1.0 }).normalize();
    let outward = rotation * local_out;
    let up = rotation * Vec3::Y;
    let height = 35.0 * remaining.powi(2) * VPM;
    let sideways = 13.0 * remaining.powi(3) * VPM;
    // The capsule straightens smoothly, before the final two-second brake.
    let tilt = (1.0 - (progress / 0.72).clamp(0.0, 1.0)).powi(2) * 0.46;
    let tilted_up = (up + outward * tilt).normalize();
    EntryPose {
        origin: origin + up * height + outward * sideways,
        rotation: Quat::from_rotation_arc(up, tilted_up) * rotation,
        openness: ((t - TOUCHDOWN_S) / CAPSULE_OPEN_S).clamp(0.0, 1.0),
        trail: if elapsed < 0.0 { 0.0 } else { (1.0 - (progress / 0.70).clamp(0.0, 1.0)).sqrt() },
        brake: ((progress - 0.60) / 0.10).clamp(0.0, 1.0) * ((1.0 - progress) / 0.05).clamp(0.0, 1.0),
        trail_dir: (up + outward * (0.56 * remaining)).normalize(),
    }
}

#[cfg(test)]
mod multiplayer_entry_tests {
    use super::*;

    #[test]
    fn capsule_approaches_at_an_angle_then_straightens_and_opens() {
        let origin = Vec3::splat(100.0);
        let initial = entry_pose(origin, Quat::IDENTITY, 2, 0.0);
        assert!(initial.origin.y > origin.y + 30.0 * VPM);
        assert!(initial.origin.x < origin.x - 5.0 * VPM);
        assert!(initial.rotation.dot(Quat::IDENTITY).abs() < 0.999);
        assert_eq!(initial.openness, 0.0);
        assert!(initial.trail > 0.0);
        let braking = entry_pose(origin, Quat::IDENTITY, 2, 7.0);
        assert!(braking.rotation.abs_diff_eq(Quat::IDENTITY, 1e-5));
        assert!(braking.brake > 0.0);
        let landed = entry_pose(origin, Quat::IDENTITY, 2, LANDING_END_S);
        assert_eq!(landed.origin, origin);
        assert_eq!(landed.openness, 1.0);
        assert_eq!(landed.brake, 0.0);
    }

    #[test]
    fn actor_stagger_is_one_second_and_lesson_is_not_involved() {
        let mut entry = MultiplayerLanding { actor: 2, elapsed: LANDING_END_S, initial_arrivals: vec![true; 4] };
        assert_eq!(entry.actor_elapsed(0), LANDING_END_S);
        assert_eq!(entry.local_elapsed(), Some(LANDING_END_S - 2.0));
        entry.elapsed += 2.0;
        assert!(entry.local_elapsed().is_none());
        assert_eq!(entry.actor_elapsed(3), LANDING_END_S - 1.0);
    }
}

/// The same capsule mesh is used in the intro and every cargo flight.
pub struct LandingCapsule {
    asset: Arc<ModelAsset>,
    opening: usize,
}

impl LandingCapsule {
    pub fn new() -> Result<Self> {
        let mut asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/capsule.glb"))?;
        let opening = asset.combine_animations("landing_open")?;
        Ok(Self { asset: Arc::new(asset), opening })
    }

    pub fn instance(&self, origin: Vec3, rotation: Quat, openness: f32) -> ModelInstance {
        ModelInstance {
            asset: self.asset.clone(),
            transform: Mat4::from_scale_rotation_translation(Vec3::splat(VPM), rotation, origin),
            animation: Some(self.opening),
            time: self.asset.animations[self.opening].duration * openness,
            looping: false,
            shadow_only: false,
            layer: ModelLayer::World,
            build: None, pose_tweak: None,
        }
    }
}
