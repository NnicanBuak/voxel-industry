//! First landing and resource sales. Persist the step, so reloading never restarts a lesson.
use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::units::VOXELS_PER_METRE as VPM;
use vi_render::{ModelAsset, ModelInstance, ModelLayer, ModelLodPolicy};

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

/// The same capsule mesh is used in the intro and every cargo flight.
pub struct LandingCapsule {
    asset: Arc<ModelAsset>,
    opening: usize,
}

impl LandingCapsule {
    pub fn new() -> Result<Self> {
        let mut asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/capsule.glb"))?;
        crate::svt::attach(&mut asset, "capsule");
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
            lod: ModelLodPolicy::MeshOnly, build: None, pose_tweak: None,
        }
    }
}
