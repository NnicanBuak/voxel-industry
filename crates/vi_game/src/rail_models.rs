//! Shared GLB assets and transforms for rail sections and vehicles.
use anyhow::Result;
use vi_core::units::RAIL_SCALE;
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;
use vi_machines::rail_geometry::{RailAnchor, RailPath, RailPose, PORT_AXIS_M, PORT_REACH_M};
use vi_render::{ModelAsset, ModelInstance, ModelLayer, ModelLodPolicy};

const RAILS: &[u8] = include_bytes!("../../../assets/models/Rails.glb");
const DEPOT: &[u8] = include_bytes!("../../../assets/models/Check_in_small.glb");
const CART: &[u8] = include_bytes!("../../../assets/models/Trolley.glb");
/// Source-model units: every instance is scaled by `RAIL_SCALE` in [`instance`].
const RAIL_LENGTH: f32 = 0.453_864_22;
const AXIS_X: f32 = -0.000_638_496;
const AXIS_Y: f32 = 0.288_358_15;
const STRAIGHT_Z: f32 = -0.032_189_07;
const LOOP_Z: f32 = 0.194_743_04;

pub struct RailModels {
    straight: Arc<ModelAsset>,
    support: Arc<ModelAsset>,
    corner: Arc<ModelAsset>,
    turnaround: Arc<ModelAsset>,
    depot: Arc<ModelAsset>,
    cart: Arc<ModelAsset>,
}

fn selected(name: &str) -> Result<Arc<ModelAsset>> {
    let mut asset = ModelAsset::from_slice(RAILS)?;
    asset.select_roots(&[name])?;
    Ok(Arc::new(asset))
}

fn instance(
    asset: &Arc<ModelAsset>,
    position: Vec3,
    rotation: Quat,
    scale: Vec3,
    local_anchor: Vec3,
) -> ModelInstance {
    let vpm = vi_core::units::VOXELS_PER_METRE;
    let scale = scale * RAIL_SCALE;
    ModelInstance {
        asset: asset.clone(),
        transform: Mat4::from_scale_rotation_translation(
            scale * vpm,
            rotation,
            position - rotation * (local_anchor * scale) * vpm,
        ),
        animation: None,
        time: 0.0,
        looping: false,
        shadow_only: false,
        layer: ModelLayer::World,
        lod: ModelLodPolicy::MeshOnly,
        build: None, pose_tweak: None,
    }
}

impl RailModels {
    pub fn new() -> Result<Self> {
        Ok(Self {
            straight: selected("Рельс")?,
            support: selected("Рельс_Опора")?,
            corner: selected("Рельс_90")?,
            turnaround: selected("Рельс_Разворот")?,
            depot: Arc::new(ModelAsset::from_slice(DEPOT)?),
            cart: Arc::new(ModelAsset::from_slice(CART)?),
        })
    }

    /// Approximate the simulation centreline, preserving curves and merging straight runs.
    pub fn path_instances(&self, path: &RailPath) -> Vec<ModelInstance> {
        if let Some(pose) = path.authored_corner() {
            return vec![self.corner_instance(pose, 1.0)];
        }
        let mut points = Vec::new();
        let source = path.samples();
        points.push(source[0]);
        for pair in source.windows(2) {
            let count = (pair[0].position.distance(pair[1].position)
                * vi_core::units::WORLD_VOXEL_SIZE_M
                / 5.0)
                .ceil()
                .max(1.0) as usize;
            for i in 1..=count {
                let t = i as f32 / count as f32;
                points.push(RailPose {
                    position: pair[0].position.lerp(pair[1].position, t),
                    rotation: pair[0].rotation.slerp(pair[1].rotation, t),
                });
            }
        }
        // Preserve the small fixed-radius corner, merging adjacent near-collinear samples.
        let mut simplified = vec![points[0]];
        let mut last = points[0];
        for i in 1..points.len() {
            let point = points[i];
            if last.position.distance(point.position) * vi_core::units::WORLD_VOXEL_SIZE_M >= 5.0
                || (last.rotation * Vec3::Z).dot(point.rotation * Vec3::Z) < 0.9986
                || i + 1 == points.len()
            {
                simplified.push(point);
                last = point;
            }
        }
        let mut result = Vec::with_capacity(simplified.len());
        for pair in simplified.windows(2) {
            let a = pair[0];
            let b = pair[1];
            let forward = (b.position - a.position).normalize_or_zero();
            let up = a.rotation.slerp(b.rotation, 0.5) * Vec3::Y;
            let right = up.cross(forward).normalize_or_zero();
            if right.length_squared() < 0.5 {
                continue;
            }
            let rotation =
                Quat::from_mat3(&glam::Mat3::from_cols(right, forward.cross(right), forward));
            let length_m = a.position.distance(b.position) * vi_core::units::WORLD_VOXEL_SIZE_M;
            result.push(instance(
                &self.straight,
                (a.position + b.position) * 0.5,
                rotation,
                Vec3::new(1.0, 1.0, length_m / (RAIL_LENGTH * RAIL_SCALE)),
                Vec3::new(AXIS_X, AXIS_Y, STRAIGHT_Z),
            ));
        }
        result
    }

    pub fn cart_instance(&self, pose: RailPose) -> ModelInstance {
        instance(
            &self.cart,
            pose.position,
            pose.rotation,
            Vec3::ONE,
            Vec3::new(0.0, 0.006_185, 0.097_225),
        )
    }

    pub fn depot_instance(&self, anchor: RailAnchor) -> ModelInstance {
        let rotation = anchor_rotation(anchor.outward, anchor.up);
        instance(
            &self.depot,
            anchor.position,
            rotation,
            Vec3::ONE,
            Vec3::new(0.0, PORT_AXIS_M / RAIL_SCALE, PORT_REACH_M / RAIL_SCALE - 0.358_875),
        )
    }

    pub fn turnaround_instance(&self, anchor: RailAnchor) -> ModelInstance {
        let rotation = anchor_rotation(-anchor.outward, anchor.up);
        instance(
            &self.turnaround,
            anchor.position,
            rotation,
            Vec3::ONE,
            Vec3::new(AXIS_X, AXIS_Y, LOOP_Z),
        )
    }

    /// Source support's top aligns with the rail axis; height is ground-to-axis in metres.
    pub fn support_instance(&self, pose: RailPose, height_m: f32) -> ModelInstance {
        instance(
            &self.support,
            pose.position,
            pose.rotation,
            Vec3::new(1.0, (height_m / (AXIS_Y * RAIL_SCALE)).max(1.0), 1.0),
            Vec3::new(AXIS_X, AXIS_Y, STRAIGHT_Z),
        )
    }

    /// Authored quarter-turn, with the input port at `pose.position`.
    pub fn corner_instance(&self, pose: RailPose, scale: f32) -> ModelInstance {
        instance(
            &self.corner,
            pose.position,
            pose.rotation,
            Vec3::splat(scale),
            Vec3::new(AXIS_X, AXIS_Y, LOOP_Z),
        )
    }
}

fn anchor_rotation(forward: Vec3, up: Vec3) -> Quat {
    let forward = forward.normalize_or_zero();
    let right = up.cross(forward).normalize_or_zero();
    if right.length_squared() < 0.5 {
        return Quat::IDENTITY;
    }
    Quat::from_mat3(&glam::Mat3::from_cols(right, forward.cross(right), forward))
}
