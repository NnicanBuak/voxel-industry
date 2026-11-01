//! Shared registry for imported machine models and their instances.
//!
//! A new static machine needs one registry entry; animated drill attachments use the same
//! loader and instance transform as the body, with their offsets derived from the rig state.
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Vec3};
use vi_machines::{MachineKind, MachineModelPlacement, Placement, BLOCK_M};
use vi_render::{ModelAsset, ModelInstance};

const DRILL: &[u8] = include_bytes!("../../../assets/models/drill.glb");
const COMPRESSOR: &[u8] = include_bytes!("../../../assets/models/compressor.glb");

struct ModelPart {
    asset: Arc<ModelAsset>,
    animation: Option<usize>,
}

impl ModelPart {
    fn load(bytes: &[u8], roots: &[&str], animation: Option<&str>) -> Result<Self> {
        let mut asset = ModelAsset::from_slice(bytes)?;
        let animation = match animation {
            Some(name) => Some(asset.combine_animations(name)?),
            None => None,
        };
        if !roots.is_empty() { asset.select_roots(roots)?; }
        Ok(Self { asset: Arc::new(asset), animation })
    }

    fn instance(&self, placement: Placement, scale: f32, offset_m: Vec3, time: f32) -> ModelInstance {
        let voxels_per_metre = vi_core::units::VOXELS_PER_METRE;
        ModelInstance {
            asset: self.asset.clone(),
            transform: Mat4::from_scale_rotation_translation(
                Vec3::splat(scale * voxels_per_metre),
                placement.rotation,
                placement.origin + placement.rotation * offset_m * voxels_per_metre,
            ),
            animation: self.animation,
            time,
            looping: self.animation.is_some(),
        }
    }
}

struct DrillAttachments { segment: ModelPart, tip: ModelPart }
struct MachineModel {
    body: ModelPart,
    /// Source-model offset in metres before applying the model scale.
    offset: Vec3,
    /// Optional rig, whose parts share the body's scale, transform and animation time.
    drill: Option<DrillAttachments>,
}

pub struct MachineModels { models: HashMap<MachineKind, MachineModel> }

impl MachineModels {
    pub fn new() -> Result<Self> {
        let drill = MachineModel {
            body: ModelPart::load(DRILL, &["Drill_Top", "Drill_Own", "Drill_Middle", "Куб.003", "Куб.004", "Куб.005"], Some("drill_loop"))?,
            offset: Vec3::new(0.359_363, -0.000_8, 0.333_954),
            drill: Some(DrillAttachments {
                segment: ModelPart::load(DRILL, &["Drill_Segment"], Some("drill_loop"))?,
                tip: ModelPart::load(DRILL, &["Drill_Down"], Some("drill_loop"))?,
            }),
        };
        let compressor = MachineModel {
            body: ModelPart::load(COMPRESSOR, &[], None)?,
            // The removed platform ended 0.407 m below the body. Rest the body on the ground.
            offset: Vec3::new(0.0, 0.004_24, 0.0723),
            drill: None,
        };
        Ok(Self { models: HashMap::from([(MachineKind::Drill, drill), (MachineKind::Compressor, compressor)]) })
    }

    pub fn instances(&self, placements: impl Iterator<Item = MachineModelPlacement>, time: f32) -> Vec<ModelInstance> {
        let mut out = Vec::new();
        for pose in placements {
            let Some(model) = self.models.get(&pose.placement.kind) else { continue };
            let scale = pose.drill.map_or(1.0, |rig| if rig.legacy { BLOCK_M / 5.014_142 } else { rig.scale });
            let offset = model.offset * scale;
            out.push(model.body.instance(pose.placement, scale, offset, time));
            if let (Some(parts), Some(rig)) = (&model.drill, pose.drill) {
                let depth = if rig.legacy { 0.0 } else { rig.depth_m };
                out.push(parts.tip.instance(pose.placement, scale, offset - Vec3::Y * depth, time));
                // The central shaft ends slightly inside the helical rim; overlap at each seam.
                let pitch = 0.33 * scale;
                for i in 0..=(depth / pitch).ceil() as usize {
                    out.push(parts.segment.instance(pose.placement, scale, offset - Vec3::Y * (i as f32 * pitch), time));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_machines::DrillModelPose;

    #[test]
    fn registry_shares_assets_and_applies_the_same_transform_path_to_machine_models() {
        let registry = MachineModels::new().unwrap();
        let compressor = Placement::new(MachineKind::Compressor, Vec3::new(20.0, 30.0, 40.0), glam::Quat::from_rotation_y(0.5));
        let drill = Placement::new(MachineKind::Drill, Vec3::new(80.0, 90.0, 100.0), glam::Quat::IDENTITY);
        let poses = [
            MachineModelPlacement { placement: compressor, drill: None },
            MachineModelPlacement { placement: compressor, drill: None },
            MachineModelPlacement { placement: drill, drill: Some(DrillModelPose { legacy: false, depth_m: 0.0, scale: 0.5 }) },
        ];
        let instances = registry.instances(poses.into_iter(), 1.25);
        assert_eq!(instances.len(), 5);
        assert!(Arc::ptr_eq(&instances[0].asset, &instances[1].asset));
        assert_eq!(instances[0].animation, None);
        assert!(instances[2..].iter().all(|m| m.animation.is_some() && m.looping && m.time == 1.25));
        let expected = compressor.origin + compressor.rotation * Vec3::new(0.0, 0.004_24, 0.0723) * vi_core::units::VOXELS_PER_METRE;
        assert!(instances[0].transform.transform_point3(Vec3::ZERO).abs_diff_eq(expected, 1e-4));
        assert!((instances[2].transform.x_axis.truncate().length() - 0.5 * vi_core::units::VOXELS_PER_METRE).abs() < 1e-4);
    }
}
