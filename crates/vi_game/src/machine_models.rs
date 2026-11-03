//! Shared registry for imported machine models and their instances.
//!
//! A new static machine needs one registry entry; animated drill attachments use the same
//! loader and instance transform as the body, with their offsets derived from the rig state.
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Vec3};
use vi_machines::{MachineKind, MachineModelPlacement, Placement, SiteModelPose, BLOCK_M, LAUNCH_MODEL_SCALE, PAD_MODEL_OFFSET_M};
use vi_render::{ModelAsset, ModelInstance};

include!(concat!(env!("OUT_DIR"), "/impostor_registry.rs"));

const DRILL: &[u8] = include_bytes!("../../../assets/models/drill.glb");
const COMPRESSOR: &[u8] = include_bytes!("../../../assets/models/compressor.glb");
const ROCKET: &[u8] = include_bytes!("../../../assets/models/rocket.glb");
const LAUNCH_PAD: &[u8] = include_bytes!("../../../assets/models/launch_pad.glb");

struct ModelPart {
    asset: Arc<ModelAsset>,
    animation: Option<usize>,
}

impl ModelPart {
    fn load_baked(bytes: &[u8], name: &str) -> Result<Self> {
        let mut asset=ModelAsset::from_slice(bytes)?;
        crate::svt::attach(&mut asset, name);
        asset.attach_impostor(baked_impostor(name).ok_or_else(||anyhow::anyhow!("missing compiled impostor {name}"))?)?;
        Ok(Self {asset:Arc::new(asset),animation:None})
    }

    /// `name` selects the virtual texture pack; parts of one file share its registration.
    fn load(bytes: &[u8], name: &str, roots: &[&str], animation: Option<&str>) -> Result<Self> {
        let mut asset = ModelAsset::from_slice(bytes)?;
        // Before `select_roots`: the pack is bound to the whole file's content hash.
        crate::svt::attach(&mut asset, name);
        let animation = match animation {
            Some(name) => Some(asset.combine_animations(name)?),
            None => None,
        };
        if !roots.is_empty() { asset.select_roots(roots)?; }
        Ok(Self { asset: Arc::new(asset), animation })
    }

    fn instance(&self, placement: Placement, scale: f32, offset_m: Vec3, time: f32) -> ModelInstance {
        let voxels_per_metre = vi_core::units::VOXELS_PER_METRE;
        use std::hash::{Hash,Hasher};
        let mut key=std::collections::hash_map::DefaultHasher::new();
        placement.origin.to_array().map(f32::to_bits).hash(&mut key);
        (Arc::as_ptr(&self.asset) as usize).hash(&mut key);
        let lod=if self.asset.impostor().is_some() {vi_render::ModelLodPolicy::Auto {id:key.finish()}} else {vi_render::ModelLodPolicy::MeshOnly};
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
            shadow_only: false, layer: vi_render::ModelLayer::World, lod,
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

pub struct MachineModels {
    models: HashMap<MachineKind, MachineModel>,
    /// The launch site: the rocket standing on the pad's circle, and the pad's deck.
    rocket: ModelPart,
    launch_pad: ModelPart,
}

impl MachineModels {
    pub fn new() -> Result<Self> {
        let drill = MachineModel {
            body: ModelPart::load(DRILL, "drill", &["Drill_Top", "Drill_Own", "Drill_Middle", "Куб.003", "Куб.004", "Куб.005"], Some("drill_loop"))?,
            offset: Vec3::new(0.359_363, -0.000_8, 0.333_954),
            drill: Some(DrillAttachments {
                segment: ModelPart::load(DRILL, "drill", &["Drill_Segment"], Some("drill_loop"))?,
                tip: ModelPart::load(DRILL, "drill", &["Drill_Down"], Some("drill_loop"))?,
            }),
        };
        let compressor = MachineModel {
            body: ModelPart::load_baked(COMPRESSOR, "compressor")?,
            // The removed platform ended 0.407 m below the body. Rest the body on the ground.
            offset: Vec3::new(0.0, 0.004_24, 0.0723),
            drill: None,
        };
        Ok(Self {
            models: HashMap::from([(MachineKind::Drill, drill), (MachineKind::Compressor, compressor)]),
            rocket: ModelPart::load_baked(ROCKET, "rocket")?,
            launch_pad: ModelPart::load_baked(LAUNCH_PAD, "launch_pad")?,
        })
    }

    pub fn instances(&self, placements: impl Iterator<Item = MachineModelPlacement>, time: f32) -> Vec<ModelInstance> {
        let mut out = Vec::new();
        for pose in placements {
            match pose.site {
                Some(SiteModelPose::Pad) => {
                    out.push(self.launch_pad.instance(pose.placement, LAUNCH_MODEL_SCALE, PAD_MODEL_OFFSET_M, time));
                    continue;
                }
                Some(SiteModelPose::Rocket { altitude_m }) => {
                    // Out of sight in flight: only the exhaust is drawn then.
                    if let Some(altitude_m) = altitude_m {
                        out.push(self.rocket.instance(pose.placement, LAUNCH_MODEL_SCALE, Vec3::Y * altitude_m, time));
                    }
                    continue;
                }
                None => {}
            }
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
            MachineModelPlacement { placement: compressor, drill: None, site: None },
            MachineModelPlacement { placement: compressor, drill: None, site: None },
            MachineModelPlacement { placement: drill, drill: Some(DrillModelPose { legacy: false, depth_m: 0.0, scale: 0.5 }), site: None },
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

    #[test]
    fn launch_site_models_follow_the_pad_and_the_rocket_and_hide_in_flight() {
        let registry = MachineModels::new().unwrap();
        let pad = Placement::new(MachineKind::Platform, Vec3::new(50.0, 60.0, 70.0), glam::Quat::from_rotation_y(0.3));
        let rocket = Placement::new(MachineKind::Rocket, Vec3::new(50.0, 70.0, 70.0), glam::Quat::from_rotation_y(0.3));
        let pose = |placement, site| MachineModelPlacement { placement, drill: None, site: Some(site) };
        let vpm = vi_core::units::VOXELS_PER_METRE;

        let instances = registry.instances([
            pose(pad, SiteModelPose::Pad),
            pose(rocket, SiteModelPose::Rocket { altitude_m: Some(4.0) }),
        ].into_iter(), 0.0);
        assert_eq!(instances.len(), 2);
        let expected_pad = pad.origin + pad.rotation * PAD_MODEL_OFFSET_M * vpm;
        assert!(instances[0].transform.transform_point3(Vec3::ZERO).abs_diff_eq(expected_pad, 1e-3));
        let expected_rocket = rocket.origin + rocket.rotation * Vec3::Y * 4.0 * vpm;
        assert!(instances[1].transform.transform_point3(Vec3::ZERO).abs_diff_eq(expected_rocket, 1e-3));
        for instance in &instances {
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                assert!((instance.transform.transform_vector3(axis).length() - vpm).abs() < 1e-3,
                    "launch models must preserve source metres on every axis");
            }
        }

        let away = registry.instances([pose(rocket, SiteModelPose::Rocket { altitude_m: None })].into_iter(), 0.0);
        assert!(away.is_empty(), "a rocket out of sight is not drawn");
    }
}
