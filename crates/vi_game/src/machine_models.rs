//! Shared registry for imported machine models and their instances.
//!
//! A new static machine needs one registry entry; animated drill attachments use the same
//! loader and instance transform as the body, with their offsets derived from the rig state.
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Vec3};
use vi_machines::{platform_edge_m, MachineKind, MachineModelPlacement, Placement, SiteModelPose, BLOCK_M, LAUNCH_MODEL_SCALE, PLATFORM_HEIGHT_M};
use vi_render::{ModelAsset, ModelInstance};

use crate::tutorial::LandingCapsule;

include!(concat!(env!("OUT_DIR"), "/impostor_registry.rs"));

const DRILL: &[u8] = include_bytes!("../../../assets/models/drill.glb");
const COMPRESSOR: &[u8] = include_bytes!("../../../assets/models/compressor.glb");
const ROCKET: &[u8] = include_bytes!("../../../assets/models/rocket.glb");
const PLATFORM: &[u8] = include_bytes!("../../../assets/models/platform.glb");
// Dimensions of Platform_5x5 and its assembled support, in source metres.
const DECK_WIDTH_M: f32 = 5.0;
const DECK_THICKNESS_M: f32 = 0.25;
const PISTON_LENGTH_M: f32 = 3.0;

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
        self.instance_scaled(placement, Vec3::splat(scale), offset_m, time)
    }

    fn instance_scaled(&self, placement: Placement, scale: Vec3, offset_m: Vec3, time: f32) -> ModelInstance {
        let voxels_per_metre = vi_core::units::VOXELS_PER_METRE;
        use std::hash::{Hash,Hasher};
        let mut key=std::collections::hash_map::DefaultHasher::new();
        placement.origin.to_array().map(f32::to_bits).hash(&mut key);
        (Arc::as_ptr(&self.asset) as usize).hash(&mut key);
        let lod=if self.asset.impostor().is_some() {vi_render::ModelLodPolicy::Auto {id:key.finish()}} else {vi_render::ModelLodPolicy::MeshOnly};
        ModelInstance {
            asset: self.asset.clone(),
            transform: Mat4::from_scale_rotation_translation(
                scale * voxels_per_metre,
                placement.rotation,
                placement.origin + placement.rotation * offset_m * voxels_per_metre,
            ),
            animation: self.animation,
            time,
            looping: self.animation.is_some(),
            shadow_only: false, layer: vi_render::ModelLayer::World, lod, build: None, pose_tweak: None,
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
    pub(crate) capsule: LandingCapsule,
    platform_deck: ModelPart,
    platform_piston: ModelPart,
    /// Drone body; `None` when the file fails to load, and the caller draws the cube instead.
    drone: Option<Arc<ModelAsset>>,
}

const DRONE: &[u8] = include_bytes!("../../../assets/models/drone.glb");
/// Drone.glb has one untextured grey material, so it is tinted to the drone's amber (linear RGB).
const DRONE_TINT: [f32; 3] = [1.0, 0.42, 0.012];
/// Scale of the source model (about 0.9 m across) so that it spans roughly the old 0.4 m cube.
const DRONE_SCALE: f32 = 0.45;
/// Source-space centre of the drone's bounds, metres; moved to the drone's position.
const DRONE_CENTER_M: Vec3 = Vec3::new(0.0, -0.01, -0.1);

fn load_drone() -> Option<Arc<ModelAsset>> {
    let mut asset = ModelAsset::from_slice(DRONE).ok()?;
    asset.tint(DRONE_TINT);
    Some(Arc::new(asset))
}

impl MachineModels {
    /// Drone model centred at `position` (voxels), standing on `rotation`'s up axis.
    pub fn drone_instance(&self, position: Vec3, rotation: glam::Quat) -> Option<ModelInstance> {
        let asset = self.drone.clone()?;
        let scale = DRONE_SCALE * vi_core::units::VOXELS_PER_METRE;
        let transform = Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, position)
            * Mat4::from_translation(-DRONE_CENTER_M);
        Some(ModelInstance {
            asset, transform, animation: None, time: 0.0, looping: false, shadow_only: false,
            layer: vi_render::ModelLayer::World, lod: vi_render::ModelLodPolicy::MeshOnly, build: None, pose_tweak: None,
        })
    }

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
            capsule: LandingCapsule::new()?,
            platform_deck: ModelPart::load(PLATFORM, "platform", &["Platform_5x5"], None)?,
            platform_piston: ModelPart::load(PLATFORM, "platform", &["Opora_Top", "Opora_Middle", "Opora_Down"], None)?,
            drone: load_drone(),
        })
    }

    pub fn instances(&self, placements: impl Iterator<Item = MachineModelPlacement>, time: f32) -> Vec<ModelInstance> {
        let mut out = Vec::new();
        for pose in placements {
            let first = out.len();
            self.push_models(&pose, time, &mut out);
            let Some(progress) = pose.build else { continue };
            // One plane for the whole building, from its placement volume: body, rig and legs
            // are cut at the same level.
            let fx = build_fx(&pose.placement, progress);
            for model in &mut out[first..] {
                model.build = Some(fx);
                // An impostor would show the finished building.
                model.lod = vi_render::ModelLodPolicy::MeshOnly;
            }
        }
        out
    }

    fn push_models(&self, pose: &MachineModelPlacement, time: f32, out: &mut Vec<ModelInstance>) {
        {
            match pose.site {
                Some(SiteModelPose::Rocket { altitude_m }) => {
                    // Out of sight in flight: only the exhaust is drawn then.
                    if let Some(altitude_m) = altitude_m {
                        out.push(self.rocket.instance(pose.placement, LAUNCH_MODEL_SCALE, Vec3::Y * altitude_m, time));
                    }
                    return;
                }
                Some(SiteModelPose::Capsule { altitude_m, openness }) => {
                    if let Some(altitude_m) = altitude_m {
                        let rotation = pose.placement.rotation;
                        let origin = pose.placement.origin + rotation * Vec3::Y * (altitude_m * vi_core::units::VOXELS_PER_METRE);
                        out.push(self.capsule.instance(origin, rotation, openness));
                    }
                    return;
                }
                None => {}
            }
            if let Some(legs) = pose.platform_legs {
                let placement = pose.placement;
                let width = platform_edge_m(placement.length_m) / DECK_WIDTH_M;
                let deck_bottom_m = PLATFORM_HEIGHT_M - DECK_THICKNESS_M;
                out.push(self.platform_deck.instance_scaled(
                    placement, Vec3::new(width, 1.0, width),
                    Vec3::Y * PLATFORM_HEIGHT_M, time,
                ));
                for (origin, depth) in legs {
                    if depth <= 0.0 { continue; }
                    // Depth is measured below the placement origin. Extend the piston up to
                    // the deck underside while keeping its foot at the same ground contact.
                    let reach = (depth + deck_bottom_m) / PISTON_LENGTH_M;
                    let piston_offset_m = deck_bottom_m + DECK_THICKNESS_M * reach;
                    out.push(self.platform_piston.instance_scaled(
                        placement, Vec3::new(1.0, reach, 1.0),
                        origin + Vec3::Y * piston_offset_m, time,
                    ));
                }
                return;
            }
            let Some(model) = self.models.get(&pose.placement.kind) else { return };
            let scale = pose.drill.map_or(vi_core::units::BUILDING_SCALE, |rig| if rig.legacy { BLOCK_M / 5.014_142 } else { rig.scale });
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
    }
}

/// Scan plane of a building under construction: base at the placement origin, top at the height
/// of its placement volume.
pub(crate) fn build_fx(placement: &Placement, progress: f32) -> vi_render::BuildFx {
    vi_render::BuildFx {
        progress,
        base: placement.origin,
        up: placement.rotation * Vec3::Y,
        height: placement.kind.size_m(placement.length_m).y * vi_core::units::VOXELS_PER_METRE,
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
            MachineModelPlacement { placement: compressor, drill: None, platform_legs: None, site: None, build: None },
            MachineModelPlacement { placement: compressor, drill: None, platform_legs: None, site: None, build: None },
            MachineModelPlacement { placement: drill, drill: Some(DrillModelPose { legacy: false, depth_m: 0.0, scale: vi_machines::DRILL_MODEL_SCALE }), platform_legs: None, site: None, build: None },
        ];
        let instances = registry.instances(poses.into_iter(), 1.25);
        assert_eq!(instances.len(), 5);
        assert!(Arc::ptr_eq(&instances[0].asset, &instances[1].asset));
        assert_eq!(instances[0].animation, None);
        assert!(instances[2..].iter().all(|m| m.animation.is_some() && m.looping && m.time == 1.25));
        let expected = compressor.origin + compressor.rotation * Vec3::new(0.0, 0.004_24, 0.0723) * vi_core::units::BUILDING_SCALE * vi_core::units::VOXELS_PER_METRE;
        assert!(instances[0].transform.transform_point3(Vec3::ZERO).abs_diff_eq(expected, 1e-4));
        assert!((instances[2].transform.x_axis.truncate().length() - vi_machines::DRILL_MODEL_SCALE * vi_core::units::VOXELS_PER_METRE).abs() < 1e-4);
    }

    #[test]
    fn platform_deck_matches_its_bounds_and_all_pistons_share_one_asset() {
        let registry = MachineModels::new().unwrap();
        let mut platform = Placement::new(MachineKind::Platform, Vec3::new(20.0, 30.0, 40.0), glam::Quat::from_rotation_z(0.3));
        platform.length_m = 10.0;
        let legs = [
            (Vec3::new(-4.5, 0.0, -4.5), 1.0),
            (Vec3::new(-4.5, 0.0, 4.5), 2.0),
            (Vec3::new(4.5, 0.0, -4.5), 3.0),
            (Vec3::new(4.5, 0.0, 4.5), 12.0),
        ];
        let pose = MachineModelPlacement { placement: platform, drill: None, platform_legs: Some(legs), site: None, build: None };
        let models = registry.instances(std::iter::once(pose), 0.0);
        let vpm = vi_core::units::VOXELS_PER_METRE;
        let world = |local| platform.origin + platform.rotation * local * vpm;
        assert_eq!(models.len(), 5);
        let (min, max) = models[0].asset.bounds().unwrap();
        let deck_bottom_m = PLATFORM_HEIGHT_M - DECK_THICKNESS_M;
        assert!(models[0].transform.transform_point3(min).abs_diff_eq(world(Vec3::new(-5.0, deck_bottom_m, -5.0)), 1e-3));
        assert!(models[0].transform.transform_point3(max).abs_diff_eq(world(Vec3::new(5.0, PLATFORM_HEIGHT_M, 5.0)), 1e-3));
        let (min, max) = models[1].asset.bounds().unwrap();
        for (piston, (origin, depth)) in models[1..].iter().zip(legs) {
            assert!(Arc::ptr_eq(&piston.asset, &models[1].asset));
            let piston_top = piston.transform.transform_point3(Vec3::Y * max.y);
            assert!(piston_top.abs_diff_eq(world(origin + Vec3::Y * deck_bottom_m), 1e-3));
            assert!(piston.transform.transform_point3(Vec3::Y * min.y).abs_diff_eq(world(origin - Vec3::Y * depth), 1e-3));
        }
    }

    #[test]
    fn building_models_share_one_scan_plane_and_built_ones_have_none() {
        let registry = MachineModels::new().unwrap();
        let drill = Placement::new(MachineKind::Drill, Vec3::new(80.0, 90.0, 100.0), glam::Quat::from_rotation_z(0.4));
        let mut platform = Placement::new(MachineKind::Platform, Vec3::new(20.0, 30.0, 40.0), glam::Quat::from_rotation_x(0.2));
        platform.length_m = 10.0;
        let rig = Some(DrillModelPose { legacy: false, depth_m: 1.0, scale: vi_machines::DRILL_MODEL_SCALE });
        let legs = Some([(Vec3::new(-4.5, 0.0, -4.5), 1.0), (Vec3::new(-4.5, 0.0, 4.5), 2.0), (Vec3::new(4.5, 0.0, -4.5), 3.0), (Vec3::new(4.5, 0.0, 4.5), 4.0)]);
        let poses = |build| [
            MachineModelPlacement { placement: drill, drill: rig, platform_legs: None, site: None, build },
            MachineModelPlacement { placement: platform, drill: None, platform_legs: legs, site: None, build },
        ];
        let built = registry.instances(poses(None).into_iter(), 0.0);
        assert!(built.len() > 7 && built.iter().all(|m| m.build.is_none()));

        let rising = registry.instances(poses(Some(0.4)).into_iter(), 0.0);
        assert_eq!(rising.len(), built.len());
        let pistons = rising.len() - 4;
        for (models, placement) in [(&rising[..pistons - 1], drill), (&rising[pistons - 1..], platform)] {
            let fx = models[0].build.expect("a building under construction carries its plane");
            assert!(models.iter().all(|m| m.build == Some(fx)), "every model of one building shares the plane");
            assert_eq!(fx.progress, 0.4);
            assert_eq!(fx.base, placement.origin);
            assert!(fx.up.abs_diff_eq(placement.rotation * Vec3::Y, 1e-6));
            let height = placement.kind.size_m(placement.length_m).y * vi_core::units::VOXELS_PER_METRE;
            assert!(height > 0.0 && (fx.height - height).abs() < 1e-4);
            assert!(models.iter().all(|m| m.lod == vi_render::ModelLodPolicy::MeshOnly));
        }
        // Transforms are untouched by the effect.
        assert!(built.iter().zip(&rising).all(|(a, b)| a.transform == b.transform));
    }

    #[test]
    fn launch_site_models_follow_the_rocket_and_hide_in_flight() {
        let registry = MachineModels::new().unwrap();
        let rocket = Placement::new(MachineKind::Rocket, Vec3::new(50.0, 70.0, 70.0), glam::Quat::from_rotation_y(0.3));
        let pose = |placement, site| MachineModelPlacement { placement, drill: None, platform_legs: None, site: Some(site), build: None };
        let vpm = vi_core::units::VOXELS_PER_METRE;

        let instances = registry.instances([
            pose(rocket, SiteModelPose::Rocket { altitude_m: Some(4.0) }),
        ].into_iter(), 0.0);
        assert_eq!(instances.len(), 1);
        let expected_rocket = rocket.origin + rocket.rotation * Vec3::Y * 4.0 * vpm;
        assert!(instances[0].transform.transform_point3(Vec3::ZERO).abs_diff_eq(expected_rocket, 1e-3));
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
