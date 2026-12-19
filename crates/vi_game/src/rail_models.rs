//! Shared GLB assets and transforms for rail sections and vehicles.
use anyhow::{Context, Result};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;
use vi_core::units::{RAIL_SCALE, WORLD_VOXEL_SIZE_M};
use vi_machines::rail_geometry::{RailAnchor, RailPath, RailPose, PORT_AXIS_M, PORT_REACH_M};
use vi_render::{ModelAsset, ModelInstance, ModelLayer, PoseTweak};

const STRAIGHT: &[u8] = include_bytes!("../../../assets/models/rail_straight.glb");
const SUPPORT: &[u8] = include_bytes!("../../../assets/models/rail_support.glb");
const CORNER: &[u8] = include_bytes!("../../../assets/models/rail_corner.glb");
const TURNAROUND: &[u8] = include_bytes!("../../../assets/models/rail_turnaround.glb");
const DEPOT: &[u8] = include_bytes!("../../../assets/models/Check_in_small.glb");
const CART: &[u8] = include_bytes!("../../../assets/models/Trolley.glb");

// Anchors are measured in GLB scene metres, including the authored node transforms.
const STRAIGHT_LENGTH_M: f32 = 0.453_864_22 * RAIL_SCALE;
pub(crate) const SUPPORT_AXIS_M: f32 = 0.302_668_2 * RAIL_SCALE;
// Authored shaft rings in scene metres. Its lower ring overlaps the foot collar.
const SHAFT_BASE_M: f32 = 0.100_546_226 * RAIL_SCALE;
const SHAFT_TOP_M: f32 = 0.149_536_18 * RAIL_SCALE;
const CART_ANCHOR: Vec3 = Vec3::new(0.0, 0.006_185 * RAIL_SCALE, 0.097_225 * RAIL_SCALE);
// Scene-space bounds include the GLB node scale and translation.
const DEPOT_REAR_Z: f32 = -0.417_708_16 * RAIL_SCALE - 0.808_338_76;
const DEPOT_FRONT_Z: f32 = 0.240_907_76 * RAIL_SCALE - 0.808_338_76;
const DEPOT_OLD_ANCHOR_Z: f32 = PORT_REACH_M - 0.358_875 * RAIL_SCALE - 0.808_338_76;
const DEPOT_DEPTH_SCALE: f32 = (DEPOT_OLD_ANCHOR_Z - DEPOT_REAR_Z) / (DEPOT_FRONT_Z - DEPOT_REAR_Z);
const DEPOT_ANCHOR: Vec3 = Vec3::new(
    0.0,
    PORT_AXIS_M,
    DEPOT_FRONT_Z,
);

pub struct RailModels {
    straight: Arc<ModelAsset>,
    support: Arc<ModelAsset>,
    support_masks: [Arc<PoseTweak>; 3],
    corner: Arc<ModelAsset>,
    turnaround: Arc<ModelAsset>,
    depot: Arc<ModelAsset>,
    cart: Arc<ModelAsset>,
}

fn instance(
    asset: &Arc<ModelAsset>,
    position: Vec3,
    rotation: Quat,
    scale: Vec3,
    local_anchor: Vec3,
) -> ModelInstance {
    let vpm = vi_core::units::VOXELS_PER_METRE;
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
        build: None, pose_tweak: None,
    }
}

impl RailModels {
    pub fn new() -> Result<Self> {
        let support = Arc::new(ModelAsset::from_slice(SUPPORT)?);
        let parts = ["SupportFoot", "SupportShaft", "SupportHead"]
            .map(|name| support.node_index(name).with_context(|| format!("missing {name} in rail support")));
        let [foot, shaft, head] = parts;
        let parts = [foot?, shaft?, head?];
        let support_masks = parts.map(|part| Arc::new(PoseTweak {
            hidden_meshes: parts.into_iter().filter(|&node| node != part).collect(),
            ..Default::default()
        }));
        Ok(Self {
            straight: Arc::new(ModelAsset::from_slice(STRAIGHT)?),
            support,
            support_masks,
            corner: Arc::new(ModelAsset::from_slice(CORNER)?),
            turnaround: Arc::new(ModelAsset::from_slice(TURNAROUND)?),
            depot: Arc::new(ModelAsset::from_slice(DEPOT)?),
            cart: Arc::new(ModelAsset::from_slice(CART)?),
        })
    }

    /// Approximate the simulation centreline, preserving curves and merging straight runs.
    pub fn path_instances(&self, path: &RailPath) -> Vec<ModelInstance> {
        if let Some(pose) = path.authored_corner() {
            return vec![self.corner_instance(pose)];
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
            let length_m = a.position.distance(b.position) * WORLD_VOXEL_SIZE_M;
            let pieces = (length_m / STRAIGHT_LENGTH_M).ceil() as usize;
            for piece in 0..pieces {
                let start_m = piece as f32 * STRAIGHT_LENGTH_M;
                let end_m = (start_m + STRAIGHT_LENGTH_M).min(length_m);
                let middle = a.position + forward * ((start_m + end_m) * 0.5 / WORLD_VOXEL_SIZE_M);
                result.push(instance(
                    &self.straight,
                    middle,
                    rotation,
                    Vec3::new(1.0, 1.0, (end_m - start_m) / STRAIGHT_LENGTH_M),
                    Vec3::ZERO,
                ));
            }
        }
        result
    }

    pub fn cart_instance(&self, pose: RailPose) -> ModelInstance {
        instance(
            &self.cart,
            pose.position,
            pose.rotation,
            Vec3::ONE,
            CART_ANCHOR,
        )
    }

    pub fn depot_instance(&self, anchor: RailAnchor) -> ModelInstance {
        let rotation = anchor_rotation(anchor.outward, anchor.up);
        instance(
            &self.depot,
            anchor.position,
            rotation,
            Vec3::new(1.0, 1.0, DEPOT_DEPTH_SCALE),
            DEPOT_ANCHOR,
        )
    }

    pub fn turnaround_instance(&self, anchor: RailAnchor) -> ModelInstance {
        let rotation = anchor_rotation(-anchor.outward, anchor.up);
        instance(
            &self.turnaround,
            anchor.position,
            rotation,
            Vec3::ONE,
            Vec3::ZERO,
        )
    }

    /// The head stays at the rail axis and the foot follows the ground.
    pub fn support_instances(&self, pose: RailPose, height_m: f32) -> impl Iterator<Item = ModelInstance> {
        let extension = (height_m - SUPPORT_AXIS_M).max(0.0);
        let axis = Vec3::Y * SUPPORT_AXIS_M;
        let mut models = [None, None, None];
        if extension == 0.0 {
            models[0] = Some(instance(&self.support, pose.position, pose.rotation, Vec3::ONE, axis));
        } else {
            let foot_anchor = axis + Vec3::Y * extension;
            let shaft_scale = 1.0 + extension / (SHAFT_TOP_M - SHAFT_BASE_M);
            let shaft_anchor = Vec3::Y * (SHAFT_TOP_M + (SUPPORT_AXIS_M - SHAFT_TOP_M) / shaft_scale);
            for (i, (scale, anchor)) in [
                (Vec3::ONE, foot_anchor),
                (Vec3::new(1.0, shaft_scale, 1.0), shaft_anchor),
                (Vec3::ONE, axis),
            ].into_iter().enumerate() {
                let mut model = instance(&self.support, pose.position, pose.rotation, scale, anchor);
                model.pose_tweak = Some(self.support_masks[i].clone());
                models[i] = Some(model);
            }
        }
        models.into_iter().flatten()
    }

    /// Authored quarter-turn, with the input port at `pose.position`.
    fn corner_instance(&self, pose: RailPose) -> ModelInstance {
        instance(
            &self.corner,
            pose.position,
            pose.rotation,
            Vec3::ONE,
            Vec3::ZERO,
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

#[test]
fn rigid_rail_models_preserve_authored_dimensions_and_anchors() {
    let models = RailModels::new().unwrap();
    let position = Vec3::new(20.0, 10.0, -30.0);
    let rotation = Quat::from_rotation_y(0.7);
    let pose = RailPose { position, rotation };
    let anchor = RailAnchor { position, outward: rotation * Vec3::Z, up: Vec3::Y };
    let cart = models.cart_instance(pose);
    let depot = models.depot_instance(anchor);
    let turnaround = models.turnaround_instance(anchor);
    let corner = models.corner_instance(pose);
    let support = models.support_instances(pose, SUPPORT_AXIS_M).next().unwrap();
    for (model, local_anchor) in [
        (cart, CART_ANCHOR),

        (turnaround, Vec3::ZERO),
        (corner, Vec3::ZERO),
        (support, Vec3::Y * SUPPORT_AXIS_M),
    ] {
        let (scale, _, _) = model.transform.to_scale_rotation_translation();
        assert!(scale.abs_diff_eq(Vec3::splat(vi_core::units::VOXELS_PER_METRE), 1e-5));
        assert!(model.transform.transform_point3(local_anchor).abs_diff_eq(position, 1e-5));
    }
    let (depot_scale, _, _) = depot.transform.to_scale_rotation_translation();
    assert!(depot_scale.abs_diff_eq(Vec3::new(1.0, 1.0, DEPOT_DEPTH_SCALE) * vi_core::units::VOXELS_PER_METRE, 1e-5));
    let (depot_min, depot_max) = models.depot.bounds().unwrap();
    assert!((depot_min.z - DEPOT_REAR_Z).abs() < 1e-5);
    assert!((depot_max.z - DEPOT_FRONT_Z).abs() < 1e-5);
    assert!(depot.transform.transform_point3(DEPOT_ANCHOR).abs_diff_eq(position, 1e-5));
    let rear = depot.transform.transform_point3(Vec3::new(0.0, PORT_AXIS_M, depot_min.z));
    let expected_rear = position + rotation * Vec3::Z * ((DEPOT_REAR_Z - DEPOT_OLD_ANCHOR_Z) * vi_core::units::VOXELS_PER_METRE);
    assert!(rear.abs_diff_eq(expected_rear, 1e-5));
    let (min, max) = models.straight.bounds().unwrap();
    assert!(((max.z - min.z) - STRAIGHT_LENGTH_M).abs() < 1e-5);
    let (min, max) = models.cart.bounds().unwrap();
    assert!(((max.z - min.z) - 0.725_567_55).abs() < 1e-5);
    let (min, max) = models.support.bounds().unwrap();
    assert_eq!(min.y, 0.0);
    assert!((max.y - SUPPORT_AXIS_M).abs() < 1e-5);
}

#[test]
fn supplied_corner_connects_both_turn_directions() {
    use vi_machines::rail_geometry::{RailMode, CORNER_RADIUS_M};

    let models = RailModels::new().unwrap();
    let a = RailAnchor { position: Vec3::ZERO, outward: Vec3::Z, up: Vec3::Y };
    let local_exit = Vec3::new(CORNER_RADIUS_M, 0.0, CORNER_RADIUS_M);
    let (min, max) = models.corner.bounds().unwrap();
    assert_eq!(min.z, 0.0);
    assert!((max.x - local_exit.x).abs() < 1e-5);
    for sign in [1.0, -1.0] {
        let b = RailAnchor {
            position: Vec3::new(sign * local_exit.x, 0.0, local_exit.z) / WORLD_VOXEL_SIZE_M,
            outward: -sign * Vec3::X,
            up: Vec3::Y,
        };
        let path = RailPath::between(a, b, RailMode::Corner, WORLD_VOXEL_SIZE_M).unwrap();
        let instances = models.path_instances(&path);
        assert_eq!(instances.len(), 1);
        let transform = instances[0].transform;
        let (entry, exit) = if sign > 0.0 { (a, b) } else { (b, a) };
        assert!(transform.transform_point3(Vec3::ZERO).abs_diff_eq(entry.position, 1e-5));
        assert!(transform.transform_point3(local_exit).abs_diff_eq(exit.position, 1e-5));
    }
}


#[test]
fn tall_support_moves_the_foot_and_stretches_only_the_shaft() {
    let models = RailModels::new().unwrap();
    let pose = RailPose { position: Vec3::Y * 100.0, rotation: Quat::IDENTITY };
    let height = 8.0;
    let vpm = vi_core::units::VOXELS_PER_METRE;
    let parts: Vec<_> = models.support_instances(pose, height).collect();
    let [foot, shaft, head] = parts.as_slice() else { panic!("expected three support parts") };
    let points = |part: &ModelInstance| part.asset.posed_points(None, 0.0, false, part.pose_tweak.as_deref());
    let bound = |part: &ModelInstance, reduce: fn(f32, f32) -> f32| {
        points(part).into_iter().map(|p| part.transform.transform_point3(p).y).reduce(reduce).unwrap()
    };
    assert!((bound(foot, f32::min) - (pose.position.y - height * vpm)).abs() < 1e-4);
    assert!((bound(head, f32::max) - pose.position.y).abs() < 1e-4);
    for rigid in [foot, head] {
        assert!(rigid.transform.to_scale_rotation_translation().0.abs_diff_eq(Vec3::splat(vpm), 1e-4));
    }
    for y in [SHAFT_BASE_M, SHAFT_TOP_M] {
        let fixed = if y == SHAFT_BASE_M { foot } else { head };
        let seam = Vec3::Y * y;
        assert!(shaft.transform.transform_point3(seam).abs_diff_eq(fixed.transform.transform_point3(seam), 1e-4));
    }
}
