//! Shared GLB assets and transforms for rail sections and vehicles.
use anyhow::{Context, Result};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;
use vi_core::units::{RAIL_SCALE, WORLD_VOXEL_SIZE_M};
use vi_machines::rail_geometry::{RailAnchor, RailPath, RailPose, PORT_AXIS_M, PORT_REACH_M};
use vi_render::{ModelAsset, ModelInstance, ModelLayer, PoseTweak};

const STRAIGHT: &[u8] = include_bytes!("../../../assets/models/rail_straight.glb");
const BRACE: &[u8] = include_bytes!("../../../assets/models/rail_under_brace.glb");
const SUPPORT: &[u8] = include_bytes!("../../../assets/models/rail_support.glb");
const TURNAROUND: &[u8] = include_bytes!("../../../assets/models/rail_turnaround.glb");
const DEPOT: &[u8] = include_bytes!("../../../assets/models/Check_in_small.glb");
const CART: &[u8] = include_bytes!("../../../assets/models/Trolley.glb");

// Anchors are measured in GLB scene metres, including the authored node transforms.
const STRAIGHT_LENGTH_M: f32 = 0.453_864_22 * RAIL_SCALE;
const HALF_ANGLE_COS_5_DEGREES: f32 = 0.999_048_2;
pub(crate) const SUPPORT_AXIS_M: f32 = 0.302_668_2 * RAIL_SCALE;
const CART_ANCHOR: Vec3 = Vec3::new(0.0, 0.006_185 * RAIL_SCALE, 0.097_225 * RAIL_SCALE);
// Keep the established depot envelope so the mouth and rear stay aligned with the track and machine.
const DEPOT_REAR_Z: f32 = -0.417_708_16 * RAIL_SCALE - 0.808_338_76;
const DEPOT_PORT_Z: f32 = PORT_REACH_M - 0.358_875 * RAIL_SCALE - 0.808_338_76;
const DEPOT_WIDTH_M: f32 = 0.536_882_34 * RAIL_SCALE;
const DEPOT_HEIGHT_M: f32 = 1.003_952_1 * RAIL_SCALE;

pub struct RailModels {
    straight: Arc<ModelAsset>,
    bent: Arc<ModelAsset>,
    strip_joints: [usize; 3],
    support: Arc<ModelAsset>,
    brace: Arc<ModelAsset>,
    brace_height: f32,
    turnaround: Arc<ModelAsset>,
    depot: Arc<ModelAsset>,
    depot_scale: Vec3,
    depot_anchor: Vec3,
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
        let brace = Arc::new(ModelAsset::from_slice(BRACE)?);
        let (brace_min, brace_max) = brace.bounds().context("missing rail brace geometry")?;
        let depot = Arc::new(ModelAsset::from_slice(DEPOT)?);
        let (depot_min, depot_max) = depot.bounds().context("missing rail depot geometry")?;
        let depot_scale = Vec3::new(DEPOT_WIDTH_M, DEPOT_HEIGHT_M, DEPOT_PORT_Z - DEPOT_REAR_Z)
            / (depot_max - depot_min);
        let depot_anchor = Vec3::new(0.0, PORT_AXIS_M / depot_scale.y, depot_max.z);
        let mut bent = ModelAsset::from_slice(STRAIGHT)?;
        let strip_joints = bent.bind_strip_joints(STRAIGHT_LENGTH_M)?;
        Ok(Self {
            straight: Arc::new(ModelAsset::from_slice(STRAIGHT)?),
            bent: Arc::new(bent),
            strip_joints,
            support: Arc::new(ModelAsset::from_slice(SUPPORT)?),
            brace,
            brace_height: brace_max.y - brace_min.y,
            turnaround: Arc::new(ModelAsset::from_slice(TURNAROUND)?),
            depot,
            depot_scale,
            depot_anchor,
            cart: Arc::new(ModelAsset::from_slice(CART)?),
        })
    }

    /// Reuse the authored rail profile at each path sample, with a shared end pose
    /// between neighbouring pieces. The rail sides then meet across the whole width.
    pub fn path_instances(&self, path: &RailPath) -> Vec<ModelInstance> {
        let len = path.len_m();
        let pieces = (len / STRAIGHT_LENGTH_M).ceil() as usize;
        let mut models = Vec::with_capacity(pieces);
        let mut start = (0.0, path.sample(0.0));
        for i in 1..=pieces {
            let distance = len * (i as f32 / pieces as f32);
            let end = (distance, path.sample(distance));
            self.strip_instances(path, start, end, &mut models);
            start = end;
        }
        models
    }

    fn strip_instances(
        &self,
        path: &RailPath,
        (a_distance, a): (f32, RailPose),
        (b_distance, b): (f32, RailPose),
        models: &mut Vec<ModelInstance>,
    ) {
        let distance = (a_distance + b_distance) * 0.5;
        let middle = path.sample(distance);
        // Keep the frame turn under 5 degrees per half-strip. The centre ring
        // also follows the actual curve, including bends in inclined sections.
        if b_distance - a_distance > 0.01
            && (a.rotation.dot(middle.rotation).abs() < HALF_ANGLE_COS_5_DEGREES
                || middle.rotation.dot(b.rotation).abs() < HALF_ANGLE_COS_5_DEGREES)
        {
            self.strip_instances(path, (a_distance, a), (distance, middle), models);
            self.strip_instances(path, (distance, middle), (b_distance, b), models);
            return;
        }
        let length_m = (b.position - a.position).length() * WORLD_VOXEL_SIZE_M;
        let half_axis = middle.rotation * Vec3::Z * (length_m * 0.5 / WORLD_VOXEL_SIZE_M);
        if a.rotation.abs_diff_eq(middle.rotation, 1e-6)
            && b.rotation.abs_diff_eq(middle.rotation, 1e-6)
            && (a.position - middle.position).abs_diff_eq(-half_axis, 1e-4)
            && (b.position - middle.position).abs_diff_eq(half_axis, 1e-4)
        {
            models.push(instance(
                &self.straight, middle.position, middle.rotation,
                Vec3::new(1.0, 1.0, length_m / STRAIGHT_LENGTH_M), Vec3::ZERO,
            ));
            return;
        }
        let to_local = middle.rotation.conjugate();
        let mut tweak = PoseTweak {
            turns: Vec::with_capacity(2),
            shifts: Vec::with_capacity(2),
            ..Default::default()
        };
        // The middle joint stays at bind pose because it is the model origin.
        let [first, _, last] = self.strip_joints;
        let half = STRAIGHT_LENGTH_M * 0.5;
        for (joint, pose, z) in [(first, a, -half), (last, b, half)] {
            tweak.turns.push((joint, to_local * pose.rotation));
            tweak.shifts.push((joint, to_local * (pose.position - middle.position)
                * WORLD_VOXEL_SIZE_M - Vec3::Z * z));
        }
        let mut model = instance(&self.bent, middle.position, middle.rotation, Vec3::ONE, Vec3::ZERO);
        model.pose_tweak = Some(Arc::new(tweak));
        models.push(model);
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
            self.depot_scale,
            self.depot_anchor,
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

    /// Keep the support at the rail and extend its brace from the base to the ground.
    pub fn support_instances(&self, pose: RailPose, height_m: f32) -> impl Iterator<Item = ModelInstance> {
        let axis = Vec3::Y * SUPPORT_AXIS_M;
        let support = instance(&self.support, pose.position, pose.rotation, Vec3::ONE, axis);
        let extension = height_m - SUPPORT_AXIS_M;
        let brace = (extension > 0.0).then(|| {
            let base = support.transform.transform_point3(Vec3::ZERO);
            instance(
                &self.brace,
                base,
                pose.rotation,
                Vec3::new(1.0, extension / self.brace_height, 1.0),
                Vec3::ZERO,
            )
        });
        std::iter::once(support).chain(brace)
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
    let support = models.support_instances(pose, SUPPORT_AXIS_M).next().unwrap();
    for (model, local_anchor) in [
        (cart, CART_ANCHOR),

        (turnaround, Vec3::ZERO),
        (support, Vec3::Y * SUPPORT_AXIS_M),
    ] {
        let (scale, _, _) = model.transform.to_scale_rotation_translation();
        assert!(scale.abs_diff_eq(Vec3::splat(vi_core::units::VOXELS_PER_METRE), 1e-5));
        assert!(model.transform.transform_point3(local_anchor).abs_diff_eq(position, 1e-5));
    }
    let (depot_min, depot_max) = models.depot.bounds().unwrap();
    assert_eq!(depot_max.z, models.depot_anchor.z);
    assert!(depot.transform.transform_point3(models.depot_anchor).abs_diff_eq(position, 1e-5));
    let rear = depot.transform.transform_point3(models.depot_anchor.with_z(depot_min.z));
    let expected_rear = position + rotation * Vec3::Z * ((DEPOT_REAR_Z - DEPOT_PORT_Z) * vi_core::units::VOXELS_PER_METRE);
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
fn strips_share_the_full_profile_on_curves_and_at_straight_joints() {
    use vi_machines::rail_geometry::{RailMode, CORNER_RADIUS_M};

    let models = RailModels::new().unwrap();
    let bind_points = models.straight.posed_points(None, 0.0, false, None);
    let cross_section = |model: &ModelInstance, sign: f32| -> Vec<Vec3> {
        model.asset.posed_points(None, 0.0, false, model.pose_tweak.as_deref())
            .into_iter().zip(&bind_points)
            .filter(|(_, bind)| (bind.z - sign * STRAIGHT_LENGTH_M * 0.5).abs() < 1e-5)
            .map(|(point, _)| model.transform.transform_point3(point))
            .collect()
    };
    let match_profiles = |first: &[Vec3], second: &[Vec3]| {
        assert!(!first.is_empty() && !second.is_empty());
        for p in first {
            assert!(second.iter().any(|q| p.abs_diff_eq(*q, 2e-4)), "open joint at {p:?}");
        }
    };
    for sign in [1.0, -1.0] {
        let radius = CORNER_RADIUS_M / WORLD_VOXEL_SIZE_M;
        let a = RailAnchor { position: Vec3::ZERO, outward: Vec3::Z, up: Vec3::Y };
        let b = RailAnchor {
            position: Vec3::new(sign * radius, 0.0, radius),
            outward: -sign * Vec3::X,
            up: Vec3::Y,
        };
        let path = RailPath::between(a, b, RailMode::Corner, WORLD_VOXEL_SIZE_M).unwrap();
        let bend = models.path_instances(&path);
        assert!(bend.len() > 1);
        for pair in bend.windows(2) {
            match_profiles(&cross_section(&pair[0], 1.0), &cross_section(&pair[1], -1.0));
        }

        // Test a straight continuation built facing the opposite travel direction.
        let c = RailAnchor { position: b.position - 10.0 * b.outward, ..b };
        let end = RailAnchor { outward: -b.outward, ..b };
        let path = RailPath::between(c, end, RailMode::Straight, WORLD_VOXEL_SIZE_M).unwrap();
        let straight = models.path_instances(&path);
        match_profiles(&cross_section(bend.last().unwrap(), 1.0),
            &cross_section(straight.last().unwrap(), 1.0));
    }
}

#[test]
fn tall_support_uses_the_brace_to_reach_the_ground() {
    let models = RailModels::new().unwrap();
    let pose = RailPose { position: Vec3::Y * 100.0, rotation: Quat::from_rotation_z(0.4) };
    let vpm = vi_core::units::VOXELS_PER_METRE;
    let down = pose.rotation * -Vec3::Y;
    for height in [SUPPORT_AXIS_M + 0.01, 8.0] {
        let parts: Vec<_> = models.support_instances(pose, height).collect();
        let [support, brace] = parts.as_slice() else { panic!("expected support and brace") };
        let (min, max) = brace.asset.bounds().unwrap();
        let seam = support.transform.transform_point3(Vec3::ZERO);
        assert!(seam.abs_diff_eq(pose.position + down * SUPPORT_AXIS_M * vpm, 1e-4));
        assert!(brace.transform.transform_point3(Vec3::Y * max.y).abs_diff_eq(seam, 1e-4));
        assert!(brace.transform.transform_point3(Vec3::Y * min.y).abs_diff_eq(pose.position + down * height * vpm, 1e-4));
        let (scale, _, _) = brace.transform.to_scale_rotation_translation();
        assert!((scale.x - vpm).abs() < 1e-4 && (scale.z - vpm).abs() < 1e-4);
    }
    assert_eq!(models.support_instances(pose, SUPPORT_AXIS_M).count(), 1);
}
