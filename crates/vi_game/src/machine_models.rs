//! Shared registry for imported machine models and their instances.
//!
//! A new static machine needs one registry entry; animated drill attachments use the same
//! loader and instance transform as the body, with their offsets derived from the rig state.
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use glam::{Mat4, Quat, Vec3};
use vi_machines::{
    platform_edge_m, MachineKind, MachineModelPlacement, Placement, RigPose, SiteModelPose,
    BLOCK_M, EXCAVATOR_BUCKET_COUNT, EXCAVATOR_INNER_RADIUS_M, EXCAVATOR_OUTER_RADIUS_M, LAUNCH_MODEL_SCALE, PLATFORM_HEIGHT_M,
};
use vi_render::{ModelAsset, ModelInstance, PoseTweak, TerrainCargoAtlas};

use crate::tutorial::LandingCapsule;


const WAREHOUSE: &[u8] = include_bytes!("../../../assets/models/warehouse.glb");
const DRILL: &[u8] = include_bytes!("../../../assets/models/drill.glb");
const TUNNEL_DRILL: &[u8] = include_bytes!("../../../assets/models/tunnel_drill.glb");
const EXCAVATOR: &[u8] = include_bytes!("../../../assets/models/excavator.glb");
const COLLECTOR: &[u8] = include_bytes!("../../../assets/models/collector.glb");
const CRUSHER: &[u8] = include_bytes!("../../../assets/models/crusher.glb");
const COMPRESSOR: &[u8] = include_bytes!("../../../assets/models/compressor.glb");
const ROCKET: &[u8] = include_bytes!("../../../assets/models/rocket.glb");
const PLATFORM: &[u8] = include_bytes!("../../../assets/models/platform.glb");
// Dimensions of Platform_5x5 and its assembled support, in source metres.
const DECK_WIDTH_M: f32 = 5.0;
const DECK_THICKNESS_M: f32 = 0.25;
const PISTON_LENGTH_M: f32 = 3.0;
const SCOOP_ANGLE: f32 = std::f32::consts::TAU / EXCAVATOR_BUCKET_COUNT as f32;
// In the wheel mesh's own (X axle, Y/Z radial) metres. These dimensions
// are within the concave cavity of the reference scoop at the +Y rim. The
// scoop walls and lip taper at the ends; the pile tapers too, leaving clearance.
const CARGO_ANCHOR: Vec3 = Vec3::new(0.0, 5.85, 0.72);
const CARGO_PROFILE: [(f32, f32); 9] = [
    (5.34, 0.10), (5.65, 0.01), (6.15, -0.12), (6.50, -0.20),
    (6.45, 0.31), (6.25, 0.54), (5.95, 0.68), (5.56, 0.84), (5.38, 0.68),
];

fn scoop_cargo_positions() -> Vec<[f32; 3]> {
    // Closed, tapered pile, fitted to the actual scoop cavity. Scale from
    // its back by cube-root(fill), so visible volume follows carried amount.
    let mut positions = Vec::new();
    let mut tri = |a: Vec3, b: Vec3, c: Vec3| {
        positions.extend([a.to_array(), b.to_array(), c.to_array()]);
    };
    let rings = [(-0.49, 0.75), (-0.32, 1.0), (0.32, 1.0), (0.49, 0.75)].map(|(x, taper)| {
        CARGO_PROFILE.map(|(y,z)| Vec3::new(x,
            CARGO_ANCHOR.y + (y - CARGO_ANCHOR.y)*taper,
            CARGO_ANCHOR.z + (z - CARGO_ANCHOR.z)*taper))
    });
    // The Y/Z profile is counter-clockwise looking down the +X axis.
    for i in 1..CARGO_PROFILE.len()-1 {
        tri(rings[0][0], rings[0][i+1], rings[0][i]);
        tri(rings[3][0], rings[3][i], rings[3][i+1]);
    }
    for strip in rings.windows(2) {
        for i in 0..CARGO_PROFILE.len() {
            let j = (i+1) % CARGO_PROFILE.len();
            tri(strip[0][i], strip[0][j], strip[1][j]);
            tri(strip[0][i], strip[1][j], strip[1][i]);
        }
    }
    positions
}

fn cargo_scale_index(kind: MachineKind) -> usize { usize::from(kind == MachineKind::MiniExcavator) }

fn scoop_cargo_atlases() -> Result<&'static [TerrainCargoAtlas; 2]> {
    // Both size-correct procedural samples are generated only once per process;
    // each world's registry then applies its real material colors/look to them.
    static ATLASES: OnceLock<[TerrainCargoAtlas; 2]> = OnceLock::new();
    if let Some(atlases) = ATLASES.get() { return Ok(atlases); }
    let positions = scoop_cargo_positions();
    let large = TerrainCargoAtlas::new(&positions, CARGO_ANCHOR,
        MachineKind::Excavator.excavator_scale() * vi_core::units::VOXELS_PER_METRE)?;
    let mini = TerrainCargoAtlas::new(&positions, CARGO_ANCHOR,
        MachineKind::MiniExcavator.excavator_scale() * vi_core::units::VOXELS_PER_METRE)?;
    let _ = ATLASES.set([large, mini]);
    Ok(ATLASES.get().expect("cargo atlases initialized"))
}

struct ModelPart {
    asset: Arc<ModelAsset>,
    animation: Option<usize>,
}

impl ModelPart {
    fn load_baked(bytes: &[u8], name: &str) -> Result<Self> {
        Self::load(bytes, name, &[], None)
    }

    fn load(bytes: &[u8], name: &str, roots: &[&str], animation: Option<&str>) -> Result<Self> {
        let mut asset = ModelAsset::from_slice(bytes).with_context(|| format!("Load {name}.glb"))?;
        let animation = animation.map(|clip| required_clip(&asset, clip)).transpose()?;
        if !roots.is_empty() {
            asset.select_roots(roots).with_context(|| format!("Select roots in {name}.glb"))?;
        }
        Ok(Self { asset: Arc::new(asset), animation })
    }

    fn instance(&self, placement: Placement, scale: f32, offset_m: Vec3, time: f32) -> ModelInstance {
        self.instance_scaled(placement, Vec3::splat(scale), offset_m, time)
    }

    fn instance_scaled(&self, placement: Placement, scale: Vec3, offset_m: Vec3, time: f32) -> ModelInstance {
        self.placed(placement.origin, placement.rotation, scale, offset_m, time)
    }

    fn placed(&self, origin: Vec3, rotation: Quat, scale: Vec3, offset_m: Vec3, time: f32) -> ModelInstance {
        let voxels_per_metre = vi_core::units::VOXELS_PER_METRE;
        ModelInstance {
            asset: self.asset.clone(),
            transform: Mat4::from_scale_rotation_translation(
                scale * voxels_per_metre,
                rotation,
                origin + rotation * offset_m * voxels_per_metre,
            ),
            animation: self.animation,
            time,
            looping: self.animation.is_some(),
            shadow_only: false, layer: vi_render::ModelLayer::World, build: None, pose_tweak: None,
        }
    }
}

fn required_clip(asset: &ModelAsset, name: &str) -> Result<usize> {
    asset.animation_index(name).with_context(|| format!("Missing clip {name}"))
}

struct DrillAttachments {
    drives: [usize; 2],
    rods: [usize; 2],
    rod_mask: Arc<PoseTweak>,
    rod_top: f32,
    rod_height: f32,
    source_height: f32,
}

impl DrillAttachments {
    fn new(asset: &ModelAsset) -> Result<Self> {
        let node = |name| asset.node_index(name).with_context(|| format!("Missing drill node {name}"));
        let rods = [node("Бурильный стержень")?, node("Бурильный стержень.001")?];
        let (rod_min, rod_max) = asset.node_bounds(rods[0]).context("Missing drill rod geometry")?;
        let (min, max) = asset.bounds().context("Missing drill geometry")?;
        Ok(Self {
            // Each drive owns both the oval housing and the spinning child.
            drives: [node("Drill_Own_L")?, node("Drill_Own_R")?],
            rods,
            rod_mask: Arc::new(PoseTweak {
                hidden_meshes: asset.mesh_nodes().into_iter().filter(|node| !rods.contains(node)).collect(),
                ..Default::default()
            }),
            rod_top: rod_max.y,
            rod_height: rod_max.y - rod_min.y,
            source_height: max.y - min.y,
        })
    }

    fn extend(&self, mut body: ModelInstance, depth: f32, out: &mut Vec<ModelInstance>) {
        if depth <= 0.0 {
            out.push(body);
            return;
        }
        let mut rods = body.clone();
        body.pose_tweak = Some(Arc::new(PoseTweak {
            hidden_meshes: self.rods.to_vec(),
            shifts: self.drives.map(|i| (i, -Vec3::Y * depth)).to_vec(),
            ..Default::default()
        }));
        out.push(body);
        // Stretch the two rods around their top caps, keeping contact with both cutters.
        let top = Vec3::Y * self.rod_top;
        rods.transform *= Mat4::from_translation(top)
            * Mat4::from_scale(Vec3::new(1.0, 1.0 + depth / self.rod_height, 1.0))
            * Mat4::from_translation(-top);
        rods.pose_tweak = Some(self.rod_mask.clone());
        out.push(rods);
    }
}

struct ExcavatorRig {
    turret: usize,
    arm: usize,
    extension: usize,
    wheel: usize,
    wheel_mesh: usize,
    deploy: usize,
    digging: [usize; 2],
}

impl ExcavatorRig {
    fn new(asset: &ModelAsset) -> Result<Self> {
        let node = |name| asset.node_index(name).with_context(|| format!("Missing excavator node {name}"));
        Ok(Self {
            turret: node("Own_Rotate")?,
            arm: node("Ковш_1")?,
            extension: node("Кость.002")?,
            wheel: node("Ковш")?,
            wheel_mesh: node("Цилиндр.001")?,
            deploy: required_clip(asset, "Экскаватор_Располагается")?,
            digging: [required_clip(asset, "Экскаватор_8_Режим")?, required_clip(asset, "Экскаватор_9_Режим")?],
        })
    }
}

struct MachineModel {
    body: ModelPart,
    /// Source-model offset in metres before applying the model scale.
    offset: Vec3,
    /// Optional rig, whose parts share the body's scale, transform and animation time.
    drill: Option<DrillAttachments>,
}

pub struct MachineModels {
    models: HashMap<MachineKind, MachineModel>,
    rigs: HashMap<MachineKind, ModelPart>,
    excavator: ExcavatorRig,
    bucket_materials: [Vec<Option<Arc<ModelAsset>>>; 2],
    tunnel_idle: usize,
    tunnel_pre_run: usize,
    /// The launch site: the rocket standing on the pad's circle, and the pad's deck.
    rocket: ModelPart,
    pub(crate) capsule: LandingCapsule,
    platform_deck: ModelPart,
    platform_piston: ModelPart,
    /// Drone body; `None` when the file fails to load, and the caller draws the cube instead.
    drone: Option<DroneModel>,
}

const DRONE: &[u8] = include_bytes!("../../../assets/models/drone.glb");
struct DroneModel {
    asset: Arc<ModelAsset>,
    center: Vec3,
    scale: f32,
}

impl DroneModel {
    fn load() -> Option<Self> {
        let asset = Arc::new(ModelAsset::from_slice(DRONE).ok()?);
        let (min, max) = asset.bounds()?;
        let half_extents = (max - min) * 0.5;
        let scale = (crate::drone::BODY_HALF_EXTENTS_M / half_extents).min_element().min(1.0);
        Some(Self { asset, center: (min + max) * 0.5, scale })
    }
}

impl MachineModels {
    /// Drone model centred at `position` (voxels), standing on `rotation`'s up axis.
    pub(crate) fn drone_instance(
        &self, position: Vec3, rotation: Quat, motion: crate::drone::DroneMotion, time: f32,
    ) -> Option<ModelInstance> {
        let drone = self.drone.as_ref()?;
        let animation = drone.asset.animation_index(motion.clip());
        let scale = drone.scale * vi_core::units::VOXELS_PER_METRE;
        let transform = Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, position)
            * Mat4::from_translation(-drone.center);
        Some(ModelInstance {
            asset: drone.asset.clone(), transform, animation, time,
            looping: motion != crate::drone::DroneMotion::Suction, shadow_only: false,
            layer: vi_render::ModelLayer::World, build: None, pose_tweak: None,
        })
    }

    pub fn new(materials: &vi_core::MaterialRegistry) -> Result<Self> {
        let body = ModelPart::load(DRILL, "drill", &[], Some("Бурильная_установка_work"))?;
        let drill = MachineModel {
            drill: Some(DrillAttachments::new(&body.asset)?),
            body,
            offset: Vec3::ZERO,
        };
        let compressor = MachineModel {
            body: ModelPart::load_baked(COMPRESSOR, "compressor")?,
            // The removed platform ended 0.407 m below the body. Rest the body on the ground.
            offset: Vec3::new(0.0, 0.004_24, 0.0723),
            drill: None,
        };
        let tunnel = ModelPart::load(TUNNEL_DRILL, "tunnel_drill", &[], Some("Копать"))?;
        let excavator = ModelPart::load_baked(EXCAVATOR, "excavator")?;
        let mut bucket_materials = [vec![None; 256], vec![None; 256]];
        let atlases = scoop_cargo_atlases()?;
        for material in materials.iter().filter(|m| m.id != vi_core::AIR && !m.invisible
            && matches!(m.state, vi_core::MaterialState::Granular | vi_core::MaterialState::Solid)) {
            for (assets, atlas) in bucket_materials.iter_mut().zip(atlases) {
                assets[material.id as usize] = Some(Arc::new(atlas.model_for(material)?));
            }
        }
        Ok(Self {
            excavator: ExcavatorRig::new(&excavator.asset)?,
            bucket_materials,
            tunnel_idle: required_clip(&tunnel.asset, "Дрелитель_2000_Idle")?,
            tunnel_pre_run: required_clip(&tunnel.asset, "Дрелитель_2000_Pre_Run")?,
            rigs: HashMap::from([
                (MachineKind::TunnelDrill, tunnel),
                (MachineKind::Excavator, excavator),
                (MachineKind::Crusher, ModelPart::load(CRUSHER, "crusher", &[], Some("Дробитель_5001_Work"))?),
                (MachineKind::Collector, ModelPart::load(COLLECTOR, "collector", &[], Some("Собиратель_Work"))?),
            ]),
            models: HashMap::from([
                (MachineKind::Drill, drill),
                (MachineKind::Compressor, compressor),
                (MachineKind::Container, MachineModel {
                    body: ModelPart::load_baked(WAREHOUSE, "warehouse")?,
                    offset: Vec3::ZERO,
                    drill: None,
                }),
            ]),
            rocket: ModelPart::load_baked(ROCKET, "rocket")?,
            capsule: LandingCapsule::new()?,
            platform_deck: ModelPart::load(PLATFORM, "platform", &["Platform_5x5"], None)?,
            platform_piston: ModelPart::load(PLATFORM, "platform", &["Opora_Top", "Opora_Middle", "Opora_Down"], None)?,
            drone: DroneModel::load(),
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
            }
        }
        out
    }

    pub fn preview(&self, placement: Placement) -> Option<ModelInstance> {
        self.rig_instance(placement, None, None, 0.0).or_else(|| {
            let model = self.models.get(&placement.kind)?;
            Some(model.body.instance(placement, 1.0, model.offset, 0.0))
        })
    }

    fn rig_instance(&self, mut placement: Placement, rig: Option<RigPose>, build: Option<f32>, time: f32) -> Option<ModelInstance> {
        let part_kind = if placement.kind.is_excavator() { MachineKind::Excavator } else { placement.kind };
        let part = self.rigs.get(&part_kind)?;
        let working = rig.is_some_and(|r| r.working);
        let elapsed = rig.map_or(0.0, RigPose::elapsed_s);
        // The GLBs use +Z for the two long arms, whereas the simulation works towards -Z.
        let offset = match part_kind {
            MachineKind::TunnelDrill => {
                placement.rotation *= Quat::from_rotation_y(std::f32::consts::PI);
                Vec3::new(0.0, 8.44, 44.45)
            }
            MachineKind::Excavator => {
                placement.rotation *= Quat::from_rotation_y(std::f32::consts::PI);
                Vec3::new(0.0, -0.06, 0.0)
            }
            MachineKind::Crusher => Vec3::new(0.0, 0.02, -0.08),
            MachineKind::Collector => Vec3::ZERO,
            _ => return None,
        };
        let scale = if part_kind == MachineKind::TunnelDrill {
            MachineKind::TUNNEL_DRILL_SCALE
        } else {
            placement.kind.excavator_scale()
        };
        let mut model = part.instance(placement, scale, offset * scale, elapsed);
        match part_kind {
            MachineKind::Excavator => {
                model.looping = false;
                if let (None, Some(rig)) = (build, rig) {
                    self.excavator.pose(&mut model, rig, scale);
                } else {
                    model.animation = Some(self.excavator.deploy);
                    model.time = build.unwrap_or(1.0) * part.asset.animations[self.excavator.deploy].duration;
                }
            }
            MachineKind::TunnelDrill => {
                let startup_duration = part.asset.animations[self.tunnel_pre_run].duration;
                if !working {
                    model.animation = Some(self.tunnel_idle);
                    model.time = time;
                } else if elapsed < startup_duration {
                    model.animation = Some(self.tunnel_pre_run);
                    model.looping = false;
                } else {
                    model.time = elapsed - startup_duration;
                }
            }
            _ => {}
        }
        Some(model)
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
            if let Some(model) = self.rig_instance(pose.placement, pose.rig, pose.build, time) {
                if let Some(rig) = pose.rig.filter(|r| r.kind.is_excavator() && pose.build.is_none() && r.bucket_visuals.iter().any(|b| b.fill > 0.0)) {
                    out.push(model.clone());
                    self.excavator.push_cargo(&model, rig, &self.bucket_materials[cargo_scale_index(rig.kind)], out);
                } else {
                    out.push(model);
                }
                return;
            }
            let Some(model) = self.models.get(&pose.placement.kind) else { return };
            if let (Some(parts), Some(rig)) = (&model.drill, pose.drill) {
                let scale = if rig.legacy { BLOCK_M / parts.source_height } else { rig.scale };
                let depth = if rig.legacy { 0.0 } else { rig.depth_m };
                let body = model.body.instance(pose.placement, scale, model.offset * scale, time);
                parts.extend(body, depth / scale, out);
            } else {
                out.push(model.body.instance(pose.placement, 1.0, model.offset, time));
            }
        }
    }
}

impl ExcavatorRig {
    /// Sample the telescoping arm from the authored digging modes. Adjust pitch and
    /// reach to keep the rotating cutter on the actual layer, independently of yaw.
    fn pose(&self, model: &mut ModelInstance, rig: RigPose, scale: f32) {
        let asset = &model.asset;
        let radius_m = rig.radius_m / scale;
        let reach = ((EXCAVATOR_OUTER_RADIUS_M - radius_m)
            / (EXCAVATOR_OUTER_RADIUS_M - EXCAVATOR_INNER_RADIUS_M)).clamp(0.0, 1.0);
        let (clip, phase) = if reach < 0.5 {
            (self.digging[0], reach * 2.0)
        } else {
            (self.digging[1], reach * 2.0 - 1.0)
        };
        let spin = rig.wheel_phase() * std::f32::consts::TAU;
        model.animation = Some(clip);
        model.time = asset.animations[clip].duration * phase;
        let pose = asset.pose(model.animation, model.time, false);
        let pivot = pose[self.arm].w_axis.truncate();
        let tip = pose[self.wheel].w_axis.truncate();
        let source = tip - pivot;
        let radius = radius_m.max(tip.x.abs());
        // The wheel is laterally offset from the turret axis. Aim its centre at the cut.
        let yaw = Quat::from_rotation_y(rig.yaw - (tip.x / radius).asin());
        let target = Vec3::new(tip.x, 6.0 - rig.depth_m / scale, (radius * radius - tip.x * tip.x).sqrt());
        let dest = target - pivot;
        let pitch = Quat::from_rotation_arc(source.normalize(), dest.normalize());
        let turn = |q| yaw * q * yaw.inverse();
        // The authored arm clips introduce their own wheel pitch. Cancel it
        // at the wheel pivot so the axle agrees with the simulation's yaw and
        // the sixteen physical scoops do not change phase when the arm moves.
        let (_, authored_rotation, _) = pose[self.wheel_mesh].to_scale_rotation_translation();
        let current_rotation = yaw * pitch * authored_rotation;
        // At sector start, its scoop lies half a scoop behind bottom. It then
        // passes through bottom and lifts toward the front during that sector.
        let reference_angle = 0.35_f32.atan2(5.9);
        let zero_phase = std::f32::consts::PI + SCOOP_ANGLE * 0.5 - reference_angle;
        let desired_rotation = Quat::from_rotation_y(rig.yaw) * Quat::from_rotation_x(zero_phase - spin);
        let wheel_turn = desired_rotation * current_rotation.inverse();
        model.pose_tweak = Some(Arc::new(PoseTweak {
            turns: vec![(self.turret, yaw), (self.arm, turn(pitch)), (self.wheel, wheel_turn)],
            shifts: vec![(self.extension, yaw * (dest - pitch * source))],
            ..Default::default()
        }));
    }

    fn push_cargo(&self, body: &ModelInstance, rig: RigPose, materials: &[Option<Arc<ModelAsset>>], out: &mut Vec<ModelInstance>) {
        let pose = body.asset.pose_with(body.animation, body.time, false, body.pose_tweak.as_deref());
        let wheel = body.transform * pose[self.wheel_mesh];
        for (slot, bucket) in rig.bucket_visuals.into_iter().enumerate() {
            if bucket.fill <= 0.0 { continue; }
            let Some(asset) = materials.get(bucket.material as usize).and_then(|model| model.clone()) else { continue };
            let transform = wheel * Mat4::from_rotation_x(slot as f32 * SCOOP_ANGLE)
                * Mat4::from_translation(CARGO_ANCHOR)
                * Mat4::from_scale(Vec3::splat(bucket.fill.clamp(0.0, 1.0).cbrt()))
                * Mat4::from_translation(-CARGO_ANCHOR);
            out.push(ModelInstance { asset, transform, animation: None, time: 0.0, looping: false,
                shadow_only: false, layer: vi_render::ModelLayer::World, build: None, pose_tweak: None });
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

    fn material_registry() -> vi_core::MaterialRegistry {
        vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap()
    }

    fn registry() -> MachineModels { MachineModels::new(&material_registry()).unwrap() }

    #[test]
    fn excavator_hits_the_commanded_layer_without_turning_its_tracks() {
        let registry = registry();
        let origin = Vec3::new(4.0, 15.0, -20.0);
        let rotation = Quat::from_rotation_z(0.7);
        for (kind, scale) in [(MachineKind::Excavator, 0.5), (MachineKind::MiniExcavator, 0.25)] {
            let placement = Placement::new(kind, origin, rotation);
            for (yaw, source_radius, source_depth) in [(0.0, 39.0, 0.0), (0.9, 30.5, -3.5), (-2.0, 23.75, 15.0), (1.4, 39.0, -6.0)] {
                let (radius_m, depth_m) = (source_radius * scale, source_depth * scale);
                let rig = RigPose { id: 1, kind, origin, rotation, yaw, radius_m, depth_m, working: true, clock: 10, wheel_subtick: 0, bucket_fill: 0.0, bucket_visuals: [Default::default(); EXCAVATOR_BUCKET_COUNT] };
                let model = registry.rig_instance(placement, Some(rig), None, 1.0).unwrap();
                let asset = &model.asset;
                let pose = asset.pose_with(model.animation, model.time, false, model.pose_tweak.as_deref());
                let wheel = pose[asset.node_index("Ковш").unwrap()].w_axis.truncate();
                let local = rotation.inverse() * (model.transform.transform_point3(wheel) - origin) / vi_core::units::VOXELS_PER_METRE;
                let target = Quat::from_rotation_y(yaw) * Vec3::new(0.0, 5.94 * scale - depth_m, -radius_m);
                assert!(local.abs_diff_eq(target, 0.01), "{kind:?}: {local:?} vs {target:?}");
                let mesh = model.transform * pose[registry.excavator.wheel_mesh];
                let axis = mesh.transform_vector3(Vec3::X).normalize();
                let expected_axis = rotation * Quat::from_rotation_y(yaw) * Vec3::NEG_X;
                assert!(axis.abs_diff_eq(expected_axis, 1e-4), "{kind:?}: wheel axle: {axis:?} vs {expected_axis:?}");
                // The authoritative chute uses the real arm-pivot direction,
                // projected onto the physical wheel plane. Check against the
                // authored animated/extended model, not just another formula.
                let pivot = model.transform.transform_point3(pose[registry.excavator.arm].w_axis.truncate());
                let to_arm = pivot - mesh.w_axis.truncate();
                let chute_dir = (to_arm - axis * to_arm.dot(axis)).normalize();
                let theta = std::f32::consts::PI + SCOOP_ANGLE * 0.5 - rig.wheel_discharge_phase() * std::f32::consts::TAU;
                let expected_chute = rotation * Quat::from_rotation_y(yaw + std::f32::consts::PI) * Vec3::new(0.0, theta.cos(), theta.sin());
                assert!(chute_dir.abs_diff_eq(expected_chute, 1e-4), "{kind:?}: arm chute: {chute_dir:?} vs {expected_chute:?}");
                let track = asset.node_index("Down_L").unwrap();
                assert!(pose[track].abs_diff_eq(asset.pose(model.animation, model.time, false)[track], 1e-4));
            }
        }
    }

    #[test]
    fn excavator_cargo_follows_distinct_authored_scoops_and_actual_fill() {
        let materials = material_registry();
        let registry = MachineModels::new(&materials).unwrap();
        let sand = materials.require("regolith").unwrap();
        let rock = materials.require("anorthosite").unwrap();
        let rotation = Quat::from_rotation_z(0.6);
        let origin = Vec3::new(14.0, 23.0, 9.0);
        for (kind, scale) in [(MachineKind::Excavator, 0.5), (MachineKind::MiniExcavator, 0.25)] {
            let placement = Placement::new(kind, origin, rotation);
            let mut buckets = [vi_machines::BucketVisual::default(); EXCAVATOR_BUCKET_COUNT];
            buckets[0] = vi_machines::BucketVisual { material: sand, fill: 0.125 };
            buckets[3] = vi_machines::BucketVisual { material: rock, fill: 1.0 };
            let rig = RigPose { id: 1, kind, origin, rotation, yaw: 0.4, radius_m: 29.0 * scale, depth_m: 3.0 * scale,
                working: true, clock: 5, wheel_subtick: 640, bucket_fill: 0.125, bucket_visuals: buckets };
            let instances = |rig| registry.instances(std::iter::once(MachineModelPlacement {
                placement, rig: Some(rig), drill: None, platform_legs: None, site: None, build: None,
            }), 1.0);
            let models = instances(rig);
            let [body, sand_model, rock_model] = models.as_slice() else { panic!("expected wheel body and two distinct loads") };
            let pose = body.asset.pose_with(body.animation, body.time, false, body.pose_tweak.as_deref());
            let wheel = body.transform * pose[registry.excavator.wheel_mesh];
            let reference = Vec3::new(0.0, 5.9, 0.35);
            let active_radial = wheel.transform_vector3(reference).normalize();
            assert!(active_radial.abs_diff_eq(rotation * Vec3::NEG_Y, 1e-4), "active scoop is not under the cutter: {active_radial:?}");
            assert!(Arc::ptr_eq(&sand_model.asset, registry.bucket_materials[cargo_scale_index(kind)][sand as usize].as_ref().unwrap()));
            assert!(Arc::ptr_eq(&rock_model.asset, registry.bucket_materials[cargo_scale_index(kind)][rock as usize].as_ref().unwrap()));
            assert!(!Arc::ptr_eq(&sand_model.asset, &rock_model.asset));
            assert!(sand_model.transform.transform_point3(CARGO_ANCHOR).abs_diff_eq(wheel.transform_point3(CARGO_ANCHOR), 1e-4));
            let expected = wheel * Mat4::from_rotation_x(3.0 * SCOOP_ANGLE);
            assert!(rock_model.transform.abs_diff_eq(expected, 1e-4));
            let visual_scale = sand_model.transform.x_axis.truncate().length() / rock_model.transform.x_axis.truncate().length();
            assert!((visual_scale.powi(3) - 0.125).abs() < 1e-4);
            // Rotation and arm extension carry the very same shared pile asset,
            // never regenerate the mesh or slide it into a neighbouring scoop.
            let later = instances(RigPose { clock: 30, depth_m: 4.0 * scale, radius_m: 26.0 * scale, ..rig });
            assert!(Arc::ptr_eq(&later[1].asset, &sand_model.asset));
            assert!(!later[1].transform.abs_diff_eq(sand_model.transform, 1e-4));
            let empty = instances(RigPose { bucket_fill: 0.0, bucket_visuals: [Default::default(); EXCAVATOR_BUCKET_COUNT], ..rig });
            assert_eq!(empty.len(), 1, "an unloaded wheel must not display resource copies");
        }
    }

    #[test]
    fn tunnel_drill_selects_idle_startup_and_digging_from_simulation_state() {
        let registry = registry();
        let kind = MachineKind::TunnelDrill;
        let (origin, rotation) = (Vec3::ZERO, Quat::IDENTITY);
        let placement = Placement::new(kind, origin, rotation);
        let rig = RigPose { id: 1, kind, origin, rotation, yaw: 0.0, radius_m: 7.8, depth_m: 0.0, working: false, clock: 10, wheel_subtick: 0, bucket_fill: 0.0, bucket_visuals: [Default::default(); EXCAVATOR_BUCKET_COUNT] };
        let idle = registry.rig_instance(placement, Some(rig), None, 2.25).unwrap();
        let startup = registry.rig_instance(placement, Some(RigPose { working: true, ..rig }), None, 2.25).unwrap();
        let digging = registry.rig_instance(placement, Some(RigPose { working: true, clock: 45, ..rig }), None, 2.25).unwrap();
        let clip = |index: Option<usize>| idle.asset.animations[index.unwrap()].name.as_str();
        assert_eq!(clip(idle.animation), "Дрелитель_2000_Idle");
        assert_eq!(clip(startup.animation), "Дрелитель_2000_Pre_Run");
        assert_eq!(clip(digging.animation), "Копать");
        assert!(idle.looping && !startup.looping && digging.looping);
        assert_eq!(idle.time, 2.25);
        assert_eq!(digging.time, 0.5);
        let cutter = idle.asset.node_index("Дрель").unwrap();
        let start = digging.asset.pose(digging.animation, 0.0, true);
        let later = digging.asset.pose(digging.animation, 0.25, true);
        assert!(!start[cutter].abs_diff_eq(later[cutter], 1e-4));
    }

    #[test]
    fn machine_previews_share_ground_contact_and_work_clips_with_built_models() {
        let registry = registry();
        let (origin, rotation) = (Vec3::ZERO, Quat::IDENTITY);
        let authored_scale = Vec3::splat(vi_core::units::VOXELS_PER_METRE);
        let scale = |model: &ModelInstance| model.transform.to_scale_rotation_translation().0;
        let drone = registry.drone_instance(origin, rotation, crate::drone::DroneMotion::Idle, 0.0).unwrap();
        for motion in crate::drone::DroneMotion::ALL {
            let frame = registry.drone_instance(origin, rotation, motion, 0.25).unwrap();
            assert!(frame.animation.is_some(), "missing {}", motion.clip());
            assert_eq!(frame.looping, motion != crate::drone::DroneMotion::Suction);
            assert_eq!(frame.time, 0.25);
        }
        assert!(scale(&drone).cmple(authored_scale).all());
        let (min, max) = drone.asset.bounds().unwrap();
        assert!(drone.transform.transform_point3((min + max) * 0.5).abs_diff_eq(origin, 0.03));
        let half_extents_m = ((max - min) * 0.5) * scale(&drone) / authored_scale;
        assert!(half_extents_m.cmple(crate::drone::BODY_HALF_EXTENTS_M + Vec3::splat(1e-6)).all());
        let ground = |m: &ModelInstance| m.asset.posed_points(m.animation, m.time, m.looping, m.pose_tweak.as_deref())
            .into_iter().map(|p| m.transform.transform_point3(p).y).reduce(f32::min).unwrap();
        for (kind, size) in [(MachineKind::TunnelDrill, MachineKind::TUNNEL_DRILL_SCALE), (MachineKind::Crusher, 1.0), (MachineKind::Collector, 1.0),
            (MachineKind::Excavator, 0.5), (MachineKind::MiniExcavator, 0.25)] {
            let placement = Placement::new(kind, origin, rotation);
            let preview = registry.preview(placement).unwrap();
            assert!(scale(&preview).abs_diff_eq(authored_scale * size, 1e-4));
            assert!(ground(&preview).abs() < 0.5, "{kind:?}: {}", ground(&preview));
            let rig = RigPose { id: 1, kind, origin, rotation, yaw: 0.0, radius_m: EXCAVATOR_OUTER_RADIUS_M * size, depth_m: 0.0, working: true, clock: 45, wheel_subtick: 0, bucket_fill: 0.0, bucket_visuals: [Default::default(); EXCAVATOR_BUCKET_COUNT] };
            let built = registry.rig_instance(placement, Some(rig), None, 0.0).unwrap();
            assert!(Arc::ptr_eq(&preview.asset, &built.asset));
            assert_eq!(preview.transform, built.transform);
            assert!(built.animation.is_some());
            if kind == MachineKind::TunnelDrill {
                let bit = built.asset.node_index("Дрель").unwrap();
                let pose = built.asset.pose(built.animation, built.time, true);
                assert!(built.transform.transform_point3(pose[bit].w_axis.truncate()).z < -430.0 * size);
                let (min, max) = built.asset.bounds().unwrap();
                assert!(((max.y - min.y) * size - 2.5).abs() < 0.1);
            }
        }
    }

    #[test]
    fn registry_shares_assets_and_applies_the_same_transform_path_to_machine_models() {
        let registry = registry();
        let compressor = Placement::new(MachineKind::Compressor, Vec3::new(20.0, 30.0, 40.0), glam::Quat::from_rotation_y(0.5));
        let drill = Placement::new(MachineKind::Drill, Vec3::new(80.0, 90.0, 100.0), glam::Quat::IDENTITY);
        let poses = [
            MachineModelPlacement { rig: None, placement: compressor, drill: None, platform_legs: None, site: None, build: None },
            MachineModelPlacement { rig: None, placement: compressor, drill: None, platform_legs: None, site: None, build: None },
            MachineModelPlacement { rig: None, placement: drill, drill: Some(DrillModelPose { legacy: false, depth_m: 0.0, scale: vi_machines::DRILL_MODEL_SCALE }), platform_legs: None, site: None, build: None },
        ];
        let instances = registry.instances(poses.into_iter(), 1.25);
        assert_eq!(instances.len(), 3);
        assert!(Arc::ptr_eq(&instances[0].asset, &instances[1].asset));
        assert_eq!(instances[0].animation, None);
        assert!(instances[2..].iter().all(|m| m.animation.is_some() && m.looping && m.time == 1.25));
        let expected = compressor.origin + compressor.rotation * Vec3::new(0.0, 0.004_24, 0.0723) * vi_core::units::VOXELS_PER_METRE;
        assert!(instances[0].transform.transform_point3(Vec3::ZERO).abs_diff_eq(expected, 1e-4));
        assert!((instances[2].transform.x_axis.truncate().length() - vi_machines::DRILL_MODEL_SCALE * vi_core::units::VOXELS_PER_METRE).abs() < 1e-4);
        for (placement, model) in [(compressor, &instances[0]), (drill, &instances[2])] {
            assert_eq!(registry.preview(placement).unwrap().transform, model.transform);
        }
    }

    #[test]
    fn animated_drill_head_axes_match_both_simulated_bores() {
        let registry = registry();
        let rotation = Quat::from_rotation_y(0.9) * Quat::from_rotation_z(0.7);
        let placement = Placement::new(MachineKind::Drill, Vec3::new(84.0, 516.0, -42.0), rotation);
        let scale = vi_machines::DRILL_MODEL_SCALE;
        let up = rotation * Vec3::Y;
        let voxels_per_metre = vi_core::units::VOXELS_PER_METRE;

        for (time, depth_m) in [(0.0, 0.0), (0.13, 36.0), (0.27, 47.9)] {
            let instances = registry.instances(std::iter::once(MachineModelPlacement {
                placement, rig: None, drill: Some(DrillModelPose { legacy: false, scale, depth_m }),
                platform_legs: None, site: None, build: None,
            }), time);
            let body = &instances[0];
            assert!(body.animation.is_some());
            let bones = body.asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref());
            for (name, offset) in ["Drill_kop_L", "Drill_kop_R"].into_iter().zip(vi_machines::DRILL_HEAD_OFFSETS_M) {
                let head = body.transform * bones[body.asset.node_index(name).unwrap()];
                let axis = head.transform_vector3(Vec3::Y).normalize();
                let bore = placement.origin + rotation * (offset * scale - Vec3::Y * depth_m) * voxels_per_metre;
                let distance = (bore - head.w_axis.truncate()).cross(axis).length();
                assert!(axis.abs_diff_eq(up, 1e-4), "{name} has a tilted axis at depth {depth_m} m");
                assert!(distance < 1e-3, "{name} misses its bore at depth {depth_m} m by {distance} voxels");
            }
        }
    }

    #[test]
    fn drill_heads_and_rods_extend_to_the_same_depth() {
        let registry = registry();
        let placement = Placement::new(MachineKind::Drill, Vec3::ONE, Quat::from_rotation_z(0.7));
        let scale = vi_machines::DRILL_MODEL_SCALE;
        let placed = |depth_m, legacy| registry.instances(std::iter::once(MachineModelPlacement {
            placement, rig: None, drill: Some(DrillModelPose { legacy, scale, depth_m }),
            platform_legs: None, site: None, build: None,
        }), 0.13);
        let rest = placed(0.0, false);
        let depth_m = 2.6;
        let extended = placed(depth_m, false);
        let [body, rods] = extended.as_slice() else { panic!("expected body and rods") };
        let model_pose = |m: &ModelInstance| m.asset.pose_with(m.animation, m.time, m.looping, m.pose_tweak.as_deref());
        let rest_pose = model_pose(&rest[0]);
        let body_pose = model_pose(body);
        let down = placement.rotation * -Vec3::Y * depth_m * vi_core::units::VOXELS_PER_METRE;
        for name in ["Drill_Own_L", "Drill_Own_R", "Drill_kop_L", "Drill_kop_R",
                     "Бурильная установка 1.001", "Бурильная установка 1.002"] {
            let i = body.asset.node_index(name).unwrap();
            let start = rest[0].transform.transform_point3(rest_pose[i].w_axis.truncate());
            let end = body.transform.transform_point3(body_pose[i].w_axis.truncate());
            assert!((end - start).abs_diff_eq(down, 1e-4));
        }
        for name in ["Бурильный стержень", "Бурильный стержень.001"] {
            let i = rods.asset.node_index(name).unwrap();
            let (bottom, top) = rods.asset.node_bounds(i).unwrap();
            assert!(rods.transform.transform_point3(top).abs_diff_eq(rest[0].transform.transform_point3(top), 1e-4));
            assert!((rods.transform.transform_point3(bottom) - rest[0].transform.transform_point3(bottom)).abs_diff_eq(down, 1e-4));
        }
        let legacy = placed(depth_m, true);
        assert_eq!(legacy.len(), 1);
        assert!(legacy[0].pose_tweak.is_none());
    }

    #[test]
    fn platform_deck_matches_its_bounds_and_all_pistons_share_one_asset() {
        let registry = registry();
        let mut platform = Placement::new(MachineKind::Platform, Vec3::new(20.0, 30.0, 40.0), glam::Quat::from_rotation_z(0.3));
        platform.length_m = 10.0;
        let legs = [
            (Vec3::new(-4.5, 0.0, -4.5), 1.0),
            (Vec3::new(-4.5, 0.0, 4.5), 2.0),
            (Vec3::new(4.5, 0.0, -4.5), 3.0),
            (Vec3::new(4.5, 0.0, 4.5), 12.0),
        ];
        let pose = MachineModelPlacement { rig: None, placement: platform, drill: None, platform_legs: Some(legs), site: None, build: None };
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
        let registry = registry();
        let drill = Placement::new(MachineKind::Drill, Vec3::new(80.0, 90.0, 100.0), glam::Quat::from_rotation_z(0.4));
        let mut platform = Placement::new(MachineKind::Platform, Vec3::new(20.0, 30.0, 40.0), glam::Quat::from_rotation_x(0.2));
        platform.length_m = 10.0;
        let rig = Some(DrillModelPose { legacy: false, depth_m: 1.0, scale: vi_machines::DRILL_MODEL_SCALE });
        let legs = Some([(Vec3::new(-4.5, 0.0, -4.5), 1.0), (Vec3::new(-4.5, 0.0, 4.5), 2.0), (Vec3::new(4.5, 0.0, -4.5), 3.0), (Vec3::new(4.5, 0.0, 4.5), 4.0)]);
        let poses = |build| [
            MachineModelPlacement { rig: None, placement: drill, drill: rig, platform_legs: None, site: None, build },
            MachineModelPlacement { rig: None, placement: platform, drill: None, platform_legs: legs, site: None, build },
        ];
        let built = registry.instances(poses(None).into_iter(), 0.0);
        assert_eq!(built.len(), 7);
        assert!(built.iter().all(|m| m.build.is_none()));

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
        }
        // Transforms are untouched by the effect.
        assert!(built.iter().zip(&rising).all(|(a, b)| a.transform == b.transform));
    }

    #[test]
    fn launch_site_models_follow_the_rocket_and_hide_in_flight() {
        let registry = registry();
        let rocket = Placement::new(MachineKind::Rocket, Vec3::new(50.0, 70.0, 70.0), glam::Quat::from_rotation_y(0.3));
        let pose = |placement, site| MachineModelPlacement { rig: None, placement, drill: None, platform_legs: None, site: Some(site), build: None };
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
