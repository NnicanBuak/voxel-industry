//! Third-person body rig and independent camera-relative first-person tool presentation.
//! The helmet is drawn separately.

use std::sync::Arc;

use anyhow::Result;
use glam::{Mat3, Mat4, Quat, Vec3};
use vi_core::units::VOXELS_PER_METRE as VPM;
use vi_core::MaterialRegistry;
use vi_physics::Player;
use vi_render::{ModelAsset, ModelInstance};
use vi_world::VoxelWorld;

use crate::body_rig::{BodyPose, Clip};
use crate::tool_model::{swing_pose, Basis, HeldTool, SwingPose};
use crate::tools::Tool;

const BODY_GLB: &[u8] = include_bytes!("../../../assets/models/human.glb");
const SHOVEL_GLB: &[u8] = include_bytes!("../../../assets/models/shovel.glb");
const DRILL_GLB: &[u8] = include_bytes!("../../../assets/models/hand_drill.glb");
/// Clips of shovel.glb: carried, carried while running, dig. They are authored in the body's
/// space against the body clips of the same kind, so the shovel plays them at the body's time.
const SHOVEL_CLIPS: [&str; 3] = ["Idle_Lopata", "Idle_Lopata_Run", "Lopata_Kopka"];
/// Working clip inside hand_drill.glb; it animates the drill bit.
const DRILL_CLIP: &str = "Drill_Work";
const VACUUM_GLB: &[u8] = include_bytes!("../../../assets/models/vacuum.glb");

/// Share of the head turn taken by the neck bone; the head bone takes the rest.
const NECK_SHARE: f32 = 0.4;

/// Skinned body of the player with clips for idle, running and tool work.
#[derive(Clone)]
pub struct PlayerModel {
    body: Arc<ModelAsset>,
    clips: [usize; Clip::ALL.len()],
    head: usize,
    neck: usize,
    hand_r: usize,
    hand_l: usize,
    /// Thigh bones: the legs turn about them, the pelvis mesh stays with the torso.
    thigh_l: usize,
    thigh_r: usize,
    /// Right upper arm: the aimed arm turns about this bone's pivot.
    arm_r: usize,
    root: usize,
    arm_l: usize,
    forearm_r: usize,
    forearm_l: usize,
    shoulder_r: usize,
    shoulder_l: usize,
    tools: Arc<HandTools>,
}

/// Glossy models of the tools drawn in the hand of the third-person body.
struct HandTools {
    shovel: Arc<ModelAsset>,
    shovel_blade: usize,
    /// Clips of the shovel model in `SHOVEL_CLIPS` order.
    shovel_clips: [usize; 3],
    drill: Arc<ModelAsset>,
    /// The drill file also carries a stray shovel; its root is collapsed.
    drill_stray: Vec<usize>,
    /// Top bone of the drill rig; its clip motion is the whole drill moving through the rig's
    /// space, so it is pinned and only the bones below it (spinning bit) animate.
    drill_root_bone: Vec<usize>,
    vacuum: Arc<ModelAsset>,
    /// Centre of the vacuum's nozzle opening in the model's own space.
    vacuum_nozzle: Vec3,
}

/// How a tool sits in the hands, in tool space (metres, as authored). The tool's `axis` is
/// turned onto a direction taken from the animated hands and its `side` onto the horizontal or
/// vertical; `grip` is the tool point that lies in the right palm. `forward_bias` tilts the
/// working direction towards the body's front while the arm is not aimed.
struct Grip {
    axis: Vec3,
    side: Vec3,
    grip: Vec3,
    forward_bias: f32,
}

/// Shovel: blade at y = 0, shaft and D-handle up to y = 0.68; the right palm holds the handle,
/// the blade dish (local Z) faces up.
const SHOVEL_GRIP: Grip = Grip { axis: Vec3::Y, side: Vec3::Z, grip: Vec3::new(0.0, 0.62, 0.0), forward_bias: 0.0 };
// The foreground asset is in its REST node pose, unlike the animated body
// clips. The handle is at low Y and the dish is at high Y facing -Z.
const VIEWMODEL_SHOVEL_GRIP: Grip = Grip { axis: Vec3::Y, side: Vec3::NEG_Z, grip: Vec3::new(0.0, 0.12, 0.0), forward_bias: 0.0 };
/// Hand drill: bit tip at y = 0, auger to y = 0.33, motor body above it with the crossbar handle
/// at y = 0.68. The bit points along -Y; the body (x offset 0.03) sits in the palm and the bit
/// leans forward-down.
const DRILL_GRIP: Grip = Grip { axis: Vec3::NEG_Y, side: Vec3::X, grip: Vec3::new(0.027, 0.48, 0.0), forward_bias: 0.5 };
/// Vacuum: nozzle towards +Z, body y = 0..0.31; the pistol handle hangs below the body at
/// z = -0.04..0.
const VACUUM_GRIP: Grip = Grip { axis: Vec3::Z, side: Vec3::Y, grip: Vec3::new(0.0, 0.08, -0.02), forward_bias: 0.6 };

/// Axes of the dish in the rigid blade mesh's local space: across, toward the handle, and up.
const BLADE_ACROSS: Vec3 = Vec3::X;
const BLADE_ALONG: Vec3 = Vec3::new(0.0, 0.9, -0.435_889_9);
const BLADE_NORMAL: Vec3 = Vec3::new(0.0, 0.435_889_9, 0.9);
/// The load is one area on the dish floor: (start along, end along, half width), metres.
/// It spans the dish up to its side edges (measured from the top projection of the blade
/// mesh: widest inner half width 0.100, handle mount at -0.012). The front stops at -0.203,
/// where the dish starts to narrow toward the lip: further on, a full-width box sticks out
/// past the front edge. The fill only raises its level.
const BLADE_HEAP_AREA: (f32, f32, f32) = (-0.203, -0.014, 0.096);
/// Where particles arrive on the dish, along the blade.
const BLADE_INTAKE_ALONG: f32 = -0.143;
const BLADE_FLOOR_H: f32 = -0.022;
const BLADE_HEAP_MAX_H: f32 = 0.029;

/// Dish frame in the rigid blade mesh's local coordinates.
fn shovel_dish() -> Mat4 {
    let origin = BLADE_ALONG * BLADE_INTAKE_ALONG + BLADE_NORMAL * BLADE_FLOOR_H;
    Mat4::from_cols(BLADE_ACROSS.extend(0.0), BLADE_ALONG.extend(0.0), BLADE_NORMAL.extend(0.0), origin.extend(1.0))
}

fn shovel_heap_local(fill: f32) -> Option<(Mat4, Vec3)> {
    let half_h = BLADE_HEAP_MAX_H * 0.5 * fill.clamp(0.0, 1.0);
    (half_h > 5e-5).then(|| {
        let (start, end, half_width) = BLADE_HEAP_AREA;
        let center = Vec3::new(0.0, (start + end) * 0.5 - BLADE_INTAKE_ALONG, half_h);
        (shovel_dish() * Mat4::from_translation(center), Vec3::new(half_width, (end - start) * 0.5, half_h))
    })
}

/// Forward lean of the torso the dig clip may keep, radians. Unlimited (pi): the Anim_Lopata_Kopka
/// squat and bend play as authored; lower it to take part of the lean out.
const DIG_LEAN_MAX: f32 = std::f32::consts::PI;
/// Reach of both hands (down and back, in metres) as the blade approaches the ground.
const DIG_HAND_REACH: Vec3 = Vec3::new(0.0, -0.14, -0.21);
/// The blade is lowest about 0.167 s into the 0.467 s clip.
const DIG_CONTACT_PHASE: f32 = 0.36;
/// Standing breath: period, chest lift (metres, model space) and arm sway (radians, 2 degrees).
const BREATH_PERIOD_S: f32 = 3.0;
const BREATH_LIFT_M: f32 = 0.01;
const BREATH_SWAY: f32 = 2.0 * std::f32::consts::PI / 180.0;
/// Handles of the hand drill's crossbar in tool space, metres: right hand (model -X) and left.
const DRILL_HANDLES: [Vec3; 2] = [Vec3::new(-0.16, 0.684, 0.0), Vec3::new(0.16, 0.684, 0.0)];
/// Two-handed drill: its handle centre sits this far below the neck and in front of it (model
/// space, metres); the bit points where the head looks, within these limits (radians).
const DRILL_HOLD: Vec3 = Vec3::new(0.0, -0.30, 0.34);
const DRILL_PITCH_MIN: f32 = -70.0 * std::f32::consts::PI / 180.0;
const DRILL_PITCH_MAX: f32 = 5.0 * std::f32::consts::PI / 180.0;
const DRILL_YAW_MAX: f32 = 35.0 * std::f32::consts::PI / 180.0;

/// The aimed arm turns at most this far from where the clip holds it, radians (80 degrees).
const AIM_ARM_LIMIT: f32 = 80.0 * std::f32::consts::PI / 180.0;

/// Direction the aimed arm points at, in body model space (+Y up, +Z forward, +X left).
fn aim_direction(pose: &BodyPose) -> Vec3 {
    let (sy, cy) = pose.aim_yaw.sin_cos();
    let (sp, cp) = pose.aim_pitch.sin_cos();
    Vec3::new(sy * cp, sp, cy * cp)
}

/// Throw at progress `p` (0..1): the arm's angle behind the view direction in radians (the arm
/// is at full reach along the view at `THROW_RELEASE`), how much the arm follows this pose
/// instead of the clip's (0..1) and the chest yaw to the character's left in radians.
fn throw_curve(p: f32) -> (f32, f32, f32) {
    const BACK: f32 = 150.0 * std::f32::consts::PI / 180.0;
    const FOLLOW: f32 = -35.0 * std::f32::consts::PI / 180.0;
    const CHEST: f32 = 22.0 * std::f32::consts::PI / 180.0;
    let ease = |x: f32| { let x = x.clamp(0.0, 1.0); x * x * (3.0 - 2.0 * x) };
    let weight = if p < 0.3 { ease(p / 0.3) } else if p < 0.6 { 1.0 } else { 1.0 - ease((p - 0.6) / 0.4) };
    let back = if p < 0.3 {
        BACK
    } else if p < crate::body_rig::THROW_RELEASE {
        BACK * (1.0 - ease((p - 0.3) / (crate::body_rig::THROW_RELEASE - 0.3)))
    } else {
        FOLLOW * ease((p - crate::body_rig::THROW_RELEASE) / 0.15)
    };
    let chest = if p < 0.3 {
        -CHEST
    } else if p < crate::body_rig::THROW_RELEASE {
        -CHEST + (CHEST * 1.8) * ease((p - 0.3) / (crate::body_rig::THROW_RELEASE - 0.3))
    } else {
        CHEST * 0.8
    };
    (back, weight, chest * weight)
}

fn rotation_of(m: &Mat4) -> Quat {
    Quat::from_mat3(&Mat3::from_cols(m.x_axis.truncate().normalize(), m.y_axis.truncate().normalize(), m.z_axis.truncate().normalize()))
}

/// Adds a model-space turn about a bone's pivot after the turn it already has, if any.
fn add_turn(turns: &mut Vec<(usize, Quat)>, node: usize, turn: Quat) {
    match turns.iter_mut().find(|t| t.0 == node) {
        Some(t) => t.1 = turn * t.1,
        None => turns.push((node, turn)),
    }
}

/// Turns of the upper arm (about the shoulder) and the forearm (about the elbow) that bring the
/// hand bone to `target` in model space, as far as the arm reaches. Pure rotations: bone lengths
/// and scales stay as they are. The elbow bends the way it does in `pose`.
fn two_bone_turns(pose: &[Mat4], arm: usize, fore: usize, hand: usize, target: Vec3) -> (Quat, Quat) {
    let (s, e, w) = (pose[arm].w_axis.truncate(), pose[fore].w_axis.truncate(), pose[hand].w_axis.truncate());
    let (l1, l2) = ((e - s).length(), (w - e).length());
    let to = target - s;
    let u = to.normalize_or(Vec3::NEG_Y);
    let d = to.length().clamp((l1 - l2).abs() + 1e-3, l1 + l2 - 1e-3);
    let a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d);
    let h = (l1 * l1 - a * a).max(0.0).sqrt();
    let pole = ((e - s) - u * (e - s).dot(u)).normalize_or(u.any_orthonormal_vector());
    let elbow = s + u * a + pole * h;
    let upper = Quat::from_rotation_arc((e - s).normalize(), (elbow - s).normalize());
    let wrist = elbow + upper * (w - e);
    let lower = Quat::from_rotation_arc((wrist - elbow).normalize(), (s + u * d - elbow).normalize());
    (upper, lower)
}

/// Frame whose first axis is `axis` and whose second is `side` made perpendicular to it.
fn frame(axis: Vec3, side: Vec3) -> glam::Mat3 {
    let x = axis.normalize();
    let y = (side - x * side.dot(x)).normalize_or(x.any_orthonormal_vector());
    glam::Mat3::from_cols(x, y, x.cross(y))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModelPose {
    pub time: f32,
    pub work: f32,
    pub held: Option<HeldTool>,
}

/// A cosmetic grip in the rendered camera frame, not the avatar's animated hand.
/// World interaction still uses the original body/physics anchor. All offsets are
/// in metres before conversion to voxels; the separate foreground projection keeps
/// the composition independent of world FOV and player pose.
#[derive(Clone, Copy)]
pub(crate) struct ViewmodelPose {
    pub basis: Basis,
    pub held: HeldTool,
    pub layer: vi_render::ModelLayer,
}

impl ViewmodelPose {
    pub fn new(camera: vi_render::Camera, mut held: HeldTool, work: f32, walk_phase: f32,
        walk_amount: f32, throw: Option<f32>, thrust: f32) -> Self {
        let forward = camera.forward.normalize_or(Vec3::NEG_Z);
        let right = forward.cross(camera.up).normalize_or(forward.any_orthonormal_vector());
        let up = right.cross(forward).normalize();
        // Per-tool grips keep large hammer heads clear of the near plane and
        // place long drill/shovel models in the lower-right view instead of
        // inheriting the avatar's chest, shoulder, landing or flight tracks.
        let mut offset = match held.tool {
            Tool::Pickaxe => Vec3::new(0.34, -0.40, 0.96),
            Tool::Shovel => Vec3::new(0.36, -0.33, 0.66),
            Tool::HandDrill | Tool::DrillVacuum => Vec3::new(0.27, -0.30, 0.76),
            Tool::Vacuum => Vec3::new(0.32, -0.28, 0.70),
            Tool::Dynamite => Vec3::new(0.34, -0.32, 0.69),
            Tool::LightCube => Vec3::new(0.33, -0.29, 0.64),
            _ => Vec3::new(0.33, -0.32, 0.68),
        };
        let raw = held.swing.map(|phase| swing_pose(held.tool, phase)).unwrap_or_default();
        // Same stroke/impact/recovery phase, with the authored motion reduced
        // to an in-screen range (the first-person tool is closer to the lens).
        let mut swing = SwingPose {
            lift: raw.lift * 0.40,
            reach: raw.reach * 0.65,
            pitch: raw.pitch * 0.52,
        };
        if matches!(held.tool, Tool::Dynamite | Tool::LightCube) {
            let release = throw.map_or(0.0, |p| (p.clamp(0.0, 1.0)*std::f32::consts::PI).sin());
            swing.reach += 0.16 * release;
            swing.lift += 0.07 * release;
            swing.pitch -= 0.20 * release;
        }
        if held.tool == Tool::Shovel {
            let thrust = thrust.clamp(0.0, 1.0);
            swing.reach += 0.13 * thrust;
            swing.pitch -= 0.25 * thrust;
        }
        let walk = walk_amount.clamp(0.0, 1.0);
        let active = if matches!(held.tool, Tool::HandDrill | Tool::DrillVacuum | Tool::Vacuum) {
            work.clamp(0.0, 1.0)
        } else { 0.0 };
        // Subtle presentation motion, bounded even when the avatar sprints,
        // jumps or the jetpack changes its skeletal animation.
        offset.x += walk_phase.sin() * walk * 0.013 + (held.time*1.3).sin()*0.003;
        offset.y += (walk_phase*2.0).sin()*walk*0.016 + (held.time*1.7).sin()*0.004
            + (held.time*52.0).sin()*0.004*active + swing.lift;
        offset.z += walk_phase.cos()*walk*0.009 + 0.065*active + swing.reach;
        held.visual_swing = Some(swing);
        let origin = camera.position + (right*offset.x + up*offset.y + forward*offset.z)*VPM;
        Self { basis: Basis { origin, right, up, forward }, held, layer: vi_render::ModelLayer::Viewmodel }
    }

    /// The work end follows the world action plane, using the normal for a
    /// flat shovel and the original aim direction for a boring tool. The
    /// foreground grip blends out, never supplying a simulation anchor.
    pub(crate) fn working_basis(self, normal: Vec3) -> Basis {
        let normal = normal.normalize_or(self.basis.up);
        let forward = if self.held.tool == Tool::Shovel {
            (self.basis.forward - normal * self.basis.forward.dot(normal))
                .normalize_or((self.basis.up - normal * self.basis.up.dot(normal))
                    .normalize_or(normal.any_orthonormal_vector()))
        } else { self.basis.forward };
        let up = if self.held.tool == Tool::Shovel { normal } else { self.basis.up };
        let right = forward.cross(up).normalize_or(forward.any_orthonormal_vector());
        Basis { origin: Vec3::ZERO, right, up: right.cross(forward).normalize(), forward }
    }

    pub(crate) fn blend_to_work(self, camera: vi_render::Camera, working: Basis, weight: f32) -> Self {
        let weight = weight.clamp(0.0, 1.0);
        let rot = |b: Basis| Quat::from_mat3(&glam::Mat3::from_cols(b.right, b.up, -b.forward));
        let orientation = rot(self.basis).slerp(rot(working), weight);
        // Keep the idle grip's apparent depth when switching to the world's
        // lens, then blend to the actual metres of the contact pose.
        let depth_ratio = (vi_render::VIEWMODEL_FOV_Y * 0.5).tan() / (camera.fov_y * 0.5).tan();
        let delta = self.basis.origin - camera.position;
        let idle_origin = self.basis.origin + self.basis.forward * delta.dot(self.basis.forward) * (depth_ratio - 1.0);
        Self {
            basis: Basis { origin: idle_origin.lerp(working.origin, weight), right: orientation * Vec3::X,
                up: orientation * Vec3::Y, forward: orientation * Vec3::NEG_Z },
            layer: vi_render::ModelLayer::Player,
            ..self
        }
    }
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
        let body = ModelAsset::from_slice(BODY_GLB)?;
        let mut clips = [0; Clip::ALL.len()];
        for (slot, clip) in clips.iter_mut().zip(Clip::ALL) {
            *slot = body.animation_index(clip.name()).ok_or_else(|| anyhow::anyhow!("player body model has no clip {}", clip.name()))?;
        }
        let head = body.node_index("head.x").ok_or_else(|| anyhow::anyhow!("player body model has no head bone"))?;
        let neck = body.node_index("neck.x").ok_or_else(|| anyhow::anyhow!("player body model has no neck bone"))?;
        let hand_r = body.node_index("hand.r").ok_or_else(|| anyhow::anyhow!("player body model has no right hand bone"))?;
        let hand_l = body.node_index("hand.l").ok_or_else(|| anyhow::anyhow!("player body model has no left hand bone"))?;
        let thigh_l = body.node_index("thigh_stretch.l").ok_or_else(|| anyhow::anyhow!("player body model has no left thigh bone"))?;
        let thigh_r = body.node_index("thigh_stretch.r").ok_or_else(|| anyhow::anyhow!("player body model has no right thigh bone"))?;
        let arm_r = body.node_index("arm_stretch.r").ok_or_else(|| anyhow::anyhow!("player body model has no right arm bone"))?;
        let bone = |name: &str| body.node_index(name).ok_or_else(|| anyhow::anyhow!("player body model has no bone {name}"));
        let (root, arm_l, forearm_r, forearm_l, shoulder_r, shoulder_l) = (bone("root.x")?, bone("arm_stretch.l")?, bone("forearm_stretch.r")?, bone("forearm_stretch.l")?, bone("shoulder.r")?, bone("shoulder.l")?);
        let load = |bytes: &[u8], _name: &str| ModelAsset::from_slice(bytes);
        let drill = load(DRILL_GLB, "hand_drill")?;
        let drill_stray = drill.node_index("Лопата.002").into_iter().collect();
        let drill_root_bone = drill.node_index("Кость.003").into_iter().collect();
        let shovel = load(SHOVEL_GLB, "shovel")?;
        let shovel_blade = shovel.node_index("Лопата.001").ok_or_else(|| anyhow::anyhow!("shovel model has no blade mesh"))?;

        let mut shovel_clips = [0; 3];
        for (slot, name) in shovel_clips.iter_mut().zip(SHOVEL_CLIPS) {
            *slot = shovel.animation_index(name).ok_or_else(|| anyhow::anyhow!("shovel model has no clip {name}"))?;
        }
        let vacuum = load(VACUUM_GLB, "vacuum")?;
        let points = vacuum.posed_points(None, 0.0, false, None);
        let tip = points.iter().map(|p| p.z).fold(f32::NEG_INFINITY, f32::max);
        let face: Vec<Vec3> = points.into_iter().filter(|p| p.z > tip - 1e-3).collect();
        let vacuum_nozzle = face.iter().copied().sum::<Vec3>() / face.len().max(1) as f32;
        let vacuum = Arc::new(vacuum);
        let tools = HandTools { shovel: Arc::new(shovel), shovel_blade, shovel_clips, drill: Arc::new(drill), drill_stray, drill_root_bone, vacuum, vacuum_nozzle };
        Ok(Self { body: Arc::new(body), clips, head, neck, hand_r, hand_l, thigh_l, thigh_r, arm_r, root, arm_l, forearm_r, forearm_l, shoulder_r, shoulder_l, tools: Arc::new(tools) })
    }

    /// Clip slot for blends and the leg layer.
    fn clip_slot(&self, clip: Clip) -> usize {
        self.clip_index(clip)
    }

    /// Main animation of an instance.
    fn animation_of(&self, clip: Clip) -> Option<usize> {
        Some(self.clip_index(clip))
    }

    fn clip_index(&self, clip: Clip) -> usize {
        self.clips[Clip::ALL.iter().position(|&c| c == clip).unwrap_or(0)]
    }

    /// Body standing on the player's feet and facing the rig's torso direction, playing the
    /// rig's clip. Crouching is the crouch clips' job; the body is never squashed.
    pub fn body_instance(&self, player: &Player, world: &VoxelWorld, pose: &BodyPose, shadow_only: bool) -> ModelInstance {
        self.body_instance_with_up(player,world,pose,player.body_up(world),shadow_only)
    }

    /// The remote visual stream supplies the already evaluated lean axis, without
    /// writing any of the player's private physics state.
    pub(crate) fn body_instance_with_up(&self, player: &Player, world: &VoxelWorld, pose: &BodyPose, body_up: Vec3, shadow_only: bool) -> ModelInstance {
        let (frame, _) = self.body_frame(player, world);
        let transform = Self::body_transform(&frame, body_up, pose.torso);
        let tweak = self.body_tweak(pose);
        let looping = !pose.clip.is_one_shot();
        ModelInstance {
            asset: self.body.clone(), transform, animation: self.animation_of(pose.clip), time: pose.time,
            looping, shadow_only, layer: vi_render::ModelLayer::Player,
            build: None, pose_tweak: Some(Arc::new(tweak)),
        }
    }

    /// Cross-fade, head turn and aimed arm of the body for this pose.
    fn body_tweak(&self, pose: &BodyPose) -> vi_render::PoseTweak {
        // Model space: +Y up, +Z forward, +X left. Looking up turns the head about -X.
        let turn = |share: f32| Quat::from_rotation_y(pose.head_yaw * share) * Quat::from_rotation_x(-pose.head_pitch * share);
        let mut tweak = vi_render::PoseTweak {
            blend: pose.fade.map(|(clip, time, weight)| vi_render::ClipBlend {
                clip: self.clip_slot(clip), time: Self::fade_time(&self.body, self.clip_slot(clip), clip, time), weight,
            }),
            turns: vec![(self.neck, turn(NECK_SHARE)), (self.head, turn(1.0 - NECK_SHARE))],
            mirror: match pose.mirror {
                crate::body_rig::FlyMirror::None => vi_render::PoseMirror::None,
                crate::body_rig::FlyMirror::Sides => vi_render::PoseMirror::Sides,
                crate::body_rig::FlyMirror::FrontBack => vi_render::PoseMirror::FrontBack,
            },
            ..Default::default()
        };
        let looping = !pose.clip.is_one_shot();
        // The legs keep their own clip, so tool clips never freeze the stride.
        tweak.lower = Some(vi_render::LowerClip {
            roots: vec![self.thigh_l, self.thigh_r],
            clip: self.clip_slot(pose.leg_clip),
            time: Self::fade_time(&self.body, self.clip_slot(pose.leg_clip), pose.leg_clip, pose.leg_time),
            blend: pose.leg_fade.map(|(clip, time, weight)| vi_render::ClipBlend {
                clip: self.clip_slot(clip), time: Self::fade_time(&self.body, self.clip_slot(clip), clip, time), weight,
            }),
        });
        // Whole legs turn about their hips to face the movement (within 90 degrees of the torso).
        if pose.leg_yaw != 0.0 && !pose.leg_clip.is_full_body() {
            let legs = Quat::from_rotation_y(pose.leg_yaw);
            tweak.turns.extend([(self.thigh_l, legs), (self.thigh_r, legs)]);
        }
        // Digging: the shoulders, neck and head turn toward the view about the vertical axis.
        if pose.twist != 0.0 {
            let twist = Quat::from_rotation_y(pose.twist);
            for bone in [self.neck, self.shoulder_l, self.shoulder_r] {
                add_turn(&mut tweak.turns, bone, twist);
            }
        }
        self.straighten_dig(pose, looping, &mut tweak);
        self.breathe(pose, &mut tweak);
        // A held item keeps the arms at the grip; only `idle_arms` of the idle clip reaches them,
        // while torso, head and legs play it whole.
        if pose.clip == Clip::Idle && pose.idle_arms < 1.0 {
            tweak.layers.push(vi_render::LowerClip {
                roots: vec![self.shoulder_l, self.shoulder_r],
                clip: vi_render::BIND_POSE,
                time: 0.0,
                blend: Some(vi_render::ClipBlend { clip: self.clip_index(Clip::Idle), time: pose.time, weight: pose.idle_arms.clamp(0.0, 1.0) }),
            });
        }
        tweak.layers.extend(self.grip_layer(pose));
        self.throw_arm(pose, looping, &mut tweak);
        if pose.aim_weight > 0.0 {
            let plain = self.body.pose_with(self.animation_of(pose.clip), pose.time, looping, Some(&tweak));
            let turn = self.aim_turn(&plain, pose);
            add_turn(&mut tweak.turns, self.arm_r, turn);
        }
        if pose.thrust > 0.0 {
            // Extend both hands together. The blade follows their midpoint and grip axis.
            let plain = self.body.pose_with(self.animation_of(pose.clip), pose.time, looping, Some(&tweak));
            let push = Vec3::new(0.0, -0.035, 0.22) * pose.thrust;
            for (arm, fore, hand) in [(self.arm_r, self.forearm_r, self.hand_r), (self.arm_l, self.forearm_l, self.hand_l)] {
                let target = plain[hand].w_axis.truncate() + push;
                let (upper, lower) = two_bone_turns(&plain, arm, fore, hand, target);
                add_turn(&mut tweak.turns, arm, upper);
                add_turn(&mut tweak.turns, fore, lower);
            }
        }
        if pose.two_hand {
            let plain = self.body.pose_with(self.animation_of(pose.clip), pose.time, looping, Some(&tweak));
            let (tool, _) = self.drill_frame(&plain, pose);
            let handles = DRILL_HANDLES.map(|h| tool.transform_point3(h));
            for (arm, fore, hand, target) in [(self.arm_r, self.forearm_r, self.hand_r, handles[0]), (self.arm_l, self.forearm_l, self.hand_l, handles[1])] {
                let (upper, lower) = two_bone_turns(&plain, arm, fore, hand, target);
                add_turn(&mut tweak.turns, arm, upper);
                add_turn(&mut tweak.turns, fore, lower);
            }
        }
        tweak
    }

    /// Arms-only layer holding the last frame of the dig clip (the loaded shovel's grip): the
    /// shoulders' subtrees only, so the body and legs never squat. `None` without a grip.
    fn grip_layer(&self, pose: &BodyPose) -> Option<vi_render::LowerClip> {
        (pose.grip > 0.0 && pose.clip != Clip::ShovelDig).then(|| vi_render::LowerClip {
            roots: vec![self.shoulder_l, self.shoulder_r],
            clip: self.clip_slot(pose.clip),
            time: pose.time,
            blend: Some(Self::dig_grip(&self.body, self.clip_slot(Clip::ShovelDig), pose.grip)),
        })
    }

    // Blend layers sample looping clips. Keep a one-shot's last sample just inside its duration.
    fn fade_time(asset: &ModelAsset, slot: usize, clip: Clip, time: f32) -> f32 {
        if clip.is_one_shot() {
            time.min(asset.animations[slot].duration - 1e-6)
        } else {
            time
        }
    }

    fn dig_grip(asset: &ModelAsset, clip: usize, weight: f32) -> vi_render::ClipBlend {
        vi_render::ClipBlend {
            clip,
            time: Self::fade_time(asset, clip, Clip::ShovelDig, crate::body_rig::DIG_CLIP_S),
            weight: weight.clamp(0.0, 1.0),
        }
    }

    /// The dig clip squats and bends the whole body over the blade. The squat stays: pelvis
    /// dropped, knees bent, feet where the clip has them. The forward bend is limited to
    /// `DIG_LEAN_MAX` by turning the torso back about the pelvis, with the thighs counter-turned
    /// and the pelvis shifted so the hips and legs keep the clip's pose and no tilt travels
    /// through the legs. Retarget the arms through the middle of the stroke so the blade
    /// reaches the ground at its authored length.
    fn straighten_dig(&self, pose: &BodyPose, looping: bool, tweak: &mut vi_render::PoseTweak) {
        if pose.clip != Clip::ShovelDig && pose.fade.map(|f| f.0) != Some(Clip::ShovelDig) {
            return;
        }
        let clip = self.animation_of(pose.clip);
        let plain = self.body.pose_with(clip, pose.time, looping, Some(tweak));
        let (root, neck) = (plain[self.root].w_axis.truncate(), plain[self.neck].w_axis.truncate());
        let spine = neck - root;
        let correction = Quat::from_rotation_x(-(spine.z.atan2(spine.y) - DIG_LEAN_MAX).max(0.0));
        add_turn(&mut tweak.turns, self.root, correction);
        // Thighs keep the orientation the clip gave them; the leg yaw (if any) stays on top.
        for thigh in [self.thigh_l, self.thigh_r] {
            let back = correction.inverse();
            match tweak.turns.iter_mut().find(|t| t.0 == thigh) {
                Some(t) => t.1 = t.1 * back,
                None => tweak.turns.push((thigh, back)),
            }
        }
        // Hips return to where the clip put them: the pelvis turn moved them about its own pivot.
        let turned = self.body.pose_with(clip, pose.time, looping, Some(tweak));
        let hips = |p: &[Mat4]| (p[self.thigh_l].w_axis.truncate() + p[self.thigh_r].w_axis.truncate()) * 0.5;
        tweak.shifts.push((self.root, hips(&plain) - hips(&turned)));
        let reach_at = |clip: Clip, time: f32| {
            if clip == Clip::ShovelDig {
                let phase = (time / crate::body_rig::DIG_CLIP_S).clamp(0.0, 1.0);
                let contact = if phase <= DIG_CONTACT_PHASE {
                    phase / DIG_CONTACT_PHASE
                } else {
                    (1.0 - phase) / (1.0 - DIG_CONTACT_PHASE)
                };
                (contact * std::f32::consts::FRAC_PI_2).sin().powi(2)
            } else {
                0.0
            }
        };
        let mut reach = reach_at(pose.clip, pose.time);
        if let Some((clip, time, weight)) = pose.fade {
            reach += (reach_at(clip, time) - reach) * weight;
        }
        let offset = Quat::from_rotation_y(pose.twist) * DIG_HAND_REACH * reach;
        let fixed = self.body.pose_with(clip, pose.time, looping, Some(tweak));
        for (arm, fore, hand) in [(self.arm_r, self.forearm_r, self.hand_r), (self.arm_l, self.forearm_l, self.hand_l)] {
            let target = plain[hand].w_axis.truncate() + offset;
            let (upper, lower) = two_bone_turns(&fixed, arm, fore, hand, target);
            add_turn(&mut tweak.turns, arm, upper);
            add_turn(&mut tweak.turns, fore, lower);
        }
    }

    /// Throw, the same for any object: the chest winds up away from the target and swings
    /// through it, and the right arm sweeps from a swing back and up to full reach along the
    /// view at `THROW_RELEASE`, follows through and returns to the clip's pose. Turns about
    /// existing bone pivots only: lengths and scales stay as authored.
    fn throw_arm(&self, pose: &BodyPose, looping: bool, tweak: &mut vi_render::PoseTweak) {
        let Some(phase) = pose.throw.filter(|p| *p < 1.0) else { return };
        let (back, weight, twist) = throw_curve(phase.max(0.0));
        let yaw = Quat::from_rotation_y(twist);
        for bone in [self.neck, self.shoulder_l, self.shoulder_r] {
            add_turn(&mut tweak.turns, bone, yaw);
        }
        // The head keeps looking at the view while the chest turns under it.
        add_turn(&mut tweak.turns, self.head, yaw.inverse());
        let plain = self.body.pose_with(self.animation_of(pose.clip), pose.time, looping, Some(tweak));
        let reach = (plain[self.hand_r].w_axis - plain[self.arm_r].w_axis).truncate().normalize_or(Vec3::NEG_Y);
        let look = Vec3::new(pose.head_yaw.sin() * pose.head_pitch.cos(), pose.head_pitch.sin(), pose.head_yaw.cos() * pose.head_pitch.cos());
        let axis = Vec3::Y.cross(look).normalize_or(Vec3::X);
        let target = Quat::from_axis_angle(axis, -back) * look;
        let turn = Quat::IDENTITY.slerp(Quat::from_rotation_arc(reach, target), weight);
        add_turn(&mut tweak.turns, self.arm_r, turn);
    }

    /// Procedural standing sway on top of the held first frame of the shovel's idle clip: the
    /// head rides up and down a centimetre over one breath; with empty hands the shoulders do the
    /// same and the arms swing a couple of degrees. A held tool or item gets only the head, so the
    /// arms follow the grip pose alone. Pure translations and turns: bone scales stay as authored.
    fn breathe(&self, pose: &BodyPose, tweak: &mut vi_render::PoseTweak) {
        if pose.clip != Clip::ShovelIdle {
            return;
        }
        let phase = std::f32::consts::TAU * pose.breath / BREATH_PERIOD_S;
        let lift = Vec3::Y * BREATH_LIFT_M * phase.sin();
        tweak.shifts.push((self.neck, lift));
        let arms = pose.idle_arms.clamp(0.0, 1.0);
        if arms <= 0.0 {
            return;
        }
        tweak.shifts.extend([(self.shoulder_r, lift * arms), (self.shoulder_l, lift * arms)]);
        let sway = BREATH_SWAY * phase.sin() * arms;
        add_turn(&mut tweak.turns, self.arm_l, Quat::from_rotation_z(sway));
        add_turn(&mut tweak.turns, self.arm_r, Quat::from_rotation_z(-sway));
    }

    /// Hand drill held with both hands, in body model space: where the tool sits and the unit
    /// direction of the bit. Depends on the neck and the head's look only, never on the arms, so
    /// the arm solver and the tool agree on it.
    fn drill_frame(&self, plain: &[Mat4], pose: &BodyPose) -> (Mat4, Vec3) {
        let neck = plain[self.neck].w_axis.truncate();
        let (yaw, pitch) = (pose.head_yaw.clamp(-DRILL_YAW_MAX, DRILL_YAW_MAX), pose.head_pitch.clamp(DRILL_PITCH_MIN, DRILL_PITCH_MAX));
        let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
        let rotation = frame(dir, Vec3::X) * frame(DRILL_GRIP.axis, DRILL_GRIP.side).transpose();
        let centre = (DRILL_HANDLES[0] + DRILL_HANDLES[1]) * 0.5;
        let at = neck + DRILL_HOLD - rotation * centre;
        (Mat4::from_cols(rotation.x_axis.extend(0.0), rotation.y_axis.extend(0.0), rotation.z_axis.extend(0.0), at.extend(1.0)), dir)
    }

    /// Model-space turn of the right upper arm that brings the hand's pointing direction towards
    /// the aim, at most `AIM_ARM_LIMIT` away from the clip and eased in by the rig's weight. A
    /// pure rotation about the shoulder pivot: bone lengths and scales stay as they are.
    fn aim_turn(&self, plain: &[Mat4], pose: &BodyPose) -> Quat {
        let finger = plain[self.hand_r].y_axis.truncate().normalize_or(Vec3::NEG_Y);
        let (axis, angle) = Quat::from_rotation_arc(finger, aim_direction(pose)).to_axis_angle();
        Quat::IDENTITY.slerp(Quat::from_axis_angle(axis, angle.min(AIM_ARM_LIMIT)), pose.aim_weight.clamp(0.0, 1.0))
    }

    /// Orthonormal body frame with metre-to-voxel conversion. The side axis
    /// comes from the torso, not the view: a head turn must not shear the body.
    fn body_transform(frame: &Frame, tilted_up: Vec3, torso: Vec3) -> Mat4 {
        let forward = (torso - tilted_up * torso.dot(tilted_up)).normalize_or(frame.forward - tilted_up * frame.forward.dot(tilted_up)).normalize_or(tilted_up.any_orthonormal_vector());
        // glTF faces +Z with +X on the character's left.
        let left = tilted_up.cross(forward).normalize_or(-frame.right);
        Mat4::from_cols((left * VPM).extend(0.0), (tilted_up * VPM).extend(0.0), (forward * VPM).extend(0.0), frame.origin.extend(1.0))
    }

    /// Model-space positions of the right and left palms in the body's current pose, and the
    /// body instance they belong to.
    fn hands(&self, body: &ModelInstance) -> (Mat4, Vec3, Vec3, Vec3) {
        let pose = body.asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref());
        let right = pose[self.hand_r];
        // The bone's Y axis runs along the hand towards the fingers.
        (body.transform, right.w_axis.truncate(), pose[self.hand_l].w_axis.truncate(), right.y_axis.truncate().normalize())
    }

    /// Whether the tool is drawn as its own model in the third-person hand.
    pub fn has_hand_model(tool: Tool) -> bool {
        matches!(tool, Tool::Shovel | Tool::HandDrill | Tool::DrillVacuum | Tool::Vacuum)
    }

    /// Tool model held in the hands of `body`, following the body's clip. `None` for tools drawn as boxes.
    pub fn tool_instance(&self, body: &ModelInstance, pose: &BodyPose, tool: Tool, shadow_only: bool) -> Option<ModelInstance> {
        if tool == Tool::Shovel {
            return Some(self.shovel_instance(body, pose, shadow_only));
        }
        let (to_world, right, _, finger) = self.hands(body);
        if matches!(tool, Tool::HandDrill | Tool::DrillVacuum) && pose.two_hand {
            return Some(self.two_handed_drill(body, pose, shadow_only));
        }
        let (asset, grip, clip, _, axis_dir, side_dir) = match tool {
            // The bit points where the fingers point; the crossbar stays horizontal.
            Tool::HandDrill | Tool::DrillVacuum => (&self.tools.drill, &DRILL_GRIP, (pose.clip == Clip::DrillWork).then_some(DRILL_CLIP), self.tools.drill_stray.clone(), finger, Vec3::X),
            Tool::Vacuum => (&self.tools.vacuum, &VACUUM_GRIP, None, vec![], finger, Vec3::Y),
            _ => return None,
        };
        // Not aimed, the tool leans towards the body's front; the aimed arm already points it.
        let axis_dir = if grip.forward_bias > 0.0 {
            (axis_dir.normalize() + Vec3::Z * grip.forward_bias * (1.0 - pose.aim_weight)).normalize()
        } else {
            axis_dir
        };
        let world = frame(axis_dir, side_dir);
        let local = frame(grip.axis, grip.side);
        let rotation = world * local.transpose();
        let matrix = Mat4::from_cols(
            rotation.x_axis.extend(0.0), rotation.y_axis.extend(0.0), rotation.z_axis.extend(0.0),
            (right - rotation * grip.grip).extend(1.0),
        );
        let animation = clip.and_then(|name| asset.animation_index(name));
        Some(ModelInstance {
            asset: asset.clone(), transform: to_world * matrix, animation, time: pose.time, looping: !pose.clip.is_one_shot(),
            shadow_only, layer: vi_render::ModelLayer::Player, build: None, pose_tweak: self.tool_tweak(tool).map(Arc::new),
        })
    }

    /// Camera tool only. Imported assets keep the same bit/nozzle and blade
    /// meshes as third person, but their pose does not sample the body rig or
    /// its body-space shovel clips. The dedicated stroke moves the shovel as
    /// a complete tool and the carried material still follows its blade.
    pub(crate) fn viewmodel_instance(&self, pose: ViewmodelPose) -> Option<ModelInstance> {
        let tool = pose.held.tool;
        let (asset, grip, idle_pitch) = match tool {
            Tool::Shovel => (&self.tools.shovel, &VIEWMODEL_SHOVEL_GRIP, -0.14),
            Tool::HandDrill | Tool::DrillVacuum => (&self.tools.drill, &DRILL_GRIP, -0.08),
            Tool::Vacuum => (&self.tools.vacuum, &VACUUM_GRIP, 0.02),
            _ => return None,
        };
        let pitch = idle_pitch + pose.held.visual_swing.unwrap_or_default().pitch;
        let basis = pose.basis.pitched(pitch);
        let (axis, side) = match tool {
            // Rest pose positive Y runs from handle toward blade.
            Tool::Shovel => (basis.forward, basis.up),
            Tool::HandDrill | Tool::DrillVacuum => (basis.forward, -basis.right),
            _ => (basis.forward, basis.up),
        };
        let rotation = frame(axis, side) * frame(grip.axis, grip.side).transpose();
        let r = rotation*VPM;
        let transform = Mat4::from_cols(r.x_axis.extend(0.0), r.y_axis.extend(0.0),
            r.z_axis.extend(0.0), (basis.origin-r*grip.grip).extend(1.0));
        let animation = (matches!(tool, Tool::HandDrill | Tool::DrillVacuum) && pose.held.working)
            .then(|| asset.animation_index(DRILL_CLIP)).flatten();
        Some(ModelInstance {
            asset: asset.clone(), transform, animation, time: pose.held.time, looping: true,
            shadow_only: false, layer: pose.layer, build: None,
            pose_tweak: self.tool_tweak(tool).map(Arc::new),
        })
    }

    pub(crate) fn viewmodel_work_point(&self, pose: ViewmodelPose) -> Vec3 {
        if let Some(model) = self.viewmodel_instance(pose) {
            match pose.held.tool {
                Tool::Shovel => return self.shovel_blade_point(&model),
                Tool::HandDrill | Tool::DrillVacuum => return model.transform.transform_point3(Vec3::new(0.027, 0.0, 0.0)),
                _ => {}
            }
        }
        let pitch = pose.held.visual_swing.unwrap_or_default().pitch;
        crate::tool_model::hammer_work_point(pose.basis, pose.held.level, pitch)
    }

    /// The rendered nozzle; gameplay retains its existing world-space anchor.
    pub(crate) fn viewmodel_mouth(&self, pose: ViewmodelPose) -> Option<(Vec3, Vec3)> {
        let tool = self.viewmodel_instance(pose)?;
        let (axis, point) = match pose.held.tool {
            Tool::Vacuum => (VACUUM_GRIP.axis, self.tools.vacuum_nozzle),
            Tool::DrillVacuum => (DRILL_GRIP.axis, crate::tool_model::COMBO_NOZZLE_CENTER_M),
            _ => return None,
        };
        Some((tool.transform.transform_point3(point), tool.transform.transform_vector3(axis).normalize_or(Vec3::Z)))
    }

    /// Nozzle opening of the vacuum as drawn in the body's hands and the direction it points,
    /// world voxels: bound to the tool model, whatever the animation does.
    pub fn vacuum_mouth(&self, body: &ModelInstance, pose: &BodyPose) -> Option<(Vec3, Vec3)> {
        let tool = self.tool_instance(body, pose, Tool::Vacuum, true)?;
        let axis = tool.transform.transform_vector3(VACUUM_GRIP.axis).normalize_or(Vec3::Z);
        Some((tool.transform.transform_point3(self.tools.vacuum_nozzle), axis))
    }

    /// The combined tool keeps the drill's handle and rotating bit, with a
    /// suction collar around the bit tip facing the same direction.
    pub fn drill_vacuum_mouth(&self, body: &ModelInstance, pose: &BodyPose) -> Option<(Vec3, Vec3)> {
        let tool = self.tool_instance(body, pose, Tool::DrillVacuum, true)?;
        let axis = tool.transform.transform_vector3(DRILL_GRIP.axis).normalize_or(Vec3::Z);
        Some((tool.transform.transform_point3(crate::tool_model::COMBO_NOZZLE_CENTER_M), axis))
    }

    /// The shovel plays its own clip in step with the body's: the clips are authored together, so
    /// the handle lies in both hands and the blade follows the dig. The body's tweaks (twist, lean
    /// correction) move the hands off their authored places; the shovel follows them rigidly about
    /// the middle of the hands.
    fn shovel_instance(&self, body: &ModelInstance, pose: &BodyPose, shadow_only: bool) -> ModelInstance {
        // Match the arms' blend into the last dig frame. Locomotion fades must not
        // replace this layer each time the player starts or stops walking.
        let grip = (pose.clip != Clip::ShovelDig).then_some(pose.grip).unwrap_or(0.0);
        let blend = if grip > 0.0 {
            Some(Self::dig_grip(&self.tools.shovel, self.shovel_clip(Clip::ShovelDig), grip))
        } else {
            pose.fade.map(|(clip, time, weight)| vi_render::ClipBlend {
                clip: self.shovel_clip(clip), time: self.shovel_time(clip, time), weight,
            })
        };
        let (animation, time, looping) = (self.shovel_clip(pose.clip), self.shovel_time(pose.clip, pose.time), !pose.clip.is_one_shot());
        let (reference_clip, reference_time) = self.shovel_reference(pose.clip, time);
        let authored = vi_render::PoseTweak {
            blend: if grip > 0.0 {
                Some(Self::dig_grip(&self.body, self.clip_slot(Clip::ShovelDig), grip))
            } else {
                pose.fade.map(|(clip, time, weight)| {
                    let (clip, time) = self.shovel_reference(clip, time);
                    let slot = self.clip_slot(clip);
                    vi_render::ClipBlend { clip: slot, time: Self::fade_time(&self.body, slot, clip, time), weight }
                })
            },
            ..Default::default()
        };
        let plain = body.asset.pose_with(self.animation_of(reference_clip), reference_time, looping, Some(&authored));
        let (r0, l0) = (plain[self.hand_r].w_axis.truncate(), plain[self.hand_l].w_axis.truncate());
        let (_, r1, l1, _) = self.hands(body);
        let turn = Quat::from_rotation_arc((l0 - r0).normalize_or(Vec3::X), (l1 - r1).normalize_or(Vec3::X));
        let (mid0, mid1) = ((r0 + l0) * 0.5, (r1 + l1) * 0.5);
        let fit = Mat4::from_rotation_translation(turn, mid1 - turn * mid0);
        ModelInstance {
            asset: self.tools.shovel.clone(), transform: body.transform * fit, animation: Some(animation), time,
            looping, shadow_only, layer: vi_render::ModelLayer::Player, build: None, pose_tweak: blend.map(|blend| Arc::new(vi_render::PoseTweak { blend: Some(blend), ..Default::default() })),
        }
    }

    /// The load on the blade: one area of the carried material whose level is the share of the
    /// blade that is full (none when empty). It rides the animated blade node.
    pub fn shovel_heap(&self, shovel: &ModelInstance, material: u32, fill: f32) -> Option<vi_render::ObjectInstance> {
        let (local, half) = shovel_heap_local(fill)?;
        let m = self.shovel_blade_transform(shovel) * local;
        let axes = [m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate()];
        Some(vi_render::ObjectInstance {
            center: m.w_axis.truncate().to_array(),
            block: 0.0,
            half_extents: [half.x * axes[0].length(), half.y * axes[1].length(), half.z * axes[2].length()],
            material,
            rotation: rotation_of(&m).to_array(),
        })
    }

    /// Point on the dish floor where intake grains arrive, in world voxels.
    pub fn shovel_blade_point(&self, shovel: &ModelInstance) -> Vec3 {
        (self.shovel_blade_transform(shovel) * shovel_dish()).w_axis.truncate()
    }

    fn shovel_blade_transform(&self, shovel: &ModelInstance) -> Mat4 {
        let pose = shovel.asset.pose_with(shovel.animation, shovel.time, shovel.looping, shovel.pose_tweak.as_deref());
        shovel.transform * pose[self.tools.shovel_blade]
    }

    fn shovel_time(&self, clip: Clip, time: f32) -> f32 {
        match clip {
            Clip::CrouchIdle | Clip::CrouchWalk => 0.0,
            _ => Self::fade_time(&self.tools.shovel, self.shovel_clip(clip), clip, time),
        }
    }

    fn shovel_reference(&self, clip: Clip, time: f32) -> (Clip, f32) {
        match clip {
            Clip::CrouchIdle | Clip::CrouchWalk => (Clip::ShovelIdle, 0.0),
            _ => (clip, time),
        }
    }

    /// Clip of the shovel model that goes with a body clip.
    fn shovel_clip(&self, clip: Clip) -> usize {
        self.tools.shovel_clips[match clip {
            Clip::ShovelDig => 2,
            Clip::ShovelRun | Clip::Run | Clip::Walk => 1,
            _ => 0,
        }]
    }

    /// The drill in both hands: handle centre in front of the chest, bit towards the look, the
    /// arms reaching the handles (see `body_tweak`).
    fn two_handed_drill(&self, body: &ModelInstance, pose: &BodyPose, shadow_only: bool) -> ModelInstance {
        let matrices = body.asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref());
        let (matrix, _) = self.drill_frame(&matrices, pose);
        let working = pose.clip == Clip::DrillWork || pose.drilling;
        ModelInstance {
            asset: self.tools.drill.clone(), transform: body.transform * matrix,
            animation: working.then(|| self.tools.drill.animation_index(DRILL_CLIP)).flatten(),
            time: if pose.clip == Clip::DrillWork { pose.time } else { pose.breath },
            looping: true, shadow_only, layer: vi_render::ModelLayer::Player, build: None, pose_tweak: self.tool_tweak(Tool::HandDrill).map(Arc::new),
        }
    }

    /// A tool model lying on the ground at `ground` (world voxels) with local `up`: the tool's
    /// axis along `forward` (made horizontal), its side facing up, and its lowest point exactly
    /// on the ground plane, so it neither sinks nor hovers. `None` for tools without a model.
    // NOTE: nothing drops tools yet; this is the single place that knows where a tool's origin is.
    #[allow(dead_code)]
    pub fn tool_on_ground(&self, tool: Tool, ground: Vec3, up: Vec3, forward: Vec3) -> Option<ModelInstance> {
        let (asset, grip) = match tool {
            Tool::Shovel => (&self.tools.shovel, &SHOVEL_GRIP),
            Tool::HandDrill | Tool::DrillVacuum => (&self.tools.drill, &DRILL_GRIP),
            Tool::Vacuum => (&self.tools.vacuum, &VACUUM_GRIP),
            _ => return None,
        };
        let up = up.normalize();
        let forward = (forward - up * forward.dot(up)).normalize_or(up.any_orthonormal_vector());
        let rotation = frame(forward, up) * frame(grip.axis, grip.side).transpose();
        let tweak = self.tool_tweak(tool);
        let (min, max) = asset.bounds_at(None, 0.0, false, tweak.as_ref())?;
        let lowest = (0..8)
            .map(|k| Vec3::new(if k & 1 == 0 { min.x } else { max.x }, if k & 2 == 0 { min.y } else { max.y }, if k & 4 == 0 { min.z } else { max.z }))
            .map(|c| (rotation * c).dot(up))
            .fold(f32::INFINITY, f32::min);
        let r = rotation * VPM;
        let origin = ground - up * (lowest * VPM);
        Some(ModelInstance {
            asset: asset.clone(), transform: Mat4::from_cols(r.x_axis.extend(0.0), r.y_axis.extend(0.0), r.z_axis.extend(0.0), origin.extend(1.0)),
            animation: None, time: 0.0, looping: false, shadow_only: false, layer: vi_render::ModelLayer::Player,
            build: None, pose_tweak: tweak.map(Arc::new),
        })
    }

    /// Pose tweak that keeps a tool's own parts out of the way: the drill file's stray shovel
    /// collapsed and the rig's top bone pinned.
    fn tool_tweak(&self, tool: Tool) -> Option<vi_render::PoseTweak> {
        matches!(tool, Tool::HandDrill | Tool::DrillVacuum).then(|| vi_render::PoseTweak { hidden: self.tools.drill_stray.clone(), pinned: self.tools.drill_root_bone.clone(), ..Default::default() })
    }

    /// Frame of the right palm for tools drawn as boxes, taken from the animated body.
    pub fn body_hand_basis(&self, body: &ModelInstance) -> Basis {
        let (to_world, right, _, finger) = self.hands(body);
        let f = frame(finger, Vec3::Y);
        // Box models: z along the tool, y up, x right.
        let (forward, up, side) = (to_world.transform_vector3(f.x_axis), to_world.transform_vector3(f.y_axis), to_world.transform_vector3(f.z_axis));
        Basis { origin: to_world.transform_point3(right), right: side.normalize(), up: up.normalize(), forward: forward.normalize() }
    }

    fn arm_geometry(f: &Frame, player: &Player, pose: ModelPose, side: f32) -> (Frame, Vec3, Vec3, Vec3, Vec3) {
        let stride = player.walk_phase.sin() * player.walk_amount;
        let bob = (player.walk_phase * 2.0).sin() * player.walk_amount;
        let breathe = (pose.time * 1.7).sin() * 0.004;
        // Hammer and shovel work in slow swings: no drill shake, the swing moves the hand instead.
        let swings = pose.held.is_some_and(|h| matches!(h.tool, Tool::Pickaxe | Tool::Shovel));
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
    pub fn hand_basis(&self, player: &Player, world: &VoxelWorld, pose: ModelPose) -> Basis {
        let (f, ..) = self.body_frame(player, world);
        let (arm, _, _, _, hand) = Self::arm_geometry(&f, player, pose, 1.0);
        Basis { origin: arm.point(hand), right: arm.right, up: arm.up, forward: arm.forward }
    }

    fn body_frame(&self, player: &Player, world: &VoxelWorld) -> (Frame, Vec3) {
        let up = player.up(world);
        let mut forward = player.heading - up * player.heading.dot(up);
        if forward.length_squared() < 1e-8 {
            forward = up.any_orthonormal_vector();
        }
        let forward = forward.normalize();
        (Frame { origin: player.feet, right: forward.cross(up).normalize(), up, forward, squash: player.crouch_scale() }, up)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_render::{ClipBlend, PoseTweak};

    fn asset() -> ModelAsset {
        ModelAsset::from_slice(BODY_GLB).unwrap()
    }

    #[test]
    fn body_model_has_every_clip_and_head_bones() {
        let asset = asset();
        for clip in Clip::ALL {
            assert!(asset.animation_index(clip.name()).is_some(), "missing clip {}", clip.name());
        }
        assert!(asset.node_index("head.x").is_some() && asset.node_index("neck.x").is_some());
    }

    #[test]
    fn head_turn_rotates_the_head_bone_about_the_vertical_axis() {
        let asset = asset();
        let idle = asset.animation_index(Clip::Idle.name());
        let head = asset.node_index("head.x").unwrap();
        let plain = asset.pose_with(idle, 0.1, true, None)[head];
        let tweak = PoseTweak { blend: None, turns: vec![(head, Quat::from_rotation_y(70f32.to_radians()))], ..Default::default() };
        let turned = asset.pose_with(idle, 0.1, true, Some(&tweak))[head];
        let (a, b) = (plain.transform_vector3(Vec3::Z), turned.transform_vector3(Vec3::Z));
        let angle = a.dot(b).clamp(-1.0, 1.0).acos().to_degrees();
        assert!((angle - 70.0).abs() < 1.0, "head turned {angle} degrees");
        // The bone pivot stays where the animation put it.
        assert!(plain.w_axis.truncate().distance(turned.w_axis.truncate()) < 1e-4);
    }

    #[test]
    fn head_turns_keep_bone_lengths_and_scale() {
        let asset = asset();
        let clip = asset.animation_index(Clip::Run.name());
        let (head, neck) = (asset.node_index("head.x").unwrap(), asset.node_index("neck.x").unwrap());
        let (hand, foot) = (asset.node_index("hand.r").unwrap(), asset.node_index("foot.l").unwrap());
        let plain = asset.pose_with(clip, 0.2, true, None);
        let axis_lengths = |m: Mat4| [m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length()];
        for yaw in [-70.0f32, -35.0, 0.0, 35.0, 70.0] {
            for pitch in [-32.0f32, 0.0, 68.0] {
                let turn = |share: f32| Quat::from_rotation_y(yaw.to_radians() * share) * Quat::from_rotation_x(-pitch.to_radians() * share);
                let tweak = PoseTweak { blend: None, turns: vec![(neck, turn(0.4)), (head, turn(0.6))], ..Default::default() };
                let turned = asset.pose_with(clip, 0.2, true, Some(&tweak));
                let pos = |p: &[Mat4], n: usize| p[n].w_axis.truncate();
                let d = |p: &[Mat4]| pos(p, head).distance(pos(p, neck));
                assert!((d(&plain) - d(&turned)).abs() < 1e-4 * d(&plain).max(1.0), "neck length changed at {yaw}/{pitch}");
                // Everything outside the head chain stays put.
                assert!(pos(&plain, hand).distance(pos(&turned, hand)) < 1e-5 && pos(&plain, foot).distance(pos(&turned, foot)) < 1e-5);
                for n in [head, neck] {
                    let (a, b) = (axis_lengths(plain[n]), axis_lengths(turned[n]));
                    for k in 0..3 {
                        assert!((a[k] - b[k]).abs() < 1e-4 * a[k].max(1e-3), "bone {n} scale changed: {a:?} vs {b:?}");
                    }
                    assert!(turned[n].determinant().is_finite() && turned[n].determinant().abs() > 1e-9);
                }
            }
        }
    }

    #[test]
    fn body_transform_is_a_pure_scaled_rotation_whatever_the_view() {
        let up = Vec3::Y;
        let frame = Frame { origin: Vec3::ZERO, right: Vec3::X, up, forward: Vec3::Z, squash: 1.0 };
        let tilted = (Vec3::Y + Vec3::X * 0.5).normalize();
        for torso in [Vec3::Z, Vec3::X, -Vec3::Z, (Vec3::X + Vec3::Z).normalize()] {
            for u in [up, tilted] {
                let m = PlayerModel::body_transform(&frame, u, torso);
                let (x, y, z) = (m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate());
                assert!(x.dot(y).abs() < 1e-3 && y.dot(z).abs() < 1e-3 && x.dot(z).abs() < 1e-3, "sheared body");
                assert!(scales(&m).iter().all(|length| (*length - VPM).abs() < 1e-3));
                assert!(x.cross(y).dot(z) > 0.0, "mirrored body");
            }
        }
    }

    /// Farthest bound corner of the tool from the right palm and the grip's distance to the palm.
    fn tool_reach(tool: Tool, clip: Clip, time: f32) -> (f32, f32) {
        let materials = MaterialRegistry::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/materials.ron")).unwrap();
        let model = PlayerModel::new(&materials).unwrap();
        let pose = BodyPose { torso: Vec3::Z, head_yaw: 0.0, head_pitch: 0.0, clip, time, fade: None, aim_yaw: 0.0, aim_pitch: 0.0, aim_weight: 0.0, leg_yaw: 0.0, leg_clip: Clip::Idle, leg_time: 0.0, leg_fade: None, two_hand: false, drilling: false, breath: 0.0, idle_arms: 1.0, grip: 0.0, thrust: 0.0, twist: 0.0, throw: None, mirror: crate::body_rig::FlyMirror::None };
        let body = ModelInstance {
            asset: model.body.clone(), transform: Mat4::IDENTITY, animation: model.animation_of(clip), time, looping: true, shadow_only: false,
            layer: vi_render::ModelLayer::Player, build: None, pose_tweak: None,
        };
        let inst = model.tool_instance(&body, &pose, tool, false).expect("tool model");
        let (min, max) = inst.asset.bounds().unwrap();
        let (_, right, ..) = model.hands(&body);
        let reach = (0..8)
            .map(|k| Vec3::new(if k & 1 == 0 { min.x } else { max.x }, if k & 2 == 0 { min.y } else { max.y }, if k & 4 == 0 { min.z } else { max.z }))
            .map(|c| inst.transform.transform_point3(c).distance(right))
            .fold(0.0, f32::max);
        let grip = match tool { Tool::Shovel => SHOVEL_GRIP.grip, Tool::HandDrill => DRILL_GRIP.grip, _ => VACUUM_GRIP.grip };
        (reach, inst.transform.transform_point3(grip).distance(right))
    }

    #[test]
    fn hand_tools_stay_in_the_palm_and_close_to_the_body() {
        // The shovel plays its own clip and is checked against both hands in `both_hands_stay_on_the_shovel_through_every_clip`.
        for (tool, clip) in [(Tool::HandDrill, Clip::DrillWork), (Tool::Vacuum, Clip::Idle), (Tool::Vacuum, Clip::Run)] {
            for time in [0.0, 0.3, 0.7] {
                let (reach, grip) = tool_reach(tool, clip, time);
                eprintln!("{tool:?} {clip:?} t={time}: reach {reach:.2} m, grip off palm {grip:.3} m");
                assert!(grip < 0.05, "{tool:?} grip {grip} m from the palm");
                assert!(reach < 1.0, "{tool:?} reaches {reach} m from the palm");
            }
        }
    }

    /// Bounds of the tool as it is actually drawn (clip and tweak of the instance), in tool space.
    fn posed_bounds(inst: &ModelInstance) -> (Vec3, Vec3) {
        inst.asset.bounds_at(inst.animation, inst.time, inst.looping, inst.pose_tweak.as_deref()).unwrap()
    }

    fn corners(min: Vec3, max: Vec3) -> impl Iterator<Item = Vec3> {
        (0..8).map(move |k| Vec3::new(if k & 1 == 0 { min.x } else { max.x }, if k & 2 == 0 { min.y } else { max.y }, if k & 4 == 0 { min.z } else { max.z }))
    }

    #[test]
    fn clips_do_not_carry_a_hand_tool_away_from_its_origin() {
        let model = model();
        for (tool, clip, grip) in [
            (Tool::HandDrill, Clip::DrillWork, &DRILL_GRIP), (Tool::HandDrill, Clip::Idle, &DRILL_GRIP),
            (Tool::Vacuum, Clip::Idle, &VACUUM_GRIP),
        ] {
            for time in [0.0, 0.2, 0.5, 0.9] {
                let pose = pose_of(clip, time, 0.0, 0.0, 0.0);
                let body = body_at(&model, &pose);
                let inst = model.tool_instance(&body, &pose, tool, false).unwrap();
                let (bind_min, bind_max) = inst.asset.bounds_at(None, 0.0, false, inst.pose_tweak.as_deref()).unwrap();
                let (min, max) = posed_bounds(&inst);
                eprintln!("{tool:?}/{clip:?} t={time}: posed {min:?}..{max:?}, bind {bind_min:?}..{bind_max:?}");
                // The drawn tool stays inside its authored envelope (the spinning bit may swell it a little).
                let slack = Vec3::splat(0.05);
                assert!(min.cmpge(bind_min - slack).all() && max.cmple(bind_max + slack).all(), "{tool:?}/{clip:?} t={time}: moved off its origin");
                // The grip point is part of the drawn tool: within 3 cm of its bounds.
                let g = grip.grip;
                assert!(g.cmpge(min - Vec3::splat(0.03)).all() && g.cmple(max + Vec3::splat(0.03)).all(), "{tool:?}/{clip:?}: grip {g:?} outside the drawn tool");
            }
        }
    }

    #[test]
    fn a_tool_lying_on_the_ground_touches_it_without_sinking_or_hovering() {
        let model = model();
        for up in [Vec3::Y, Vec3::new(0.3, 1.0, -0.2).normalize()] {
            for tool in [Tool::Shovel, Tool::HandDrill, Tool::Vacuum] {
                let ground = Vec3::new(10.0, 20.0, 30.0);
                let inst = model.tool_on_ground(tool, ground, up, Vec3::X).unwrap();
                let (min, max) = posed_bounds(&inst);
                let heights: Vec<f32> = corners(min, max).map(|c| (inst.transform.transform_point3(c) - ground).dot(up)).collect();
                let lowest = heights.iter().copied().fold(f32::INFINITY, f32::min);
                let highest = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert!(lowest.abs() < 1e-3, "{tool:?}: lowest point {lowest} voxels from the ground");
                assert!(highest > 0.0 && highest < 0.4 * VPM, "{tool:?}: lies {highest} voxels thick; expected a flat tool");
            }
        }
        assert!(model.tool_on_ground(Tool::Pickaxe, Vec3::ZERO, Vec3::Y, Vec3::X).is_none());
    }

    fn scales(m: &Mat4) -> [f32; 3] {
        [m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length()]
    }

    fn assert_same_scales(plain: &[Mat4], posed: &[Mat4], what: &str) {
        for n in 0..plain.len() {
            let (a, b) = (scales(&plain[n]), scales(&posed[n]));
            assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-4 * a[k].max(1e-3)), "{what}: node {n} scale changed");
        }
    }

    /// Angle of the pelvis-to-neck line from the vertical, degrees, leaning forward positive.
    fn torso_lean(model: &PlayerModel, pose: &[Mat4]) -> f32 {
        let v = pose[model.neck].w_axis.truncate() - pose[model.root].w_axis.truncate();
        v.z.atan2(v.y).to_degrees()
    }

    #[test]
    fn digging_squats_with_the_clips_legs_and_a_limited_lean_without_tilting_sideways() {
        let model = model();
        let asset = model.body.clone();
        let knee = asset.node_index("leg_stretch.l").unwrap();
        let foot = asset.node_index("foot.l").unwrap();
        let standing = asset.pose(None, 0.0, true);
        // The clip lasts 0.467 s and moves the arms only: the pelvis stays slightly lowered.
        for clip_time in [0.0f32, 0.08, 0.16, 0.24, 0.32, 0.4, 0.46] {
            let mut pose = pose_of(Clip::ShovelDig, clip_time, 0.0, 0.0, 0.0);
            // The rig hands the dig clip to the legs while digging.
            pose.leg_clip = Clip::ShovelDig;
            pose.leg_time = clip_time;
            let tweak = model.body_tweak(&pose);
            let dig = Some(model.clip_index(Clip::ShovelDig));
            let raw = asset.pose_with(dig, clip_time, false, None);
            let got = asset.pose_with(dig, clip_time, false, Some(&tweak));
            let after = torso_lean(&model, &got);
            assert!(after.abs() <= 12.0, "dig leans {after} degrees");
            // Squat: the pelvis stays down where the clip put it, the knees stay bent, the feet stay put.
            assert!(standing[model.root].w_axis.y - got[model.root].w_axis.y > 0.03, "no squat: pelvis y {} vs standing {}", got[model.root].w_axis.y, standing[model.root].w_axis.y);
            assert!(got[model.root].w_axis.distance(raw[model.root].w_axis) < 0.02, "the pelvis left the clip's place");
            assert!(got[foot].w_axis.distance(raw[foot].w_axis) < 0.03, "feet moved from the clip's pose");
            let shin = |p: &[Mat4]| (p[knee].w_axis - p[model.thigh_l].w_axis).truncate().normalize();
            assert!(shin(&got).dot(shin(&raw)) > 0.99, "legs tilted away from the clip's squat");
            // No sideways lean or twist of the pelvis and torso: x/z drift of the spine line stays tiny.
            let spine = got[model.neck].w_axis.truncate() - got[model.root].w_axis.truncate();
            assert!(spine.x.abs() < 0.03, "torso leans sideways: {}", spine.x);
            let hips = got[model.thigh_l].w_axis.truncate() - got[model.thigh_r].w_axis.truncate();
            assert!(hips.z.abs() < 0.02 && hips.y.abs() < 0.02, "pelvis turned diagonally: {hips:?}");
            assert_same_scales(&raw, &got, "dig");
        }
    }

    #[test]
    fn digging_twists_only_the_shoulders_and_neck_about_the_vertical_axis() {
        let model = model();
        let asset = model.body.clone();
        let dig = Some(model.clip_index(Clip::ShovelDig));
        let mut base = pose_of(Clip::ShovelDig, 0.3, 0.0, 0.0, 0.0);
        base.leg_clip = Clip::ShovelDig;
        base.leg_time = 0.3;
        let rest = asset.pose_with(dig, 0.3, false, Some(&model.body_tweak(&base)));
        for deg in [-40.0f32, -15.0, 15.0, 40.0] {
            let mut pose = base;
            pose.twist = deg.to_radians();
            let got = asset.pose_with(dig, 0.3, false, Some(&model.body_tweak(&pose)));
            // Pelvis and legs do not move.
            for n in [model.root, model.thigh_l, model.thigh_r] {
                assert!(got[n].abs_diff_eq(rest[n], 1e-4), "node {n} moved with the twist");
            }
            // The shoulder line turns by the twist about the vertical axis.
            let line = |p: &[Mat4]| p[model.shoulder_l].w_axis.truncate() - p[model.shoulder_r].w_axis.truncate();
            let (a, b) = (line(&rest), line(&got));
            let turned = (a.z * b.x - a.x * b.z).atan2(a.x * b.x + a.z * b.z).to_degrees();
            assert!(turned.abs() < deg.abs() + 1.0, "shoulders turned {turned} for a twist of {deg}");
            let facing = |p: &[Mat4]| p[model.shoulder_l].transform_vector3(Vec3::Z);
            let (f, g) = (facing(&rest), facing(&got));
            let yaw = (f.z * g.x - f.x * g.z).atan2(f.x * g.x + f.z * g.z).to_degrees();
            assert!((yaw - deg).abs() < 1.5, "shoulder bone turned {yaw}, wanted {deg}");
            assert_same_scales(&rest, &got, "twist");
        }
    }

    #[test]
    fn tools_keep_their_authored_size_in_the_hand_on_the_ground_and_while_aiming() {
        let model = model();
        let pose = pose_of(Clip::ShovelIdle, 0.0, 0.0, 0.0, 0.0);
        let body = body_at(&model, &pose);
        for tool in [Tool::Shovel, Tool::HandDrill, Tool::Vacuum] {
            let held = model.tool_instance(&body, &pose, tool, false).unwrap();
            let flat = model.tool_on_ground(tool, Vec3::ZERO, Vec3::Y, Vec3::X).unwrap();
            assert!(scales(&held.transform).iter().all(|length| (*length - 1.0).abs() < 1e-3), "{tool:?}");
            assert!(scales(&flat.transform).iter().all(|length| (*length - VPM).abs() < 1e-3), "{tool:?}");
        }
    }

    fn drill_dir(yaw_deg: f32, pitch_deg: f32) -> Vec3 {
        let (yaw, pitch) = (yaw_deg.to_radians().clamp(-DRILL_YAW_MAX, DRILL_YAW_MAX), pitch_deg.to_radians().clamp(DRILL_PITCH_MIN, DRILL_PITCH_MAX));
        Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos())
    }

    #[test]
    fn the_drill_is_held_by_both_hands_at_its_two_handles() {
        let model = model();
        let hand_l = model.hand_l;
        for (clip, yaw, pitch) in [(Clip::DrillWork, 0.0f32, 0.0f32), (Clip::DrillWork, 20.0, -40.0), (Clip::Idle, 0.0, -60.0), (Clip::Run, -25.0, 10.0)] {
            for time in [0.0f32, 0.3, 0.7] {
                let mut pose = pose_of(clip, time, 0.0, 0.0, 0.0);
                (pose.leg_clip, pose.leg_time) = (clip, time);
                pose.two_hand = true;
                pose.head_yaw = yaw.to_radians();
                pose.head_pitch = pitch.to_radians();
                let body = body_at(&model, &pose);
                let drill = model.tool_instance(&body, &pose, Tool::HandDrill, false).unwrap();
                let got = body.asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref());
                let plain = body.asset.pose_with(body.animation, body.time, body.looping, None);
                let handles = DRILL_HANDLES.map(|h| drill.transform.transform_point3(h));
                let hands = [got[model.hand_r].w_axis.truncate(), got[hand_l].w_axis.truncate()];
                for k in 0..2 {
                    assert!(hands[k].distance(handles[k]) < 0.05, "{clip:?} t={time} yaw {yaw} pitch {pitch}: hand {k} is {} m from its handle", hands[k].distance(handles[k]));
                }
                let mid = (hands[0] + hands[1]) * 0.5;
                let centre = drill.transform.transform_point3((DRILL_HANDLES[0] + DRILL_HANDLES[1]) * 0.5);
                assert!(mid.distance(centre) < 0.05, "drill centre is {} m from the middle of the hands", mid.distance(centre));
                // The bit leads away from the hands, along the look.
                let bit = drill.transform.transform_point3(Vec3::ZERO);
                assert!((bit - centre).normalize().dot(drill_dir(yaw, pitch)) > 0.95, "bit does not point along the look");
                // Arms only turn: bone lengths and scales are as authored.
                assert_same_scales(&plain, &got, "two-handed drill");
                for (a, b, c) in [(model.arm_r, model.forearm_r, model.hand_r), (model.arm_l, model.forearm_l, hand_l)] {
                    let len = |p: &[Mat4]| ((p[b].w_axis - p[a].w_axis).truncate().length(), (p[c].w_axis - p[b].w_axis).truncate().length());
                    let (x, y) = (len(&plain), len(&got));
                    assert!((x.0 - y.0).abs() < 1e-4 && (x.1 - y.1).abs() < 1e-4, "bone lengths changed: {x:?} -> {y:?}");
                }
            }
        }
    }

    #[test]
    fn standing_breath_is_a_small_three_second_sway_without_clips() {
        let model = model();
        let asset = model.body.clone();
        for clip in [Clip::ShovelIdle] {
            let at = |breath: f32| {
                let mut pose = pose_of(clip, 0.0, 0.0, 0.0, 0.0);
                pose.breath = breath;
                // A held shovel keeps the sway off the shoulders and arms.
                pose.idle_arms = if clip == Clip::ShovelIdle { 0.0 } else { 1.0 };
                let body = body_at(&model, &pose);
                asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref())
            };
            let rest = at(0.0);
            let chest = |p: &[Mat4]| (p[model.neck].w_axis.y, p[model.shoulder_r].w_axis.y);
            let (mut lo, mut hi) = (0.0f32, 0.0f32);
            for step in 0..120 {
                let t = step as f32 * 0.05;
                let (neck, shoulder) = chest(&at(t));
                let (dn, ds) = (neck - chest(&rest).0, shoulder - chest(&rest).1);
                assert!(dn.abs() <= 0.015 && ds.abs() <= 0.015, "{clip:?} t={t}: chest moved {dn} / {ds}");
                lo = lo.min(dn);
                hi = hi.max(dn);
                // One period is three seconds.
                assert!((chest(&at(t + BREATH_PERIOD_S)).0 - neck).abs() < 1e-4, "not periodic with {BREATH_PERIOD_S} s");
                assert_same_scales(&rest, &at(t), "breath");
            }
            assert!(hi > 0.008 && lo < -0.008, "breath too faint: {lo}..{hi}");
            // The peak is a quarter period in, the half period is back at rest.
            assert!((chest(&at(BREATH_PERIOD_S * 0.25)).0 - chest(&rest).0 - BREATH_LIFT_M).abs() < 1e-4);
            assert!((chest(&at(BREATH_PERIOD_S * 0.5)).0 - chest(&rest).0).abs() < 1e-4);
        }
    }

    #[test]
    fn standing_plays_the_idle_clip_and_a_held_item_keeps_the_grip_on_the_arms() {
        let model = model();
        let asset = model.body.clone();
        let idle = model.clip_index(Clip::Idle);
        let default = asset.pose(None, 0.0, true);
        let arms = [model.arm_r, model.forearm_r, model.hand_r, model.arm_l, model.forearm_l, model.hand_l];
        let at = |time: f32, idle_arms: f32| {
            let mut pose = pose_of(Clip::Idle, time, 0.0, 0.0, 0.0);
            (pose.leg_time, pose.idle_arms) = (time, idle_arms);
            let body = body_at(&model, &pose);
            assert_eq!(body.animation, Some(idle), "standing plays Anim_Idle");
            asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref())
        };
        let body_nodes = [model.root, model.neck, model.head, model.thigh_l, model.thigh_r];
        let mut arm_offset = 0.0f32;
        for k in 0..10 {
            let t = k as f32 * 0.13;
            let clip = asset.pose(Some(idle), t, true);
            // Empty hands: the whole clip, the procedural breath is gone.
            let free = at(t, 1.0);
            for &n in arms.iter().chain(&body_nodes) {
                assert!(free[n].abs_diff_eq(clip[n], 1e-4), "t={t}: node {n} is off the idle clip");
            }
            // Holding something: torso, head and legs still play the clip; the arms sit between
            // the grip (Default) pose and the clip, 40% of the way to the clip.
            let held = at(t, crate::body_rig::HELD_IDLE_ARMS);
            for &n in &body_nodes {
                assert!(held[n].abs_diff_eq(clip[n], 1e-4), "t={t}: held item: node {n} left the idle clip");
            }
            for &n in &[model.hand_r, model.hand_l] {
                let (to_clip, to_grip) = (clip[n].w_axis.distance(default[n].w_axis), held[n].w_axis.distance(default[n].w_axis));
                arm_offset = arm_offset.max(to_clip);
                assert!(to_grip <= to_clip * crate::body_rig::HELD_IDLE_ARMS * 1.6 + 1e-3, "t={t}: held hand strays {to_grip} m of {to_clip} m");
            }
        }
        assert!(arm_offset > 0.05, "the clip's arms hardly differ from the grip pose: {arm_offset}");
        // The shovel handle follows the hands through the sway of its held idle.
        for step in 0..60 {
            let mut pose = pose_of(Clip::ShovelIdle, 0.0, 0.0, 0.0, 0.0);
            pose.breath = step as f32 * 0.05;
            pose.idle_arms = crate::body_rig::HELD_IDLE_ARMS;
            let body = body_at(&model, &pose);
            let inst = model.tool_instance(&body, &pose, Tool::Shovel, false).unwrap();
            let (_, right, ..) = model.hands(&body);
            let near = drawn_points(&inst).iter().map(|p| p.distance(right)).fold(f32::INFINITY, f32::min);
            assert!(near < 0.10, "shovel {near} m off the palm");
        }
    }

    /// Hand and shoulder of the right arm, the look direction and the pose, for a throw at `phase`.
    fn throw_hand(model: &PlayerModel, phase: Option<f32>, yaw_deg: f32, pitch_deg: f32) -> (Vec3, Vec3, Vec3, Vec<Mat4>) {
        let mut pose = pose_of(Clip::Idle, 0.0, 0.0, 0.0, 0.0);
        (pose.head_yaw, pose.head_pitch, pose.throw) = (yaw_deg.to_radians(), pitch_deg.to_radians(), phase);
        let body = body_at(model, &pose);
        let got = body.asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref());
        let (yaw, pitch) = (pose.head_yaw, pose.head_pitch);
        let look = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
        (got[model.hand_r].w_axis.truncate(), got[model.arm_r].w_axis.truncate(), look, got)
    }

    #[test]
    fn a_throw_winds_up_behind_then_the_hand_goes_forward_along_the_view_at_the_release() {
        let model = model();
        let release = crate::body_rig::THROW_RELEASE;
        for (yaw, pitch) in [(0.0f32, 0.0f32), (30.0, 10.0), (-40.0, 25.0), (0.0, -30.0), (60.0, 0.0)] {
            let (wind_hand, wind_shoulder, look, _) = throw_hand(&model, Some(0.3), yaw, pitch);
            let (hand, shoulder, ..) = throw_hand(&model, Some(release), yaw, pitch);
            let wound = (wind_hand - wind_shoulder).dot(look);
            let reach = (hand - shoulder).dot(look);
            let arm = (hand - shoulder).length();
            eprintln!("view {yaw}/{pitch}: along the view {wound:.2} m at the wind-up, {reach:.2} m at the release (arm {arm:.2} m)");
            assert!(wound < -0.2, "view {yaw}/{pitch}: the hand is {wound} m along the view at the wind-up; it should be behind");
            assert!(reach / arm > 0.95, "view {yaw}/{pitch}: at the release the hand leaves the shoulder {} of its length along the view", reach / arm);
            // The hand never goes back while the arm is thrown.
            let mut previous = wind_hand.dot(look);
            for k in 31..=50 {
                let (h, ..) = throw_hand(&model, Some(k as f32 / 100.0), yaw, pitch);
                assert!(h.dot(look) >= previous - 1e-3, "view {yaw}/{pitch}: the hand moved backwards at phase {}", k as f32 / 100.0);
                previous = h.dot(look);
            }
            assert!(hand.dot(look) - wind_hand.dot(look) > 0.4, "view {yaw}/{pitch}: the hand travelled {} m along the view", hand.dot(look) - wind_hand.dot(look));
        }
    }

    #[test]
    fn a_finished_throw_leaves_the_base_pose_and_keeps_bone_sizes() {
        let model = model();
        let (.., base) = throw_hand(&model, None, 20.0, 5.0);
        for phase in [Some(0.0f32), Some(1.0), Some(1.2)] {
            let (.., got) = throw_hand(&model, phase, 20.0, 5.0);
            for (n, (a, b)) in base.iter().zip(&got).enumerate() {
                assert!(a.abs_diff_eq(*b, 1e-4), "{phase:?}: node {n} is off the base pose");
            }
        }
        let (.., mid) = throw_hand(&model, Some(0.45), 20.0, 5.0);
        assert_same_scales(&base, &mid, "throw");
        let (wrist, elbow) = (model.hand_r, model.forearm_r);
        let arm = |p: &[Mat4]| (p[wrist].w_axis - p[elbow].w_axis).truncate().length();
        assert!((arm(&base) - arm(&mid)).abs() < 1e-4, "the forearm changed length");
        // The release comes inside the animation, and the throw is a short one.
        assert!((0.0..1.0).contains(&crate::body_rig::THROW_RELEASE));
        assert!((0.4..=0.5).contains(&crate::body_rig::THROW_DURATION_S));
        // The pose is continuous: no jump of the hand between neighbouring phases.
        let mut previous = throw_hand(&model, Some(0.0), 0.0, 0.0).0;
        for k in 1..100 {
            let (hand, ..) = throw_hand(&model, Some(k as f32 / 100.0), 0.0, 0.0);
            assert!(hand.distance(previous) < 0.12, "hand jumped {} m at phase {}", hand.distance(previous), k as f32 / 100.0);
            previous = hand;
        }
    }

    /// Model-space vertices of a tool as drawn on `inst`, in the body's space.
    fn drawn_points(inst: &ModelInstance) -> Vec<Vec3> {
        inst.asset.posed_points(inst.animation, inst.time, inst.looping, inst.pose_tweak.as_deref()).into_iter().map(|p| inst.transform.transform_point3(p)).collect()
    }

    /// Lowest drawn vertex of the body: the sole of the planted feet.
    fn sole_y(body: &ModelInstance) -> f32 {
        body.asset.posed_points(body.animation, body.time, body.looping, body.pose_tweak.as_deref()).iter().map(|p| p.y).fold(f32::INFINITY, f32::min)
    }

    #[test]
    fn loaded_shovel_thrust_moves_the_blade_forward_without_lifting() {
        let model = model();
        let blade = |thrust| {
            let mut pose = pose_of(Clip::ShovelIdle, 0.0, 0.0, 0.0, 0.0);
            pose.grip = 1.0;
            pose.thrust = thrust;
            let body = body_at(&model, &pose);
            model.shovel_blade_point(&model.tool_instance(&body, &pose, Tool::Shovel, false).unwrap())
        };
        let delta = blade(1.0) - blade(0.0);
        assert!(delta.z > 0.06 && delta.y < 0.04, "{delta:?}");
    }

    #[test]
    fn the_blade_point_rides_the_animated_blade_and_the_grip_keeps_the_legs_standing() {
        let model = model();
        // The point lies on the drawn blade: close to the lowest vertices at the bottom of the dig,
        // and it moves with the clip.
        let at = |t: f32| {
            let mut pose = pose_of(Clip::ShovelDig, t, 0.0, 0.0, 0.0);
            (pose.leg_clip, pose.leg_time) = (Clip::ShovelDig, t);
            let body = body_at(&model, &pose);
            let inst = model.tool_instance(&body, &pose, Tool::Shovel, false).unwrap();
            let blade = model.shovel_blade_point(&inst);
            let mut tweak = inst.pose_tweak.as_deref().cloned().unwrap_or_default();
            tweak.hidden_meshes.push(inst.asset.node_index("Черенок.001").unwrap());
            let nearest = inst.asset.posed_points(inst.animation, inst.time, inst.looping, Some(&tweak))
                .iter().map(|p| inst.transform.transform_point3(*p).distance(blade))
                .fold(f32::INFINITY, f32::min);
            (blade, nearest)
        };
        let (start, near_start) = at(0.0);
        let (end, near_end) = at(crate::body_rig::DIG_CLIP_S);
        // The middle of the dish lies on a broad face between mesh vertices.
        assert!(near_start < 0.085 && near_end < 0.085, "point strays from the blade: {near_start} {near_end}");
        let travel = (0..=10).map(|k| at(k as f32 / 10.0 * crate::body_rig::DIG_CLIP_S).0.distance(start)).fold(0.0f32, f32::max);
        eprintln!("blade point: start {start:?} end {end:?} max travel {travel}");
        assert!(travel > 0.1, "the point does not follow the dig");

        // Loaded and standing: the arms take the dig grip, the legs and pelvis stay as in the idle.
        let mut plain = pose_of(Clip::ShovelIdle, 0.0, 0.0, 0.0, 0.0);
        let mut gripped = plain;
        gripped.grip = 1.0;
        plain.grip = 0.0;
        let (a, b) = (body_at(&model, &plain), body_at(&model, &gripped));
        let pa = a.asset.pose_with(a.animation, a.time, a.looping, a.pose_tweak.as_deref());
        let pb = b.asset.pose_with(b.animation, b.time, b.looping, b.pose_tweak.as_deref());
        let hand = |p: &[Mat4]| p[model.hand_r].w_axis.truncate();
        assert!(hand(&pa).distance(hand(&pb)) > 0.02, "the grip leaves the hand where it was");
        for node in [model.thigh_l, model.thigh_r] {
            assert!(pa[node].w_axis.truncate().distance(pb[node].w_axis.truncate()) < 1e-4, "node {node} moved with the grip");
        }
    }

    #[test]
    fn loaded_shovel_keeps_the_last_dig_frame_during_locomotion_fades() {
        let model = model();
        let final_clip = Some(model.shovel_clip(Clip::ShovelDig));
        let blade = model.tools.shovel_blade;
        let expected = model.tools.shovel.pose(final_clip, crate::body_rig::DIG_CLIP_S, false)[blade];
        for (clip, previous) in [(Clip::ShovelRun, Clip::ShovelIdle), (Clip::ShovelIdle, Clip::ShovelRun)] {
            for weight in [1.0, 0.6, 0.2, 0.0] {
                let mut pose = pose_of(clip, 0.3, 0.0, 0.0, 0.0);
                pose.grip = 1.0;
                pose.fade = Some((previous, 0.15, weight));
                let body = body_at(&model, &pose);
                let shovel = model.tool_instance(&body, &pose, Tool::Shovel, false).unwrap();
                let bones = shovel.asset.pose_with(shovel.animation, shovel.time, shovel.looping, shovel.pose_tweak.as_deref());
                assert!(bones[blade].abs_diff_eq(expected, 1e-4));
            }
        }
    }

    #[test]
    fn the_shovel_blade_reaches_the_ground_at_the_bottom_of_the_dig() {
        let model = model();
        let steps = 28;
        for twist in [0.0f32, 0.5, -0.7] {
            let mut lowest = f32::INFINITY;
            let mut highest = f32::NEG_INFINITY;
            let mut ground = 0.0;
            for k in 0..=steps {
                let t = k as f32 / steps as f32 * crate::body_rig::DIG_CLIP_S;
                let mut pose = pose_of(Clip::ShovelDig, t, 0.0, 0.0, 0.0);
                (pose.leg_clip, pose.leg_time, pose.twist) = (Clip::ShovelDig, t, twist);
                let body = body_at(&model, &pose);
                let inst = model.tool_instance(&body, &pose, Tool::Shovel, false).unwrap();
                let blade = drawn_points(&inst).iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
                lowest = lowest.min(blade);
                highest = highest.max(blade);
                ground = sole_y(&body);
            }
            eprintln!("twist {twist}: blade from {highest:.3} m down to {lowest:.3} m, sole at {ground:.3} m");
            assert!(lowest <= ground + 0.03, "twist {twist}: the blade stops {} m above the ground", lowest - ground);
            assert!(lowest >= ground - 0.06, "twist {twist}: the blade sinks {} m into the ground", ground - lowest);
            assert!(highest > ground + 0.25, "twist {twist}: the blade does not lift");
        }
    }

    #[test]
    fn both_hands_stay_on_the_shovel_through_every_clip() {
        let model = model();
        for (clip, length, twist) in [(Clip::ShovelIdle, 1.0f32, 0.0f32), (Clip::ShovelRun, 1.167, 0.0), (Clip::ShovelDig, 0.467, 0.0), (Clip::ShovelDig, 0.467, 0.6)] {
            let mut worst = 0.0f32;
            for k in 0..=20 {
                let t = k as f32 / 20.0 * length * 0.999;
                let mut pose = pose_of(clip, t, 0.0, 0.0, 0.0);
                if clip == Clip::ShovelDig { (pose.leg_clip, pose.leg_time, pose.twist) = (Clip::ShovelDig, t, twist); }
                let body = body_at(&model, &pose);
                let shovel = drawn_points(&model.tool_instance(&body, &pose, Tool::Shovel, false).unwrap());
                let (_, right, left, _) = model.hands(&body);
                for hand in [right, left] {
                    worst = worst.max(shovel.iter().map(|p| p.distance(hand)).fold(f32::INFINITY, f32::min));
                }
            }
            eprintln!("{clip:?} twist {twist}: farthest palm from the shovel {worst:.3} m");
            assert!(worst < 0.10, "{clip:?} twist {twist}: a palm is {worst} m from the shovel");
        }
    }

    /// Thinnest forearm of the body mesh, metres (the estimate is the 5th percentile of radii: 5.5 cm).
    const FOREARM_CLEARANCE_M: f32 = 0.045;

    #[test]
    fn the_working_drill_keeps_clear_of_the_forearms_outside_the_grip() {
        let model = model();
        let mut worst = f32::INFINITY;
        for pitch in [5.0f32, -20.0, -40.0, -70.0] {
            for yaw in [-35.0f32, 0.0, 35.0] {
                for k in 0..=4 {
                    let mut pose = pose_of(Clip::DrillWork, k as f32 * 0.05, 0.0, 0.0, 0.0);
                    pose.two_hand = true;
                    (pose.head_yaw, pose.head_pitch) = (yaw.to_radians(), pitch.to_radians());
                    let body = body_at(&model, &pose);
                    let drill = model.tool_instance(&body, &pose, Tool::HandDrill, false).unwrap();
                    let got = body.asset.pose_with(body.animation, body.time, true, body.pose_tweak.as_deref());
                    let points = drawn_points(&drill);
                    let handles = DRILL_HANDLES.map(|h| drill.transform.transform_point3(h));
                    for (fore, hand, handle) in [(model.forearm_r, model.hand_r, handles[0]), (model.forearm_l, model.hand_l, handles[1])] {
                        let (elbow, wrist) = (got[fore].w_axis.truncate(), got[hand].w_axis.truncate());
                        for s in 0..=10 {
                            let q = elbow.lerp(wrist, s as f32 / 10.0);
                            // The grip itself (hand around the handle) is allowed to touch.
                            if q.distance(handle) < 0.10 {
                                continue;
                            }
                            worst = worst.min(points.iter().map(|p| p.distance(q)).fold(f32::INFINITY, f32::min));
                        }
                    }
                }
            }
        }
        eprintln!("closest the drill gets to a forearm axis outside the grip: {worst:.3} m");
        assert!(worst >= FOREARM_CLEARANCE_M, "the drill is {worst} m from a forearm axis; it cuts into the arm");
    }

    fn model() -> PlayerModel {
        let materials = MaterialRegistry::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/materials.ron")).unwrap();
        PlayerModel::new(&materials).unwrap()
    }

    fn body_at(model: &PlayerModel, pose: &BodyPose) -> ModelInstance {
        ModelInstance {
            asset: model.body.clone(), transform: Mat4::IDENTITY, animation: model.animation_of(pose.clip), time: pose.time,
            looping: !pose.clip.is_one_shot(), shadow_only: false, layer: vi_render::ModelLayer::Player,
            build: None, pose_tweak: Some(Arc::new(model.body_tweak(pose))),
        }
    }

    fn pose_of(clip: Clip, time: f32, yaw_deg: f32, pitch_deg: f32, weight: f32) -> BodyPose {
        BodyPose {
            torso: Vec3::Z, head_yaw: 0.0, head_pitch: 0.0, clip, time, fade: None,
            aim_yaw: yaw_deg.to_radians(), aim_pitch: pitch_deg.to_radians(), aim_weight: weight, leg_yaw: 0.0, leg_clip: Clip::Idle, leg_time: 0.0, leg_fade: None, two_hand: false, drilling: false, breath: 0.0, idle_arms: 1.0, grip: 0.0, thrust: 0.0, twist: 0.0, throw: None, mirror: crate::body_rig::FlyMirror::None,
        }
    }

    fn angle_deg(a: Vec3, b: Vec3) -> f32 {
        a.normalize().dot(b.normalize()).clamp(-1.0, 1.0).acos().to_degrees()
    }

    #[test]
    fn mirrored_flight_swaps_the_sides_or_the_front_and_back_of_the_pose() {
        use vi_render::PoseMirror;
        let model = model();
        let body = &model.body;
        let clip = Some(model.clip_index(Clip::FlyLeft));
        let node = |name: &str| body.node_index(name).unwrap();
        let (hand_l, hand_r, head) = (node("hand.l"), node("hand.r"), node("head.x"));
        let plain = body.pose_with(clip, 0.3, true, None);
        let pos = |pose: &[Mat4], n: usize| pose[n].w_axis.truncate();
        let sides = body.pose_with(clip, 0.3, true, Some(&PoseTweak { mirror: PoseMirror::Sides, ..Default::default() }));
        let flip_x = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
        assert!((pos(&sides, hand_l) - flip_x(pos(&plain, hand_r))).length() < 1e-3, "left hand takes the mirrored right hand");
        assert!((pos(&sides, hand_r) - flip_x(pos(&plain, hand_l))).length() < 1e-3);
        assert!((pos(&sides, head) - flip_x(pos(&plain, head))).length() < 1e-3);
        let back = body.pose_with(clip, 0.3, true, Some(&PoseTweak { mirror: PoseMirror::FrontBack, ..Default::default() }));
        let flip_z = |v: Vec3| Vec3::new(v.x, v.y, -v.z);
        for n in [hand_l, hand_r, head] {
            assert!((pos(&back, n) - flip_z(pos(&plain, n))).length() < 1e-3, "{} swings the other way", body.node_name(n));
        }
        // Bone lengths and sizes survive: the reflection is a pure conjugation.
        let len = |pose: &[Mat4]| (pos(pose, hand_l) - pos(pose, head)).length();
        assert!((len(&back) - len(&plain)).abs() < 1e-3);
        // A head turn asked for in the result stays a turn of that head, reflected or not.
        let turn = Quat::from_rotation_y(0.5);
        let turned = body.pose_with(clip, 0.3, true, Some(&PoseTweak { mirror: PoseMirror::Sides, turns: vec![(head, turn)], ..Default::default() }));
        let turned_plain = body.pose_with(clip, 0.3, true, Some(&PoseTweak { turns: vec![(head, turn.inverse())], ..Default::default() }));
        assert!((pos(&turned, head) - flip_x(pos(&turned_plain, head))).length() < 1e-3);
    }

    #[test]
    fn each_tool_points_along_the_hands_with_its_grip_in_the_palm() {
        let model = model();
        for (tool, clip, grip) in [
            (Tool::HandDrill, Clip::DrillWork, &DRILL_GRIP), (Tool::HandDrill, Clip::Idle, &DRILL_GRIP), (Tool::HandDrill, Clip::Run, &DRILL_GRIP),
            (Tool::Vacuum, Clip::Idle, &VACUUM_GRIP), (Tool::Vacuum, Clip::Run, &VACUUM_GRIP),
        ] {
            for time in [0.0, 0.25, 0.6] {
                let pose = pose_of(clip, time, 0.0, 0.0, 0.0);
                let body = body_at(&model, &pose);
                let inst = model.tool_instance(&body, &pose, tool, false).unwrap();
                let (_, right, left, finger) = model.hands(&body);
                let at = |p: Vec3| inst.transform.transform_point3(p);
                assert!(at(grip.grip).distance(right) < 0.03, "{tool:?}/{clip:?}: grip is {} m off the palm", at(grip.grip).distance(right));
                let axis = inst.transform.transform_vector3(grip.axis);
                let (along, limit) = if tool == Tool::Shovel { (right - left, 5.0) } else { (finger, 50.0) };
                let angle = angle_deg(axis, along);
                assert!(angle < limit, "{tool:?}/{clip:?} t={time}: axis {angle:.1} degrees off the hands (limit {limit})");
                let (min, max) = inst.asset.bounds().unwrap();
                let reach = (0..8)
                    .map(|k| Vec3::new(if k & 1 == 0 { min.x } else { max.x }, if k & 2 == 0 { min.y } else { max.y }, if k & 4 == 0 { min.z } else { max.z }))
                    .map(|c| at(c).distance(right))
                    .fold(0.0, f32::max);
                assert!(reach < 1.0, "{tool:?} reaches {reach} m");
            }
        }
    }

    #[test]
    fn drill_bit_and_nozzle_lead_the_tool_and_lean_forward() {
        let model = model();
        for (tool, tip_local) in [(Tool::HandDrill, Vec3::ZERO), (Tool::Vacuum, Vec3::new(0.0, 0.17, 0.18))] {
            let pose = pose_of(Clip::Idle, 0.3, 0.0, 0.0, 0.0);
            let body = body_at(&model, &pose);
            let inst = model.tool_instance(&body, &pose, tool, false).unwrap();
            let (_, right, ..) = model.hands(&body);
            let tip = inst.transform.transform_point3(tip_local);
            assert!(tip.z > right.z + 0.1, "{tool:?} tip is not in front of the hand: {tip:?} vs {right:?}");
        }
    }

    /// Hand pointing direction and the axis lengths of the right upper arm bone.
    fn arm_state(model: &PlayerModel, pose: &BodyPose) -> (Vec3, [f32; 3]) {
        let body = body_at(model, pose);
        let matrices = body.asset.pose_with(body.animation, body.time, body.looping, body.pose_tweak.as_deref());
        let m = matrices[model.arm_r];
        (matrices[model.hand_r].y_axis.truncate().normalize(), [m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length()])
    }

    #[test]
    fn the_aimed_arm_turns_towards_the_target_within_its_limit_without_distortion() {
        let model = model();
        let (finger_rest, scale_rest) = arm_state(&model, &pose_of(Clip::Idle, 0.3, 0.0, 0.0, 0.0));
        // Right of the view, up and down.
        for (yaw, pitch) in [(-40.0f32, 0.0f32), (0.0, 50.0), (0.0, -30.0), (-30.0, 30.0)] {
            let pose = pose_of(Clip::Idle, 0.3, yaw, pitch, 1.0);
            let (finger, scale) = arm_state(&model, &pose);
            let target = aim_direction(&pose);
            let (before, after, turned) = (angle_deg(finger_rest, target), angle_deg(finger, target), angle_deg(finger, finger_rest));
            assert!(after < before - 1.0 || after < 1.0, "yaw {yaw} pitch {pitch}: {before:.1} -> {after:.1} degrees off the target");
            assert!(turned <= 80.5, "yaw {yaw} pitch {pitch}: arm turned {turned:.1} degrees, over the limit");
            for k in 0..3 {
                assert!((scale[k] - scale_rest[k]).abs() < 1e-4 * scale_rest[k].max(1e-3), "arm bone scale changed: {scale:?} vs {scale_rest:?}");
            }
        }
        // Far targets are limited, not followed all the way round.
        let (finger, _) = arm_state(&model, &pose_of(Clip::Idle, 0.3, 70.0, 70.0, 1.0));
        assert!(angle_deg(finger, finger_rest) <= 80.5);
        // Weight 0 leaves the clip's pose untouched; half weight is in between.
        let (finger0, _) = arm_state(&model, &pose_of(Clip::Idle, 0.3, -40.0, 0.0, 0.0));
        assert!(finger0.distance(finger_rest) < 1e-4);
        let (half, _) = arm_state(&model, &pose_of(Clip::Idle, 0.3, -40.0, 0.0, 0.5));
        let (full, _) = arm_state(&model, &pose_of(Clip::Idle, 0.3, -40.0, 0.0, 1.0));
        assert!(half.dot(finger_rest) < 0.9999 && half.dot(finger_rest) > full.dot(finger_rest));
    }

    #[test]
    fn the_vacuum_nozzle_follows_the_aimed_arm() {
        let model = model();
        for (yaw, pitch) in [(-35.0f32, 0.0f32), (0.0, 40.0), (0.0, -35.0)] {
            let nozzle = |weight: f32| {
                let pose = pose_of(Clip::Idle, 0.3, yaw, pitch, weight);
                let body = body_at(&model, &pose);
                let tool = model.tool_instance(&body, &pose, Tool::Vacuum, false).unwrap();
                (tool.transform.transform_vector3(Vec3::Z), aim_direction(&pose))
            };
            let ((aimed, target), (hanging, _)) = (nozzle(1.0), nozzle(0.0));
            let (a, b) = (angle_deg(aimed, target), angle_deg(hanging, target));
            assert!(a < b && a < 40.0, "yaw {yaw} pitch {pitch}: nozzle {a:.1} deg off target (hanging: {b:.1})");
        }
    }

    #[test]
    fn leg_turn_rotates_the_legs_about_the_hips_and_leaves_the_upper_body() {
        let model = model();
        let asset = model.body.clone();
        let clip = Some(model.clip_index(Clip::Run));
        let pose_at = |yaw_deg: f32| {
            let mut pose = pose_of(Clip::Run, 0.2, 0.0, 0.0, 0.0);
            pose.leg_yaw = yaw_deg.to_radians();
            asset.pose_with(clip, 0.2, true, Some(&model.body_tweak(&pose)))
        };
        let plain = pose_at(0.0);
        let node = |n: &str| asset.node_index(n).unwrap();
        let lengths = |m: Mat4| [m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length()];
        for yaw in [-135.0f32, -90.0, -45.0, 45.0, 90.0, 180.0] {
            let turned = pose_at(yaw);
            // Feet face the new direction (the foot bone's forward turns by yaw about the vertical).
            for foot in ["foot.l", "foot.r"] {
                let (a, b) = (plain[node(foot)].transform_vector3(Vec3::Z), turned[node(foot)].transform_vector3(Vec3::Z));
                let (a, b) = (Vec3::new(a.x, 0.0, a.z).normalize(), Vec3::new(b.x, 0.0, b.z).normalize());
                let signed = a.cross(b).y.atan2(a.dot(b)).to_degrees();
                let diff = (signed - yaw + 180.0).rem_euclid(360.0) - 180.0;
                assert!(diff.abs() < 3.0, "{foot} turned {signed}, wanted {yaw}");
            }
            // Torso, head and hands do not move.
            for n in ["root.x", "neck.x", "head.x", "hand.l", "hand.r", "shoulder.l", "arm_stretch.r"] {
                assert!(plain[node(n)].w_axis.truncate().distance(turned[node(n)].w_axis.truncate()) < 1e-5, "{n} moved");
                assert!(plain[node(n)].x_axis.truncate().distance(turned[node(n)].x_axis.truncate()) < 1e-5, "{n} rotated");
            }
            // No bone scale changes anywhere.
            for n in 0..plain.len() {
                let (a, b) = (lengths(plain[n]), lengths(turned[n]));
                for k in 0..3 {
                    assert!((a[k] - b[k]).abs() < 1e-4 * a[k].max(1e-3), "node {n} scale changed");
                }
            }
        }
    }

    #[test]
    fn tool_clips_drive_the_upper_body_only_and_the_legs_follow_their_own_clip() {
        let model = model();
        let asset = model.body.clone();
        let node = |n: &str| asset.node_index(n).unwrap();
        let legs = ["thigh_stretch.l", "leg_stretch.l", "foot.l", "foot.r", "leg_stretch.r", "toes_01.r"];
        let upper = ["arm_stretch.r", "forearm_stretch.l", "hand.r", "hand.l"];
        let run = Some(model.clip_index(Clip::Run));
        for clip in [Clip::DrillWork, Clip::ShovelIdle, Clip::ShovelRun] {
            let mut pose = pose_of(clip, 0.35, 0.0, 0.0, 0.0);
            pose.leg_clip = Clip::Run;
            pose.leg_time = 0.6;
            let looping = clip != Clip::ShovelDig;
            let got = asset.pose_with(Some(model.clip_index(clip)), pose.time, looping, Some(&model.body_tweak(&pose)));
            let run_pose = asset.pose_with(run, 0.6, true, None);
            let action = asset.pose_with(Some(model.clip_index(clip)), pose.time, looping, None);
            // Bones are compared relative to the hip root, which keeps the action clip's motion.
            let rel = |p: &[Mat4], n: &str| p[node("root.x")].inverse() * p[node(n)];
            if clip == Clip::ShovelDig {
                // The dig pose is straightened: the leg chain is upright like the run pose's, the
                // arms are re-aimed at the hands' places, so only the legs' shape is compared.
                let thigh = |p: &[Mat4], n: &str| p[node("thigh_stretch.l")].inverse() * p[node(n)];
                for n in legs {
                    assert!(thigh(&got, n).abs_diff_eq(thigh(&run_pose, n), 1e-3), "{clip:?}: {n} is not in the run pose");
                }
                continue;
            }
            for n in legs {
                assert!(rel(&got, n).abs_diff_eq(rel(&run_pose, n), 1e-3), "{clip:?}: {n} is not in the run pose");
            }
            for n in upper {
                assert!(got[node(n)].abs_diff_eq(action[node(n)], 1e-4), "{clip:?}: {n} is not in the action pose");
            }
        }
        // Standing on the ground: legs in the idle clip.
        let mut pose = pose_of(Clip::Idle, 0.4, 0.0, 0.0, 0.0);
        pose.leg_time = 0.4;
        let got = asset.pose_with(Some(model.clip_index(Clip::Idle)), 0.4, true, Some(&model.body_tweak(&pose)));
        let idle = asset.pose(Some(model.clip_index(Clip::Idle)), 0.4, true);
        for n in legs {
            assert!(got[node(n)].abs_diff_eq(idle[node(n)], 1e-4), "{n} not idle");
        }
        // Bone scale stays as authored under the mask and a leg turn.
        pose.leg_yaw = 90f32.to_radians();
        let plain = asset.pose_with(Some(model.clip_index(Clip::ShovelDig)), 0.3, false, None);
        let turned = asset.pose_with(Some(model.clip_index(Clip::ShovelDig)), 0.3, false, Some(&model.body_tweak(&pose)));
        let lengths = |m: Mat4| [m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length()];
        for n in upper {
            let (a, b) = (lengths(plain[node(n)]), lengths(turned[node(n)]));
            assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-4 * a[k].max(1e-3)), "{n} scale changed");
        }
        for m in &turned {
            assert!(lengths(*m).iter().all(|x| x.is_finite() && *x > 0.0));
        }
    }

    #[test]
    fn crossfade_moves_between_two_clips() {
        let asset = asset();
        let idle = asset.animation_index(Clip::Idle.name());
        let run = asset.animation_index(Clip::Run.name()).unwrap();
        let foot = asset.node_index("foot.l").unwrap();
        let at = |w: f32| asset.pose_with(idle, 0.0, true, Some(&PoseTweak { blend: Some(ClipBlend { clip: run, time: 0.3, weight: w }), turns: vec![], ..Default::default() }))[foot].w_axis.truncate();
        assert!(at(0.0).distance(asset.pose(idle, 0.0, true)[foot].w_axis.truncate()) < 1e-5);
        assert!(at(1.0).distance(asset.pose(Some(run), 0.3, true)[foot].w_axis.truncate()) < 1e-4);
        assert!(at(0.0).distance(at(1.0)) > 1e-3, "clips should differ at the foot");
    }

    #[test]
    fn the_body_is_never_squashed_by_crouching() {
        let frame = Frame { origin: Vec3::ZERO, right: Vec3::X, up: Vec3::Y, forward: Vec3::Z, squash: 0.6 };
        let m = PlayerModel::body_transform(&frame, Vec3::Y, Vec3::Z);
        let (x, y, z) = (m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length());
        assert!((x - y).abs() < 1e-4 && (y - z).abs() < 1e-4, "uniform scale: {x} {y} {z}");
    }
}
