//! Visual state of the player's body: where the torso faces, how far the head is turned and
//! which clip plays. It only mirrors the player's state; it never moves the player.

use glam::{Quat, Vec3};

use crate::tools::Tool;

/// Head turn limit to either side of the torso, radians (70 degrees).
pub const HEAD_YAW_MAX: f32 = 70.0 * std::f32::consts::PI / 180.0;
/// Head tilt limits, radians: 68 degrees up, 32 degrees down.
pub const HEAD_PITCH_UP: f32 = 68.0 * std::f32::consts::PI / 180.0;
pub const HEAD_PITCH_DOWN: f32 = 32.0 * std::f32::consts::PI / 180.0;
/// Torso alignment speed with the view while moving forward, radians per second (360 deg/s).
const ALIGN_RATE: f32 = std::f32::consts::TAU;
/// Horizontal speed under which the body counts as standing, m/s.
const MOVING_M_S: f32 = 0.2;
/// Ground speed at which the run clip plays at its authored rate, m/s.
const RUN_REFERENCE_M_S: f32 = 3.5;
/// Cross-fade between two clips, seconds.
const FADE_S: f32 = 0.18;
/// Vertical limits of the aimed arm, radians (70 degrees either way).
pub const AIM_PITCH_MAX: f32 = 70.0 * std::f32::consts::PI / 180.0;
/// Rate at which the aimed arm joins and leaves the aim, and follows it, 1/s.
const AIM_BLEND_RATE: f32 = 10.0;
const AIM_FOLLOW_RATE: f32 = 16.0;
/// Legs turn towards the movement direction at this exponential rate (1/s) but never faster
/// than `LEG_TURN_MAX` (rad/s, about 690 deg/s): quick, without a teleport.
const LEG_FOLLOW_RATE: f32 = 18.0;
const LEG_TURN_MAX: f32 = 12.0;
/// Torso turn speed towards the movement direction in the orbit camera, radians per second (540 deg/s).
const ORBIT_TURN_RATE: f32 = 3.0 * std::f32::consts::PI;

/// Clips of the body model, by their names in the asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clip {
    Idle,
    Run,
    ShovelIdle,
    ShovelRun,
    ShovelDig,
    DrillWork,
}

impl Clip {
    pub const ALL: [Clip; 6] = [Clip::Idle, Clip::Run, Clip::ShovelIdle, Clip::ShovelRun, Clip::ShovelDig, Clip::DrillWork];

    pub fn name(self) -> &'static str {
        match self {
            Clip::Idle => "Idle_Pricol",
            Clip::Run => "Anim_Run_Full",
            Clip::ShovelIdle => "Anim_Lopata_Idle",
            Clip::ShovelRun => "Anim_Lopata_Run",
            Clip::ShovelDig => "Anim_Lopata_Kopka",
            Clip::DrillWork => "Anim_Drill_Work",
        }
    }
}

/// What the rig reads from the game each tick.
#[derive(Clone, Copy, Debug)]
pub struct RigInput {
    /// Unit view direction projected on the ground plane.
    pub heading: Vec3,
    pub up: Vec3,
    /// Ground-plane velocity, m/s.
    pub velocity: Vec3,
    pub grounded: bool,
    /// View pitch, radians, positive looking up.
    pub pitch: f32,
    pub tool: Tool,
    /// Progress 0..1 of a swing or scoop in progress.
    pub swing: Option<f32>,
    pub working: bool,
    /// The right arm should point along the view (vacuum in use).
    pub aiming: bool,
    /// Orbit camera: the torso ignores the view and turns to face the movement instead.
    pub orbit: bool,
    pub dt: f32,
}

#[derive(Clone, Copy, Debug)]
struct Playing {
    clip: Clip,
    time: f32,
}

/// Result handed to the model: facing, head angles and clip state.
#[derive(Clone, Copy, Debug)]
pub struct BodyPose {
    /// Unit torso direction on the ground plane.
    pub torso: Vec3,
    /// Head yaw to the character's left of the torso, radians, within the limit.
    pub head_yaw: f32,
    /// Head pitch, radians, positive looking up, within the limits.
    pub head_pitch: f32,
    pub clip: Clip,
    /// Seconds into the clip.
    pub time: f32,
    /// Outgoing clip, its time and the share it still contributes.
    pub fade: Option<(Clip, f32, f32)>,
    /// Smoothed direction the aimed arm points at, relative to the torso: yaw to the character's
    /// left and pitch up, radians, within the limits.
    pub aim_yaw: f32,
    pub aim_pitch: f32,
    /// 0 = arm follows the clip, 1 = arm points at the aim.
    pub aim_weight: f32,
    /// Yaw of the legs and pelvis to the character's left of the torso, radians in (-pi, pi]:
    /// the direction of movement. The run clip always plays forward relative to the legs.
    pub leg_yaw: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct BodyRig {
    torso: Vec3,
    main: Playing,
    previous: Option<(Playing, f32)>,
    head_yaw: f32,
    head_pitch: f32,
    aim_yaw: f32,
    aim_pitch: f32,
    aim_weight: f32,
    leg_yaw: f32,
}

/// Signed angle from `from` to `to` about `up`, positive to the left.
fn signed_angle(from: Vec3, to: Vec3, up: Vec3) -> f32 {
    let left = up.cross(from);
    to.dot(left).atan2(to.dot(from))
}

fn turn(v: Vec3, up: Vec3, angle: f32) -> Vec3 {
    (Quat::from_axis_angle(up, angle) * v).normalize_or(v)
}

impl BodyRig {
    pub fn new(heading: Vec3) -> Self {
        Self { torso: heading, main: Playing { clip: Clip::Idle, time: 0.0 }, previous: None, head_yaw: 0.0, head_pitch: 0.0, aim_yaw: 0.0, aim_pitch: 0.0, aim_weight: 0.0, leg_yaw: 0.0 }
    }

    /// A body standing still and facing `heading`, for scenes that have no rig of their own.
    pub fn standing(heading: Vec3, pitch: f32, up: Vec3) -> BodyPose {
        let mut rig = Self::new(heading);
        rig.update(&RigInput {
            heading, up, velocity: Vec3::ZERO, grounded: true, pitch, tool: Tool::Empty, swing: None, working: false, aiming: false, orbit: false, dt: 0.0,
        });
        rig.pose()
    }

    pub fn update(&mut self, i: &RigInput) {
        let heading = (i.heading - i.up * i.heading.dot(i.up)).normalize_or(self.torso);
        self.torso = (self.torso - i.up * self.torso.dot(i.up)).normalize_or(heading);
        let ground = i.velocity - i.up * i.velocity.dot(i.up);
        let speed = ground.length();
        let moving = speed > MOVING_M_S;
        let dir = if moving { ground / speed } else { Vec3::ZERO };

        // Moving forward lines the torso up with the view; sideways and backwards it keeps its own
        // facing until the head would pass its limit.
        if i.orbit {
            // The view is the camera's business: the torso only turns to face the movement, at a
            // bounded rate, and keeps its facing while standing. The head looks within its limit.
            if moving {
                let step = ORBIT_TURN_RATE * i.dt;
                self.torso = turn(self.torso, i.up, signed_angle(self.torso, dir, i.up).clamp(-step, step));
            }
        } else {
            if moving && dir.dot(heading) > 0.5 {
                let angle = signed_angle(self.torso, heading, i.up);
                let step = ALIGN_RATE * i.dt;
                self.torso = turn(self.torso, i.up, angle.clamp(-step, step));
            }
            let rel = signed_angle(self.torso, heading, i.up);
            if rel.abs() > HEAD_YAW_MAX {
                self.torso = turn(self.torso, i.up, rel - HEAD_YAW_MAX * rel.signum());
            }
        }
        self.head_yaw = signed_angle(self.torso, heading, i.up).clamp(-HEAD_YAW_MAX, HEAD_YAW_MAX);
        self.head_pitch = i.pitch.clamp(-HEAD_PITCH_DOWN, HEAD_PITCH_UP);

        // Legs face where the body goes, whatever the torso does. Wrapping the difference sends
        // them the short way round; an exactly opposite target continues in the current sense.
        let target = if moving { signed_angle(self.torso, dir, i.up) } else { 0.0 };
        let mut delta = (target - self.leg_yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        if delta < -std::f32::consts::PI + 1e-3 && self.leg_yaw >= 0.0 {
            delta += std::f32::consts::TAU;
        }
        let limit = LEG_TURN_MAX * i.dt;
        self.leg_yaw += (delta * (1.0 - (-LEG_FOLLOW_RATE * i.dt).exp())).clamp(-limit, limit);
        self.leg_yaw = (self.leg_yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;

        // The aimed arm eases in and out; its direction is smoothed on its own so the hand does
        // not snap with every mouse flick. A fresh aim starts from the current view.
        let target_pitch = i.pitch.clamp(-AIM_PITCH_MAX, AIM_PITCH_MAX);
        let ease = |rate: f32| 1.0 - (-rate * i.dt).exp();
        if i.aiming && self.aim_weight < 0.01 {
            (self.aim_yaw, self.aim_pitch) = (self.head_yaw, target_pitch);
        }
        self.aim_weight += (f32::from(u8::from(i.aiming)) - self.aim_weight) * ease(AIM_BLEND_RATE);
        if self.aim_weight < 0.001 && !i.aiming {
            self.aim_weight = 0.0;
        }
        self.aim_yaw += (self.head_yaw - self.aim_yaw) * ease(AIM_FOLLOW_RATE);
        self.aim_pitch += (target_pitch - self.aim_pitch) * ease(AIM_FOLLOW_RATE);

        let want = Self::choose(i, moving);
        if want != self.main.clip {
            self.previous = Some((self.main, FADE_S));
            self.main = Playing { clip: want, time: 0.0 };
        }
        // Playback follows the real speed; the legs turn to face the movement instead of reversing.
        let rate = match want {
            // Airborne: freeze the stride mid-step instead of running on the spot.
            Clip::Run | Clip::ShovelRun if !i.grounded => 0.0,
            Clip::Run | Clip::ShovelRun => {
                (speed / RUN_REFERENCE_M_S).clamp(0.35, 1.7)
            }
            _ => 1.0,
        };
        self.main.time = match (want, i.swing) {
            (Clip::ShovelDig, Some(phase)) => phase * 1.0,
            _ => self.main.time + i.dt * rate,
        };
        if let Some((mut old, left)) = self.previous {
            old.time += i.dt;
            let left = left - i.dt;
            self.previous = (left > 0.0).then_some((old, left));
        }
    }

    fn choose(i: &RigInput, moving: bool) -> Clip {
        // Idle clips are for standing on the ground only; in the air the stride clip is held still.
        let run = (moving && i.grounded) || !i.grounded;
        match i.tool {
            Tool::Shovel if i.swing.is_some() => Clip::ShovelDig,
            Tool::Shovel if run => Clip::ShovelRun,
            Tool::Shovel => Clip::ShovelIdle,
            Tool::HandDrill if i.working => Clip::DrillWork,
            _ if run => Clip::Run,
            _ => Clip::Idle,
        }
    }

    pub fn pose(&self) -> BodyPose {
        BodyPose {
            torso: self.torso,
            head_yaw: self.head_yaw,
            head_pitch: self.head_pitch,
            clip: self.main.clip,
            time: self.main.time,
            fade: self.previous.map(|(p, left)| (p.clip, p.time, (left / FADE_S).clamp(0.0, 1.0))),
            aim_yaw: self.aim_yaw,
            aim_pitch: self.aim_pitch,
            aim_weight: self.aim_weight,
            leg_yaw: self.leg_yaw,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(heading: Vec3, velocity: Vec3) -> RigInput {
        RigInput {
            heading, up: Vec3::Y, velocity, grounded: true, pitch: 0.0, tool: Tool::Empty, swing: None, working: false, aiming: false, orbit: false, dt: 1.0 / 60.0,
        }
    }

    fn at(deg: f32) -> Vec3 {
        Quat::from_rotation_y(deg.to_radians()) * Vec3::Z
    }

    #[test]
    fn head_follows_the_view_inside_the_limit_while_the_torso_stays() {
        let mut rig = BodyRig::new(Vec3::Z);
        rig.update(&input(at(40.0), Vec3::ZERO));
        let pose = rig.pose();
        assert!((pose.head_yaw.to_degrees() - 40.0).abs() < 0.01);
        assert!(pose.torso.dot(Vec3::Z) > 0.9999);
    }

    #[test]
    fn torso_follows_when_the_head_passes_seventy_degrees() {
        let mut rig = BodyRig::new(Vec3::Z);
        rig.update(&input(at(-120.0), Vec3::ZERO));
        let pose = rig.pose();
        assert!((pose.head_yaw.to_degrees() + 70.0).abs() < 0.01);
        assert!((signed_angle(Vec3::Z, pose.torso, Vec3::Y).to_degrees() + 50.0).abs() < 0.01);
    }

    #[test]
    fn head_pitch_is_clamped() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::ZERO);
        i.pitch = 1.5;
        rig.update(&i);
        assert!((rig.pose().head_pitch.to_degrees() - 68.0).abs() < 0.01);
        i.pitch = -1.5;
        rig.update(&i);
        assert!((rig.pose().head_pitch.to_degrees() + 32.0).abs() < 0.01);
    }

    #[test]
    fn walking_forward_aligns_the_torso_at_a_bounded_rate() {
        let mut rig = BodyRig::new(Vec3::Z);
        let view = at(60.0);
        rig.update(&input(view, view * 3.0));
        let step = signed_angle(Vec3::Z, rig.pose().torso, Vec3::Y).to_degrees();
        assert!((step - 6.0).abs() < 0.01, "one tick at 360 deg/s turns 6 degrees, got {step}");
        for _ in 0..30 {
            rig.update(&input(view, view * 3.0));
        }
        assert!(rig.pose().torso.dot(view) > 0.9999);
        assert!(rig.pose().head_yaw.abs() < 0.001);
    }

    #[test]
    fn strafing_keeps_the_torso_facing() {
        let mut rig = BodyRig::new(Vec3::Z);
        rig.update(&input(Vec3::Z, Vec3::X * 2.0));
        assert!(rig.pose().torso.dot(Vec3::Z) > 0.9999);
    }

    #[test]
    fn clips_follow_state_and_fade_between_them() {
        let mut rig = BodyRig::new(Vec3::Z);
        rig.update(&input(Vec3::Z, Vec3::ZERO));
        assert_eq!(rig.pose().clip, Clip::Idle);
        rig.update(&input(Vec3::Z, Vec3::Z * 3.0));
        let pose = rig.pose();
        assert_eq!(pose.clip, Clip::Run);
        assert_eq!(pose.fade.map(|f| f.0), Some(Clip::Idle));
        let mut i = input(Vec3::Z, Vec3::ZERO);
        i.tool = Tool::Shovel;
        i.swing = Some(0.5);
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::ShovelDig);
        assert!((rig.pose().time - 0.5).abs() < 1e-5);
        i.tool = Tool::HandDrill;
        i.swing = None;
        i.working = true;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::DrillWork);
    }

    #[test]
    fn idle_plays_only_on_the_ground() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::ZERO);
        i.grounded = false;
        for tool in [Tool::Empty, Tool::Shovel, Tool::Vacuum, Tool::Pickaxe, Tool::HandDrill] {
            i.tool = tool;
            rig.update(&i);
            assert!(!matches!(rig.pose().clip, Clip::Idle | Clip::ShovelIdle), "{tool:?} idles in the air");
        }
        i.tool = Tool::Empty;
        rig.update(&i);
        let t = rig.pose().time;
        rig.update(&i);
        assert_eq!(rig.pose().time, t, "the airborne pose is held");
        i.grounded = true;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::Idle);
    }

    #[test]
    fn the_aimed_arm_eases_in_follows_the_view_and_stays_within_limits() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(at(30.0), Vec3::ZERO);
        i.aiming = true;
        i.pitch = 1.5;
        rig.update(&i);
        let first = rig.pose();
        assert!(first.aim_weight > 0.0 && first.aim_weight < 0.5, "eases in, got {}", first.aim_weight);
        assert!((first.aim_yaw.to_degrees() - 30.0).abs() < 0.5, "starts at the view");
        for _ in 0..120 {
            rig.update(&i);
        }
        let pose = rig.pose();
        assert!(pose.aim_weight > 0.99);
        assert!(pose.aim_pitch <= AIM_PITCH_MAX + 1e-4 && (pose.aim_pitch - AIM_PITCH_MAX).abs() < 0.01);
        i.pitch = -1.5;
        rig.update(&i);
        assert!(rig.pose().aim_pitch < pose.aim_pitch && rig.pose().aim_pitch > -AIM_PITCH_MAX, "smoothed, not snapped");
        i.aiming = false;
        for _ in 0..240 {
            rig.update(&i);
        }
        assert_eq!(rig.pose().aim_weight, 0.0);
    }

    /// Runs the rig for `ticks` frames and returns the leg yaw in degrees.
    fn legs_after(rig: &mut BodyRig, heading: Vec3, velocity: Vec3, ticks: usize) -> f32 {
        for _ in 0..ticks {
            rig.update(&input(heading, velocity));
        }
        rig.pose().leg_yaw.to_degrees()
    }

    #[test]
    fn legs_face_the_movement_while_the_upper_body_keeps_its_rules() {
        // Screen/character left is +yaw: Z forward, +X left.
        for (velocity, expected) in [
            (Vec3::Z * 3.0, 0.0), (Vec3::X * 3.0, 90.0), (-Vec3::X * 3.0, -90.0),
            ((Vec3::Z + Vec3::X).normalize() * 3.0, 45.0), ((Vec3::Z - Vec3::X).normalize() * 3.0, -45.0),
            ((-Vec3::Z + Vec3::X).normalize() * 3.0, 135.0), (-Vec3::Z * 3.0, 180.0),
        ] {
            let mut rig = BodyRig::new(Vec3::Z);
            let yaw = legs_after(&mut rig, Vec3::Z, velocity, 60);
            let diff = (yaw - expected + 180.0).rem_euclid(360.0) - 180.0;
            assert!(diff.abs() < 1.0, "velocity {velocity:?}: legs at {yaw}, expected {expected}");
            let pose = rig.pose();
            if velocity.dot(Vec3::Z) <= 0.0 {
                assert!(pose.torso.dot(Vec3::Z) > 0.9999, "the torso keeps its facing");
            }
            assert!(pose.head_yaw.abs() < 1e-4, "the head still follows the view");
            assert_eq!(pose.clip, Clip::Run);
            assert!(pose.time > 0.0, "the stride plays forward");
        }
    }

    #[test]
    fn legs_turn_smoothly_the_short_way_and_return_when_standing() {
        let mut rig = BodyRig::new(Vec3::Z);
        legs_after(&mut rig, Vec3::Z, Vec3::Z * 3.0, 30);
        let mut previous = rig.pose().leg_yaw;
        let step_limit = LEG_TURN_MAX / 60.0 + 1e-4;
        let mut crossed_side = None;
        // Forward, then straight back: no jump above the limit, and the turn goes through one side only.
        for _ in 0..60 {
            rig.update(&input(Vec3::Z, -Vec3::Z * 3.0));
            let now = rig.pose().leg_yaw;
            let mut d = now - previous;
            if d > std::f32::consts::PI { d -= std::f32::consts::TAU; }
            if d < -std::f32::consts::PI { d += std::f32::consts::TAU; }
            assert!(d.abs() <= step_limit, "leg yaw jumped {} deg in one frame", d.to_degrees());
            if d.abs() > 1e-5 {
                let sign = d.signum();
                assert!(*crossed_side.get_or_insert(sign) == sign, "legs twisted back and forth");
            }
            previous = now;
        }
        assert!((previous.abs().to_degrees() - 180.0).abs() < 1.0);
        // Standing still: legs return to the torso without crossing 180 the long way.
        let yaw = legs_after(&mut rig, Vec3::Z, Vec3::ZERO, 90);
        assert!(yaw.abs() < 0.5, "legs did not return: {yaw}");
        // A strafe keeps the torso facing while the legs sit at 90 degrees.
        let mut rig = BodyRig::new(Vec3::Z);
        let yaw = legs_after(&mut rig, Vec3::Z, Vec3::X * 2.0, 60);
        assert!((yaw - 90.0).abs() < 1.0 && rig.pose().torso.dot(Vec3::Z) > 0.9999);
    }

    #[test]
    fn leg_turn_follows_the_torso_as_it_aligns() {
        // Moving forward along the view: the torso comes round, the legs stay with the movement.
        let mut rig = BodyRig::new(Vec3::Z);
        let view = at(60.0);
        for _ in 0..40 {
            rig.update(&input(view, view * 3.0));
        }
        assert!(rig.pose().leg_yaw.abs() < 0.01_f32.max(1e-2));
    }

    #[test]
    fn orbit_torso_turns_to_the_movement_and_ignores_the_camera() {
        let step_limit = ORBIT_TURN_RATE / 60.0 + 1e-4;
        for camera_yaw in [0.0f32, 90.0, 180.0, -50.0] {
            // W/A/S/D relative to the camera: forward, left (+90), back, right (-90).
            for (key_yaw, name) in [(0.0f32, "W"), (90.0, "A"), (180.0, "S"), (-90.0, "D")] {
                let mut rig = BodyRig::new(Vec3::Z);
                let view = at(camera_yaw);
                let velocity = at(camera_yaw + key_yaw) * 3.0;
                let mut previous = rig.pose().torso;
                for _ in 0..60 {
                    let mut i = input(view, velocity);
                    i.orbit = true;
                    rig.update(&i);
                    let now = rig.pose().torso;
                    let turned = signed_angle(previous, now, Vec3::Y).abs();
                    assert!(turned <= step_limit, "{name}: turned {} deg in one frame", turned.to_degrees());
                    previous = now;
                }
                let want = at(camera_yaw + key_yaw);
                assert!(rig.pose().torso.dot(want) > 0.9999, "camera {camera_yaw} {name}: torso {:?}, wanted {want:?}", rig.pose().torso);
                assert!(rig.pose().head_yaw.abs() <= HEAD_YAW_MAX + 1e-4);
            }
        }
    }

    #[test]
    fn orbit_torso_keeps_its_facing_without_movement_and_while_the_camera_turns() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(at(30.0), at(30.0) * 3.0);
        i.orbit = true;
        for _ in 0..60 {
            rig.update(&i);
        }
        let facing = rig.pose().torso;
        i.velocity = Vec3::ZERO;
        for deg in [60.0f32, 150.0, -120.0, 10.0] {
            i.heading = at(deg);
            for _ in 0..30 {
                rig.update(&i);
            }
            assert!(rig.pose().torso.dot(facing) > 0.999_999, "camera yaw {deg} turned the character");
            assert!(rig.pose().head_yaw.abs() <= HEAD_YAW_MAX + 1e-4, "head within its limit");
        }
    }
}
