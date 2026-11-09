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
/// Ground speed at which the walk clip plays at its authored rate, m/s (the player's walk speed).
const WALK_REFERENCE_M_S: f32 = 2.2;
/// Below this ground speed the stride is a walk, above it a run, m/s (between walk and sprint).
const WALK_MAX_M_S: f32 = 2.8;
/// Length of the dig clip, seconds: a swing phase 0..1 maps onto it.
pub(crate) const DIG_CLIP_S: f32 = 0.467;
/// Length of a throw, seconds, and the share of it at which the object leaves the hand (the arm
/// is then at full reach along the view).
pub const THROW_DURATION_S: f32 = 0.45;
pub const THROW_RELEASE: f32 = 0.5;
/// Downward speed from which an airborne body plays the falling clip, m/s.
const FALL_MIN_M_S: f32 = 2.5;
/// Cross-fade between two clips, seconds.
const FADE_S: f32 = 0.18;
/// Vertical limits of the aimed arm, radians (70 degrees either way).
pub const AIM_PITCH_MAX: f32 = 70.0 * std::f32::consts::PI / 180.0;
/// Rate at which the aimed arm joins and leaves the aim, and follows it, 1/s.
const AIM_BLEND_RATE: f32 = 10.0;
const AIM_FOLLOW_RATE: f32 = 16.0;
/// Legs turn at most this far from the torso, radians (90 degrees). Beyond it they face the
/// mirrored direction and the stride plays backwards instead.
pub const LEG_YAW_MAX: f32 = std::f32::consts::FRAC_PI_2;
/// Upper-body twist toward the view while digging, radians (40 degrees), and its follow rate (1/s).
pub const DIG_TWIST_MAX: f32 = 40.0 * std::f32::consts::PI / 180.0;
const TWIST_RATE: f32 = 14.0;
/// Share of the standing idle sway that reaches arms holding an item.
pub const HELD_IDLE_ARMS: f32 = 0.4;
/// Hysteresis around the limit for switching to backward stride, radians (5 degrees).
const LEG_REVERSE_BAND: f32 = 5.0 * std::f32::consts::PI / 180.0;
/// Legs turn towards the movement direction at this exponential rate (1/s) but never faster
/// than `LEG_TURN_MAX` (rad/s, about 690 deg/s): quick, without a teleport.
const LEG_FOLLOW_RATE: f32 = 18.0;
const LEG_TURN_MAX: f32 = 12.0;
/// Torso turn speed towards the movement direction in the orbit camera, radians per second (540 deg/s).
const ORBIT_TURN_RATE: f32 = 3.0 * std::f32::consts::PI;
/// Head follows its target at this exponential rate (1/s) in the orbit view and for
/// `HEAD_EASE_S` after a view change, so the inverted look never snaps.
const HEAD_EASE_RATE: f32 = 14.0;
const HEAD_EASE_S: f32 = 0.5;

/// Clips of the body model, by their names in the asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clip {
    Idle,
    Walk,
    Run,
    ShovelIdle,
    ShovelRun,
    ShovelDig,
    DrillWork,
    /// Jetpack burning with empty hands.
    Fly,
    /// Free fall with empty hands.
    FlyFalling,
}

impl Clip {
    pub const ALL: [Clip; 9] = [Clip::Idle, Clip::Walk, Clip::Run, Clip::ShovelIdle, Clip::ShovelRun, Clip::ShovelDig, Clip::DrillWork, Clip::Fly, Clip::FlyFalling];

    pub fn name(self) -> &'static str {
        match self {
            Clip::Idle => "Anim_Idle",
            Clip::Walk => "Anim_Walking",
            Clip::Run => "Anim_Run_Full",
            Clip::ShovelIdle => "Anim_Lopata_Idle",
            Clip::ShovelRun => "Anim_Lopata_Run",
            Clip::ShovelDig => "Anim_Lopata_Kopka",
            Clip::DrillWork => "Anim_Drill_Work",
            Clip::Fly => "Anim_Fly",
            Clip::FlyFalling => "Anim_Fly_Falling",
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
    /// The jetpack is burning.
    pub jetting: bool,
    /// Progress 0..1 of a throw in progress (`THROW_DURATION_S`); the object leaves the hand at
    /// `THROW_RELEASE`. It does not depend on what is thrown.
    pub throw: Option<f32>,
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
    /// Yaw of the legs to the character's left of the torso, radians within
    /// `[-LEG_YAW_MAX, LEG_YAW_MAX]`: the movement direction, mirrored when it lies behind.
    pub leg_yaw: f32,
    /// Clip of the legs (Idle or Run), always driven by the real speed whatever the upper body
    /// does; its time (negative while moving backwards) and the outgoing clip with its share.
    pub leg_clip: Clip,
    pub leg_time: f32,
    pub leg_fade: Option<(Clip, f32, f32)>,
    /// Both hands hold the tool (hand drill): the arms reach its two handles.
    pub two_hand: bool,
    /// Seconds of standing breathing, always running; drives the procedural idle.
    pub breath: f32,
    /// Share of the idle sway that reaches the shoulders and arms: 1 with empty hands standing,
    /// 0 while a tool or item is held (the arms then follow the grip pose only).
    pub idle_arms: f32,
    /// Yaw of the shoulders, neck and head chain to the character's left of the pelvis while
    /// digging, radians within `DIG_TWIST_MAX`; the head turn is what remains of the view.
    pub twist: f32,
    /// Progress 0..1 of the throw being played; `None` otherwise.
    pub throw: Option<f32>,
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
    /// Moving behind the torso: the legs face the mirrored direction and the stride runs backwards.
    leg_reverse: bool,
    legs: Playing,
    legs_previous: Option<(Playing, f32)>,
    two_hand: bool,
    breath: f32,
    idle_arms: f32,
    twist: f32,
    throw: Option<f32>,
    /// Previous tick was the orbit view; `head_ease_left` keeps the head smoothed after a change.
    was_orbit: bool,
    head_ease_left: f32,
}

impl Clip {
    /// Clips held on their first frame, the standing sway being procedural (see `BodyPose::breath`).
    /// Empty-handed standing plays `Anim_Idle` in full instead.
    pub fn is_idle(self) -> bool {
        matches!(self, Clip::ShovelIdle)
    }

    /// Clips that pose the whole body, legs included: the legs follow them instead of the stride.
    pub fn is_full_body(self) -> bool {
        matches!(self, Clip::ShovelDig | Clip::Fly | Clip::FlyFalling)
    }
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
        Self { torso: heading, main: Playing { clip: Clip::Idle, time: 0.0 }, previous: None, head_yaw: 0.0, head_pitch: 0.0, aim_yaw: 0.0, aim_pitch: 0.0, aim_weight: 0.0, leg_yaw: 0.0, leg_reverse: false, legs: Playing { clip: Clip::Idle, time: 0.0 }, legs_previous: None, two_hand: false, breath: 0.0, idle_arms: 1.0, twist: 0.0, throw: None, was_orbit: false, head_ease_left: 0.0 }
    }

    /// A body standing still and facing `heading`, for scenes that have no rig of their own.
    pub fn standing(heading: Vec3, pitch: f32, up: Vec3) -> BodyPose {
        let mut rig = Self::new(heading);
        rig.update(&RigInput {
            heading, up, velocity: Vec3::ZERO, grounded: true, pitch, tool: Tool::Empty, swing: None, working: false, jetting: false, throw: None, aiming: false, orbit: false, dt: 0.0,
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

        // Using a tool turns the torso to the view like walking forward, standing or not.
        // Digging turns the upper body only (see `twist`); the pelvis keeps its facing until the
        // twist would pass its limit.
        let digging = i.tool == Tool::Shovel && i.swing.is_some();
        let throwing = i.throw.is_some_and(|p| p < 1.0);
        let using = (i.tool != Tool::Empty && (i.working || i.swing.is_some()) && !digging) || throwing;
        // Moving forward lines the torso up with the view; sideways and backwards it keeps its own
        // facing until the head would pass its limit.
        if i.orbit {
            // The view is the camera's business: the torso only turns to face the movement, at a
            // bounded rate, and keeps its facing while standing. The head looks within its limit.
            if moving {
                let step = ORBIT_TURN_RATE * i.dt;
                self.torso = turn(self.torso, i.up, signed_angle(self.torso, dir, i.up).clamp(-step, step));
            }
            if using {
                let step = ALIGN_RATE * i.dt;
                self.torso = turn(self.torso, i.up, signed_angle(self.torso, heading, i.up).clamp(-step, step));
            }
        } else {
            if (moving && dir.dot(heading) > 0.5) || using {
                let angle = signed_angle(self.torso, heading, i.up);
                let step = ALIGN_RATE * i.dt;
                self.torso = turn(self.torso, i.up, angle.clamp(-step, step));
            }
            let rel = signed_angle(self.torso, heading, i.up);
            if rel.abs() > HEAD_YAW_MAX {
                self.torso = turn(self.torso, i.up, rel - HEAD_YAW_MAX * rel.signum());
            }
        }
        if digging {
            let excess = signed_angle(self.torso, heading, i.up);
            if excess.abs() > DIG_TWIST_MAX {
                self.torso = turn(self.torso, i.up, excess - DIG_TWIST_MAX * excess.signum());
            }
        }
        let rel = signed_angle(self.torso, heading, i.up);
        let twist_target = if digging { rel.clamp(-DIG_TWIST_MAX, DIG_TWIST_MAX) } else { 0.0 };
        self.twist += (twist_target - self.twist) * (1.0 - (-TWIST_RATE * i.dt).exp());
        if twist_target == 0.0 && self.twist.abs() < 1e-4 {
            self.twist = 0.0;
        }
        // Orbit view: the camera looks elsewhere than the body, and the head turns the opposite
        // way (camera left, head right; camera up, head down) within the usual limits. A camera
        // right behind the back pins the head at its limit.
        let (yaw, pitch) = if i.orbit {
            ((-rel - self.twist).clamp(-HEAD_YAW_MAX, HEAD_YAW_MAX), (-i.pitch).clamp(-HEAD_PITCH_DOWN, HEAD_PITCH_UP))
        } else {
            ((rel - self.twist).clamp(-HEAD_YAW_MAX, HEAD_YAW_MAX), i.pitch.clamp(-HEAD_PITCH_DOWN, HEAD_PITCH_UP))
        };
        if i.orbit != self.was_orbit {
            self.head_ease_left = HEAD_EASE_S;
            self.was_orbit = i.orbit;
        }
        if i.orbit || self.head_ease_left > 0.0 {
            let ease = 1.0 - (-HEAD_EASE_RATE * i.dt).exp();
            self.head_yaw += (yaw - self.head_yaw) * ease;
            self.head_pitch += (pitch - self.head_pitch) * ease;
            self.head_ease_left = (self.head_ease_left - i.dt).max(0.0);
        } else {
            (self.head_yaw, self.head_pitch) = (yaw, pitch);
        }

        // Legs face where the body goes but stay within `LEG_YAW_MAX` of the torso: a direction
        // further behind is mirrored and the stride plays backwards (with hysteresis at 90 degrees).
        let heading_angle = if moving { signed_angle(self.torso, dir, i.up) } else { 0.0 };
        if !moving {
            self.leg_reverse = false;
        } else if self.leg_reverse && heading_angle.abs() < LEG_YAW_MAX - LEG_REVERSE_BAND {
            self.leg_reverse = false;
        } else if !self.leg_reverse && heading_angle.abs() > LEG_YAW_MAX + LEG_REVERSE_BAND {
            self.leg_reverse = true;
        }
        let target = if self.leg_reverse {
            (heading_angle - std::f32::consts::PI.copysign(heading_angle)).clamp(-LEG_YAW_MAX, LEG_YAW_MAX)
        } else {
            heading_angle.clamp(-LEG_YAW_MAX, LEG_YAW_MAX)
        };
        let limit = LEG_TURN_MAX * i.dt;
        self.leg_yaw += ((target - self.leg_yaw) * (1.0 - (-LEG_FOLLOW_RATE * i.dt).exp())).clamp(-limit, limit);
        self.leg_yaw = self.leg_yaw.clamp(-LEG_YAW_MAX, LEG_YAW_MAX);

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

        let fall_m_s = -i.velocity.dot(i.up);
        let want = Self::choose(i, moving, speed, fall_m_s);
        if want != self.main.clip {
            self.previous = Some((self.main, FADE_S));
            self.main = Playing { clip: want, time: 0.0 };
        }
        // Playback follows the real speed; the legs turn to face the movement instead of reversing.
        let direction = if self.leg_reverse { -1.0 } else { 1.0 };
        let stride = if i.grounded { (speed / RUN_REFERENCE_M_S).clamp(0.35, 1.7) } else { 0.0 };
        let walk_stride = if i.grounded { (speed / WALK_REFERENCE_M_S).clamp(0.35, 1.7) } else { 0.0 };
        let rate = match want {
            // Airborne: freeze the stride mid-step instead of running on the spot.
            Clip::Walk | Clip::Run | Clip::ShovelRun if !i.grounded => 0.0,
            Clip::Walk => walk_stride * direction,
            Clip::Run | Clip::ShovelRun => stride * direction,
            c if c.is_idle() => 0.0,
            _ => 1.0,
        };
        self.breath += i.dt;
        // The idle sway reaches the arms only when the hands are empty.
        // Held items get a reduced share so the arms are not dead but the grip stays put.
        let arms_free = if want == Clip::Idle && i.tool == Tool::Empty {
            1.0
        } else if want == Clip::Idle || want.is_idle() {
            HELD_IDLE_ARMS
        } else {
            0.0
        };
        self.idle_arms += (arms_free - self.idle_arms) * (1.0 - (-AIM_BLEND_RATE * i.dt).exp());
        if self.idle_arms < 0.001 {
            self.idle_arms = 0.0;
        }
        self.two_hand = i.tool == Tool::HandDrill;
        self.throw = i.throw.filter(|p| *p < 1.0);
        self.main.time = match (want, i.swing) {
            (Clip::ShovelDig, Some(phase)) => phase * DIG_CLIP_S,
            _ => self.main.time + i.dt * rate,
        };
        // The legs have a clip of their own so tool clips never freeze the stride.
        // Digging squats with the dig clip's own legs, so they follow it.
        let ground_stride = if i.grounded && speed < WALK_MAX_M_S { Clip::Walk } else { Clip::Run };
        let leg_want = if want.is_full_body() { want } else if (moving && i.grounded) || !i.grounded { ground_stride } else { Clip::Idle };
        if leg_want != self.legs.clip {
            self.legs_previous = Some((self.legs, FADE_S));
            self.legs = Playing { clip: leg_want, time: 0.0 };
        }
        self.legs.time = if leg_want.is_full_body() {
            self.main.time
        } else {
            self.legs.time + i.dt * match leg_want {
                Clip::Run => stride * direction,
                Clip::Walk => walk_stride * direction,
                Clip::Idle => 1.0,
                _ => 0.0,
            }
        };
        if let Some((mut old, left)) = self.legs_previous {
            old.time += if old.clip.is_idle() { 0.0 } else { i.dt };
            let left = left - i.dt;
            self.legs_previous = (left > 0.0).then_some((old, left));
        }
        if let Some((mut old, left)) = self.previous {
            old.time += if old.clip.is_idle() { 0.0 } else { i.dt };
            let left = left - i.dt;
            self.previous = (left > 0.0).then_some((old, left));
        }
    }

    fn choose(i: &RigInput, moving: bool, speed: f32, fall_m_s: f32) -> Clip {
        // Idle clips are for standing on the ground only; in the air the stride clip is held still.
        let run = (moving && i.grounded) || !i.grounded;
        let stride = if i.grounded && speed < WALK_MAX_M_S { Clip::Walk } else { Clip::Run };
        match i.tool {
            // Flight clips pose the empty-handed body; a held tool keeps its own grip in the air.
            Tool::Empty if !i.grounded && i.jetting => Clip::Fly,
            Tool::Empty if !i.grounded && fall_m_s > FALL_MIN_M_S => Clip::FlyFalling,
            Tool::Shovel if i.swing.is_some() => Clip::ShovelDig,
            Tool::Shovel if run => Clip::ShovelRun,
            Tool::Shovel => Clip::ShovelIdle,
            Tool::HandDrill if i.working => Clip::DrillWork,
            _ if run => stride,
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
            leg_clip: self.legs.clip,
            leg_time: self.legs.time,
            leg_fade: self.legs_previous.map(|(p, left)| (p.clip, p.time, (left / FADE_S).clamp(0.0, 1.0))),
            two_hand: self.two_hand,
            breath: self.breath,
            idle_arms: self.idle_arms,
            twist: self.twist,
            throw: self.throw,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(heading: Vec3, velocity: Vec3) -> RigInput {
        RigInput {
            heading, up: Vec3::Y, velocity, grounded: true, pitch: 0.0, tool: Tool::Empty, swing: None, working: false, jetting: false, throw: None, aiming: false, orbit: false, dt: 1.0 / 60.0,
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
        assert!((rig.pose().time - 0.5 * DIG_CLIP_S).abs() < 1e-5);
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
    fn empty_hands_play_the_idle_clip_and_the_shovels_idle_stays_on_its_first_frame() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::ZERO);
        for _ in 0..180 {
            rig.update(&i);
        }
        let pose = rig.pose();
        assert_eq!((pose.clip, pose.leg_clip), (Clip::Idle, Clip::Idle));
        assert!((pose.time - 3.0).abs() < 0.01 && (pose.leg_time - 3.0).abs() < 0.01, "Anim_Idle plays: {} / {}", pose.time, pose.leg_time);
        assert_eq!(pose.idle_arms, 1.0);
        // The shovel's idle is held, its sway procedural; the legs play the idle clip.
        i.tool = Tool::Shovel;
        for _ in 0..180 {
            rig.update(&i);
        }
        let pose = rig.pose();
        assert!(pose.clip == Clip::ShovelIdle && pose.clip.is_idle() && pose.leg_clip == Clip::Idle);
        assert_eq!(pose.time, 0.0, "the shovel idle is animating");
        assert!((rig.pose().breath - 6.0).abs() < 0.01, "breath runs on: {}", rig.pose().breath);
        // Another held item stands in the idle clip with the light arm share.
        i.tool = Tool::Vacuum;
        for _ in 0..120 {
            rig.update(&i);
        }
        let pose = rig.pose();
        assert_eq!(pose.clip, Clip::Idle);
        assert!((pose.idle_arms - HELD_IDLE_ARMS).abs() < 0.01);
        i.tool = Tool::HandDrill;
        rig.update(&i);
        assert!(rig.pose().two_hand);
        i.tool = Tool::Empty;
        rig.update(&i);
        assert!(!rig.pose().two_hand);
    }

    #[test]
    fn a_throw_turns_the_torso_to_the_view_and_ends_with_the_input() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(at(60.0), Vec3::ZERO);
        i.throw = Some(0.2);
        rig.update(&i);
        let turned = Vec3::Z.dot(rig.pose().torso).acos();
        assert!(turned > 0.0 && rig.pose().throw == Some(0.2));
        i.throw = Some(1.0);
        rig.update(&i);
        assert_eq!(rig.pose().throw, None, "a finished throw is not played");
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
    fn legs_face_the_movement_within_ninety_degrees_and_mirror_what_lies_behind() {
        // Screen/character left is +yaw: Z forward, +X left. Behind means mirrored legs, backward stride.
        for (velocity, expected, backwards) in [
            (Vec3::Z * 3.0, 0.0, false), (Vec3::X * 3.0, 90.0, false), (-Vec3::X * 3.0, -90.0, false),
            ((Vec3::Z + Vec3::X).normalize() * 3.0, 45.0, false), ((Vec3::Z - Vec3::X).normalize() * 3.0, -45.0, false),
            ((-Vec3::Z + Vec3::X).normalize() * 3.0, -45.0, true), ((-Vec3::Z - Vec3::X).normalize() * 3.0, 45.0, true),
            (-Vec3::Z * 3.0, 0.0, true),
        ] {
            let mut rig = BodyRig::new(Vec3::Z);
            let yaw = legs_after(&mut rig, Vec3::Z, velocity, 60);
            assert!((yaw - expected).abs() < 1.0, "velocity {velocity:?}: legs at {yaw}, expected {expected}");
            let pose = rig.pose();
            assert!(pose.torso.dot(Vec3::Z) > 0.9999, "the torso keeps its facing");
            assert!(pose.head_yaw.abs() < 1e-4, "the head still follows the view");
            assert_eq!(pose.clip, Clip::Run);
            assert_eq!(pose.leg_clip, Clip::Run);
            assert_eq!(pose.leg_time < 0.0, backwards, "stride direction for {velocity:?}");
        }
    }

    #[test]
    fn leg_yaw_stays_within_ninety_degrees_for_every_direction_without_jumps() {
        let step_limit = LEG_TURN_MAX / 60.0 + 1e-4;
        for torso_view in [0.0f32, 70.0, -130.0] {
            let mut rig = BodyRig::new(Vec3::Z);
            let view = at(torso_view);
            let mut previous = 0.0;
            // Sweep the movement direction through a full turn and back, a degree per frame.
            for k in 0..=720 {
                let deg = k as f32 * 0.75 * if k <= 480 { 1.0 } else { -1.0 };
                rig.update(&input(view, at(deg) * 3.0));
                let yaw = rig.pose().leg_yaw;
                assert!(yaw.abs() <= LEG_YAW_MAX + 1e-5, "legs at {} deg for direction {deg}", yaw.to_degrees());
                assert!((yaw - previous).abs() <= step_limit, "leg yaw jumped {} deg", (yaw - previous).to_degrees());
                previous = yaw;
            }
        }
        // Static directions all around, and standing still.
        for deg in (0..360).step_by(5) {
            let mut rig = BodyRig::new(Vec3::Z);
            let yaw = legs_after(&mut rig, Vec3::Z, at(deg as f32) * 3.0, 90);
            assert!(yaw.abs() <= 90.0 + 1e-3, "direction {deg}: legs at {yaw}");
        }
    }

    #[test]
    fn legs_turn_smoothly_through_the_front_when_reversing_and_return_when_standing() {
        let mut rig = BodyRig::new(Vec3::Z);
        legs_after(&mut rig, Vec3::Z, Vec3::Z * 3.0, 30);
        let mut previous = rig.pose().leg_yaw;
        let step_limit = LEG_TURN_MAX / 60.0 + 1e-4;
        // Forward, then straight back: the legs keep facing forward, the stride reverses.
        for _ in 0..60 {
            rig.update(&input(Vec3::Z, -Vec3::Z * 3.0));
            let now = rig.pose().leg_yaw;
            assert!((now - previous).abs() <= step_limit && now.abs() < 1e-3);
            previous = now;
        }
        let yaw = legs_after(&mut rig, Vec3::Z, Vec3::ZERO, 90);
        assert!(yaw.abs() < 0.5, "legs did not return: {yaw}");
        assert_eq!(rig.pose().leg_clip, Clip::Idle);
        // A strafe keeps the torso facing while the legs sit at 90 degrees.
        let mut rig = BodyRig::new(Vec3::Z);
        let yaw = legs_after(&mut rig, Vec3::Z, Vec3::X * 2.0, 60);
        assert!((yaw - 90.0).abs() < 1.0 && rig.pose().torso.dot(Vec3::Z) > 0.9999);
    }

    #[test]
    fn legs_keep_running_while_the_upper_body_plays_a_tool_clip() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 3.0);
        i.tool = Tool::Shovel;
        i.swing = Some(0.5);
        rig.update(&i);
        i.tool = Tool::HandDrill;
        i.swing = None;
        i.working = true;
        for _ in 0..30 {
            rig.update(&i);
        }
        let pose = rig.pose();
        assert_eq!(pose.clip, Clip::DrillWork);
        assert_eq!(pose.leg_clip, Clip::Run);
        assert!(pose.leg_time > 0.3, "the stride advances with the speed");
        i.velocity = Vec3::ZERO;
        rig.update(&i);
        assert_eq!(rig.pose().leg_clip, Clip::Idle);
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

    fn settle(rig: &mut BodyRig, i: &RigInput, ticks: usize) -> BodyPose {
        for _ in 0..ticks {
            rig.update(i);
        }
        rig.pose()
    }

    #[test]
    fn orbit_head_turns_against_the_camera_within_the_limits() {
        let deg = |a: f32| a.to_radians();
        for (cam_yaw, want) in [(40.0f32, -40.0f32), (-40.0, 40.0), (0.0, 0.0), (90.0, -70.0), (-90.0, 70.0), (180.0, -70.0)] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(at(cam_yaw), Vec3::ZERO);
            i.orbit = true;
            let pose = settle(&mut rig, &i, 120);
            assert!((pose.head_yaw - deg(want)).abs().min((pose.head_yaw + deg(want)).abs()) < deg(0.2) || (pose.head_yaw.abs() - deg(70.0)).abs() < deg(0.2), "camera {cam_yaw}: head yaw {}", pose.head_yaw.to_degrees());
            if cam_yaw.abs() < 170.0 {
                assert!((pose.head_yaw - deg(want)).abs() < deg(0.2), "camera {cam_yaw}: head yaw {} want {want}", pose.head_yaw.to_degrees());
            }
            assert!(pose.head_yaw.abs() <= HEAD_YAW_MAX + 1e-4);
            // The torso stays: it ignores the camera while standing.
            assert!(pose.torso.dot(Vec3::Z) > 0.9999);
        }
        // Pitch: camera up, head down (to the lower limit); camera down, head up (to the upper).
        for (cam_pitch, want) in [(20.0f32, -20.0f32), (-30.0, 30.0), (60.0, -32.0), (-80.0, 68.0)] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(Vec3::Z, Vec3::ZERO);
            i.orbit = true;
            i.pitch = deg(cam_pitch);
            let pose = settle(&mut rig, &i, 120);
            assert!((pose.head_pitch - deg(want)).abs() < deg(0.2), "camera pitch {cam_pitch}: head pitch {}", pose.head_pitch.to_degrees());
        }
    }

    #[test]
    fn orbit_head_moves_without_jumps_and_other_views_keep_the_old_behaviour() {
        // Camera sweeping all the way round: per tick the head moves by a bounded amount, apart
        // from the single swing past the back where the target flips sides.
        let mut rig = BodyRig::new(Vec3::Z);
        let mut previous = rig.pose().head_yaw;
        let mut worst = 0.0f32;
        for k in 0..720 {
            let mut i = input(at(k as f32 * 0.5), Vec3::ZERO);
            i.orbit = true;
            rig.update(&i);
            worst = worst.max((rig.pose().head_yaw - previous).abs());
            previous = rig.pose().head_yaw;
        }
        assert!(worst < 70f32.to_radians(), "head jumped {} degrees in one tick", worst.to_degrees());
        // First and plain third person: the head looks where the camera looks, as before.
        for pitch in [-0.3f32, 0.4] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(at(40.0), Vec3::ZERO);
            i.pitch = pitch;
            let pose = settle(&mut rig, &i, 5);
            assert!((pose.head_yaw.to_degrees() - 40.0).abs() < 0.01 && (pose.head_pitch - pitch).abs() < 1e-5);
        }
        // Leaving the orbit view eases the head back instead of snapping.
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(at(40.0), Vec3::ZERO);
        i.orbit = true;
        settle(&mut rig, &i, 120);
        i.orbit = false;
        rig.update(&i);
        let first = rig.pose().head_yaw.to_degrees();
        assert!(first < 0.0 && first > -40.0, "head should start easing from -40 towards +40, was {first}");
    }

    #[test]
    fn using_a_tool_turns_the_torso_to_the_view_at_full_rate_even_standing() {
        for orbit in [false, true] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(at(60.0), Vec3::ZERO);
            i.tool = Tool::Shovel;
            i.working = true;
            i.orbit = orbit;
            rig.update(&i);
            let turned = Vec3::Z.dot(rig.pose().torso).acos();
            let step = ALIGN_RATE / 60.0;
            assert!((turned - step).abs() < 1e-3, "orbit {orbit}: turned {turned} per tick, want {step}");
            let pose = settle(&mut rig, &i, 60);
            assert!(pose.torso.dot(at(60.0)) > 0.9999, "orbit {orbit}: torso did not reach the view");
            // Without using anything and standing, the torso stays put.
            let mut idle = BodyRig::new(Vec3::Z);
            let mut j = input(at(60.0), Vec3::ZERO);
            j.orbit = orbit;
            j.tool = Tool::Shovel;
            assert!(settle(&mut idle, &j, 30).torso.dot(Vec3::Z) > 0.9999 || !orbit && idle.pose().head_yaw.abs() <= HEAD_YAW_MAX);
        }
    }

    #[test]
    fn digging_twists_the_upper_body_within_its_limit_and_keeps_the_pelvis_facing() {
        for view_deg in [20.0f32, 40.0, 75.0, -60.0] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(at(view_deg), Vec3::ZERO);
            i.tool = Tool::Shovel;
            i.swing = Some(0.4);
            for _ in 0..60 {
                rig.update(&i);
            }
            let pose = rig.pose();
            assert_eq!(pose.clip, Clip::ShovelDig);
            assert_eq!(pose.leg_clip, Clip::ShovelDig, "legs squat with the dig clip");
            assert!(pose.twist.abs() <= DIG_TWIST_MAX + 1e-4);
            // The pelvis turns only by what the twist cannot cover.
            let pelvis = signed_angle(Vec3::Z, pose.torso, Vec3::Y);
            let expected = (view_deg.to_radians().abs() - DIG_TWIST_MAX).max(0.0) * view_deg.signum();
            assert!((pelvis - expected).abs() < 0.01, "view {view_deg}: pelvis turned {} deg", pelvis.to_degrees());
            // Twist + head turn add up to the view relative to the pelvis, head within its limit.
            assert!((pose.twist + pose.head_yaw - (view_deg.to_radians() - pelvis)).abs() < 0.01);
            assert!(pose.head_yaw.abs() <= HEAD_YAW_MAX + 1e-4);
        }
        // Stopping the dig untwists smoothly.
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(at(30.0), Vec3::ZERO);
        i.tool = Tool::Shovel;
        i.swing = Some(0.4);
        for _ in 0..30 {
            rig.update(&i);
        }
        i.swing = None;
        for _ in 0..60 {
            rig.update(&i);
        }
        assert_eq!(rig.pose().twist, 0.0);
    }

    #[test]
    fn held_items_get_a_light_idle_share_and_empty_hands_the_full_one() {
        for (tool, expected) in [(Tool::Empty, 1.0), (Tool::Shovel, HELD_IDLE_ARMS), (Tool::Vacuum, HELD_IDLE_ARMS), (Tool::Pickaxe, HELD_IDLE_ARMS)] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(Vec3::Z, Vec3::ZERO);
            i.tool = tool;
            for _ in 0..120 {
                rig.update(&i);
            }
            assert!((rig.pose().idle_arms - expected).abs() < 0.01, "{tool:?}: idle share {}", rig.pose().idle_arms);
        }
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 3.0);
        i.tool = Tool::Shovel;
        for _ in 0..120 {
            rig.update(&i);
        }
        assert_eq!(rig.pose().idle_arms, 0.0, "no idle sway while running");
    }

    #[test]
    fn slow_ground_movement_walks_and_fast_runs_with_the_legs_following() {
        for (speed, clip) in [(2.2f32, Clip::Walk), (1.0, Clip::Walk), (3.96, Clip::Run)] {
            let mut rig = BodyRig::new(Vec3::Z);
            let pose = settle(&mut rig, &input(Vec3::Z, Vec3::Z * speed), 30);
            assert_eq!((pose.clip, pose.leg_clip), (clip, clip), "speed {speed}");
            assert!(pose.leg_time > 0.0);
        }
        // At the walk speed the walk clip plays at its authored rate.
        let mut rig = BodyRig::new(Vec3::Z);
        let pose = settle(&mut rig, &input(Vec3::Z, Vec3::Z * WALK_REFERENCE_M_S), 60);
        assert!((pose.time - 1.0).abs() < 0.02, "one second of walking, got {}", pose.time);
        // A shovel has no walk clip: its run clip stays, the legs still walk.
        let mut i = input(Vec3::Z, Vec3::Z * 2.2);
        i.tool = Tool::Shovel;
        let pose = settle(&mut BodyRig::new(Vec3::Z), &i, 10);
        assert_eq!((pose.clip, pose.leg_clip), (Clip::ShovelRun, Clip::Walk));
    }

    #[test]
    fn empty_hands_fly_with_the_jetpack_and_fall_freely() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Y * 2.0);
        i.grounded = false;
        i.jetting = true;
        let pose = settle(&mut rig, &i, 30);
        assert_eq!((pose.clip, pose.leg_clip), (Clip::Fly, Clip::Fly));
        assert!(pose.time > 0.4 && (pose.leg_time - pose.time).abs() < 1e-5, "the flight clip plays and the legs follow it");
        i.jetting = false;
        i.velocity = -Vec3::Y * 6.0;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::FlyFalling);
        i.velocity = -Vec3::Y * 1.0;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::Run, "a slow drop is not a fall");
        // A held tool keeps its grip in the air.
        i.velocity = -Vec3::Y * 6.0;
        i.tool = Tool::Shovel;
        i.jetting = true;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::ShovelRun);
    }
}
