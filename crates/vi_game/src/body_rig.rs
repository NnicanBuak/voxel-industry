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
/// Prevent slope contact corrections from restarting a run at the walk/run boundary.
const RUN_EXIT_M_S: f32 = 2.55;
/// Brief losses of tangential speed on step edges can pause a sprint without ending the stride.
const SPRINT_STALL_S: f32 = 0.1;
/// Length of the dig clip, seconds: a swing phase 0..1 maps onto it.
pub(crate) const DIG_CLIP_S: f32 = 0.467;
/// Length of a throw, seconds, and the share of it at which the object leaves the hand (the arm
/// is then at full reach along the view).
pub const THROW_DURATION_S: f32 = 0.45;
pub const THROW_RELEASE: f32 = 0.5;
/// Downward speed from which an airborne body plays the falling clip, m/s.
const FALL_MIN_M_S: f32 = 0.5;
/// A ground contact lost for less than this is a step, not a jump, seconds. Voxel slopes break
/// contact for a few ticks at every step; the flight clips wait for it to pass.
pub const AIR_GRACE_S: f32 = 0.22;
/// Landing: a fall faster than this, m/s, plays the landing clip for `LAND_S` seconds, which
/// runs the jump clip backwards from `LAND_FROM_S` into the clip's first frame.
const LAND_MIN_FALL_M_S: f32 = 3.0;
const LAND_S: f32 = 0.3;
const LAND_FROM_S: f32 = 0.45;
/// Ground speed at which the crouch-walk clip plays at its authored rate, m/s.
const CROUCH_REFERENCE_M_S: f32 = 1.0;
/// Seconds a dig clip is played through when it is finished or run backwards (a full pass).
pub const DIG_PASS_S: f32 = 0.45;
/// Jetting sideways to the left: the sideways flight clip plays between these angles (with
/// hysteresis), radians.
/// Borders between the forward, sideways and backward flight poses, degrees from the torso.
const FLY_SIDE_FROM_DEG: f32 = 55.0;
const FLY_BACK_FROM_DEG: f32 = 125.0;
const FLY_DIR_HYSTERESIS_DEG: f32 = 15.0;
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
/// Hysteresis around the limit for switching to backward stride, radians (15 degrees): a pure
/// sideways walk (90 degrees, give or take the torso's wobble) keeps one direction.
const LEG_REVERSE_BAND: f32 = 15.0 * std::f32::consts::PI / 180.0;
/// Legs turn towards the movement direction at this exponential rate (1/s) but never faster
/// than `LEG_TURN_MAX` (rad/s, about 690 deg/s): quick, without a teleport.
const LEG_FOLLOW_RATE: f32 = 18.0;
const LEG_TURN_MAX: f32 = 12.0;
/// Torso turn speed towards the movement direction in the orbit camera, radians per second (540 deg/s).
const ORBIT_TURN_RATE: f32 = 3.0 * std::f32::consts::PI;
/// Head follows its target at this exponential rate (1/s) in the orbit view and for
/// `HEAD_EASE_S` after a view change, so the inverted look never snaps.
/// View angle from the torso beyond which the orbit head fades back to straight.
const HEAD_BEHIND_FROM: f32 = 110.0 * std::f32::consts::PI / 180.0;
const HEAD_EASE_RATE: f32 = 14.0;
const HEAD_EASE_S: f32 = 0.5;

/// Clips of the body model, by their names in the asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
    /// Jetpack burning while moving sideways to the left.
    FlyLeft,
    /// Landing after a fall: the jump clip backwards (plays once).
    Land,
    /// Crouched, walking.
    CrouchWalk,
    /// Crouched, standing: a paused frame of the crouch-walk clip.
    CrouchIdle,
}

impl Clip {
    fn is_crouch(self) -> bool {
        matches!(self, Clip::CrouchWalk | Clip::CrouchIdle)
    }

    pub const ALL: [Clip; 13] = [Clip::Idle, Clip::Walk, Clip::Run, Clip::ShovelIdle, Clip::ShovelRun, Clip::ShovelDig, Clip::DrillWork, Clip::Fly, Clip::FlyFalling, Clip::FlyLeft, Clip::Land, Clip::CrouchWalk, Clip::CrouchIdle];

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
            Clip::FlyLeft => "Anim_Fly_Left",
            Clip::Land => "Anim_Fly_Fall",
            Clip::CrouchWalk | Clip::CrouchIdle => "Anim_Walking_Down",
        }
    }
}

/// What the rig reads from the game each tick.
#[derive(Clone, Copy, Debug)]
pub struct RigInput {
    /// Unit view direction projected on the ground plane.
    pub heading: Vec3,
    pub up: Vec3,
    /// World-space velocity, m/s.
    pub velocity: Vec3,
    pub grounded: bool,
    pub sprinting: bool,
    /// A short downward capsule probe sees support, even though the latest physics
    /// substep did not classify its contact as ground. Cosmetic only.
    pub ground_nearby: bool,
    /// Real jump events distinguish a takeoff from upward collision deflection.
    pub jump_count: u64,
    /// View pitch, radians, positive looking up.
    pub pitch: f32,
    pub tool: Tool,
    /// Progress 0..1 of a swing or scoop in progress.
    pub swing: Option<f32>,
    pub working: bool,
    /// The jetpack dashes along the ground (Shift with a movement key): the forward or sideways
    /// flight clip plays. Rising and falling never depend on the jetpack.
    pub dashing: bool,
    /// The jetpack burns (rise, dash or descent): the flight clip plays, never the fall clip.
    pub jetting: bool,
    /// Progress 0..1 of a throw in progress (`THROW_DURATION_S`); the object leaves the hand at
    /// `THROW_RELEASE`. It does not depend on what is thrown.
    pub throw: Option<f32>,
    /// The right arm should point along the view (vacuum in use).
    pub aiming: bool,
    /// Orbit camera: the torso ignores the view and turns to face the movement instead.
    pub orbit: bool,
    /// The player is crouched on the ground.
    pub crouch: bool,
    /// World direction from the aimed arm's shoulder to the point under the crosshair; zero when
    /// unknown (the arm then follows the view direction).
    pub aim_look: Vec3,
    /// Extension of the low forward throw, from rest to release.
    pub thrust: f32,
    /// The shovel blade carries a load: the arms hold the dig clip's grip (arms only).
    pub carrying: bool,
    pub dt: f32,
}

#[derive(Clone, Copy, Debug)]
struct Playing {
    clip: Clip,
    time: f32,
}

/// Result handed to the model: facing, head angles and clip state.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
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
    /// The drill is working even while the crouch clip drives the body.
    pub drilling: bool,
    /// Seconds of standing breathing, always running; drives the procedural idle.
    pub breath: f32,
    /// Share of the idle sway that reaches the shoulders and arms: 1 with empty hands standing,
    /// 0 while a tool or item is held (the arms then follow the grip pose only).
    pub idle_arms: f32,
    /// Share 0..1 of the dig clip's last frame held by the arms only (loaded shovel); body and
    /// legs keep their own clips, so nothing squats.
    pub grip: f32,
    pub thrust: f32,
    /// Yaw of the shoulders, neck and head chain to the character's left of the pelvis while
    /// digging, radians within `DIG_TWIST_MAX`; the head turn is what remains of the view.
    pub twist: f32,
    /// Progress 0..1 of the throw being played; `None` otherwise.
    pub throw: Option<f32>,
    /// Reflection of the flight pose: the clips are authored for flying forward and to the left,
    /// so the right and backwards swap the sides or the front and back of the whole pose.
    pub mirror: FlyMirror,
}

/// Which way the flight pose is reflected, see `BodyPose::mirror`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FlyMirror {
    #[default]
    None,
    Sides,
    FrontBack,
}

/// Direction of a jetpack dash relative to the torso.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum FlyDir {
    #[default]
    Forward,
    Left,
    Right,
    Back,
}

impl FlyDir {
    /// Sector of a movement angle (radians, positive to the left of the torso) with a margin
    /// that keeps the current sector near its borders.
    fn of(angle: f32, current: Option<FlyDir>) -> FlyDir {
        let deg = angle.to_degrees();
        let margin = |d: FlyDir| if current == Some(d) { FLY_DIR_HYSTERESIS_DEG } else { 0.0 };
        let in_sector = |d: FlyDir, lo: f32, hi: f32| deg >= lo - margin(d) && deg < hi + margin(d);
        if in_sector(FlyDir::Forward, -FLY_SIDE_FROM_DEG, FLY_SIDE_FROM_DEG) {
            FlyDir::Forward
        } else if in_sector(FlyDir::Left, FLY_SIDE_FROM_DEG, FLY_BACK_FROM_DEG) {
            FlyDir::Left
        } else if in_sector(FlyDir::Right, -FLY_BACK_FROM_DEG, -FLY_SIDE_FROM_DEG) {
            FlyDir::Right
        } else {
            FlyDir::Back
        }
    }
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
    drilling: bool,
    breath: f32,
    idle_arms: f32,
    /// Smoothed share 0..1 of the arms' dig-clip grip while the blade is loaded.
    grip: f32,
    thrust: f32,
    twist: f32,
    throw: Option<f32>,
    /// A cut-off scoop finishes its forward motion.
    dig: Option<f32>,
    /// Seconds since the last ground contact, the fastest fall since, landing time left.
    air_time: f32,
    peak_fall: f32,
    land_left: f32,
    /// The visual phase used for both the body and held-item visibility.
    phase: AirPhase,
    jump_count: u64,
    intentional_air: bool,
    running: bool,
    sprint_stall: f32,
    /// Direction of the dash while one is under way, kept for the sector hysteresis.
    fly_dir: Option<FlyDir>,
    /// Previous tick was the orbit view; `head_ease_left` keeps the head smoothed after a change.
    was_orbit: bool,
    head_ease_left: f32,
}

impl Clip {
    /// Poses whose animation clock stays paused while standing still.
    pub fn is_idle(self) -> bool {
        matches!(self, Clip::ShovelIdle | Clip::CrouchIdle)
    }

    /// Clips that pose the whole body, legs included: the legs follow them instead of the stride.
    pub fn is_full_body(self) -> bool {
        matches!(self, Clip::ShovelDig | Clip::Fly | Clip::FlyFalling | Clip::FlyLeft | Clip::Land)
    }

    /// Clips played once and held on their last frame instead of looping.
    pub fn is_one_shot(self) -> bool {
        matches!(self, Clip::ShovelDig | Clip::Land)
    }
}

/// Vertical speed below which a short loss of ground contact is a step or a slope, m/s.
const STEP_V_M_S: f32 = 1.0;
/// Longest a slow contact loss counts as ground (stairs, slopes), seconds.
const COYOTE_MAX_S: f32 = 0.6;

/// Air phase of the body, the pure result of contact, vertical speed and thrust.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AirPhase {
    Ground,
    /// In the air without thrust, not falling yet (jump rise or apex).
    Rise,
    /// Free fall: no thrust, moving down.
    Fall,
    /// The jetpack burns.
    Fly,
}

/// Picks the air phase. `air_time` is seconds since the last contact, `v_up` the vertical
/// speed in m/s (positive up). Thrust wins over any vertical speed, so a Shift flight with a
/// negative `v_up` never falls. Without thrust a contact loss shorter than `AIR_GRACE_S`, or
/// one up to `COYOTE_MAX_S` with a slow vertical speed (below `STEP_V_M_S`: steps, slopes),
/// stays Ground; a real jump (fast rise) or a long drop leaves it.
pub fn air_phase(grounded: bool, air_time: f32, v_up: f32, jetting: bool) -> AirPhase {
    if grounded {
        return AirPhase::Ground;
    }
    if jetting {
        return AirPhase::Fly;
    }
    let left = air_time >= AIR_GRACE_S && (air_time >= COYOTE_MAX_S || v_up.abs() >= STEP_V_M_S);
    match left {
        false => AirPhase::Ground,
        true if -v_up > FALL_MIN_M_S => AirPhase::Fall,
        true => AirPhase::Rise,
    }
}

/// Air and posture state the clip choice needs besides the raw input.
#[derive(Clone, Copy)]
struct AirState {
    airborne: bool,
    phase: AirPhase,
    landing: bool,
    fly_dir: FlyDir,
    crouch: bool,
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
        Self { torso: heading, main: Playing { clip: Clip::Idle, time: 0.0 }, previous: None, head_yaw: 0.0, head_pitch: 0.0, aim_yaw: 0.0, aim_pitch: 0.0, aim_weight: 0.0, leg_yaw: 0.0, leg_reverse: false, legs: Playing { clip: Clip::Idle, time: 0.0 }, legs_previous: None, two_hand: false, drilling: false, breath: 0.0, idle_arms: 1.0, grip: 0.0, thrust: 0.0, twist: 0.0, throw: None, dig: None, air_time: 0.0, peak_fall: 0.0, land_left: 0.0, phase: AirPhase::Ground, jump_count: 0, intentional_air: false, running: false, sprint_stall: 0.0, fly_dir: None, was_orbit: false, head_ease_left: 0.0 }
    }

    /// A body standing still and facing `heading`, for scenes that have no rig of their own.
    pub fn standing(heading: Vec3, pitch: f32, up: Vec3) -> BodyPose {
        let mut rig = Self::new(heading);
        rig.update(&RigInput {
            heading, up, velocity: Vec3::ZERO, grounded: true, sprinting: false, ground_nearby: true, jump_count: 0, pitch, tool: Tool::Empty, swing: None, working: false, dashing: false, jetting: false, throw: None, aiming: false, orbit: false, crouch: false, thrust: 0.0, carrying: false, aim_look: Vec3::ZERO, dt: 0.0,
        });
        rig.pose()
    }

    pub fn airborne(&self) -> bool {
        self.phase != AirPhase::Ground
    }

    pub fn update(&mut self, i: &RigInput) {
        let fall_m_s = -i.velocity.dot(i.up);
        let was_air = self.airborne();
        let jumped = i.jump_count != self.jump_count;
        self.jump_count = i.jump_count;
        if jumped || (!i.grounded && i.jetting) {
            self.intentional_air = true;
        } else if i.grounded {
            self.intentional_air = false;
        }
        // Slope faces can push the capsule upward without reporting a ground contact.
        // Keep the stride whenever there is actual nearby support, unless the player
        // deliberately jumped/thrust or has already transitioned to an air pose.
        // Do not "land" early when a genuinely airborne player approaches the floor.
        let supported = i.grounded || (i.ground_nearby && !i.jetting
            && !self.intentional_air && !was_air);
        if supported {
            if i.grounded && was_air && self.peak_fall > LAND_MIN_FALL_M_S {
                self.land_left = LAND_S;
            }
            self.air_time = 0.0;
            self.peak_fall = 0.0;
        } else {
            self.air_time += i.dt;
            self.peak_fall = self.peak_fall.max(fall_m_s);
        }
        self.land_left = (self.land_left - i.dt).max(0.0);
        let phase = if !i.grounded && (self.intentional_air || was_air) {
            // Once airborne, speed-based grace cannot bring the rig back to ground.
            if i.jetting { AirPhase::Fly }
            else if fall_m_s > FALL_MIN_M_S { AirPhase::Fall }
            else { AirPhase::Rise }
        } else {
            air_phase(supported, self.air_time, -fall_m_s, i.jetting)
        };
        self.phase = phase;
        let airborne = phase != AirPhase::Ground;
        let hands_free;
        let i = if airborne {
            self.land_left = 0.0;
            self.aim_weight = 0.0;
            self.grip = 0.0;
            hands_free = RigInput {
                tool: Tool::Empty, swing: None, working: false, throw: None,
                aiming: false, crouch: false, thrust: 0.0, ..*i
            };
            &hands_free
        } else {
            i
        };
        let heading = (i.heading - i.up * i.heading.dot(i.up)).normalize_or(self.torso);
        self.torso = (self.torso - i.up * self.torso.dot(i.up)).normalize_or(heading);
        let ground = i.velocity - i.up * i.velocity.dot(i.up);
        let speed = ground.length();
        let moving = speed > MOVING_M_S;
        let sprinting = !airborne && !i.crouch && i.sprinting;
        self.sprint_stall = if sprinting && !moving && self.running { self.sprint_stall + i.dt } else { 0.0 };
        let holding_stride = sprinting && !moving && self.running && self.sprint_stall < SPRINT_STALL_S;
        if !airborne {
            let threshold = if self.running { RUN_EXIT_M_S } else { WALK_MAX_M_S };
            self.running = holding_stride || (moving && (sprinting || speed >= threshold));
        } else {
            self.running = false;
        }
        let dir = if moving { ground / speed } else { Vec3::ZERO };

        // Using a tool turns the torso to the view like walking forward, standing or not.
        // Digging turns the upper body only (see `twist`); the pelvis keeps its facing until the
        // twist would pass its limit.
        self.thrust = if i.tool == Tool::Shovel { i.thrust } else { 0.0 };
        self.dig = if i.tool != Tool::Shovel || self.thrust > 0.0 {
            None
        } else {
            i.swing.or_else(|| self.dig.map(|p| p + i.dt / DIG_PASS_S).filter(|&p| p < 1.0))
        };
        let digging = self.dig.is_some();
        let throwing = i.throw.is_some_and(|p| p < 1.0);
        let using = (i.tool != Tool::Empty && (i.working || i.swing.is_some()) && !digging) || throwing;
        // Moving forward lines the torso up with the view; sideways and backwards it keeps its own
        // facing until the head would pass its limit.
        if i.orbit {
            // The view is the camera's business: the torso only turns to face the movement, at a
            // bounded rate, and keeps its facing while standing. The head looks within its limit.
            // While a tool is in use the body faces the camera whichever way it walks.
            if using || digging || i.aiming {
                let step = ALIGN_RATE * i.dt;
                self.torso = turn(self.torso, i.up, signed_angle(self.torso, heading, i.up).clamp(-step, step));
            } else if moving {
                let step = ORBIT_TURN_RATE * i.dt;
                self.torso = turn(self.torso, i.up, signed_angle(self.torso, dir, i.up).clamp(-step, step));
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
        // Orbit view: the camera looks elsewhere than the body; the head follows the view like in
        // first person, within the usual limits. A view pointing behind the body (the camera in
        // front of the character) never turns the head backwards: past `HEAD_BEHIND_FROM` the
        // turn fades out to a straight head at exactly behind, so there is no flip across it.
        let (yaw, pitch) = if i.orbit {
            let ahead = ((std::f32::consts::PI - rel.abs()) / (std::f32::consts::PI - HEAD_BEHIND_FROM)).clamp(0.0, 1.0);
            ((rel - self.twist).clamp(-HEAD_YAW_MAX, HEAD_YAW_MAX) * ahead, i.pitch.clamp(-HEAD_PITCH_DOWN, HEAD_PITCH_UP) * ahead)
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
        if !holding_stride {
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
        }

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
        // The arm points from its own shoulder at the target point, not parallel to the view.
        let (arm_yaw, arm_pitch) = match (i.aim_look - i.up * i.aim_look.dot(i.up)).try_normalize() {
            Some(flat) => (signed_angle(self.torso, flat, i.up).clamp(-LEG_YAW_MAX, LEG_YAW_MAX), i.aim_look.normalize().dot(i.up).clamp(-1.0, 1.0).asin().clamp(-AIM_PITCH_MAX, AIM_PITCH_MAX)),
            None => (self.head_yaw, target_pitch),
        };
        self.aim_yaw += (arm_yaw - self.aim_yaw) * ease(AIM_FOLLOW_RATE);
        self.aim_pitch += (arm_pitch - self.aim_pitch) * ease(AIM_FOLLOW_RATE);

        let dash_dir = (i.dashing && speed > 1.0).then(|| FlyDir::of(signed_angle(self.torso, dir, i.up), self.fly_dir));
        self.fly_dir = dash_dir;
        let fly_dir = dash_dir.unwrap_or_default();
        let landing = self.land_left > 0.0 && !moving && i.tool == Tool::Empty;
        let state = AirState { airborne, phase, landing, fly_dir, crouch: i.crouch };
        let want = Self::choose(i, digging, moving || holding_stride, self.running, state);
        if want.is_crouch() && self.main.clip.is_crouch() {
            self.main.clip = want;
        } else if want != self.main.clip {
            self.previous = Some((self.main, FADE_S));
            self.main = Playing { clip: want, time: if want == Clip::Land { LAND_FROM_S } else { 0.0 } };
        }
        // Playback follows the real speed; the legs turn to face the movement instead of reversing.
        let direction = if self.leg_reverse { -1.0 } else { 1.0 };
        let stride = if !airborne && !holding_stride { (speed / RUN_REFERENCE_M_S).clamp(0.35, 1.7) } else { 0.0 };
        let walk_stride = if !airborne { (speed / WALK_REFERENCE_M_S).clamp(0.35, 1.7) } else { 0.0 };
        let crouch_stride = if !airborne { (speed / CROUCH_REFERENCE_M_S).clamp(0.35, 1.7) } else { 0.0 };
        let rate = match want {
            // Airborne: freeze the stride mid-step instead of running on the spot.
            Clip::Walk | Clip::Run | Clip::ShovelRun | Clip::CrouchWalk if airborne => 0.0,
            Clip::Walk => walk_stride * direction,
            Clip::Run | Clip::ShovelRun => stride * direction,
            Clip::CrouchWalk => crouch_stride * direction,
            Clip::Land => -LAND_FROM_S / LAND_S,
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
        // The grip share keeps rising during the dig itself (the layer is skipped while that clip
        // plays whole), so no idle pose shows between the dig and the loaded pose.
        let grip_want = if i.tool == Tool::Shovel && (i.carrying || self.thrust > 0.0) { 1.0 } else { 0.0 };
        self.grip += (grip_want - self.grip) * (1.0 - (-AIM_BLEND_RATE * i.dt).exp());
        if self.grip < 0.001 {
            self.grip = 0.0;
        } else if self.grip > 0.999 {
            self.grip = 1.0;
        }
        self.two_hand = matches!(i.tool, Tool::HandDrill | Tool::DrillVacuum);
        self.drilling = self.two_hand && i.working;
        self.throw = i.throw.filter(|p| *p < 1.0);
        self.main.time = match (want, self.dig) {
            (Clip::ShovelDig, Some(phase)) => phase * DIG_CLIP_S,
            (clip, _) if clip.is_crouch() => self.main.time + i.dt * rate,
            _ => (self.main.time + i.dt * rate).max(0.0),
        };
        // The legs have a clip of their own so tool clips never freeze the stride.
        // Digging squats with the dig clip's own legs, so they follow it.
        let ground_stride = if i.crouch && !airborne { Clip::CrouchWalk } else if !airborne && !self.running { Clip::Walk } else { Clip::Run };
        let leg_want = if want.is_full_body() {
            want
        } else if i.crouch && !airborne && !moving {
            Clip::CrouchIdle
        } else if ((moving || holding_stride) && !airborne) || (airborne && want != Clip::Idle) {
            ground_stride
        } else {
            Clip::Idle
        };
        if leg_want.is_crouch() && self.legs.clip.is_crouch() {
            self.legs.clip = leg_want;
        } else if leg_want != self.legs.clip {
            self.legs_previous = Some((self.legs, FADE_S));
            self.legs = Playing { clip: leg_want, time: 0.0 };
        }
        self.legs.time = if leg_want.is_full_body() || want.is_crouch() {
            self.main.time
        } else {
            self.legs.time + i.dt * match leg_want {
                Clip::Run => stride * direction,
                Clip::Walk => walk_stride * direction,
                Clip::CrouchWalk => crouch_stride * direction,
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

    fn choose(i: &RigInput, dig: bool, moving: bool, running: bool, air: AirState) -> Clip {
        // Idle clips are for standing on the ground only; in the air the stride clip is held still.
        let run = (moving && !air.airborne) || air.airborne;
        let stride = if air.crouch && !air.airborne {
            Clip::CrouchWalk
        } else if !air.airborne && !running {
            Clip::Walk
        } else {
            Clip::Run
        };
        match i.tool {
            // Any thrust (rise, dash, descent) plays the flight clip, whatever the vertical
            // speed; the fall clip is for free fall only; a plain rise stands in the idle pose.
            _ if air.phase == AirPhase::Fly => if i.dashing && matches!(air.fly_dir, FlyDir::Left | FlyDir::Right) { Clip::FlyLeft } else { Clip::Fly },
            _ if air.phase == AirPhase::Fall => Clip::FlyFalling,
            _ if air.airborne => Clip::Idle,
            Tool::Shovel if dig => Clip::ShovelDig,
            _ if air.crouch => if moving { Clip::CrouchWalk } else { Clip::CrouchIdle },
            Tool::Empty if air.landing => Clip::Land,
            Tool::Shovel if run => Clip::ShovelRun,
            Tool::Shovel => Clip::ShovelIdle,
            Tool::HandDrill | Tool::DrillVacuum if i.working => Clip::DrillWork,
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
            drilling: self.drilling,
            breath: self.breath,
            idle_arms: self.idle_arms,
            grip: self.grip,
            thrust: self.thrust,
            twist: self.twist,
            throw: self.throw,
            mirror: match (self.main.clip, self.fly_dir) {
                (Clip::FlyLeft, Some(FlyDir::Right)) => FlyMirror::Sides,
                (Clip::Fly, Some(FlyDir::Back)) => FlyMirror::FrontBack,
                _ => FlyMirror::None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(heading: Vec3, velocity: Vec3) -> RigInput {
        RigInput {
            heading, up: Vec3::Y, velocity, grounded: true, sprinting: false, ground_nearby: false, jump_count: 0, pitch: 0.0, tool: Tool::Empty, swing: None, working: false, dashing: false, jetting: false, throw: None, aiming: false, orbit: false, crouch: false, thrust: 0.0, carrying: false, aim_look: Vec3::ZERO, dt: 1.0 / 60.0,
        }
    }

    /// One tick of the air-phase function with the rig's own bookkeeping (air time, peak).
    fn phases(frames: &[(bool, f32, bool)]) -> Vec<AirPhase> {
        let dt = 1.0 / 60.0;
        let mut air = 0.0;
        frames.iter().map(|&(grounded, v_up, jet)| {
            air = if grounded { 0.0 } else { air + dt };
            air_phase(grounded, air, v_up, jet)
        }).collect()
    }

    #[test]
    fn vertical_takeoff_plays_flight() {
        // Thrust straight up: rising at 3 m/s, jetpack burning, no Shift.
        let p = phases(&vec![(false, 3.0, true); 30]);
        assert!(p.iter().all(|&x| x == AirPhase::Fly));
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Y * 3.0);
        (i.grounded, i.jetting) = (false, true);
        for _ in 0..10 { rig.update(&i); }
        assert_eq!(rig.pose().clip, Clip::Fly);
    }

    #[test]
    fn shift_flight_with_negative_vertical_speed_stays_flight() {
        let p = phases(&vec![(false, -4.0, true); 60]);
        assert!(p.iter().all(|&x| x == AirPhase::Fly));
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 5.0 - Vec3::Y * 4.0);
        (i.grounded, i.jetting, i.dashing) = (false, true, true);
        for _ in 0..30 {
            rig.update(&i);
            if rig.pose().clip != Clip::Idle { assert_eq!(rig.pose().clip, Clip::Fly); }
        }
        assert_eq!(rig.pose().clip, Clip::Fly);
    }

    #[test]
    fn free_fall_without_thrust_falls() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, -Vec3::Y * 3.0);
        i.grounded = false;
        for _ in 0..60 { rig.update(&i); }
        assert_eq!(rig.pose().clip, Clip::FlyFalling);
        let p = phases(&vec![(false, -3.0, false); 60]);
        assert_eq!(*p.last().unwrap(), AirPhase::Fall);
    }

    #[test]
    fn stairs_and_slopes_never_leave_the_ground() {
        // One-voxel stairs: contact lost for up to 12 ticks at a time, tiny vertical speed.
        let mut frames = Vec::new();
        for _ in 0..20 {
            frames.extend(vec![(true, 0.0, false); 6]);
            frames.extend(vec![(false, 0.6, false); 12]);
            frames.extend(vec![(false, -0.8, false); 12]);
        }
        assert!(phases(&frames).iter().all(|&x| x == AirPhase::Ground));
        // Downhill slope: long stretches of contact loss while sliding down at ~0.5 m/s.
        let slope: Vec<_> = (0..300).map(|n| (n % 30 == 0, -0.5, false)).collect();
        assert!(phases(&slope).iter().all(|&x| x == AirPhase::Ground));
        // Through the rig: the walk clip is kept on every frame.
        let mut rig = BodyRig::new(Vec3::Z);
        for (g, v, j) in frames {
            let mut i = input(Vec3::Z, Vec3::Z * 3.0 + Vec3::Y * v);
            (i.grounded, i.jetting) = (g, j);
            rig.update(&i);
            assert!(!matches!(rig.pose().clip, Clip::Fly | Clip::FlyFalling | Clip::FlyLeft), "left the ground");
        }
    }

    #[test]
    fn slope_support_keeps_the_run_clock_and_held_tool_across_contact_jitter() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 3.6);
        i.tool = Tool::Vacuum;
        rig.update(&i);
        let mut last = rig.pose().leg_time;
        // Long, intermittent losses of reported contact and steep upwards correction.
        // Horizontal speed also varies around the usual run threshold.
        for frame in 0..180 {
            i.grounded = frame % 90 == 0;
            i.ground_nearby = true;
            let speed = if frame % 2 == 0 { 2.7 } else { 3.0 };
            i.velocity = Vec3::Z * speed + Vec3::Y * 1.8;
            rig.update(&i);
            let pose = rig.pose();
            assert_eq!((pose.clip, pose.leg_clip), (Clip::Run, Clip::Run));
            assert!(!rig.airborne());
            assert!(pose.leg_time > last, "the stride must not restart");
            last = pose.leg_time;
        }
    }

    #[test]
    fn uphill_sprint_keeps_stride_through_step_edge_slowdowns() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 3.6);
        i.sprinting = true;
        rig.update(&i);
        let mut phase = rig.pose().leg_time;
        for _ in 0..20 {
            for speed in [3.6, 1.6, 0.1, 0.1, 2.0] {
                i.grounded = speed == 3.6;
                i.ground_nearby = true;
                i.velocity = Vec3::Z * speed + Vec3::Y * 1.5;
                rig.update(&i);
                let pose = rig.pose();
                assert_eq!((pose.clip, pose.leg_clip), (Clip::Run, Clip::Run));
                if speed > MOVING_M_S { assert!(pose.leg_time > phase); }
                else { assert_eq!(pose.leg_time, phase); }
                phase = pose.leg_time;
            }
        }
        i.grounded = true;
        i.velocity = Vec3::ZERO;
        ticks(&mut rig, &i, 12);
        assert_eq!(rig.pose().leg_clip, Clip::Idle, "holding sprint into a wall still stops the stride");
        i.sprinting = false;
        i.velocity = Vec3::Z * 2.2;
        rig.update(&i);
        assert_eq!(rig.pose().leg_clip, Clip::Walk);
    }

    #[test]
    fn nearby_ground_does_not_hide_real_takeoff_fall_or_jet() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 3.6);
        rig.update(&i);
        i.grounded = false;
        i.ground_nearby = true;
        i.jump_count += 1;
        i.velocity += Vec3::Y * 2.1;
        rig.update(&i);
        assert!(rig.airborne());
        assert_eq!(rig.pose().clip, Clip::Idle);
        i.velocity = Vec3::Z * 3.6 - Vec3::Y;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::FlyFalling);
        i.grounded = true;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::Run);
        i.grounded = false;
        i.jetting = true;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::Fly);
    }

    #[test]
    fn a_real_drop_stays_airborne_near_the_floor_until_contact() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 3.6);
        rig.update(&i);
        i.grounded = false;
        i.velocity -= Vec3::Y * 4.0;
        ticks(&mut rig, &i, 30);
        assert_eq!(rig.pose().clip, Clip::FlyFalling);
        i.ground_nearby = true;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::FlyFalling);
        i.grounded = true;
        i.velocity = Vec3::ZERO;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::Land);
    }

    #[test]
    fn real_jump_and_long_drop_still_leave_the_ground() {
        // Jump: 2.1 m/s up, 1.62 m/s² pull; airborne once past the grace, falls on the way down.
        let jump: Vec<_> = (0..120).map(|n| (n == 0, 2.1 - 1.62 * (n as f32 / 60.0), false)).collect();
        let p = phases(&jump);
        assert_eq!(p[20], AirPhase::Rise);
        assert_eq!(p[100], AirPhase::Fall);
        // Walking off a cliff: slow at first, Ground only until COYOTE_MAX_S, then Fall.
        let drop: Vec<_> = (0..90).map(|n| (n == 0, -1.62 * (n as f32 / 60.0), false)).collect();
        let p = phases(&drop);
        assert_eq!(p[10], AirPhase::Ground);
        assert_eq!(p[89], AirPhase::Fall);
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
    fn falling_stows_tools_even_when_they_are_in_use() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, -Vec3::Y * 2.0);
        i.grounded = false;
        i.working = true;
        for tool in [Tool::Shovel, Tool::Vacuum, Tool::Pickaxe, Tool::HandDrill] {
            i.tool = tool;
            let pose = settle(&mut rig, &i, 40);
            assert_eq!((pose.clip, pose.leg_clip), (Clip::FlyFalling, Clip::FlyFalling), "{tool:?}");
            assert!(!pose.two_hand);
        }
        i.working = false;
        i.tool = Tool::Empty;
        i.velocity = Vec3::ZERO;
        settle(&mut rig, &i, 200);
        assert_eq!(rig.pose().clip, Clip::Idle, "empty hands hang in the idle pose when not falling");
        i.grounded = true;
        ticks(&mut rig, &i, 40);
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
    fn orbit_head_follows_the_view_within_the_limits_and_straightens_when_it_points_behind() {
        let deg = |a: f32| a.to_radians();
        for (view_yaw, want) in [(40.0f32, 40.0f32), (-40.0, -40.0), (0.0, 0.0), (90.0, 70.0), (-90.0, -70.0), (110.0, 70.0), (145.0, 35.0), (180.0, 0.0), (-180.0, 0.0)] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(at(view_yaw), Vec3::ZERO);
            i.orbit = true;
            let pose = settle(&mut rig, &i, 120);
            assert!((pose.head_yaw - deg(want)).abs() < deg(0.2), "view {view_yaw}: head yaw {} want {want}", pose.head_yaw.to_degrees());
            assert!(pose.head_yaw.abs() <= HEAD_YAW_MAX + 1e-4);
            // The torso stays: it ignores the camera while standing.
            assert!(pose.torso.dot(Vec3::Z) > 0.9999);
        }
        for (view_pitch, want) in [(20.0f32, 20.0f32), (-30.0, -30.0), (60.0, 60.0), (-80.0, -32.0), (85.0, 68.0)] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(Vec3::Z, Vec3::ZERO);
            i.orbit = true;
            i.pitch = deg(view_pitch);
            let pose = settle(&mut rig, &i, 120);
            assert!((pose.head_pitch - deg(want)).abs() < deg(0.2), "view pitch {view_pitch}: head pitch {}", pose.head_pitch.to_degrees());
        }
    }

    #[test]
    fn the_aimed_arm_points_from_the_shoulder_at_the_target_point() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::ZERO);
        i.aiming = true;
        // Target 30 degrees to the left and 20 degrees up of the torso, whatever the view says.
        i.aim_look = (at(30.0) * 20f32.to_radians().cos() + Vec3::Y * 20f32.to_radians().sin()).normalize();
        let pose = settle(&mut rig, &i, 120);
        assert!((pose.aim_yaw.to_degrees() - 30.0).abs() < 0.3 && (pose.aim_pitch.to_degrees() - 20.0).abs() < 0.3, "{} / {}", pose.aim_yaw.to_degrees(), pose.aim_pitch.to_degrees());
        // A target behind the back is limited to the side.
        i.aim_look = -Vec3::Z;
        assert!(settle(&mut rig, &i, 120).aim_yaw.abs() <= LEG_YAW_MAX + 1e-4);
    }

    #[test]
    fn orbit_head_moves_without_jumps_and_other_views_keep_the_old_behaviour() {
        // Camera sweeping all the way round: per tick the head moves by a bounded amount.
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
        assert!(worst < 5f32.to_radians(), "head jumped {} degrees in one tick", worst.to_degrees());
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
        let mut i = input(at(150.0), Vec3::ZERO);
        i.orbit = true;
        settle(&mut rig, &i, 120);
        let orbit_yaw = rig.pose().head_yaw.to_degrees();
        i.orbit = false;
        rig.update(&i);
        let first = rig.pose().head_yaw.to_degrees();
        assert!(first > orbit_yaw && first < 70.0, "head should start easing from {orbit_yaw} towards 70, was {first}");
    }

    #[test]
    fn orbit_torso_keeps_facing_the_camera_while_a_tool_is_used_and_walking() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, at(90.0) * 3.0);
        i.orbit = true;
        i.tool = Tool::Vacuum;
        i.working = true;
        let pose = settle(&mut rig, &i, 120);
        assert!(pose.torso.dot(Vec3::Z) > 0.999, "walking sideways with a working tool turned the body: {:?}", pose.torso);
        // Without the tool the body turns to the walking direction.
        i.working = false;
        i.tool = Tool::Empty;
        let pose = settle(&mut rig, &i, 120);
        assert!(pose.torso.dot(at(90.0)) > 0.99);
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
    fn empty_hands_idle_while_rising_and_fall_from_a_slow_drop_whatever_the_jetpack_does() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Y * 2.0);
        i.grounded = false;
        let pose = settle(&mut rig, &i, 30);
        assert_eq!((pose.clip, pose.leg_clip), (Clip::Idle, Clip::Idle), "rising");
        i.velocity = -Vec3::Y * 1.0;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::FlyFalling, "a slow drop already falls");
        i.velocity = -Vec3::Y * 0.2;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::Idle, "the apex is not a fall");
        // Dashing sideways or forward plays the flight clips; dashing downwards still flies.
        (i.dashing, i.jetting) = (true, true);
        i.velocity = Vec3::Z * 3.0;
        assert_eq!(settle(&mut rig, &i, 10).clip, Clip::Fly);
        i.velocity = at(90.0) * 3.0;
        assert_eq!(settle(&mut rig, &i, 10).clip, Clip::FlyLeft);
        i.velocity = Vec3::Z * 3.0 - Vec3::Y * 2.0;
        assert_eq!(settle(&mut rig, &i, 10).clip, Clip::Fly);
        // The tool stays stowed even if its action button is held.
        (i.dashing, i.jetting) = (false, false);
        i.velocity = -Vec3::Y * 6.0;
        i.tool = Tool::Shovel;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::FlyFalling);
        i.working = true;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::FlyFalling);
    }

    fn ticks(rig: &mut BodyRig, i: &RigInput, n: usize) {
        for _ in 0..n {
            rig.update(i);
        }
    }

    #[test]
    fn a_short_loss_of_ground_contact_on_a_step_keeps_the_stride() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 2.0);
        ticks(&mut rig, &i, 10);
        let walking = rig.pose().clip;
        i.grounded = false;
        i.velocity = Vec3::Z * 2.0 + Vec3::Y * 1.5;
        // 0.15 s of air: the contact lost on a voxel step.
        for _ in 0..9 {
            rig.update(&i);
            assert_eq!(rig.pose().clip, walking);
            assert!(!matches!(rig.pose().leg_clip, Clip::Fly | Clip::FlyFalling));
        }
        i.grounded = true;
        ticks(&mut rig, &i, 3);
        assert_eq!(rig.pose().clip, walking);
        assert_ne!(rig.pose().clip, Clip::Land);
    }

    #[test]
    fn dash_direction_picks_the_flight_clip_and_its_reflection() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Z * 3.0);
        i.grounded = false;
        (i.dashing, i.jetting) = (true, true);
        for (deg, clip, mirror) in [
            (0.0, Clip::Fly, FlyMirror::None),
            (90.0, Clip::FlyLeft, FlyMirror::None),
            (-90.0, Clip::FlyLeft, FlyMirror::Sides),
            (180.0, Clip::Fly, FlyMirror::FrontBack),
            (0.0, Clip::Fly, FlyMirror::None),
        ] {
            i.velocity = at(deg) * 3.0;
            let pose = settle(&mut rig, &i, 20);
            assert_eq!((pose.clip, pose.mirror), (clip, mirror), "{deg} degrees");
        }
        // Near a border the current pose holds on.
        i.velocity = at(65.0) * 3.0;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::Fly);
        i.velocity = at(80.0) * 3.0;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::FlyLeft);
        i.velocity = at(65.0) * 3.0;
        assert_eq!(settle(&mut rig, &i, 5).clip, Clip::FlyLeft);
        // Without a dash nothing is reflected.
        (i.dashing, i.jetting) = (false, false);
        i.velocity = at(-90.0) * 3.0;
        assert_eq!(settle(&mut rig, &i, 5).mirror, FlyMirror::None);
    }

    #[test]
    fn fall_and_landing_pick_their_clips() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::Y * 4.0);
        i.grounded = false;
        ticks(&mut rig, &i, 20);
        assert_eq!(rig.pose().clip, Clip::Idle);
        i.velocity = -Vec3::Y * 7.0;
        ticks(&mut rig, &i, 5);
        assert_eq!(rig.pose().clip, Clip::FlyFalling);
        i.grounded = true;
        i.velocity = Vec3::ZERO;
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::Land);
        assert!((rig.pose().time - LAND_FROM_S).abs() < 0.05, "landing starts late in the clip");
        ticks(&mut rig, &i, 8);
        assert!(rig.pose().time < LAND_FROM_S, "and runs backwards");
        ticks(&mut rig, &i, 30);
        assert_eq!(rig.pose().clip, Clip::Idle);
    }

    #[test]
    fn crouching_plays_the_crouch_clips() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::ZERO);
        i.tool = Tool::Shovel;
        i.crouch = true;
        ticks(&mut rig, &i, 30);
        let p = rig.pose();
        assert_eq!((p.clip, p.leg_clip), (Clip::CrouchIdle, Clip::CrouchIdle));
        assert_eq!(Clip::CrouchIdle.name(), "Anim_Walking_Down");
        assert_eq!(p.time, 0.0, "standing crouched holds the first frame");
        i.velocity = Vec3::Z;
        ticks(&mut rig, &i, 30);
        let p = rig.pose();
        assert_eq!((p.clip, p.leg_clip), (Clip::CrouchWalk, Clip::CrouchWalk));
        assert!(p.time > 0.1);
        assert_eq!(p.time, p.leg_time);
        i.velocity = Vec3::ZERO;
        ticks(&mut rig, &i, 30);
        let stopped = rig.pose();
        assert_eq!((stopped.clip, stopped.leg_clip), (Clip::CrouchIdle, Clip::CrouchIdle));
        assert_eq!((stopped.time, stopped.leg_time), (p.time, p.leg_time));
        i.velocity = Vec3::Z;
        rig.update(&i);
        assert!(rig.pose().time > stopped.time);
    }

    #[test]
    fn pure_strafing_never_flips_direction_or_clip() {
        for side in [90.0f32, -90.0] {
            let mut rig = BodyRig::new(Vec3::Z);
            let mut i = input(Vec3::Z, at(side) * 2.0);
            ticks(&mut rig, &i, 30);
            let first = rig.pose();
            for k in 0..240 {
                // The movement angle wobbles by up to 10 degrees around the sideways direction.
                let wobble = 10.0 * (k as f32 * 0.7).sin();
                i.velocity = at(side + wobble) * 2.0;
                rig.update(&i);
                let p = rig.pose();
                assert_eq!((p.clip, p.leg_clip), (first.clip, first.leg_clip), "clip changed at {k}");
                assert!(p.leg_time >= 0.0 || first.leg_time < 0.0);
                assert!((p.leg_yaw - first.leg_yaw).abs() < 0.5, "legs flipped at {k}: {} vs {}", p.leg_yaw, first.leg_yaw);
            }
        }
    }

    #[test]
    fn a_cut_off_dig_finishes_and_a_throw_keeps_the_standing_pose() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::ZERO);
        i.tool = Tool::Shovel;
        i.swing = Some(0.4);
        rig.update(&i);
        i.swing = None;
        // The swing is cut off (the blade filled up): the clip finishes, then the idle returns.
        rig.update(&i);
        assert_eq!(rig.pose().clip, Clip::ShovelDig);
        assert!(rig.pose().time > 0.4 * DIG_CLIP_S, "runs on towards the end");
        ticks(&mut rig, &i, 60);
        assert_eq!(rig.pose().clip, Clip::ShovelIdle);
        for extension in [0.2, 0.6, 1.0, 0.5, 0.0] {
            i.thrust = extension;
            rig.update(&i);
            assert_eq!(rig.pose().clip, Clip::ShovelIdle);
            assert_eq!(rig.pose().thrust, extension);
        }
        ticks(&mut rig, &i, 5);
        assert_eq!(rig.pose().clip, Clip::ShovelIdle);
    }

    #[test]
    fn a_loaded_shovel_holds_the_dig_grip_on_the_arms_only() {
        let mut rig = BodyRig::new(Vec3::Z);
        let mut i = input(Vec3::Z, Vec3::ZERO);
        i.tool = Tool::Shovel;
        i.carrying = true;
        ticks(&mut rig, &i, 60);
        let pose = rig.pose();
        assert_eq!(pose.grip, 1.0, "the arms take the grip");
        assert_eq!(pose.clip, Clip::ShovelIdle, "the body keeps its own clip");
        assert!(!pose.leg_clip.is_full_body(), "the legs never squat with the dig clip");
        // Empty blade or another tool: no grip.
        i.carrying = false;
        ticks(&mut rig, &i, 120);
        assert_eq!(rig.pose().grip, 0.0);
        i.carrying = true;
        i.tool = Tool::Pickaxe;
        ticks(&mut rig, &i, 120);
        assert_eq!(rig.pose().grip, 0.0);
        // The dig itself plays whole; the grip is already full when it ends (no idle in between).
        i.tool = Tool::Shovel;
        i.swing = Some(0.5);
        ticks(&mut rig, &i, 120);
        assert_eq!((rig.pose().clip, rig.pose().grip), (Clip::ShovelDig, 1.0));
        i.swing = None;
        ticks(&mut rig, &i, 60);
        assert_eq!((rig.pose().clip, rig.pose().grip), (Clip::ShovelIdle, 1.0));
    }
}
