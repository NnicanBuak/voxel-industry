//! Render-only remote pose stream, independent of deterministic lockstep.
//! Received samples are timestamped locally; prediction never writes player/world state.

use std::{collections::VecDeque, time::{Duration, Instant}};
use glam::Vec3;
use crate::{body_rig::BodyPose, tool_model::HeldTool};

pub(crate) const POSE_PREFIX: &[u8; 3] = b"VP2";
pub(crate) const POSE_INTERVAL: Duration = Duration::from_millis(50);
const MAX_PACKET: usize = 1170;
const HEADER: usize = 19;
const INTERPOLATION_DELAY: Duration = Duration::from_millis(30);
const MAX_PREDICTION: Duration = Duration::from_millis(100);
const MAX_SAMPLE_GAP: Duration = Duration::from_millis(250);
const MAX_DISPLACEMENT: f32 = 2.5 * vi_core::units::VOXELS_PER_METRE;
const TELEPORT_DISTANCE: f32 = 8.0 * vi_core::units::VOXELS_PER_METRE;
#[cfg(any(debug_assertions, test))]
pub(crate) const PUPPET_ONE_WAY: Duration = Duration::from_millis(45);

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct VisualPose {
    pub feet: Vec3,
    pub heading: Vec3,
    /// In world voxels per second, like Player.velocity.
    pub velocity: Vec3,
    pub pitch: f32,
    pub grounded: bool,
    /// A cosmetic arrival clock; the avatar is hidden until the sender finishes.
    pub arrival_s: Option<f32>,
    /// Leaned body axis (jet-dash), separate from the radial physics up.
    pub body_up: Option<Vec3>,
    pub body: Option<BodyPose>,
    pub held: Option<HeldTool>,
}

fn finite(x: f32) -> bool { x.is_finite() && x.abs() <= 1.0e7 }
fn angle(x: f32) -> bool { x.is_finite() && x.abs() <= std::f32::consts::TAU }
fn fraction(x: f32) -> bool { x.is_finite() && (0.0..=1.0).contains(&x) }
fn direction(v: Vec3) -> bool { v.is_finite() && v.length_squared() > 0.01 && v.length_squared() < 4.0 }

impl VisualPose {
    pub(crate) fn valid(&self) -> bool {
        self.feet.is_finite() && self.feet.abs().max_element() < 1.0e8
            && self.velocity.is_finite() && self.velocity.abs().max_element() < 1.0e5
            && direction(self.heading) && angle(self.pitch)
            && self.arrival_s.is_none_or(|t| t.is_finite() && (-3.0..=crate::tutorial::LANDING_END_S).contains(&t))
            && self.body_up.is_none_or(direction)
            && self.body.is_none_or(|b| {
                direction(b.torso)
                    && [b.head_yaw,b.head_pitch,b.aim_yaw,b.aim_pitch,b.leg_yaw,b.twist].into_iter().all(angle)
                    && [b.time,b.leg_time,b.breath].into_iter().all(finite)
                    && [b.aim_weight,b.idle_arms,b.grip].into_iter().all(fraction)
                    && b.fade.is_none_or(|(_, t, w)| finite(t) && fraction(w))
                    && b.leg_fade.is_none_or(|(_, t, w)| finite(t) && fraction(w))
                    && b.throw.is_none_or(fraction)
            })
            && self.held.is_none_or(|h| {
                finite(h.time) && fraction(h.fill) && (1..=4).contains(&h.level) && h.swing.is_none_or(fraction)
                    && h.payload.is_none_or(|(m,f)| m < 256 && fraction(f))
                    && h.visual_swing.is_none_or(|s| [s.lift,s.reach,s.pitch].into_iter().all(|v| v.is_finite() && v.abs() < 10.0))
            })
    }
}

/// A compact, versioned cosmetic packet, never a simulation command.
pub(crate) fn encode(manifest: u64, sequence: u64, pose: VisualPose) -> Option<Vec<u8>> {
    if !pose.valid() { return None; }
    let payload = bincode::serialize(&pose).ok()?;
    if payload.len() > MAX_PACKET - HEADER { return None; }
    let mut bytes = POSE_PREFIX.to_vec();
    bytes.extend_from_slice(&manifest.to_le_bytes());
    bytes.extend_from_slice(&sequence.to_le_bytes());
    bytes.extend_from_slice(&payload);
    Some(bytes)
}

pub(crate) fn decode(manifest: u64, bytes: &[u8]) -> Option<(u64, VisualPose)> {
    if bytes.len() <= HEADER || bytes.len() > MAX_PACKET || !bytes.starts_with(POSE_PREFIX) { return None; }
    if u64::from_le_bytes(bytes[3..11].try_into().ok()?) != manifest { return None; }
    let sequence = u64::from_le_bytes(bytes[11..19].try_into().ok()?);
    let pose: VisualPose = bincode::deserialize(&bytes[HEADER..]).ok()?;
    pose.valid().then_some((sequence, pose))
}

#[derive(Clone, Copy)]
struct TimedPose { sequence: u64, received: Instant, pose: VisualPose }

#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderSample {
    pub pose: VisualPose,
    /// Extrapolation actually applied, bounded to MAX_PREDICTION.
    pub predicted_ms: u32,
}

#[derive(Default)]
pub(crate) struct PoseTrack { samples: VecDeque<TimedPose> }

fn unit_lerp(a: Vec3, b: Vec3, t: f32) -> Vec3 { a.lerp(b,t).normalize_or(b.normalize_or(Vec3::Z)) }
fn lerp(a: f32, b: f32, t: f32) -> f32 { a + (b-a)*t }

fn interpolate_body(a: BodyPose, b: BodyPose, t: f32) -> BodyPose {
    let mut r = if t < 0.5 { a } else { b };
    r.torso = unit_lerp(a.torso, b.torso, t);
    r.head_yaw = lerp(a.head_yaw, b.head_yaw, t);
    r.head_pitch = lerp(a.head_pitch, b.head_pitch, t);
    r.aim_yaw = lerp(a.aim_yaw, b.aim_yaw, t);
    r.aim_pitch = lerp(a.aim_pitch, b.aim_pitch, t);
    r.aim_weight = lerp(a.aim_weight, b.aim_weight, t);
    r.leg_yaw = lerp(a.leg_yaw, b.leg_yaw, t);
    r.breath = lerp(a.breath, b.breath, t);
    r.idle_arms = lerp(a.idle_arms, b.idle_arms, t);
    r.grip = lerp(a.grip, b.grip, t);
    r.twist = lerp(a.twist, b.twist, t);
    if a.clip == b.clip { r.time = lerp(a.time,b.time,t); }
    if a.leg_clip == b.leg_clip { r.leg_time = lerp(a.leg_time,b.leg_time,t); }
    if let (Some(a), Some(b)) = (a.throw, b.throw) { r.throw = Some(lerp(a,b,t)); }
    if let (Some((ca,ta,wa)), Some((cb,tb,wb))) = (a.fade,b.fade) {
        if ca == cb { r.fade = Some((ca,lerp(ta,tb,t),lerp(wa,wb,t))); }
    }
    if let (Some((ca,ta,wa)), Some((cb,tb,wb))) = (a.leg_fade,b.leg_fade) {
        if ca == cb { r.leg_fade = Some((ca,lerp(ta,tb,t),lerp(wa,wb,t))); }
    }
    r
}

fn interpolate(a: VisualPose, b: VisualPose, t: f32) -> VisualPose {
    if a.feet.distance_squared(b.feet) > TELEPORT_DISTANCE*TELEPORT_DISTANCE { return if t < 1.0 { a } else { b }; }
    let mut r = if t < 0.5 { a } else { b };
    r.arrival_s = match (a.arrival_s, b.arrival_s) {
        (Some(a), Some(b)) => Some(lerp(a, b, t)),
        (Some(a), None) if t < 1.0 => Some(a),
        (_, b) => b,
    };
    r.feet = a.feet.lerp(b.feet,t);
    r.heading = unit_lerp(a.heading,b.heading,t);
    r.velocity = a.velocity.lerp(b.velocity,t);
    r.pitch = lerp(a.pitch,b.pitch,t);
    if let (Some(a),Some(b)) = (a.body_up,b.body_up) { r.body_up = Some(unit_lerp(a,b,t)); }
    if let (Some(a),Some(b)) = (a.body,b.body) { r.body = Some(interpolate_body(a,b,t)); }
    if let (Some(a),Some(b)) = (a.held,b.held) {
        if a.tool == b.tool {
            if let Some(h) = &mut r.held {
                h.time = lerp(a.time,b.time,t);
                h.fill = lerp(a.fill,b.fill,t);
                if let (Some(a),Some(b)) = (a.swing,b.swing) { h.swing = Some(lerp(a,b,t)); }
                if let (Some(a),Some(b)) = (a.visual_swing,b.visual_swing) {
                    h.visual_swing = Some(crate::tool_model::SwingPose {
                        lift: lerp(a.lift,b.lift,t), reach: lerp(a.reach,b.reach,t), pitch: lerp(a.pitch,b.pitch,t),
                    });
                }
            }
        }
    }
    r
}

impl PoseTrack {
    pub(crate) fn push(&mut self, sequence: u64, pose: VisualPose, received: Instant) {
        if !pose.valid() || self.samples.back().is_some_and(|last| sequence <= last.sequence || received < last.received) { return; }
        // The newest pose replaces same-instant packets; no division by zero on batching.
        if self.samples.back().is_some_and(|last| received == last.received) { self.samples.pop_back(); }
        if self.samples.len() >= 8 { self.samples.pop_front(); }
        self.samples.push_back(TimedPose { sequence, received, pose });
    }

    pub(crate) fn sample(&self, now: Instant) -> Option<RenderSample> {
        let first = *self.samples.front()?;
        let last = *self.samples.back()?;
        let target = now.checked_sub(INTERPOLATION_DELAY).unwrap_or(now);
        if target <= first.received { return Some(RenderSample { pose: first.pose, predicted_ms: 0 }); }
        let mut previous = first;
        for &next in self.samples.iter().skip(1) {
            if target <= next.received {
                let interval = next.received.duration_since(previous.received);
                let pose = if target == next.received { next.pose } else if interval > MAX_SAMPLE_GAP { previous.pose } else {
                    let t = (target.duration_since(previous.received).as_secs_f32()/interval.as_secs_f32()).clamp(0.0,1.0);
                    interpolate(previous.pose,next.pose,t)
                };
                return Some(RenderSample { pose, predicted_ms: 0 });
            }
            previous = next;
        }
        let dt = target.saturating_duration_since(last.received).min(MAX_PREDICTION);
        let mut pose = last.pose;
        let dt_s = dt.as_secs_f32();
        // This is a visual approximation only. Clamp the displacement and time,
        // freeze after a dropped snapshot and never extrapolate authoritative actions.
        pose.feet += (pose.velocity * dt_s).clamp_length_max(MAX_DISPLACEMENT);
        if let Some(t) = &mut pose.arrival_s { *t = (*t + dt_s).min(crate::tutorial::LANDING_END_S); }
        let prev = self.samples.iter().rev().nth(1);
        if let (Some(body),Some(prev)) = (&mut pose.body,prev) {
            if let Some(old) = prev.pose.body {
                let interval = last.received.duration_since(prev.received);
                if interval <= MAX_SAMPLE_GAP && interval > Duration::ZERO {
                    let inv = 1.0/interval.as_secs_f32();
                    if body.clip == old.clip { body.time += ((body.time-old.time)*inv).clamp(-5.0,5.0)*dt_s; }
                    if body.leg_clip == old.leg_clip { body.leg_time += ((body.leg_time-old.leg_time)*inv).clamp(-5.0,5.0)*dt_s; }
                }
            }
            body.breath += dt_s;
        }
        if let Some(held) = &mut pose.held { held.time += dt_s; }
        Some(RenderSample { pose, predicted_ms: dt.as_millis() as u32 })
    }
}

#[cfg(any(debug_assertions, test))]
pub(crate) struct DebugPuppet {
    pub offset: Vec3,
    pending: VecDeque<(Instant, Vec<u8>)>,
    track: PoseTrack,
}

#[cfg(any(debug_assertions, test))]
impl DebugPuppet {
    pub(crate) fn new(offset: Vec3) -> Self {
        Self { offset, pending: VecDeque::new(), track: PoseTrack::default() }
    }

    pub(crate) fn enqueue(&mut self, now: Instant, packet: Vec<u8>) {
        if self.pending.len() >= 64 { self.pending.pop_front(); }
        self.pending.push_back((now + PUPPET_ONE_WAY, packet));
    }

    pub(crate) fn pump(&mut self, now: Instant, manifest: u64) {
        while self.pending.front().is_some_and(|(due,_)| *due <= now) {
            let (due,packet) = self.pending.pop_front().unwrap();
            if let Some((sequence,pose)) = decode(manifest,&packet) { self.track.push(sequence,pose,due); }
        }
    }

    pub(crate) fn sample(&self, now: Instant) -> Option<RenderSample> {
        let mut sample = self.track.sample(now)?;
        sample.pose.feet += self.offset;
        Some(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pose(x: f32, vx: f32) -> VisualPose {
        VisualPose { feet: Vec3::X*x, heading: Vec3::Z, velocity: Vec3::X*vx,
            pitch: 0.0, grounded: true, arrival_s: None, body_up: None, body: None, held: None }
    }

    #[test]
    fn arrival_clock_roundtrips_and_cannot_predict_an_early_avatar() {
        let now = Instant::now();
        let mut arrival = pose(0.0, 0.0);
        arrival.arrival_s = Some(9.9);
        let (_, decoded) = decode(7, &encode(7, 1, arrival).unwrap()).unwrap();
        assert_eq!(decoded.arrival_s, arrival.arrival_s);
        let mut track = PoseTrack::default();
        track.push(1, decoded, now);
        assert!(track.sample(now + Duration::from_secs(2)).unwrap().pose.arrival_s.is_some());
        track.push(2, pose(0.0, 0.0), now + Duration::from_millis(100));
        assert!(track.sample(now + Duration::from_millis(80)).unwrap().pose.arrival_s.is_some());
        assert!(track.sample(now + Duration::from_millis(150)).unwrap().pose.arrival_s.is_none());
    }

    #[test]
    fn sequence_interpolates_and_prediction_is_bounded() {
        let now = Instant::now();
        let mut track = PoseTrack::default();
        track.push(1,pose(0.0,20.0),now);
        track.push(2,pose(1.0,20.0),now+Duration::from_millis(50));
        track.push(1,pose(100.0,100.0),now+Duration::from_millis(60)); // stale
        assert!((track.sample(now+Duration::from_millis(55)).unwrap().pose.feet.x-0.5).abs()<0.001);
        let sample = track.sample(now+Duration::from_secs(2)).unwrap();
        assert_eq!(sample.predicted_ms,100);
        assert!((sample.pose.feet.x-3.0).abs()<0.001);
        assert_eq!(track.sample(now+Duration::from_secs(3)).unwrap().pose.feet,sample.pose.feet);
    }

    #[test]
    fn puppet_uses_the_same_wire_and_predictor_after_half_rtt() {
        let now=Instant::now();
        let packet=encode(7,1,pose(0.0,20.0)).unwrap();
        assert!(decode(8,&packet).is_none());
        let mut puppet=DebugPuppet::new(Vec3::Y*2.0);
        puppet.enqueue(now,packet);
        puppet.pump(now+Duration::from_millis(44),7);
        assert!(puppet.sample(now+Duration::from_millis(44)).is_none());
        puppet.pump(now+Duration::from_millis(45),7);
        assert_eq!(puppet.sample(now+Duration::from_millis(45)).unwrap().pose.feet,Vec3::Y*2.0);
        let sample=puppet.sample(now+Duration::from_millis(100)).unwrap();
        assert_eq!(sample.predicted_ms,25);
        assert!((sample.pose.feet.x-0.5).abs()<0.001);
    }

    #[test]
    fn animated_player_and_held_tool_survive_the_visual_wire() {
        use crate::{body_rig::{BodyRig, Clip}, tool_model::SwingPose, tools::Tool};
        let now = Instant::now();
        let mut a = pose(0.0, 20.0);
        let mut body = BodyRig::standing(Vec3::Z, 0.2, Vec3::Y);
        body.clip = Clip::DrillWork;
        body.time = 0.2;
        a.body = Some(body);
        a.body_up = Some(Vec3::new(0.0, 1.0, 0.2).normalize());
        a.held = Some(HeldTool {
            tool: Tool::HandDrill, fill: 0.4, working: true, time: 1.0,
            swing: None, visual_swing: Some(SwingPose { lift: 0.1, reach: 0.2, pitch: 0.3 }),
            level: 2, payload: None,
        });
        let bytes = encode(7, 1, a).expect("animated pose fits a native packet");
        assert!(bytes.len() <= MAX_PACKET);
        let (seq, decoded) = decode(7, &bytes).unwrap();
        assert_eq!(seq, 1);
        assert_eq!(decoded.body.unwrap().clip, Clip::DrillWork);
        assert_eq!(decoded.body_up, a.body_up);
        assert_eq!(decoded.held.unwrap().tool, Tool::HandDrill);
        assert!(decoded.held.unwrap().working);
        let mut b = a;
        b.feet = Vec3::X;
        b.body.as_mut().unwrap().time = 0.3;
        b.held.as_mut().unwrap().time = 1.1;
        let mut track = PoseTrack::default();
        track.push(seq, decoded, now);
        track.push(2, b, now + POSE_INTERVAL);
        let middle = track.sample(now + Duration::from_millis(55)).unwrap().pose;
        assert!((middle.body.unwrap().time - 0.25).abs() < 0.001);
        assert!((middle.held.unwrap().time - 1.05).abs() < 0.001);
    }

    #[test]
    fn visual_packets_reject_invalid_data_and_teleports_do_not_sweep() {
        assert!(encode(7,1,pose(f32::NAN,0.0)).is_none());
        let now=Instant::now();
        let mut track=PoseTrack::default();
        track.push(1,pose(0.0,0.0),now);
        track.push(2,pose(TELEPORT_DISTANCE*2.0,0.0),now+Duration::from_millis(50));
        assert_eq!(track.sample(now+Duration::from_millis(55)).unwrap().pose.feet,Vec3::ZERO);
    }
}
