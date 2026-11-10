//! Streaming order: which region is needed first, given where the camera is and where it is going.
//! Pure functions shared by the world's generation queue and the renderer's upload planner, so
//! both agree on "nearest first" and unit tests need no world or GPU.

use glam::Vec3;

/// Seconds of travel the order and the request set look ahead.
pub const LOOKAHEAD_S: f32 = 1.0;
/// Speed below which motion is noise (voxels per second, 0.5 m/s): no direction bias.
const MIN_SPEED: f32 = 5.0;
/// Speed cap (voxels per second, 60 m/s): a teleport or a hitch must not turn into a huge bias.
const MAX_SPEED: f32 = 600.0;
/// A single step longer than this (voxels) is a jump, not travel: the velocity restarts at zero.
const JUMP: f32 = 256.0;
/// Weight of the filtered velocity kept per update; the rest is the new sample.
const SMOOTH: f32 = 0.8;
/// Share of the travelled-ahead distance that counts as already close, and the surcharge on
/// ground behind the motion (it is left behind faster than it is needed).
const AHEAD_BONUS: f32 = 0.5;
const BEHIND_PENALTY: f32 = 0.5;

/// Filters the focus velocity (voxels per second) from one step of `delta` voxels over `dt` seconds.
pub fn smooth_velocity(previous: Vec3, delta: Vec3, dt: f32) -> Vec3 {
    if dt <= 1e-4 || delta.length() > JUMP {
        return Vec3::ZERO;
    }
    let sample = delta / dt;
    let speed = sample.length();
    let sample = if speed > MAX_SPEED { sample * (MAX_SPEED / speed) } else { sample };
    previous * SMOOTH + sample * (1.0 - SMOOTH)
}

/// Streaming priority of `point` (smaller = sooner), in voxels: the distance to the focus, cut by
/// half the distance covered towards the point within [`LOOKAHEAD_S`], and raised by half the
/// distance it lies behind the motion. Stationary focus: plain distance. Monotone along the
/// direction of travel, so a nearer region ahead always precedes a farther one.
pub fn priority(point: Vec3, focus: Vec3, velocity: Vec3) -> f32 {
    let offset = point - focus;
    let distance = offset.length();
    let speed = velocity.length();
    if speed < MIN_SPEED {
        return distance;
    }
    let along = offset.dot(velocity / speed);
    if along >= 0.0 {
        distance - AHEAD_BONUS * along.min(speed * LOOKAHEAD_S)
    } else {
        distance - BEHIND_PENALTY * along
    }
}

/// Points of the predicted path (excluding the focus), every `step` voxels up to the lookahead.
/// Empty for a stationary focus.
pub fn path_ahead(focus: Vec3, velocity: Vec3, step: f32) -> impl Iterator<Item = Vec3> {
    let speed = velocity.length();
    let reach = if speed < MIN_SPEED { 0.0 } else { speed * LOOKAHEAD_S };
    let dir = if speed < MIN_SPEED { Vec3::ZERO } else { velocity / speed };
    let count = if reach > 0.0 { (reach / step).ceil() as u32 } else { 0 };
    (1..=count).map(move |i| focus + dir * (i as f32 * step).min(reach))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_priority_is_plain_distance() {
        let f = Vec3::new(10.0, 20.0, 30.0);
        let p = Vec3::new(50.0, 20.0, 30.0);
        assert_eq!(priority(p, f, Vec3::ZERO), 40.0);
        assert_eq!(priority(p, f, Vec3::splat(1.0)), 40.0, "noise-level speed gives no bias");
    }

    #[test]
    fn ahead_comes_before_equally_near_ground_beside_and_behind() {
        let v = Vec3::new(100.0, 0.0, 0.0);
        let ahead = priority(Vec3::new(64.0, 0.0, 0.0), Vec3::ZERO, v);
        let beside = priority(Vec3::new(0.0, 0.0, 64.0), Vec3::ZERO, v);
        let behind = priority(Vec3::new(-64.0, 0.0, 0.0), Vec3::ZERO, v);
        assert!(ahead < beside && beside < behind, "{ahead} {beside} {behind}");
    }

    #[test]
    fn nearer_ahead_always_precedes_farther_ahead() {
        let v = Vec3::new(0.0, 0.0, 80.0);
        let mut last = -1.0;
        for step in 0..60 {
            let p = priority(Vec3::new(0.0, 0.0, step as f32 * 8.0), Vec3::ZERO, v);
            assert!(p >= last, "not monotone at {step}: {p} < {last}");
            last = p;
        }
    }

    #[test]
    fn the_region_underfoot_is_never_starved_by_the_far_lookahead() {
        let v = Vec3::new(300.0, 0.0, 0.0);
        let underfoot = priority(Vec3::new(16.0, 0.0, 16.0), Vec3::ZERO, v);
        let far_ahead = priority(Vec3::new(280.0, 0.0, 0.0), Vec3::ZERO, v);
        assert!(underfoot < far_ahead);
    }

    #[test]
    fn velocity_filter_follows_steady_motion_and_resets_on_jumps() {
        let mut v = Vec3::ZERO;
        for _ in 0..60 {
            v = smooth_velocity(v, Vec3::new(1.0, 0.0, 0.0), 1.0 / 60.0);
        }
        assert!((v.x - 60.0).abs() < 1.0, "{v}");
        assert_eq!(smooth_velocity(v, Vec3::new(5000.0, 0.0, 0.0), 0.016), Vec3::ZERO);
        let capped = smooth_velocity(Vec3::ZERO, Vec3::new(200.0, 0.0, 0.0), 0.016);
        assert!(capped.length() <= MAX_SPEED);
    }

    #[test]
    fn path_covers_the_lookahead_and_is_empty_when_still() {
        assert_eq!(path_ahead(Vec3::ZERO, Vec3::ZERO, 32.0).count(), 0);
        let points: Vec<_> = path_ahead(Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0), 32.0).collect();
        assert_eq!(points.len(), 4);
        assert_eq!(*points.last().unwrap(), Vec3::new(100.0, 0.0, 0.0));
    }
}
