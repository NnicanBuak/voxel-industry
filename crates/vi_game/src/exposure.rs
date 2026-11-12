//! Eye adaptation: the exposure follows how bright the camera's surroundings are, so caves open
//! up and sunlit ground does not blow out. Pure logic; the caller feeds measurements.

/// Exposure in direct sunlight on open ground.
pub const SUN_EXPOSURE: f32 = 0.95;
/// Lowest and highest exposure ever produced.
pub const MIN_EXPOSURE: f32 = 0.8;
pub const MAX_EXPOSURE: f32 = 1.7;
/// Time constant of the adaptation, seconds: about 63 % of a change is done after this long.
pub const ADAPTATION_TIME_S: f32 = 0.6;

/// Exposure the eye settles at.
///
/// `sky` is the sky light at the camera, 0 (sealed) .. 1 (open); `sun_visibility` the share of
/// the sun disk that can be seen, 0..1; `day` is 0 at night and 1 in full daylight. Non-finite
/// inputs count as the darkest case.
pub fn target_exposure(sky: f32, sun_visibility: f32, day: f32) -> f32 {
    let unit = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
    let (sky, sun, day) = (unit(sky), unit(sun_visibility), unit(day));
    // Open sky alone gives a quarter of the light; direct sun in daytime the rest.
    let light = sky * (0.25 + 0.75 * sun * day);
    (MAX_EXPOSURE + (SUN_EXPOSURE - MAX_EXPOSURE) * light).clamp(MIN_EXPOSURE, MAX_EXPOSURE)
}

/// Smoothed exposure of the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeAdaptation {
    exposure: f32,
    target: f32,
}

impl Default for EyeAdaptation {
    fn default() -> Self {
        Self { exposure: 1.0, target: 1.0 }
    }
}

impl EyeAdaptation {
    /// Current exposure multiplier, always within [`MIN_EXPOSURE`], [`MAX_EXPOSURE`].
    pub fn exposure(&self) -> f32 {
        self.exposure
    }

    pub fn target(&self) -> f32 {
        self.target
    }

    /// Advances by `dt` seconds. `sky` is `None` while the light field around the camera has
    /// not loaded: the previous target stays.
    pub fn update(&mut self, dt: f32, sky: Option<f32>, sun_visibility: f32, day: f32) {
        if let Some(sky) = sky {
            self.target = target_exposure(sky, sun_visibility, day);
        }
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let blend = 1.0 - (-dt / ADAPTATION_TIME_S).exp();
        self.exposure = (self.exposure + (self.target - self.exposure) * blend).clamp(MIN_EXPOSURE, MAX_EXPOSURE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caves_are_exposed_higher_than_sunlit_ground() {
        let cave = target_exposure(0.0, 0.0, 1.0);
        let sun = target_exposure(1.0, 1.0, 1.0);
        let night = target_exposure(1.0, 0.0, 0.0);
        assert!(cave > sun, "{cave} vs {sun}");
        assert!(night > sun && night < cave);
        assert_eq!(cave, MAX_EXPOSURE);
        assert!((sun - SUN_EXPOSURE).abs() < 1e-6);
    }

    #[test]
    fn about_63_percent_of_the_way_after_one_time_constant() {
        let mut eye = EyeAdaptation::default();
        eye.update(0.0, Some(1.0), 1.0, 1.0);
        eye.update(0.0, Some(1.0), 1.0, 1.0);
        let start = eye.exposure();
        // Walk into a cave and adapt for 0.6 s in 60 frames.
        for _ in 0..60 {
            eye.update(0.01, Some(0.0), 0.0, 1.0);
        }
        let path = (eye.exposure() - start) / (eye.target() - start);
        assert!((path - 0.632).abs() < 0.01, "{path}");
    }

    #[test]
    fn exposure_stays_within_limits_for_any_input() {
        let mut eye = EyeAdaptation::default();
        for (dt, sky, sun, day) in [
            (1000.0, Some(f32::NAN), f32::INFINITY, -5.0),
            (f32::NAN, Some(-3.0), 7.0, f32::NAN),
            (-1.0, Some(100.0), 1.0, 1.0),
            (0.5, None, 0.0, 0.0),
            (10.0, Some(0.0), 0.0, 0.0),
        ] {
            eye.update(dt, sky, sun, day);
            assert!((MIN_EXPOSURE..=MAX_EXPOSURE).contains(&eye.exposure()), "{}", eye.exposure());
            assert!((MIN_EXPOSURE..=MAX_EXPOSURE).contains(&eye.target()));
        }
    }

    #[test]
    fn unknown_light_keeps_the_previous_target() {
        let mut eye = EyeAdaptation::default();
        eye.update(0.1, Some(0.0), 0.0, 1.0);
        let target = eye.target();
        eye.update(0.1, None, 1.0, 1.0);
        assert_eq!(eye.target(), target);
    }
}
