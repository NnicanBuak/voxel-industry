//! Cave ambient layer: a light-field-free lift of the darkest radiance around the camera.
//!
//! The WGSL mirror is `cave_ambient_lift` in `common.wgsl`; keep both in step.

/// Strength (linear radiance) that slider 1.0 stands for: 0.4 of the former 0.07 floor.
pub const STRENGTH_UNIT: f32 = 0.07 * 0.4;
/// Radiance scale of the lift: the lift halves each time the surface radiance grows by `KNEE * ln 2`.
pub const KNEE: f32 = 0.12;
/// Metres per voxel edge (the shader works in voxels).
pub const VOXELS_PER_METRE: f32 = 10.0;
const RADIUS_BASE_M: f32 = 20.0;
const RADIUS_PER_SLIDER_M: f32 = 8.0;
const RADIUS_MAX_M: f32 = 48.0;

/// Peak lift (linear radiance, at the camera and zero surface radiance) for a slider value.
pub fn strength(slider: f32) -> f32 {
    slider.clamp(0.0, 3.0) * STRENGTH_UNIT
}

/// Radius (m) of the ambient zone; grows with the slider up to a cap, 0 when the slider is 0.
pub fn radius_m(slider: f32) -> f32 {
    let s = slider.clamp(0.0, 3.0);
    if s <= 0.0 {
        return 0.0;
    }
    (RADIUS_BASE_M + RADIUS_PER_SLIDER_M * s).min(RADIUS_MAX_M)
}

/// Smooth weight, 1 at the camera and exactly 0 (with zero slope) at `radius_m`.
pub fn falloff(dist_m: f32, radius_m: f32) -> f32 {
    if radius_m <= 0.0 {
        return 0.0;
    }
    let t = (1.0 - dist_m / radius_m).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Radiance after the ambient layer: dark values are raised, bright ones are left alone.
pub fn lift(radiance: f32, slider: f32, dist_m: f32) -> f32 {
    let w = falloff(dist_m, radius_m(slider));
    radiance + strength(slider) * w * (-radiance / KNEE).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_slider_is_forty_percent_of_old_floor() {
        assert!((strength(1.0) - 0.07 * 0.4).abs() < 1e-9);
        assert!((lift(0.0, 1.0, 0.0) - 0.028).abs() < 1e-6);
    }

    #[test]
    fn zero_outside_radius_and_slider_zero() {
        let r = radius_m(1.0);
        assert_eq!(lift(0.0, 1.0, r), 0.0);
        assert_eq!(lift(0.0, 1.0, r + 50.0), 0.0);
        assert_eq!(lift(0.3, 0.0, 1.0), 0.3);
        assert_eq!(radius_m(0.0), 0.0);
    }

    #[test]
    fn falloff_is_monotone_and_smooth() {
        let r = radius_m(1.0);
        let mut prev = f32::MAX;
        for i in 0..=200 {
            let w = falloff(r * i as f32 / 200.0, r);
            assert!(w <= prev + 1e-7);
            // No step: neighbouring samples differ by a small amount.
            if prev != f32::MAX {
                assert!(prev - w < 0.03);
            }
            prev = w;
        }
        assert_eq!(falloff(0.0, r), 1.0);
        assert!(falloff(r * 0.999, r) < 1e-5);
    }

    #[test]
    fn lift_is_monotone_in_radiance_and_keeps_bright() {
        for slider in [0.5, 1.0, 3.0] {
            let mut prev = -1.0;
            for i in 0..400 {
                let l = lift(i as f32 * 0.005, slider, 3.0);
                assert!(l >= prev, "slider {slider}");
                prev = l;
            }
            // A bright lamp surface is nearly untouched.
            assert!(lift(1.0, slider, 0.0) - 1.0 < 1e-3);
        }
    }

    #[test]
    fn slider_raises_darks_and_radius() {
        assert!(lift(0.0, 2.0, 5.0) > lift(0.0, 1.0, 5.0));
        assert!(radius_m(2.0) > radius_m(1.0));
        assert!(radius_m(3.0) <= RADIUS_MAX_M);
        assert!((24.0..=32.0).contains(&radius_m(1.0)));
    }
}
