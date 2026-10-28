//! Two-body orbit helpers for objects around the moon. Only the moon's gravity is modelled: its
//! own orbit around Earth is unaffected by losing mass (Kepler's third law for a body much
//! lighter than Earth does not depend on it) and rocket impulses are ignored.

use std::f64::consts::TAU;

use glam::DVec3;

/// Speed of a circular orbit at radius `r` metres around a body with gravitational parameter
/// `gm` (m³/s²).
pub fn circular_speed(gm: f64, r: f64) -> f64 {
    if gm <= 0.0 {
        return 0.0;
    }
    (gm / r).sqrt()
}

/// Speed needed at radius `r` to leave the body for good.
pub fn escape_speed(gm: f64, r: f64) -> f64 {
    if gm <= 0.0 {
        return 0.0;
    }
    (2.0 * gm / r).sqrt()
}

/// What an object will do under the moon's gravity alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Orbit {
    /// Closed ellipse: radii in metres from the moon's centre, period in seconds.
    Bound { periapsis: f64, apoapsis: f64, period: f64 },
    /// Enough energy to leave the moon's gravity for good.
    Escaping,
}

impl Orbit {
    /// Classifies a state vector (metres from the centre, metres per second).
    pub fn from_state(gm: f64, position: DVec3, velocity: DVec3) -> Self {
        if gm <= 0.0 {
            return Orbit::Escaping;
        }
        let r = position.length();
        let energy = 0.5 * velocity.length_squared() - gm / r;
        if energy >= 0.0 {
            return Orbit::Escaping;
        }
        let a = -gm / (2.0 * energy);
        let h = position.cross(velocity).length();
        let e = (1.0 + 2.0 * energy * h * h / (gm * gm)).max(0.0).sqrt();
        Orbit::Bound { periapsis: a * (1.0 - e), apoapsis: a * (1.0 + e), period: TAU * (a.powi(3) / gm).sqrt() }
    }

    /// A bound orbit whose periapsis is below `surface` hits the ground within one revolution.
    pub fn is_stable(&self, surface: f64) -> bool {
        matches!(self, Orbit::Bound { periapsis, .. } if *periapsis > surface)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_orbit_and_escape() {
        let gm = 4.0e5;
        let r = 250.0;
        let v = circular_speed(gm, r);
        match Orbit::from_state(gm, DVec3::new(r, 0.0, 0.0), DVec3::new(0.0, v, 0.0)) {
            Orbit::Bound { periapsis, apoapsis, period } => {
                assert!((periapsis - r).abs() < 1e-6 && (apoapsis - r).abs() < 1e-6);
                assert!((period - TAU * r / v).abs() < 1e-6);
            }
            Orbit::Escaping => panic!("circular orbit is bound"),
        }
        let fast = DVec3::new(0.0, escape_speed(gm, r) * 1.01, 0.0);
        assert_eq!(Orbit::from_state(gm, DVec3::new(r, 0.0, 0.0), fast), Orbit::Escaping);
    }

    #[test]
    fn suborbital_path_is_not_stable() {
        let gm = 4.0e5;
        let r = 250.0;
        let slow = DVec3::new(0.0, circular_speed(gm, r) * 0.5, 0.0);
        assert!(!Orbit::from_state(gm, DVec3::new(r, 0.0, 0.0), slow).is_stable(r));
    }
}
