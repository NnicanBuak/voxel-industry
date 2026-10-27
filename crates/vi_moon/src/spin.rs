use std::f64::consts::TAU;

use glam::{DMat3, DQuat, DVec3, Vec3};
use serde::{Deserialize, Serialize};

/// Rotation of the moon as a free rigid body.
///
/// Angular momentum is conserved in the inertial frame; it only changes when mass ships off the
/// moon ([`Spin::depart`]). The angular velocity follows from the current inertia, so moving mass
/// inwards spins the moon up, taking mass from the equator or lifting it out of deep pits slows
/// it, and an uneven moon precesses.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spin {
    /// Body-to-inertial rotation.
    orientation: DQuat,
    /// Inertial frame, kg·m²/s.
    angular_momentum: DVec3,
    /// Body frame, rad/s.
    omega: DVec3,
    /// Physical seconds elapsed.
    time: f64,
}

impl Spin {
    /// Starts rotating about the body-frame `axis` with period `period_s`.
    pub fn new(axis: DVec3, period_s: f64, inertia: f64) -> Self {
        let omega = axis.normalize() * (TAU / period_s);
        Self { orientation: DQuat::IDENTITY, angular_momentum: omega * inertia, omega, time: 0.0 }
    }

    /// Angular velocity in the body frame, rad/s.
    pub fn omega(&self) -> DVec3 {
        self.omega
    }

    /// Angular momentum in the inertial frame, kg·m²/s.
    pub fn angular_momentum(&self) -> DVec3 {
        self.angular_momentum
    }

    pub fn orientation(&self) -> DQuat {
        self.orientation
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// Time for one revolution, s (infinite when not spinning).
    pub fn period(&self) -> f64 {
        let w = self.omega.length();
        if w > 0.0 {
            TAU / w
        } else {
            f64::INFINITY
        }
    }

    /// Advances by `dt` physical seconds under the given body-frame inertia tensor.
    pub fn step(&mut self, inertia: DMat3, dt: f64) {
        let l_body = self.orientation.inverse() * self.angular_momentum;
        if inertia.determinant().abs() > 1e-30 {
            self.omega = inertia.inverse() * l_body;
        }
        let angle = self.omega * dt;
        if angle.length_squared() > 0.0 {
            self.orientation = (self.orientation * DQuat::from_scaled_axis(angle)).normalize();
        }
        self.time += dt;
    }

    /// Mass `mass_kg` leaves the moon from `r` (body-frame metres from the centre of mass) with
    /// `velocity` (body-frame m/s, relative to the ground there). It carries away the angular
    /// momentum of the rotating ground it started from plus its own motion.
    pub fn depart(&mut self, r: DVec3, mass_kg: f64, velocity: DVec3) {
        let r_in = self.orientation * r;
        let v_in = self.orientation * (self.omega.cross(r) + velocity);
        self.angular_momentum -= r_in.cross(v_in) * mass_kg;
    }

    /// Direction fixed in inertial space, expressed in the body frame.
    pub fn to_body(&self, inertial: Vec3) -> Vec3 {
        (self.orientation.inverse() * inertial.as_dvec3()).as_vec3()
    }
}

/// Earth and the sun as seen from the moon's frame.
///
/// Earth circles the sky once per orbit in the inertial frame (the orbit of the moon is not
/// affected by its mass); a tidally locked moon turns at the same rate and keeps Earth still.
/// The sun is fixed in inertial space (the yearly motion is ignored).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Sky {
    earth0: Vec3,
    sun: Vec3,
    axis: Vec3,
    /// Mean motion of the orbit, rad/s.
    pub orbit_rate: f64,
}

impl Sky {
    /// Directions at time zero in the body frame; `axis` is the orbit normal.
    pub fn new(earth0: Vec3, sun: Vec3, axis: Vec3, orbit_period_s: f64) -> Self {
        Self { earth0: earth0.normalize(), sun: sun.normalize(), axis: axis.normalize(), orbit_rate: TAU / orbit_period_s }
    }

    /// Orbit normal (and initial spin axis) in the body frame.
    pub fn axis(&self) -> Vec3 {
        self.axis
    }

    /// Unit vectors towards Earth and the sun in the body frame.
    pub fn directions(&self, spin: &Spin) -> (Vec3, Vec3) {
        let swing = DQuat::from_axis_angle(self.axis.as_dvec3(), self.orbit_rate * spin.time());
        let earth = (swing * self.earth0.as_dvec3()).as_vec3();
        (spin.to_body(earth), spin.to_body(self.sun))
    }
}
