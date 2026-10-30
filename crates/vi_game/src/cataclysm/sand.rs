//! Representative voxel-sized grains sampled from each parcel's covariance.
//! Opposite pairs preserve its centre and momentum. Radial relative velocities
//! have zero internal angular momentum and an explicitly budgeted kinetic energy.
use glam::{DMat3, Mat3, Quat, Vec3};
use vi_render::ObjectInstance;

use super::physics::{Grain, Moments};

pub const SAMPLES: usize = 32;

struct Random(u64);
impl Random {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
    }
    fn direction(&mut self) -> Vec3 {
        let y = self.unit() * 2.0 - 1.0;
        let angle = self.unit() * std::f32::consts::TAU;
        let r = (1.0 - y * y).max(0.0).sqrt();
        Vec3::new(r * angle.cos(), y, r * angle.sin())
    }
}

struct Sample {
    offset: Vec3,
    velocity: Vec3,
    half: f32,
    rotation: Quat,
}

pub(super) struct SandVisual {
    material: u8,
    samples: Vec<Sample>,
}

impl SandVisual {
    pub fn new(material: u8, moments: Moments, seed: u32, voxel_m: f32) -> Self {
        let com = moments.center();
        let outer = DMat3::from_cols(com * com.x, com * com.y, com * com.z);
        let covariance = moments.second / moments.mass - outer;
        // Cholesky square root retains the thin, sloped surface layer rather than
        // replacing every region by an axis-aligned cube.
        let a = covariance.x_axis.x.max(1e-10).sqrt();
        let b = covariance.x_axis.y / a;
        let c = covariance.x_axis.z / a;
        let d = (covariance.y_axis.y - b * b).max(1e-10).sqrt();
        let e = (covariance.y_axis.z - b * c) / d;
        let f = (covariance.z_axis.z - c * c - e * e).max(1e-10).sqrt();
        let root = Mat3::from_cols(Vec3::new(a as f32, b as f32, c as f32),
            Vec3::new(0.0, d as f32, e as f32), Vec3::new(0.0, 0.0, f as f32)) / voxel_m;
        let count = (moments.voxels as usize).clamp(2, SAMPLES).div_ceil(2) * 2;
        let mut random = Random(seed as u64 ^ ((material as u64) << 48) ^ 0x53414e44);
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count / 2 {
            // Uniform ellipsoid, with covariance I before the matrix transform.
            let point = random.direction() * (5.0f32.sqrt() * random.unit().cbrt());
            let offset = root * point;
            let velocity = offset * (0.6 + 0.8 * random.unit());
            let half = 0.35 + random.unit() * 0.3;
            let axis = random.direction();
            let rotation = Quat::from_axis_angle(axis, random.unit() * std::f32::consts::TAU);
            for sign in [-1.0, 1.0] {
                samples.push(Sample { offset: offset * sign, velocity: velocity * sign, half, rotation });
            }
        }
        Self { material, samples }
    }

    pub fn append(&self, out: &mut Vec<ObjectInstance>, center: Vec3, age: f32) {
        for sample in &self.samples {
            out.push(ObjectInstance { center: (center + sample.offset + sample.velocity * age).to_array(),
                half_extents: [sample.half; 3], material: self.material as u32,
                rotation: sample.rotation.to_array(), block: 0.0 });
        }
    }
}

pub(super) fn normalize_dispersion(visuals: &mut [SandVisual], grains: &[Grain], energy_j: f64, voxel_m: f32) {
    let current: f64 = visuals.iter().zip(grains).map(|(v, g)| {
        let sample_mass = g.moments.mass / v.samples.len() as f64;
        v.samples.iter().map(|s| 0.5 * sample_mass * s.velocity.as_dvec3().length_squared() * (voxel_m as f64).powi(2)).sum::<f64>()
    }).sum();
    let scale = (energy_j / current.max(1e-30)).sqrt() as f32;
    for visual in visuals { for sample in &mut visual.samples { sample.velocity *= scale; } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn grains_are_small_irregular_reproducible_and_preserve_packet_momenta_and_energy() {
        let mut m = Moments::default();
        m.add_box(DVec3::new(1.0, 3.0, -2.0), DVec3::new(1.6, 0.2, 1.6), 1000.0, 2560);
        let mut visuals = vec![SandVisual::new(1, m, 123, 0.1)];
        let replay = SandVisual::new(1, m, 123, 0.1);
        assert_eq!(visuals[0].samples.len(), SAMPLES);
        assert!(visuals[0].samples.iter().zip(&replay.samples).all(|(a, b)| a.offset == b.offset));
        assert_ne!(visuals[0].samples[0].offset, SandVisual::new(1, m, 456, 0.1).samples[0].offset);
        let grains = vec![Grain { moments: m, position: m.center(), velocity: DVec3::ZERO }];
        normalize_dispersion(&mut visuals, &grains, 12_345.0, 0.1);
        let v = &visuals[0];
        assert!(v.samples.iter().all(|s| s.half <= 0.65 && s.half >= 0.35));
        let mass = m.mass / SAMPLES as f64;
        let p: DVec3 = v.samples.iter().map(|s| s.velocity.as_dvec3() * mass * 0.1).sum();
        let center: DVec3 = v.samples.iter().map(|s| s.offset.as_dvec3()).sum();
        let l: DVec3 = v.samples.iter().map(|s| s.offset.as_dvec3().cross(s.velocity.as_dvec3()) * mass * 0.01).sum();
        let energy: f64 = v.samples.iter().map(|s| 0.5 * mass * s.velocity.as_dvec3().length_squared() * 0.01).sum();
        assert!(p.length() < 1e-8 && center.length() < 1e-8 && l.length() < 1e-3);
        assert!((energy - 12_345.0).abs() / 12_345.0 < 1e-6);
    }
}
