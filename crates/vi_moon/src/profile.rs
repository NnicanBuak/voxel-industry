use std::f64::consts::PI;

/// Radial mass distribution of the intact moon.
///
/// The voxel moon is only roughly spherical (craters, hills), so the field of the *intact*
/// moon is modelled as this spherically symmetric profile and the ledger tracks everything
/// that changes afterwards. At the start gravity is therefore exactly radial.
#[derive(Clone, Debug)]
pub struct MassProfile {
    /// Shell width, voxels.
    step: f32,
    voxel_m: f64,
    /// Mean density of each shell, g/cm³ (= t/m³).
    density: Vec<f32>,
    /// Mass enclosed by the outer edge of each shell, kg.
    enclosed: Vec<f64>,
    inertia: f64,
}

/// Kilograms in one cubic metre of 1 g/cm³ matter.
const KG_PER_M3_PER_DENSITY: f64 = 1000.0;

impl MassProfile {
    /// Builds a profile from mean shell densities; shell `i` spans `i*step .. (i+1)*step`
    /// voxels from the centre.
    pub fn from_shells(density: Vec<f32>, step: f32, voxel_m: f32) -> Self {
        let (step_f, voxel) = (step as f64, voxel_m as f64);
        let mut enclosed = Vec::with_capacity(density.len());
        let mut mass = 0.0;
        let mut inertia = 0.0;
        for (i, &rho) in density.iter().enumerate() {
            let (r0, r1) = (i as f64 * step_f * voxel, (i + 1) as f64 * step_f * voxel);
            let shell = 4.0 / 3.0 * PI * (r1.powi(3) - r0.powi(3)) * rho as f64 * KG_PER_M3_PER_DENSITY;
            // Solid spherical shell about a central axis: 2/5 m (r1⁵ - r0⁵) / (r1³ - r0³).
            let moment = if r1 > r0 { (2.0 / 5.0) * shell * (r1.powi(5) - r0.powi(5)) / (r1.powi(3) - r0.powi(3)) } else { 0.0 };
            inertia += moment;
            mass += shell;
            enclosed.push(mass);
        }
        Self { step, voxel_m: voxel, density, enclosed, inertia }
    }

    /// Mass enclosed within `r` voxels of the centre, kg.
    pub fn enclosed_kg(&self, r: f32) -> f64 {
        if r <= 0.0 || self.density.is_empty() {
            return 0.0;
        }
        let shell = (r / self.step) as usize;
        if shell >= self.density.len() {
            return self.total_kg();
        }
        let inner = if shell == 0 { 0.0 } else { self.enclosed[shell - 1] };
        let r0 = shell as f64 * self.step as f64 * self.voxel_m;
        let r1 = r as f64 * self.voxel_m;
        inner + 4.0 / 3.0 * PI * (r1.powi(3) - r0.powi(3)) * self.density[shell] as f64 * KG_PER_M3_PER_DENSITY
    }

    pub fn total_kg(&self) -> f64 {
        self.enclosed.last().copied().unwrap_or(0.0)
    }

    /// Moment of inertia about any axis through the centre, kg·m².
    pub fn inertia(&self) -> f64 {
        self.inertia
    }

    /// Outer radius covered by the profile, voxels.
    pub fn extent(&self) -> f32 {
        self.density.len() as f32 * self.step
    }

    pub fn voxel_m(&self) -> f32 {
        self.voxel_m as f32
    }

    /// Mass of a volume of `volume_m3` cubic metres at `density` g/cm³, kg.
    pub fn kg(volume_m3: f64, density: f32) -> f64 {
        volume_m3 * density as f64 * KG_PER_M3_PER_DENSITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_sphere_matches_closed_forms() {
        // 100 shells of 1 voxel, 1 m voxels, 3 g/cm³.
        let p = MassProfile::from_shells(vec![3.0; 100], 1.0, 1.0);
        let mass = 4.0 / 3.0 * PI * 100f64.powi(3) * 3000.0;
        assert!((p.total_kg() / mass - 1.0).abs() < 1e-9);
        assert!((p.enclosed_kg(50.0) / (mass / 8.0) - 1.0).abs() < 1e-9);
        let inertia = 0.4 * mass * 100.0 * 100.0;
        assert!((p.inertia() / inertia - 1.0).abs() < 1e-9, "{} vs {}", p.inertia(), inertia);
        assert_eq!(p.enclosed_kg(500.0), p.total_kg());
    }
}
