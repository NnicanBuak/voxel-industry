//! Contact loads in SI units. Soil coefficients are gameplay calibration, not a geotechnical model.

/// A perfectly inelastic normal impact, measured immediately before contact.
#[derive(Clone, Copy, Debug, Default)]
pub struct Impact {
    pub mass_kg: f32,
    pub speed_m_s: f32,
}

impl Impact {
    pub fn impulse_ns(self) -> f32 { self.mass_kg * self.speed_m_s }
    pub fn energy_j(self) -> f32 { 0.5 * self.mass_kg * self.speed_m_s.powi(2) }
}

/// Bit 0/1 selects the supporting left/right sole. A landing can load both soles.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FootPressure {
    pub mass_kg: f32,
    /// Sustained weight multiplier (walking); impact energy is supplied separately.
    pub load_factor: f32,
    pub impact_speed_m_s: f32,
    pub feet: u8,
}

pub struct SoilResponse {
    pub depth_voxels: u32,
    pub ejecta_energy_j: f32,
    /// Bound on the sum of the outgoing grains' scalar momenta.
    pub ejecta_impulse_ns: f32,
}

impl FootPressure {
    /// Weight compresses one layer. Impact work increases penetration under the same tread.
    /// Both energy and momentum are divided between supporting soles before distributing them
    /// over the actual excavated mass; fewer grains must never receive an unlimited impulse.
    pub fn soil_response(self, gravity: f32, sole_area_m2: f32, voxel_m: f32) -> Option<SoilResponse> {
        let supports = (self.feet & 3).count_ones() as f32;
        if supports == 0.0 || !self.mass_kg.is_finite() || self.mass_kg <= 0.0
            || !self.load_factor.is_finite() || self.load_factor < 0.75
            || !self.impact_speed_m_s.is_finite() || self.impact_speed_m_s < 0.0
            || !gravity.is_finite() || gravity < 0.0
            || !sole_area_m2.is_finite() || sole_area_m2 <= 0.0
            || !voxel_m.is_finite() || voxel_m <= 0.0
        { return None; }
        let force = self.mass_kg * gravity * self.load_factor / supports;
        let impact = Impact { mass_kg: self.mass_kg / supports, speed_m_s: self.impact_speed_m_s };
        if force / sole_area_m2 <= 40.0 && impact.energy_j() == 0.0 { return None; }
        // 25% of impact energy works against a calibrated 2.5 kPa soil resistance.
        let penetration = (impact.energy_j() * 0.25 / (2500.0 * sole_area_m2 * voxel_m)).sqrt();
        // Bound contact work even for debug teleports; 24 layers = 1.2 m at the current voxel size.
        let depth_voxels = (1.0 + penetration).floor().clamp(1.0, 24.0) as u32;
        Some(SoilResponse {
            depth_voxels,
            // Walking needs enough tangential motion for grains to clear the boot print.
            // Keep the ejecta bounded by contact work and impulse, while allocating a larger
            // share of both to the short, low-gravity footstep flight.
            ejecta_energy_j: force * voxel_m * 0.90 + impact.energy_j() * 0.75,
            ejecta_impulse_ns: force * 0.48 + impact.impulse_ns() * 0.80,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impact_uses_mass_and_speed_in_si_units() {
        let impact = Impact { mass_kg: 100.0, speed_m_s: 6.0 };
        assert_eq!(impact.impulse_ns(), 600.0);
        assert_eq!(impact.energy_j(), 1800.0);
        assert_eq!(Impact { speed_m_s: 12.0, ..impact }.energy_j(), 7200.0);
    }

    #[test]
    fn faster_and_heavier_landings_excavate_more_and_share_the_available_energy() {
        let load = FootPressure { mass_kg: 100.0, load_factor: 1.0, feet: 3, ..Default::default() };
        let walk = load.soil_response(1.62, 0.29, 0.05).unwrap();
        let fall = FootPressure { impact_speed_m_s: 6.0, ..load }.soil_response(1.62, 0.29, 0.05).unwrap();
        let fast = FootPressure { impact_speed_m_s: 12.0, ..load }.soil_response(1.62, 0.29, 0.05).unwrap();
        assert_eq!(walk.depth_voxels, 1);
        assert!(fall.depth_voxels > walk.depth_voxels && fast.depth_voxels > fall.depth_voxels);
        assert!(fast.ejecta_energy_j > fall.ejecta_energy_j && fall.ejecta_energy_j > walk.ejecta_energy_j);
        let heavy = FootPressure { mass_kg: 200.0, impact_speed_m_s: 6.0, ..load }.soil_response(1.62, 0.29, 0.05).unwrap();
        assert!((heavy.ejecta_energy_j / fall.ejecta_energy_j - 2.0).abs() < 1e-5);
        let single = FootPressure { feet: 1, impact_speed_m_s: 6.0, ..load }.soil_response(1.62, 0.29, 0.05).unwrap();
        assert!((single.ejecta_energy_j - 2.0 * fall.ejecta_energy_j).abs() < 1e-5);
        assert!(load.soil_response(0.0, 0.29, 0.05).is_none());
        assert!(FootPressure { impact_speed_m_s: 6.0, ..load }.soil_response(0.0, 0.29, 0.05).is_some());
        assert!(FootPressure { impact_speed_m_s: f32::NAN, ..load }.soil_response(1.62, 0.29, 0.05).is_none());
    }
}
