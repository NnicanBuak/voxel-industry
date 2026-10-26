//! Local soil response to a supported mass; all quantities use metres, kilograms and seconds.

/// Bit 0/1 selects the supporting left/right sole. A landing can load both soles.
#[derive(Clone, Copy, Debug, Default)]
pub struct FootPressure {
    pub mass_kg: f32,
    pub load_factor: f32,
    pub feet: u8,
}

pub struct SoilResponse {
    pub depth_voxels: u32,
    pub up_speed: f32,
    pub outward_speed: f32,
}

impl FootPressure {
    /// Pressure = mass × local gravity × contact load / supporting tread area.
    /// Plastic soil absorbs most of the work: ejecta rise at most three voxels, even on impact.
    pub fn soil_response(self, gravity: f32, sole_area_m2: f32, voxel_m: f32) -> Option<SoilResponse> {
        let supports = (self.feet & 3).count_ones();
        if supports == 0
            || !self.mass_kg.is_finite()
            || self.mass_kg <= 0.0
            || !self.load_factor.is_finite()
            || self.load_factor < 0.75
            || !gravity.is_finite()
            || gravity <= 0.0
            || sole_area_m2 <= 0.0
            || voxel_m <= 0.0
        {
            return None;
        }
        let pressure = self.mass_kg * gravity * self.load_factor / (sole_area_m2 * supports as f32);
        const SOIL_YIELD_PA: f32 = 40.0;
        const COMPLIANCE_M_PER_PA: f32 = 0.0003;
        if pressure <= SOIL_YIELD_PA {
            return None;
        }
        let lift = ((pressure - SOIL_YIELD_PA) * COMPLIANCE_M_PER_PA).min(3.0 * voxel_m);
        let up_speed = (2.0 * gravity * lift).sqrt();
        Some(SoilResponse {
            depth_voxels: (1.0 + pressure / 1000.0).floor().clamp(1.0, 3.0) as u32,
            up_speed,
            outward_speed: up_speed * 0.35,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_and_support_area_control_pressure_and_ejecta_stay_low() {
        let load = FootPressure { mass_kg: 80.0, load_factor: 1.0, feet: 1 };
        let single = load.soil_response(1.62, 0.35, 0.05).unwrap();
        let double = FootPressure { feet: 3, ..load }.soil_response(1.62, 0.35, 0.05).unwrap();
        assert!(single.up_speed > double.up_speed, "two soles share the weight");
        let lift = single.up_speed.powi(2) / (2.0 * 1.62);
        assert!((0.05..0.15).contains(&lift), "normal ejecta lift: {lift} m");
        assert!(single.outward_speed * 2.0 * single.up_speed / 1.62 < 0.20, "short lateral range");
        let impact = FootPressure { load_factor: 100.0, ..load }.soil_response(1.62, 0.35, 0.05).unwrap();
        assert!(impact.up_speed.powi(2) / (2.0 * 1.62) <= 0.15001);
        assert!(FootPressure { mass_kg: 1.0, ..load }.soil_response(1.62, 0.35, 0.05).is_none());
        assert!(load.soil_response(0.0, 0.35, 0.05).is_none());
    }
}
