//! Gameplay impulse from dynamite; all calculations use SI units until applied to Player.
use glam::Vec3;

pub fn player_impulse(blasts: &[(Vec3, f32)], center: Vec3, up: Vec3, voxel_m: f32, mass_kg: f32) -> Vec3 {
    let mut impulse = Vec3::ZERO;
    for &(position, energy_j) in blasts {
        if !energy_j.is_finite() || energy_j <= 0.0 { continue; }
        let offset_m = (center - position) * voxel_m;
        let distance_m = offset_m.length();
        // A standard charge reaches six metres; upgrades expand the affected volume.
        let radius_m = 6.0 * (energy_j / 100_000.0).cbrt();
        if distance_m >= radius_m { continue; }
        let direction = if distance_m > 0.001 { offset_m / distance_m } else { up.normalize_or_zero() };
        // Two percent of the calibrated charge energy supplies the close-range kick.
        let speed = (2.0 * energy_j * 0.02 / mass_kg.max(1.0)).sqrt().min(14.0);
        let falloff = (1.0 - distance_m / radius_m).powi(2);
        impulse += direction * speed * falloff;
    }
    impulse
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dynamite_pushes_away_weakens_with_distance_and_respects_mass_and_power() {
        let charge = [(Vec3::ZERO, 100_000.0)];
        let kick = |x, mass| player_impulse(&charge, Vec3::X * x, Vec3::Y, 0.1, mass);
        let near = kick(10.0, 100.0);
        assert!(near.x > 4.0 && near.y == 0.0);
        assert!(kick(30.0, 100.0).length() < near.length());
        assert_eq!(kick(60.0, 100.0), Vec3::ZERO);
        assert!(kick(10.0, 200.0).length() < near.length());
        let upgraded = player_impulse(&[(Vec3::ZERO, 800_000.0)], Vec3::X * 10.0, Vec3::Y, 0.1, 100.0);
        assert!(upgraded.length() > near.length());
        let centered = player_impulse(&charge, Vec3::ZERO, Vec3::Y, 0.1, 100.0);
        assert!(centered.is_finite() && centered.y > 6.0);
        assert_eq!(player_impulse(&[], Vec3::ZERO, Vec3::Y, 0.1, 100.0), Vec3::ZERO);
    }
    #[test]
    fn simultaneous_charges_both_contribute() {
        let single = player_impulse(&[(Vec3::ZERO, 100_000.0)], Vec3::Y * 10.0, Vec3::Y, 0.1, 100.0);
        let both = player_impulse(&[(Vec3::ZERO, 100_000.0); 2], Vec3::Y * 10.0, Vec3::Y, 0.1, 100.0);
        assert!((both - single * 2.0).length() < 0.0001);
    }
}
