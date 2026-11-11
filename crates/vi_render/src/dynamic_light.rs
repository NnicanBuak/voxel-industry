//! Dynamic light: every light that moves with the player (the always-on player glow and the
//! flashlight). CPU-side decisions only; the renderer feeds the result to the brick light field
//! and to the shader flags.

use glam::IVec3;

/// Brick level of the always-on player glow: the light reaches this many bricks (modest on purpose).
pub const PLAYER_LIGHT_LEVEL: u8 = 6;
/// Brick level of the flashlight: the light reaches this many bricks.
pub const FLASHLIGHT_LEVEL: u8 = 13;
/// Reach of the smooth (High) player glow, metres; the shader fades it to zero here.
pub const PLAYER_LIGHT_RADIUS_M: f32 = 5.0;
/// Shader flag bit: flashlight cone at the exact camera position.
pub const FLAG_CONE: u32 = 1;
/// Shader flag bit: smooth player glow at the exact camera position.
pub const FLAG_GLOW: u32 = 2;

/// Quality of moving light sources.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DynamicLight {
    /// No moving light at all; static lamps and cave light are unaffected.
    Off,
    /// Sources snap to the brick grid and light it brick by brick.
    #[default]
    Low,
    /// Sources keep their exact position: no stepping while the player moves.
    High,
}

impl DynamicLight {
    pub const ALL: [DynamicLight; 3] = [DynamicLight::Off, DynamicLight::Low, DynamicLight::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::High => "High",
        }
    }

    /// High needs the exact-position shader path; without it the mode drops to Low.
    pub fn effective(self, subvoxel_available: bool) -> Self {
        if self == Self::High && !subvoxel_available { Self::Low } else { self }
    }

    /// Emitters for the brick light field. `brick` is the brick that holds the player.
    pub fn emitters(self, flashlight: bool, brick: IVec3) -> Vec<(IVec3, u8)> {
        match self {
            Self::Off => Vec::new(),
            Self::Low => vec![(brick, if flashlight { FLASHLIGHT_LEVEL } else { PLAYER_LIGHT_LEVEL })],
            // The glow of High is drawn by the shader at the exact position; only the flashlight
            // still needs the grid to reach around corners.
            Self::High if flashlight => vec![(brick, FLASHLIGHT_LEVEL)],
            Self::High => Vec::new(),
        }
    }

    /// `FLAG_*` bits for the shader.
    pub fn shader_flags(self, flashlight: bool) -> u32 {
        match self {
            Self::High => FLAG_GLOW | if flashlight { FLAG_CONE } else { 0 },
            Self::Off | Self::Low => 0,
        }
    }
}

/// CPU mirror of `smooth_flash_level` in common.wgsl. `level` is the grid block light (0..1) at
/// voxel position `p`, `eye` the exact flashlight position (voxels). Shifts the level by the
/// Manhattan-distance difference (in 8-voxel cells) between the emitter cell centre and `eye`.
#[cfg(test)]
fn smoothed_flash_level(p: glam::Vec3, eye: glam::Vec3, level: f32) -> f32 {
    let centre = (eye / 8.0).floor() * 8.0 + glam::Vec3::splat(4.0);
    let d = (p - centre).abs() - (p - eye).abs();
    let shift = (d.x + d.y + d.z) / (8.0 * 15.0);
    let t = (level / (2.0 / 15.0)).clamp(0.0, 1.0);
    (level + shift * t * t * (3.0 - 2.0 * t)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    /// Open-air flood: level falls by one per Manhattan cell from the emitter cell centre.
    fn grid_level(p: Vec3, eye: Vec3) -> f32 {
        let centre = (eye / 8.0).floor() * 8.0 + Vec3::splat(4.0);
        let d = (p - centre).abs();
        ((FLASHLIGHT_LEVEL as f32 - (d.x + d.y + d.z) / 8.0) / 15.0).max(0.0)
    }

    #[test]
    fn flash_reach_glides_across_cell_borders() {
        let p = Vec3::new(30.0, 6.0, 2.0);
        let before = Vec3::new(7.999, 5.0, 3.0);
        let after = Vec3::new(8.001, 5.0, 3.0);
        let a = smoothed_flash_level(p, before, grid_level(p, before));
        let b = smoothed_flash_level(p, after, grid_level(p, after));
        assert!((a - b).abs() < 1e-3, "hop of {} between cells", (a - b).abs());
        // The raw grid level jumps by a whole cell step there.
        assert!((grid_level(p, before) - grid_level(p, after)).abs() > 0.05);
    }

    const BRICK: IVec3 = IVec3::new(3, -2, 7);

    #[test]
    fn off_writes_no_sources() {
        for flashlight in [false, true] {
            assert!(DynamicLight::Off.emitters(flashlight, BRICK).is_empty());
            assert_eq!(DynamicLight::Off.shader_flags(flashlight), 0);
        }
    }

    #[test]
    fn player_light_is_on_without_flashlight() {
        assert_eq!(DynamicLight::Low.emitters(false, BRICK), vec![(BRICK, PLAYER_LIGHT_LEVEL)]);
        assert_eq!(DynamicLight::High.shader_flags(false), FLAG_GLOW);
        assert!(DynamicLight::High.emitters(false, BRICK).is_empty());
    }

    #[test]
    fn low_snaps_to_the_given_brick_and_flashlight_overrides_glow() {
        assert_eq!(DynamicLight::Low.emitters(true, BRICK), vec![(BRICK, FLASHLIGHT_LEVEL)]);
        assert_eq!(DynamicLight::Low.shader_flags(true), 0, "Low never uses exact positions");
    }

    #[test]
    fn high_keeps_exact_position_for_glow_and_cone() {
        assert_eq!(DynamicLight::High.shader_flags(true), FLAG_GLOW | FLAG_CONE);
        assert_eq!(DynamicLight::High.emitters(true, BRICK), vec![(BRICK, FLASHLIGHT_LEVEL)]);
    }

    #[test]
    fn high_falls_back_to_low_without_exact_path() {
        assert_eq!(DynamicLight::High.effective(false), DynamicLight::Low);
        assert_eq!(DynamicLight::High.effective(true), DynamicLight::High);
        assert_eq!(DynamicLight::Off.effective(false), DynamicLight::Off);
    }

    #[test]
    fn shader_radius_matches_constant() {
        let shader = include_str!("shaders/common.wgsl");
        assert!(shader.contains("floor(e / 8.0) + vec3f(0.5)) * 8.0"));
        assert!(shader.contains(&format!("distance_m / {PLAYER_LIGHT_RADIUS_M:.1}")));
    }

    #[test]
    fn default_is_low() {
        assert_eq!(DynamicLight::default(), DynamicLight::Low);
    }
}
