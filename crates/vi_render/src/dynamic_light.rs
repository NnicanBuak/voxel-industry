//! Dynamic light: every light that moves with the player (the always-on player glow and the
//! flashlight). CPU-side decisions only; the renderer feeds the result to the brick light field
//! and to the shader flags.

use glam::IVec3;

/// Brick level of the always-on player glow: the light reaches this many bricks (modest on purpose).
pub const PLAYER_LIGHT_LEVEL: u8 = 6;
/// Brick level of the flashlight: the light reaches this many bricks.
pub const FLASHLIGHT_LEVEL: u8 = 13;
/// Reach of the smooth (High) player glow, metres; the shader fades it to zero here.
#[cfg(test)]
pub const PLAYER_LIGHT_RADIUS_M: f32 = 5.0;
/// Shader flag bit: flashlight cone at the exact camera position.
pub const FLAG_CONE: u32 = 1;
/// Shader flag bit: smooth player glow at the exact camera position.
pub const FLAG_GLOW: u32 = 2;
/// Shader flag bit: voxel-stepped flashlight cone (Low).
pub const FLAG_VOXEL_CONE: u32 = 4;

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
            Self::Low if flashlight => FLAG_VOXEL_CONE,
            Self::Off | Self::Low => 0,
        }
    }
}

/// Direction grid of the Low cone: components snap to multiples of 1/CONE_DIR_STEPS.
/// Angular step = cell size / cone reach = 1 voxel / (FLASHLIGHT_LEVEL * 8 voxels) = 1/104 rad
/// = 0.55 deg, so direction precision matches the voxel snap of the position at full reach.
/// Always below the 1 deg cap.
#[cfg(test)]
pub const CONE_DIR_STEPS: f32 = FLASHLIGHT_LEVEL as f32 * 8.0;

/// CPU mirror of `quantize_cone_dir` in common.wgsl.
#[cfg(test)]
pub fn quantize_cone_dir(d: glam::Vec3) -> glam::Vec3 {
    ((d * CONE_DIR_STEPS).round() + glam::Vec3::splat(1e-4)).normalize()
}

/// CPU mirror of the Low voxel cone in `lighting_with` (common.wgsl). Returns the cone mask (0..1)
/// for the surface point `p` with normal `n`; `eye`/`fwd` are the exact camera position and look
/// direction. Eye and lit voxel snap to voxel centres and `fwd` to 1/4 steps, so the result is
/// constant inside a voxel and for any sub-voxel camera shift that keeps the same voxel.
#[cfg(test)]
pub fn voxel_cone_mask(p: glam::Vec3, n: glam::Vec3, eye: glam::Vec3, fwd: glam::Vec3) -> f32 {
    let half = glam::Vec3::splat(0.5);
    let vq = (p - n * 0.5).floor() + half;
    let eq = eye.floor() + half;
    let fq = quantize_cone_dir(fwd);
    let to_eye = (eq - vq + glam::Vec3::splat(1e-4)).normalize();
    let x = ((-to_eye).dot(fq) - 0.88) / (0.97 - 0.88);
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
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
        assert_eq!(DynamicLight::Low.shader_flags(true), FLAG_VOXEL_CONE, "Low uses the voxel cone only");
        assert_eq!(DynamicLight::Low.shader_flags(false), 0);
    }

    #[test]
    fn low_cone_is_constant_inside_a_voxel_and_ignores_subvoxel_camera_shift() {
        let n = Vec3::Y;
        let fwd = Vec3::new(0.2, -0.1, 1.0).normalize();
        let eye = Vec3::new(10.2, 20.3, 5.1);
        // Cone edge: sweep a plane of surface points and compare every sample with its voxel centre.
        for x in 0..40 {
            for z in 0..40 {
                let p = Vec3::new(x as f32 + 0.1, 19.0, z as f32 + 0.1);
                let q = Vec3::new(x as f32 + 0.9, 19.0, z as f32 + 0.8);
                let base = voxel_cone_mask(p, n, eye, fwd);
                assert_eq!(base, voxel_cone_mask(q, n, eye, fwd), "mask varies inside voxel");
                let shifted = eye + Vec3::new(0.6, -0.2, 0.7);
                assert_eq!(base, voxel_cone_mask(p, n, shifted, fwd), "subvoxel camera shift changed mask");
            }
        }
    }

    #[test]
    fn low_cone_direction_steps_at_most_one_degree() {
        let dir = |deg: f32| {
            let a = deg.to_radians();
            Vec3::new(a.sin(), 0.2, a.cos()).normalize()
        };
        let mut prev = quantize_cone_dir(dir(0.0));
        let (mut changes, mut max_step) = (0, 0.0f32);
        for i in 1..=2000 {
            let q = quantize_cone_dir(dir(i as f32 * 0.005));
            if q != prev {
                changes += 1;
                max_step = max_step.max(prev.dot(q).clamp(-1.0, 1.0).acos().to_degrees());
                prev = q;
            }
        }
        assert!(max_step <= 1.0, "direction step {max_step} deg");
        // Rotating well over a step changes the quantized direction (and so the mask); 10 deg sweep.
        assert!(changes >= 10, "only {changes} direction steps over 10 deg");
        // A turn far below one step leaves the mask unchanged for most start angles.
        let same = (0..200)
            .filter(|&i| {
                let a = i as f32 * 0.05;
                quantize_cone_dir(dir(a)) == quantize_cone_dir(dir(a + 0.05))
            })
            .count();
        assert!(same > 150, "tiny turns changed direction too often: {same}/200");
    }

    #[test]
    fn low_cone_has_stepped_edge_and_high_cone_moves_with_subvoxel_shift() {
        let n = Vec3::Y;
        let fwd = Vec3::Z;
        let eye = Vec3::new(10.1, 20.5, 5.1);
        let lit = (0..40).filter(|&x| voxel_cone_mask(Vec3::new(x as f32 + 0.5, 19.0, 30.0), n, eye, fwd) > 0.0).count();
        assert!(lit > 0 && lit < 40, "cone should cover part of the row, got {lit}");
        // High mirrors the shader's exact cone: it reacts to a sub-voxel shift.
        let exact = |p: Vec3, e: Vec3| {
            let x = (((p - e).normalize()).dot(fwd) - 0.88) / 0.09;
            let x = x.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };
        let p = Vec3::new(18.5, 19.0, 30.0);
        assert_ne!(exact(p, eye), exact(p, eye + Vec3::new(0.6, 0.0, 0.0)));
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
