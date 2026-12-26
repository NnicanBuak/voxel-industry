//! Far-lands (LOD cell) shading: face normal + wrapped Lambert, no light field, no shadow ray.
//!
//! WGSL mirrors: `far_lod_normal` in `voxel_normals.wgsl`, the `ndl` term of `lighting_with` and the
//! far branch of `sun_shadow_surface_margin` in `common.wgsl`. Keep them in step.
use glam::Vec3;

/// Terminator wrap of the diffuse term (`TERMINATOR_WRAP` in `common.wgsl`).
pub const TERMINATOR_WRAP: f32 = 0.2;
/// `dot(face, up)` below which a LOD face keeps its own normal (`FAR_TOP_MIN`).
pub const FAR_TOP_MIN: f32 = 0.55;
/// `dot(face, up)` from which a LOD face takes the smooth ground normal (`FAR_TOP_FULL`).
pub const FAR_TOP_FULL: f32 = 0.85;

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shading normal of a far LOD hit: entry face `face`, blended to `smooth` (height-field normal)
/// where the face looks up along the radial `up`.
pub fn far_lod_normal(face: Vec3, up: Vec3, smooth: Vec3) -> Vec3 {
    let w = smoothstep(FAR_TOP_MIN, FAR_TOP_FULL, face.dot(up));
    if w <= 0.0 {
        return face;
    }
    face.lerp(smooth, w).normalize()
}

/// Sun diffuse weight (0..1) of a far surface: wrapped Lambert, always 0 for faces turned away.
pub fn sun_diffuse(normal: Vec3, sun: Vec3) -> f32 {
    ((normal.dot(sun) + TERMINATOR_WRAP) / (1.0 + TERMINATOR_WRAP)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMON: &str = include_str!("shaders/common.wgsl");
    const NORMALS: &str = include_str!("shaders/voxel_normals.wgsl");

    #[test]
    fn face_turned_from_sun_is_unlit_and_facing_face_is_lit() {
        let sun = Vec3::new(1.0, 0.3, 0.0).normalize();
        let up = Vec3::Y;
        // Cliff faces (no up component): normal stays the face.
        assert_eq!(far_lod_normal(Vec3::X, up, up), Vec3::X);
        assert_eq!(far_lod_normal(Vec3::NEG_X, up, up), Vec3::NEG_X);
        assert!(sun_diffuse(far_lod_normal(Vec3::X, up, up), sun) > 0.9);
        assert_eq!(sun_diffuse(far_lod_normal(Vec3::NEG_X, up, up), sun), 0.0);
        // Underside is unlit.
        assert_eq!(sun_diffuse(far_lod_normal(Vec3::NEG_Y, up, up), sun), 0.0);
    }

    #[test]
    fn ground_face_takes_smooth_normal_and_follows_terminator() {
        let up = Vec3::Y;
        let slope = Vec3::new(0.3, 1.0, 0.0).normalize();
        let n = far_lod_normal(Vec3::Y, up, slope);
        assert!((n - slope).length() < 1e-5);
        // Sun below the horizon: ground on the night side is unlit.
        assert_eq!(sun_diffuse(n, Vec3::new(0.0, -0.9, 0.4).normalize()), 0.0);
        assert!(sun_diffuse(n, Vec3::Y) > 0.9);
    }

    #[test]
    fn blend_is_continuous_across_the_threshold() {
        let up = Vec3::Y;
        let smooth = Vec3::new(0.2, 1.0, 0.1).normalize();
        let mut prev = far_lod_normal(Vec3::new(1.0, 0.5, 0.0).normalize(), up, smooth);
        for i in 0..=100 {
            let a = 0.4 + 0.6 * i as f32 / 100.0; // face tilt 0.4..1.0 of up
            let face = Vec3::new((1.0 - a * a).sqrt(), a, 0.0);
            let n = far_lod_normal(face, up, smooth);
            assert!((n - prev).length() < 0.2, "jump at {a}");
            prev = n;
        }
    }

    #[test]
    fn far_surfaces_use_face_normal_and_geometric_sky_share() {
        assert!(COMMON.contains("fn far_sun_access"), "far sun share comes from sky light above the ground");
        assert!(NORMALS.contains("return far_lod_normal(p, n, footprint);"),
            "coarse LOD hits must use the face-based normal");
        // Far ambient blends towards the coarse lifted estimate, never towards a constant.
        assert!(COMMON.contains("mix(exact_level, coarse_sky_level(base), fade)"),
            "far ambient must use the shared coarse sky estimate");
        assert!(!COMMON.contains("mix(levels.x, 1.0,"), "far ambient must not be forced to open sky");
        let shadow = COMMON.split("fn resolve_sun_shadow(").nth(1).unwrap().split("\n}").next().unwrap();
        assert_eq!(shadow.matches("far_sun_access(sky_surface)").count(), 1);
        assert!(shadow.contains("let far = far_sun_access(sky_surface);")
            && shadow.contains("if (fade >= 1.0) { return model * far; }"),
            "a fully faded far surface keeps the sky gate");
    }

    #[test]
    fn shadows_off_only_drops_the_traced_term() {
        // The Shadows Off branch must keep the far blend of the sky gate and never touch ambient.
        let off = COMMON.split("fn untraced_sun_sky_access(").nth(1).expect("shadows-off sky gate");
        let off = off.split("fn sun_shadow_surface_with_sky(").next().unwrap();
        assert_eq!(off.matches("far_sun_access(sky_surface)").count(), 1);
        assert_eq!(off.matches("sun_sky_access(sky_surface)").count(), 1);
        assert!(COMMON.contains("if (frame.params.w < 0.0) { return untraced_sun_sky_access(sky_surface, t_base); }"));
        let ambient = COMMON.split("fn ambient_sky_level(").nth(1).unwrap().split("fn light_channels(").next().unwrap();
        assert!(ambient.contains("if (projected) { return coarse_sky_level(base); }"),
            "a proven generated LOD receiver cannot blend its underground proxy sample back in");
        assert!(COMMON.contains("ambient_sky_level(p, sky_surface.xyz, levels3.x, sky_surface.w > 0.0)"),
            "the projected flag must follow the actual terrain receiver");
        assert!(!ambient.contains("params.w"), "ambient channels must not read the shadow mode");
    }
}
