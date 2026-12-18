struct ModelMaterial {
    base: vec4f,
    emission: vec4f,
    factors: vec4f,
    uv: vec4u,
    flags: vec4f,
    controls: vec4f,
    lighting: vec4f,
    switches: vec4u,
};
// WGSL normalize(0) is indeterminate. In particular, MSL fast math may propagate
// the result through every lighting channel. Keep the original direction when
// defined; use the caller's geometric fallback only for degenerate inputs.
fn model_valid_direction(v: vec3f) -> bool {
    let av = abs(v);
    let scale = max(av.x, max(av.y, av.z));
    // A positive finite scale also excludes collapsed frames. The component
    // comparison is written positively so NaNs cannot pass the test.
    return scale > 1e-30 && all(av < vec3f(3.0e38));
}
fn model_unit_or(v: vec3f, fallback: vec3f) -> vec3f {
    if (model_valid_direction(v)) {
        let av = abs(v);
        let scale = max(av.x, max(av.y, av.z));
        // Scaling before length avoids overflow/underflow in normalize().
        return normalize(v / scale);
    }
    return fallback;
}
// Reflections below this share of the surface colour are not worth a ray.
const REFLECTION_MIN_SHARE: f32 = 0.06;
fn model_direct_brdf(base: vec3f, n: vec3f, view: vec3f, light: vec3f,
    metallic: f32, roughness: f32) -> vec3f {
    let nl = clamp(dot(n, light), 0.0, 1.0);
    if (nl <= 0.0) { return vec3f(0.0); }
    let half_dir = model_unit_or(view + light + n * 1e-7, n);
    let nv = clamp(dot(n,view), 0.0001, 1.0);
    let nh = clamp(dot(n,half_dir), 0.0, 1.0);
    let vh = clamp(dot(view,half_dir), 0.0, 1.0);
    let f0 = mix(vec3f(0.04), base, metallic);
    let fresnel = f0 + (vec3f(1.0)-f0) * pow(1.0-vh,5.0);
    let a = roughness * roughness;
    let a2 = a*a;
    // Equivalent GGX denominator without subtracting nearly equal numbers
    // at a normal-aligned smooth highlight; all terms are non-negative.
    let nh2 = nh*nh;
    let denom = (1.0-nh2) + nh2*a2;
    let distribution = a2 / max(3.14159265*denom*denom, 1e-7);
    // Height-correlated Smith GGX visibility.
    let gv = nl * sqrt(nv*nv*(1.0-a2)+a2);
    let gl = nv * sqrt(nl*nl*(1.0-a2)+a2);
    let visibility = 0.5 / max(gv+gl,1e-5);
    let specular = distribution * visibility * fresnel;
    let diffuse = (vec3f(1.0)-fresnel) * (1.0-metallic) * base / 3.14159265;
    return (diffuse + specular) * nl;
}
fn shade_model_surface(base: vec4f, alpha: f32, n: vec3f, geometric_normal: vec3f,
    metallic: f32, roughness: f32, occlusion: f32, emission: vec3f, world: vec3f, settings: ModelMaterial) -> vec4f {
    if (normals_debug()) { return vec4f(normal_color(n).rgb, alpha); }
    switch settings.switches.y {
        case 1u: { return vec4f(base.rgb,alpha); }
        case 2u: { return vec4f(n*0.5+0.5,alpha); }
        case 3u: { return vec4f(vec3f(metallic),alpha); }
        case 4u: { return vec4f(vec3f(roughness),alpha); }
        case 5u: { return vec4f(emission*settings.lighting.y,alpha); }
        default: {}
    }
    if (settings.emission.w > 0.5) { return vec4f(base.rgb*settings.lighting.y, alpha); }
    let view = model_unit_or(frame.cam_pos.xyz - world, geometric_normal);
    let light = model_unit_or(frame.sun_dir.xyz, vec3f(0.0));
    let nv = clamp(dot(n,view), 0.0001, 1.0);
    let nl = clamp(dot(n,light), 0.0, 1.0);
    let f0 = mix(vec3f(0.04), base.rgb, metallic);
    var shadow = sun_sky_access(world);
    if (nl > 0.0 && frame.params.w >= 0.0) {
        // Box models share the legacy object's voxel hull: a triangle-sized bias can
        // remain inside its stair steps. Normal maps must not steer this offset.
        // Geometry shadows skip hulls and retain their small receiver bias.
        let voxel_bias = select(1.5, 0.05, hulls_hidden());
        shadow = sun_shadow_surface_object(world + geometric_normal * 0.05,
            world + geometric_normal * voxel_bias, length(world-frame.cam_pos.xyz));
    }
    let direct = model_direct_brdf(base.rgb, n, view, light, metallic, roughness)
        * SUN_COLOR * frame.sun_dir.w * shadow * mix(1.0, occlusion, AO_DIRECT);
    // Use the very same moving-light cone, falloff and mode as the voxel renderer.
    // The BRDF applies the surface cosine once and preserves roughness-dependent specular.
    let channels = light_channels(world, n, 1.0);
    var flashlight = vec3f(0.0);
    if (any(channels.flashlight_radiance > vec3f(0.0))) {
        flashlight = model_direct_brdf(base.rgb, n, view, channels.flashlight_direction, metallic, roughness)
            * channels.flashlight_radiance;
    }
    let local_fill = channels.local_fill * base.rgb * (1.0-metallic)
        * mix(1.0, occlusion, settings.factors.w);
    // Mirror of the surroundings. One sharp ray: jittering it inside the GGX lobe speckles without a
    // temporal filter, so rough surfaces fade the reflection out instead of blurring it. The sun
    // glint above already covers the brightest reflection.
    var mirror = vec3f(0.0);
    // This path is a single sharp ray, not a roughness-prefiltered environment.
    // Fade only the sharp image out by medium roughness; the GGX direct lobe above remains.
    let reflect_weight = 1.0 - smoothstep(0.15, 0.50, roughness);
    // Schlick Fresnel, independent of base colour for non-metallic materials.
    let fr = f0 + (vec3f(1.0) - f0) * pow(1.0 - clamp(nv, 0.0, 1.0), 5.0);
    // A ray costs as much as a shadow ray: skip faint reflections (face-on dielectrics).
    let threshold = REFLECTION_MIN_SHARE * select(2.0, select(1.0, 0.5, frame.helmet.z >= 3.0), frame.helmet.z >= 2.0);
    if (frame.helmet.z > 0.5 && reflect_weight * max(fr.r, max(fr.g, fr.b)) > threshold) {
        var dir = reflect(-view, n);
        // A normal map can bend the mirror direction into the surface: use the geometric one.
        if (dot(dir, geometric_normal) <= 0.02) { dir = reflect(-view, geometric_normal); }
        let origin = world + geometric_normal * 0.02;
        let env = model_reflection_radiance(origin, dir, length(world - frame.cam_pos.xyz));
        mirror = env * fr * reflect_weight * mix(1.0, occlusion, settings.factors.w);
    }
    // Low diffuse ambient; reflections of the world come from the mirror ray above.
    let ambient = base.rgb * (1.0-metallic) * settings.lighting.x * mix(1.0,occlusion,settings.factors.w) * sky_miss_scale(world);
    return vec4f((direct + flashlight + local_fill + ambient + mirror + emission)*settings.lighting.y, alpha);
}
