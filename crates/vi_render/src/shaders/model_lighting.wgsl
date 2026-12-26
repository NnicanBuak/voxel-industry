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
// A triangle limits the voxel ray and wins exact ties. An unavailable BVH
// disables the mirror as a whole, including its sky contribution.
struct ModelMirror {
    enabled: bool,
    triangle: bool,
    unlit: bool,
    limit: f32,
    steps: i32,
    base: vec3f,
    emission: vec3f,
    normal: vec3f,
};

struct ModelLight {
    sunlight: f32,
    channels: LightChannels,
    reflection: vec3f,
};

// Run three compact stages at the original fragment and keep all intermediates
// local. Sharing the DDA and the light-field lookup prevents the driver from
// expanding a fresh world traversal for every receiver. Transparent triangles
// still shade in draw order, including multiple hits on the same pixel.
fn model_light_passes(world: vec3f, n: vec3f, geometric: vec3f, nl: f32,
    reflect_surface: bool, view: vec3f) -> ModelLight {
    let primary = 0u;
    let mirror = 1u;
    let bounce = 2u;
    let distance = length(world - frame.cam_pos.xyz);
    var result: ModelLight;
    var stage = primary;
    var position = world;
    var normal = n;
    var surface = world + geometric * 0.05;
    // The box-model collision hull can enclose stepped triangles.
    var start = world + geometric * select(1.5, 0.05, hulls_hidden());
    var margin = scene_shadow_projection.origin.w;
    var t_base = distance;
    var reflected: ModelMirror;
    var ground: Hit;

    loop {
        var direction = frame.sun_dir.xyz;
        var limit = frame.lod_distances.w;
        var steps = SHADOW_STEPS;
        var visibility = 0.0;
        var fade = 0.0;
        var trace_required = false;
        if (stage == mirror) {
            start = world + geometric * 0.02;
            direction = reflect(-view, n);
            if (dot(direction, geometric) <= 0.02) { direction = reflect(-view, geometric); }
            reflected = model_reflection_candidate(start, direction);
            if (!reflected.enabled) { break; }
            limit = reflected.limit;
            steps = reflected.steps;
            trace_required = true;
        } else if (stage == primary && nl <= 0.0) {
            // The BRDF is zero on this side. Local and reflected light still apply.
            visibility = 0.0;
        } else if (stage == primary && frame.params.w < 0.0) {
            visibility = sun_sky_access(world);
        } else if (frame.params.w < 0.0) {
            visibility = untraced_sun_sky_access(surface, t_base);
        } else {
            visibility = model_shadow_visibility_margin(surface, margin);
            fade = far_shadow_fade(t_base);
            trace_required = visibility > 0.0 && fade < 1.0;
        }

        var hit: Hit;
        if (trace_required) {
            hit = trace(start, direction, limit, steps, t_base, hulls_hidden(), false);
        }
        if (stage == mirror) {
            if (hit.hit && (!reflected.triangle || hit.t < limit)) {
                ground = hit;
                position = start + direction * hit.t;
                normal = secondary_normal(direction, hit.axis, position, hit.t);
                surface = position + normal * 0.35;
                let natural = materials[hit.mat].w < -0.5;
                start = select(surface, natural_shadow_start(surface), natural);
                margin = 0.0;
                t_base += hit.t;
                if (natural) { normal = normalize(mix(normal, normalize(position-frame.world.xyz), 0.7)); }
            } else {
                if (!reflected.triangle) {
                    result.reflection = sky(direction) * sky_miss_scale(start);
                    break;
                }
                if (reflected.unlit) {
                    result.reflection = reflected.base;
                    break;
                }
                position = start + direction * limit;
                normal = reflected.normal;
                surface = position + normal * 0.05;
                start = position + normal * 0.35;
                t_base += limit;
            }
            stage = bounce;
            continue;
        }

        // Match sun_shadow_with_model, including the sky gate on the far side.
        if (visibility > 0.0 && fade > 0.0) {
            let distant = far_sun_access(surface);
            let traced = select(1.0, 0.0, hit.hit);
            visibility *= select(mix(traced, distant, fade), distant, fade >= 1.0);
        } else if (trace_required && hit.hit) {
            visibility = 0.0;
        }
        let channels = light_channels(position, normal, 1.0);
        if (stage == primary) {
            result.sunlight = visibility;
            result.channels = channels;
            if (!reflect_surface) { break; }
            stage = mirror;
            continue;
        }
        if (ground.hit) {
            let mat = materials[ground.mat];
            var albedo = mat.rgb;
            if (mat.w < -0.5) { albedo *= natural_blotch(ground.cell, t_base * pixel_angle()); }
            result.reflection = albedo * apply_light_channels(channels, visibility, 0.8);
            if (mat.w > 0.5 && mat.w < 1.5) { result.reflection += mat.rgb * 0.8; }
        } else {
            result.reflection = model_palette(reflected.base) * apply_light_channels(channels, visibility, 1.0) + reflected.emission;
        }
        break;
    }
    return result;
}

// Preserve emissive and diagnostic colours. Pull only lit base colours
// towards their luminance to keep painted equipment in the terrain palette.
fn model_palette(rgb: vec3f) -> vec3f {
    return saturate_color(rgb, 0.80) * 0.94;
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
    let paint = model_palette(base.rgb);
    let view = model_unit_or(frame.cam_pos.xyz - world, geometric_normal);
    let light = model_unit_or(frame.sun_dir.xyz, vec3f(0.0));
    let nv = clamp(dot(n,view), 0.0001, 1.0);
    let nl = clamp(dot(n,light), 0.0, 1.0);
    let f0 = mix(vec3f(0.04), paint, metallic);
    // This path is a single sharp ray, not a roughness-prefiltered environment.
    // Fade only the sharp image out by medium roughness; the GGX direct lobe above remains.
    let reflect_weight = 1.0 - smoothstep(0.15, 0.50, roughness);
    // Schlick Fresnel, independent of base colour for non-metallic materials.
    let fr = f0 + (vec3f(1.0) - f0) * pow(1.0 - clamp(nv, 0.0, 1.0), 5.0);
    // A ray costs as much as a shadow ray: skip faint reflections (face-on dielectrics).
    let threshold = REFLECTION_MIN_SHARE * select(2.0, select(1.0, 0.5, frame.helmet.z >= 3.0), frame.helmet.z >= 2.0);
    let mirror_enabled = frame.helmet.z > 0.5 && reflect_weight * max(fr.r, max(fr.g, fr.b)) > threshold;
    let illumination = model_light_passes(world, n, geometric_normal, nl, mirror_enabled, view);
    let shadow = illumination.sunlight;
    let mirror = illumination.reflection * fr * reflect_weight * mix(1.0, occlusion, settings.factors.w);
    let direct = model_direct_brdf(paint, n, view, light, metallic, roughness)
        * SUN_COLOR * frame.sun_dir.w * shadow * mix(1.0, occlusion, AO_DIRECT);
    // Use the very same moving-light cone, falloff and mode as the voxel renderer.
    // The BRDF applies the surface cosine once and preserves roughness-dependent specular.
    let channels = illumination.channels;
    var flashlight = vec3f(0.0);
    if (any(channels.flashlight_radiance > vec3f(0.0))) {
        flashlight = model_direct_brdf(paint, n, view, channels.flashlight_direction, metallic, roughness)
            * channels.flashlight_radiance;
    }
    let local_fill = channels.local_fill * paint * (1.0-metallic)
        * mix(1.0, occlusion, settings.factors.w);
    // Low diffuse ambient; reflections of the world come from the mirror ray above.
    let ambient = paint * (1.0-metallic) * settings.lighting.x * mix(1.0,occlusion,settings.factors.w) * sky_miss_scale(world);
    return vec4f((direct + flashlight + local_fill + ambient + mirror + emission)*settings.lighting.y, alpha);
}
