// glTF metallic/roughness: color/emission textures are sRGB, data maps are linear.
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
@group(1) @binding(0) var<uniform> material: ModelMaterial;
@group(1) @binding(1) var base_map: texture_2d<f32>;
@group(1) @binding(2) var base_sampler: sampler;
@group(1) @binding(3) var mr_map: texture_2d<f32>;
@group(1) @binding(4) var mr_sampler: sampler;
@group(1) @binding(5) var normal_map: texture_2d<f32>;
@group(1) @binding(6) var normal_sampler: sampler;
@group(1) @binding(7) var ao_map: texture_2d<f32>;
@group(1) @binding(8) var ao_sampler: sampler;
@group(1) @binding(9) var emission_map: texture_2d<f32>;
@group(1) @binding(10) var emission_sampler: sampler;
struct ModelTransform { model: mat4x4f, normal: mat4x4f };
@group(2) @binding(0) var<uniform> node: ModelTransform;
struct ModelVertex {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv0: vec2f,
    @location(3) uv1: vec2f,
    @location(4) color: vec4f,
    @location(5) tangent: vec4f,
};
struct ModelOut {
    @builtin(position) position: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv0: vec2f,
    @location(3) uv1: vec2f,
    @location(4) color: vec4f,
    @location(5) tangent: vec4f,
    @location(6) @interpolate(flat) handedness: f32,
};
@vertex fn vs_model(v: ModelVertex) -> ModelOut {
    var out: ModelOut;
    out.world = (node.model * vec4f(v.position, 1.0)).xyz;
    out.position = frame.view_proj * vec4f(out.world - frame.cam_pos.xyz, 1.0);
    out.normal = (node.normal * vec4f(v.normal, 0.0)).xyz;
    out.uv0 = v.uv0; out.uv1 = v.uv1; out.color = v.color;
    out.handedness = sign(determinant(mat3x3f(node.model[0].xyz,node.model[1].xyz,node.model[2].xyz)));
    out.tangent = vec4f((node.model * vec4f(v.tangent.xyz, 0.0)).xyz, v.tangent.w * out.handedness);
    return out;
}
fn model_uv(v: ModelOut, uv_set: u32) -> vec2f { return select(v.uv0, v.uv1, uv_set == 1u); }
// Reflections below this share of the surface colour are not worth a ray.
const REFLECTION_MIN_SHARE: f32 = 0.06;
@fragment fn fs_model(v: ModelOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let base = select(vec4f(1.0),textureSample(base_map, base_sampler, model_uv(v, material.uv.x)), (material.switches.x & 1u) != 0u) * material.base * v.color;
    let mr = select(vec4f(1.0),textureSample(mr_map, mr_sampler, model_uv(v, material.uv.y)), (material.switches.x & 2u) != 0u);
    let nm = select(vec3f(0.0,0.0,1.0),textureSample(normal_map, normal_sampler, model_uv(v, material.uv.z)).xyz * 2.0 - 1.0, (material.switches.x & 4u) != 0u);
    let occlusion = select(1.0,textureSample(ao_map, ao_sampler, model_uv(v, material.uv.w)).r, (material.switches.x & 8u) != 0u);
    let emission = select(vec3f(0.0),textureSample(emission_map, emission_sampler, model_uv(v, u32(material.flags.x))).rgb * material.emission.rgb * material.controls.w, (material.switches.x & 16u) != 0u);
    let is_front = front == (v.handedness > 0.0);
    let geometric_normal = normalize(v.normal) * select(-1.0, 1.0, is_front);
    var n = geometric_normal;
    // Derivative tangent frame also works for meshes exported without TANGENT attributes.
    let dp1 = dpdx(v.world); let dp2 = dpdy(v.world);
    let duv1 = dpdx(model_uv(v, material.uv.z)); let duv2 = dpdy(model_uv(v, material.uv.z));
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(v.tangent.w) > 0.5) {
        let t = normalize(v.tangent.xyz - n * dot(n,v.tangent.xyz));
        let b = cross(n,t) * v.tangent.w;
        n = normalize(mat3x3f(t,b,n) * vec3f(nm.xy * material.factors.z * material.controls.z, nm.z));
    } else if (abs(det) > 1e-10) {
        let raw_t = (dp1 * duv2.y - dp2 * duv1.y) / det;
        let raw_b = (-dp1 * duv2.x + dp2 * duv1.x) / det;
        let t = normalize(raw_t - n * dot(n, raw_t));
        let b = normalize(cross(n, t)) * select(-1.0, 1.0, dot(cross(n,t), raw_b) >= 0.0);
        n = normalize(mat3x3f(t,b,n) * vec3f(nm.xy * material.factors.z * material.controls.z, nm.z));
    }
    if (!is_front && material.flags.w < 0.5) { discard; }
    if (material.flags.y == 1.0 && base.a < material.flags.z) { discard; }
    var alpha = 1.0;
    if (material.flags.y == 2.0) { alpha = base.a; }
    let metallic = select(clamp(material.factors.x * mr.b,0.0,1.0),material.controls.x,material.controls.x >= 0.0);
    let roughness = select(clamp(material.factors.y * mr.g,0.045,1.0),material.controls.y,material.controls.y >= 0.0);
    switch material.switches.y {
        case 1u: { return vec4f(base.rgb,alpha); }
        case 2u: { return vec4f(n*0.5+0.5,alpha); }
        case 3u: { return vec4f(vec3f(metallic),alpha); }
        case 4u: { return vec4f(vec3f(roughness),alpha); }
        case 5u: { return vec4f(emission*material.lighting.y,alpha); }
        default: {}
    }
    if (material.emission.w > 0.5) { return vec4f(base.rgb*material.lighting.y, alpha); }
    let view = normalize(frame.cam_pos.xyz - v.world);
    let light = normalize(frame.sun_dir.xyz);
    let half_dir = normalize(view + light);
    let nv = max(dot(n,view), 0.0001);
    let nl = max(dot(n,light), 0.0);
    let nh = max(dot(n,half_dir), 0.0);
    let vh = max(dot(view,half_dir), 0.0);
    let f0 = mix(vec3f(0.04), base.rgb, metallic);
    let fresnel = f0 + (vec3f(1.0)-f0) * pow(1.0-vh,5.0);
    let a = roughness * roughness;
    let a2 = a*a;
    let denom = nh*nh*(a2-1.0)+1.0;
    let distribution = a2 / max(3.14159265*denom*denom, 1e-7);
    // Height-correlated Smith GGX visibility.
    let gv = nl * sqrt(nv*nv*(1.0-a2)+a2);
    let gl = nv * sqrt(nl*nl*(1.0-a2)+a2);
    let visibility = 0.5 / max(gv+gl,1e-5);
    let specular = distribution * visibility * fresnel;
    let diffuse = (vec3f(1.0)-fresnel) * (1.0-metallic) * base.rgb / 3.14159265;
    var shadow = 1.0;
    if (nl > 0.0 && frame.params.w >= 0.0) {
        // Box models share the legacy object's voxel hull: a triangle-sized bias can
        // remain inside its stair steps. Normal maps must not steer this offset.
        // Geometry shadows skip hulls and retain their small receiver bias.
        let voxel_bias = select(1.5, 0.05, scene_shadow_projection.params.x > 0.5);
        shadow = sun_shadow_surface(v.world + geometric_normal * 0.05,
            v.world + geometric_normal * voxel_bias, length(v.world-frame.cam_pos.xyz));
    }
    let direct = (diffuse+specular) * nl * frame.sun_dir.w * shadow * mix(1.0, occlusion, AO_DIRECT);
    // Mirror of the surroundings. One sharp ray: jittering it inside the GGX lobe speckles without a
    // temporal filter, so rough surfaces fade the reflection out instead of blurring it. The sun
    // glint above already covers the brightest reflection.
    var mirror = vec3f(0.0);
    let reflect_weight = 1.0 - smoothstep(0.45, 0.85, roughness);
    // Split-sum style Fresnel: grazing angles reflect more, rough ones less.
    let fr = f0 + (max(vec3f(1.0 - roughness), f0) - f0) * pow(1.0 - nv, 5.0);
    // A ray costs as much as a shadow ray: skip faint reflections (face-on dielectrics).
    if (frame.helmet.z > 0.5 && reflect_weight * max(fr.r, max(fr.g, fr.b)) > REFLECTION_MIN_SHARE) {
        var dir = reflect(-view, n);
        // A normal map can bend the mirror direction into the surface: use the geometric one.
        if (dot(dir, geometric_normal) <= 0.02) { dir = reflect(-view, geometric_normal); }
        let origin = v.world + geometric_normal * 0.35;
        let env = reflection_radiance(origin, dir, length(v.world - frame.cam_pos.xyz));
        mirror = env * fr * reflect_weight * mix(1.0, occlusion, material.factors.w);
    }
    // Low diffuse ambient; reflections of the world come from the mirror ray above.
    let ambient = base.rgb * (1.0-metallic) * material.lighting.x * mix(1.0,occlusion,material.factors.w);
    return vec4f((direct + ambient + mirror + emission)*material.lighting.y, alpha);
}

// Edges use the same posed vertices as PBR, including skinning and node animation.
@fragment fn fs_model_wire() -> @location(0) vec4f {
    return vec4f(1.0);
}
