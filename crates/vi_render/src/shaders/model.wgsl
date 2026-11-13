// glTF metallic/roughness: color/emission textures are sRGB, data maps are linear.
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
// ModelTransform lives in model_build.wgsl.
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
@fragment fn fs_model(v: ModelOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if (impostor_dither(v.position.xy, node.lod.y) < node.lod.x) { discard; }
    // Virtualized materials: switches.z = stack header, switches.w = layer mask | uv set << 5.
    let vt_uv = model_uv(v, (material.switches.w >> 5u) & 1u);
    let vt_dx = dpdx(vt_uv); let vt_dy = dpdy(vt_uv);
    var vt: VtLookup;
    if (material.switches.z != 0u) { vt = vt_lookup(material.switches.z, vt_uv, vt_dx, vt_dy); }
    let vt_layers = select(0u, material.switches.w & 31u, vt.ok);
    let base_texel = select(textureSample(base_map, base_sampler, model_uv(v, material.uv.x)), vt_fetch(vt_atlas_base, vt), (vt_layers & 1u) != 0u);
    let mr_texel = select(textureSample(mr_map, mr_sampler, model_uv(v, material.uv.y)), vt_fetch(vt_atlas_mr, vt), (vt_layers & 2u) != 0u);
    let normal_texel = select(textureSample(normal_map, normal_sampler, model_uv(v, material.uv.z)), vt_fetch(vt_atlas_normal, vt), (vt_layers & 4u) != 0u);
    let ao_texel = select(textureSample(ao_map, ao_sampler, model_uv(v, material.uv.w)), vt_fetch(vt_atlas_ao, vt), (vt_layers & 8u) != 0u);
    let emission_texel = select(textureSample(emission_map, emission_sampler, model_uv(v, u32(material.flags.x))), vt_fetch(vt_atlas_emission, vt), (vt_layers & 16u) != 0u);
    let base = select(vec4f(1.0),base_texel, (material.switches.x & 1u) != 0u) * material.base * v.color;
    let mr = select(vec4f(1.0),mr_texel, (material.switches.x & 2u) != 0u);
    let nm = select(vec3f(0.0,0.0,1.0),normal_texel.xyz * 2.0 - 1.0, (material.switches.x & 4u) != 0u);
    let occlusion = select(1.0,ao_texel.r, (material.switches.x & 8u) != 0u);
    let emission = select(vec3f(0.0),emission_texel.rgb * material.emission.rgb * material.controls.w, (material.switches.x & 16u) != 0u);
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
    if (normals_debug()) {
        var face = normalize(cross(dp1,dp2));
        face *= select(-1.0,1.0,dot(face,geometric_normal)>=0.0);
        return vec4f(normal_color(n).rgb,alpha);
    }
    let metallic = select(clamp(material.factors.x * mr.b,0.0,1.0),material.controls.x,material.controls.x >= 0.0);
    let roughness = select(clamp(material.factors.y * mr.g,0.045,1.0),material.controls.y,material.controls.y >= 0.0);
    let shaded = shade_model_surface(base, alpha, n, geometric_normal, metallic, roughness, occlusion, emission, v.world, material);
    if (vt_params.debug != 0u && material.switches.z != 0u) { return vec4f(vt_debug(vt, shaded.rgb), shaded.a); }
    if (node.build.w > 0.5) {
        let fx = build_shade(shaded.rgb, v.world, geometric_normal, normalize(frame.cam_pos.xyz - v.world), node.build, node.build_plane, frame.resolution.z);
        if (build_discard(v.position.xy, fx.a)) { discard; }
        return vec4f(fx.rgb, shaded.a);
    }
    return shaded;
}

// Edges use the same posed vertices as PBR, including skinning and node animation.
@fragment fn fs_model_wire() -> @location(0) vec4f {
    return vec4f(1.0);
}
