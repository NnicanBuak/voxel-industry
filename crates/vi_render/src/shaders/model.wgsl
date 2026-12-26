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
    @location(7) local_position: vec3f,
};
@vertex fn vs_model(v: ModelVertex) -> ModelOut {
    var out: ModelOut;
    out.local_position = v.position;
    out.world = (node.model * vec4f(v.position, 1.0)).xyz;
    out.position = frame.view_proj * vec4f(out.world - frame.cam_pos.xyz, 1.0);
    out.normal = (node.normal * vec4f(v.normal, 0.0)).xyz;
    out.uv0 = v.uv0; out.uv1 = v.uv1; out.color = v.color;
    out.handedness = sign(determinant(mat3x3f(node.model[0].xyz,node.model[1].xyz,node.model[2].xyz)));
    out.tangent = vec4f((node.model * vec4f(v.tangent.xyz, 0.0)).xyz, v.tangent.w * out.handedness);
    return out;
}
fn model_uv(v: ModelOut, uv_set: u32) -> vec2f { return select(v.uv0, v.uv1, uv_set == 1u); }

const MODEL_TEXEL_FLAG: u32 = 0x40000000u;
const MODEL_TEXEL_EDGE: f32 = 0.5; // world voxels

fn model_texels_enabled() -> bool { return (frame.dims.y & MODEL_TEXEL_FLAG) != 0u; }

struct ModelTexelSample {
    screen_offset: vec2f,
    tint: f32,
};

fn model_texel_plane(p: vec3f, axis: u32) -> vec2f {
    return select(select(p.xy, p.xz, axis == 1u), p.yz, axis == 0u);
}

fn model_texel_sample(world: vec3f, dx: vec3f, dy: vec3f) -> ModelTexelSample {
    let original = ModelTexelSample(vec2f(0.0), 1.0);
    if (!model_texels_enabled()) { return original; }
    let face = abs(cross(dx, dy));
    // Break near ties consistently on diagonal faces despite interpolator rounding.
    let dominant = max(face.x, max(face.y, face.z)) * 0.995;
    let axis = select(select(2u, 1u, face.y >= dominant), 0u, face.x >= dominant);
    let x = model_texel_plane(dx, axis);
    let y = model_texel_plane(dy, axis);
    let det = x.x * y.y - x.y * y.x;
    if (!(abs(det) > 1e-14)) { return original; }

    // Blend out subpixel cells before they turn into moving noise at a distance
    // or at a grazing angle. The lattice itself stays fixed in world space.
    let footprint = max(length(x), length(y));
    let amount = 1.0 - smoothstep(MODEL_TEXEL_EDGE * 0.5, MODEL_TEXEL_EDGE, footprint);
    if (amount <= 0.0) { return original; }
    let p = model_texel_plane(world, axis);
    let cell = floor(p / MODEL_TEXEL_EDGE);
    let delta = (cell + 0.5) * MODEL_TEXEL_EDGE - p;
    // Invert the projected surface derivatives to move only the material
    // sample to the cell center. Coverage, depth and lighting use the mesh.
    let offset = vec2f(delta.x * y.y - delta.y * y.x, x.x * delta.y - x.y * delta.x) / det;
    let grain = hash3f(vec3i(vec2i(cell), i32(axis))).x;
    return ModelTexelSample(offset * amount, 1.0 + (grain - 0.5) * 0.07 * amount);
}

fn sample_model_map(map: texture_2d<f32>, map_sampler: sampler, uv: vec2f, offset: vec2f) -> vec4f {
    if (!model_texels_enabled()) { return textureSample(map, map_sampler, uv); }
    // Differentiating snapped UVs would force a coarse mip at every cell edge.
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    // Keep the sample inside its original UV tile. Even a small overshoot
    // would pull the opposite edge across a seam on repeating samplers.
    let tile = floor(uv);
    let inset = 0.5 / vec2f(textureDimensions(map, 0));
    let snapped = uv + dx * offset.x + dy * offset.y;
    let bounded = clamp(snapped, min(uv, tile + inset), max(uv, tile + 1.0 - inset));
    return textureSampleGrad(map, map_sampler, bounded, dx, dy);
}

// The lit window resembles a pixelated cast-resin face, while the
// refracted ray samples a shared 3D luminous core instead of a flat decal.
fn beacon_resin(local_position: vec3f, offset: vec3f, view_ray: vec3f, normal: vec3f,
    intensity: f32, time: f32) -> vec4f {
    let q = abs(local_position * 2.0);
    let uv = select(select(q.xy, q.xz, q.y > q.z), q.yz, q.x >= max(q.y, q.z));
    let cell = floor(uv * 8.0);
    // Three concentric, stepped octagons on each of the six faces.
    let ring = max(max(cell.x, cell.y), cell.x + cell.y - 4.0);
    let window = 1.0 - smoothstep(4.0, 7.0, ring);
    let rim = smoothstep(0.935, 0.995, max(uv.x, uv.y));

    let ray = refract(view_ray, normal, 0.68);
    let closest = offset - ray * min(dot(offset, ray), 0.0);
    let r2 = dot(closest, closest);
    let pulse = 0.5 + 0.5 * sin(time * 2.1);
    let core = exp(-r2 * mix(5.2, 2.9, pulse)) * (0.32 + 1.20 * pulse);
    let fresnel = pow(1.0 - clamp(-dot(view_ray, normal), 0.0, 1.0), 3.0);

    let shell = mix(vec3f(0.004, 0.28, 0.26), vec3f(0.003, 0.075, 0.13), rim);
    let resin = vec3f(0.014, 0.55, 0.43) + vec3f(0.055, 0.95, 0.70) * core;
    let color = mix(shell, resin, window) + vec3f(0.008, 0.13, 0.15) * fresnel;
    // The thin central pane transmits a little of the actual background;
    // stepped walls and grazing angles are denser, like thick tinted resin.
    // Warning flashes only modulate the emission, never the material opacity.
    let opacity = clamp(mix(0.97, 0.84, window) + 0.08 * fresnel + 0.02 * rim, 0.84, 0.99);
    return vec4f(intensity * color, opacity);
}

@fragment fn fs_model(v: ModelOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let dp1 = dpdx(v.world);
    let dp2 = dpdy(v.world);
    let texel = model_texel_sample(v.world, dp1, dp2);
    let offset = texel.screen_offset;
    let base_uv = model_uv(v, material.uv.x);
    // Map presence is uniform per draw. Avoid sampling placeholder textures.
    let has_base_map = (material.switches.x & 1u) != 0u;
    var base_texel = vec4f(1.0);
    if (has_base_map) { base_texel = sample_model_map(base_map, base_sampler, base_uv, offset); }
    var mr_texel = vec4f(1.0);
    if ((material.switches.x & 2u) != 0u) { mr_texel = sample_model_map(mr_map, mr_sampler, model_uv(v, material.uv.y), offset); }
    var normal_texel = vec4f(1.0);
    if (material.switches.z != 0u && (material.switches.x & 4u) != 0u) { normal_texel = sample_model_map(normal_map, normal_sampler, model_uv(v, material.uv.z), offset); }
    var ao_texel = vec4f(1.0);
    if ((material.switches.x & 8u) != 0u) { ao_texel = sample_model_map(ao_map, ao_sampler, model_uv(v, material.uv.w), offset); }
    var emission_texel = vec4f(1.0);
    if ((material.switches.x & 16u) != 0u) { emission_texel = sample_model_map(emission_map, emission_sampler, model_uv(v, u32(material.flags.x)), offset); }
    var vertex_rgb = v.color.rgb;
    if (model_texels_enabled()) {
        vertex_rgb = clamp(vertex_rgb + dpdx(v.color.rgb) * offset.x + dpdy(v.color.rgb) * offset.y,
            vec3f(0.0), vec3f(1.0));
    }
    var base = base_texel * material.base * vec4f(vertex_rgb, v.color.a);
    if (material.flags.y > 0.5 && has_base_map && model_texels_enabled()) {
        // Cutouts and blended materials keep the same coverage as the mesh's
        // ordinary PBR and shadow draws.
        base.a = textureSample(base_map, base_sampler, base_uv).a * material.base.a * v.color.a;
    }
    let mr = mr_texel;
    let nm = select(vec3f(0.0,0.0,1.0),normal_texel.xyz * 2.0 - 1.0, (material.switches.x & 4u) != 0u);
    let occlusion = ao_texel.r;
    var emission = select(vec3f(0.0),emission_texel.rgb * material.emission.rgb * material.controls.w, (material.switches.x & 16u) != 0u);
    let is_front = front == (v.handedness > 0.0);
    let side = select(-1.0, 1.0, is_front);
    // Evaluate derivatives unconditionally, before discard; orient a valid
    // triangle normal with respect to the visible side of the model.
    let face = cross(dp1,dp2);
    let toward_camera = model_unit_or(frame.cam_pos.xyz - v.world, vec3f(0.0,1.0,0.0));
    let safe_face = model_unit_or(face, toward_camera);
    let visible_face = safe_face * select(-1.0,1.0,dot(safe_face,toward_camera)>=0.0);
    let vertex_normal = model_unit_or(v.normal * side, visible_face);
    var n = vertex_normal;
    var geometric_normal = vertex_normal;
    if (dot(face,face) > 1e-16 && model_valid_direction(face)) {
        geometric_normal = safe_face * select(-1.0,1.0,dot(safe_face,vertex_normal)>=0.0);
    }
    if (material.switches.w == 1u) {
        let p = v.local_position * 2.0;
        let offset = (node.model * vec4f(p, 0.0)).xyz / max(length(node.model[0].xyz), 1e-6);
        let resin = beacon_resin(v.local_position, offset, -toward_camera,
            model_unit_or(v.normal, vertex_normal * side), base.g, frame.resolution.z);
        emission = resin.rgb;
        base = vec4f(emission * 0.08, resin.a);
    }
    base = vec4f(base.rgb * texel.tint, base.a);
    emission *= texel.tint;
    // Derivative tangent frame also works for meshes exported without TANGENT attributes.
    let duv1 = dpdx(model_uv(v, material.uv.z)); let duv2 = dpdy(model_uv(v, material.uv.z));
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    // No normal texture means the geometric normal exactly (not a quantized dummy texel).
    let has_normal_map = material.switches.z != 0u && (material.switches.x & 4u) != 0u;
    if (has_normal_map) {
        let authored_t = v.tangent.xyz - n * dot(n,v.tangent.xyz);
        var t = vec3f(0.0);
        var handedness = 1.0;
        if (abs(v.tangent.w) > 0.5 && model_valid_direction(authored_t)) {
            t = model_unit_or(authored_t, vec3f(0.0));
            handedness = sign(v.tangent.w);
        } else if (abs(det) > 1e-10) {
            // Normalisation makes the determinant's magnitude irrelevant;
            // multiplying by its sign avoids amplifying nearly degenerate UVs.
            let raw_t = (dp1 * duv2.y - dp2 * duv1.y) * sign(det);
            let raw_b = (-dp1 * duv2.x + dp2 * duv1.x) * sign(det);
            t = model_unit_or(raw_t - n * dot(n, raw_t), vec3f(0.0));
            handedness = select(-1.0, 1.0, dot(cross(n,t), raw_b) >= 0.0);
        }
        // A collapsed tangent frame or zero normal texel must not poison PBR
        // lighting, shadow-ray origin, or the reflection direction.
        if (model_valid_direction(t)) {
            let b = model_unit_or(cross(n,t), vec3f(0.0)) * handedness;
            if (model_valid_direction(b)) {
                n = model_unit_or(mat3x3f(t,b,n) * vec3f(nm.xy * material.factors.z * material.controls.z, nm.z), n);
            }
        }
    }
    if (!is_front && material.flags.w < 0.5) { discard; }
    if (material.flags.y == 1.0 && base.a < material.flags.z) { discard; }
    var alpha = 1.0;
    if (material.flags.y == 2.0) { alpha = base.a; }
    if (normals_debug()) {
        return vec4f(normal_color(n).rgb,alpha);
    }
    let metallic = select(clamp(material.factors.x * mr.b,0.0,1.0),material.controls.x,material.controls.x >= 0.0);
    let roughness = select(clamp(material.factors.y * mr.g,0.045,1.0),material.controls.y,material.controls.y >= 0.0);
    let shaded = shade_model_surface(base, alpha, n, geometric_normal, metallic, roughness, occlusion, emission, v.world, material);
    if (node.build.w < -0.5) {
        return vec4f(mix(shaded.rgb, vec3f(1.0, 0.08, 0.02), 0.7), shaded.a);
    }
    if (node.build.w > 0.5) {
        let fx = build_shade(shaded.rgb, v.world, geometric_normal, toward_camera, node.build, node.build_plane, frame.resolution.z);
        if (build_discard(v.position.xy, fx.a)) { discard; }
        return vec4f(fx.rgb, shaded.a);
    }
    return shaded;
}

// Edges use the same posed vertices as PBR, including skinning and node animation.
@fragment fn fs_model_wire() -> @location(0) vec4f {
    return vec4f(1.0);
}
