// The sun pass reads exactly the posed vertices and node transforms used by glTF PBR.
struct ShadowProjection { matrix: mat4x4f, origin: vec4f, params: vec4f };
@group(0) @binding(0) var<uniform> shadow_projection: ShadowProjection;
struct ShadowMaterial {
    base: vec4f, emission: vec4f, factors: vec4f, uv: vec4u, flags: vec4f,
    controls: vec4f, lighting: vec4f, switches: vec4u,
};
@group(1) @binding(0) var<uniform> shadow_material: ShadowMaterial;
@group(1) @binding(1) var shadow_base_map: texture_2d<f32>;
@group(1) @binding(2) var shadow_base_sampler: sampler;
// Same node uniform as the PBR pass (model_build.wgsl).
@group(2) @binding(0) var<uniform> shadow_node: ModelTransform;
struct ShadowVertex {
    @location(0) position: vec3f, @location(1) normal: vec3f,
    @location(2) uv0: vec2f, @location(3) uv1: vec2f,
    @location(4) color: vec4f, @location(5) tangent: vec4f,
};
struct ShadowOut {
    @builtin(position) position: vec4f,
    @location(0) uv0: vec2f, @location(1) uv1: vec2f,
    @location(2) alpha: f32,
    @location(3) @interpolate(flat) lod: vec2f,
    // Height above the building base and the scan level (1e9 = finished, nothing cut).
    @location(4) build_height: f32,
    @location(5) @interpolate(flat) build_level: f32,
};
@vertex fn vs_shadow(v: ShadowVertex) -> ShadowOut {
    var out: ShadowOut;
    let world = (shadow_node.model * vec4f(v.position, 1.0)).xyz;
    out.position = shadow_projection.matrix * vec4f(world - shadow_projection.origin.xyz, 1.0);
    out.uv0 = v.uv0; out.uv1 = v.uv1; out.alpha = v.color.a; out.lod=shadow_node.lod.xy;
    out.build_height = build_height(world, shadow_node.build_plane); out.build_level = build_level(shadow_node.build);
    return out;
}
@fragment fn fs_shadow(v: ShadowOut) {
    if impostor_dither(v.position.xy,v.lod.y)<v.lod.x {discard;}
    // The hologram above the scan plane casts no shadow.
    if (build_above(v.build_height, v.build_level)) { discard; }
    let uv = select(v.uv0, v.uv1, shadow_material.uv.x == 1u);
    // Virtualized alpha masks read whatever is resident; shadows never request pages.
    let dx = dpdx(uv); let dy = dpdy(uv);
    var vt: VtLookup;
    if (shadow_material.switches.z != 0u) { vt = vt_lookup(shadow_material.switches.z, uv, dx, dy); }
    let texel = select(textureSample(shadow_base_map, shadow_base_sampler, uv), vt_fetch(vt_atlas_base, vt),
        vt.ok && (shadow_material.switches.w & 1u) != 0u);
    let alpha = select(1.0, texel.a, (shadow_material.switches.x & 1u) != 0u)
        * shadow_material.base.a * v.alpha;
    if (shadow_material.flags.y == 1.0 && alpha < shadow_material.flags.z) { discard; }
    // Alpha-blended surfaces transmit light; a single opaque depth cannot represent them.
    if (shadow_material.flags.y == 2.0) { discard; }
    // Two-sided rasterization deliberately casts the triangle silhouette from either side.
}
