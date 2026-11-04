// Lighting pass of the ray tracing path: shades the G-buffer with the shared `shade_hit`, so a
// frame differs from the DDA frame only by what the trace and shadow passes found.

@group(1) @binding(0) var<storage, read> rt_hits: array<RtHit>;
@group(1) @binding(1) var<uniform> rt_size: vec4u;
// Smoothed indirect irradiance of the GI pass (see rt_gi.wgsl); unused while the pass is off.
@group(1) @binding(2) var<storage, read> gi_data: array<vec2u>;
@group(1) @binding(3) var<uniform> gi_layout: vec4u;

@fragment
fn fs_world_rt(in: FullscreenOut) -> WorldOut {
    let px = vec2u(in.pos.xy);
    let i = px.y * rt_size.x + px.x;
    let g = rt_hits[i];
    // The sky pass has already drawn the misses.
    if (!rt_is_hit(g)) { discard; }
    // With shadows off the shadow pass is not dispatched, so its bits stay zero.
    shadow_in = select(f32((g.tags & RT_SHADOW_MASK) >> RT_SHADOW_SHIFT) / 255.0, 1.0, frame.params.w < 0.0);
    // Far terrain and coarse proxies are outside the GI pass and keep the plain ambient.
    let indirect = frame.lod_distances.x > 0.5 && rt_unpack(g).lod < 16;
    gi_share = select(0.0, 1.0, indirect);
    let shade = shade_hit_with_normal(in.pos.xy, rt_unpack(g),vec4f(unpack_shading_normal(g.shading_normal),1.0));
    var out: WorldOut;
    out.color = shade.color;
    if (indirect) {
        let a = unpack2x16float(gi_data[gi_layout.x + i].x);
        let b = unpack2x16float(gi_data[gi_layout.x + i].y);
        // Indirect light reaches the surface through its own colour, and corners block it.
        out.color = vec4f(out.color.rgb + vec3f(a.x, a.y, b.x) * shade.albedo * shade.ao, out.color.a);
    }
    out.depth = shade.depth;
    return out;
}
