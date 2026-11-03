// Lighting pass of the ray tracing path: shades the G-buffer with the shared `shade_hit`, so a
// frame differs from the DDA frame only by what the trace and shadow passes found.

@group(1) @binding(0) var<storage, read> rt_hits: array<RtHit>;
@group(1) @binding(1) var<storage, read> rt_shadows: array<f32>;
@group(1) @binding(2) var<uniform> rt_size: vec4u;

@fragment
fn fs_world_rt(in: FullscreenOut) -> WorldOut {
    let px = vec2u(in.pos.xy);
    let i = px.y * rt_size.x + px.x;
    let g = rt_hits[i];
    // The sky pass has already drawn the misses.
    if (g.tags == 0u) { discard; }
    shadow_in = rt_shadows[i];
    let shade = shade_hit(in.pos.xy, rt_unpack(g));
    var out: WorldOut;
    out.color = shade.color;
    out.depth = shade.depth;
    return out;
}
