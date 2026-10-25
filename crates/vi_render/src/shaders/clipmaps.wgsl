struct ClipUpdate { min_level: vec4i, extent: vec4u };
@group(1) @binding(0) var<uniform> update: ClipUpdate;

// Packed signed density plus a local material. The procedural surface contributes a
// continuous signed radial field; explicit data contributes filtered volume occupancy.
@compute @workgroup_size(64)
fn update_clipmaps(@builtin(global_invocation_id) id: vec3u) {
    let count = update.extent.x * update.extent.y * update.extent.z;
    if (id.x >= count) { return; }
    let level = u32(update.min_level.w);
    let c = update.min_level.xyz + vec3i(i32(id.x % update.extent.x),
        i32(id.x / update.extent.x % update.extent.y), i32(id.x / (update.extent.x * update.extent.y)));
    let step = f32(frame.clip_levels[level].w);
    let p = (vec3f(c) + 0.5) * step;
    var density = 0.0;
    var material = 0u;
    // A stratified box filter, with density and material taken from the same samples.
    // Hidden building hulls never become visible terrain in the density cache.
    for (var i = 0u; i < 8u; i++) {
        let offset = (vec3f(f32(i & 1u), f32((i >> 1u) & 1u), f32(i >> 2u)) - 0.5) * step * 0.5;
        let q = p + offset;
        let v = vec3i(floor(q));
        var d = -1.0;
        if (all(v >= vec3i(0)) && all(v < vec3i(world_size()))) {
            if (chunk_entry(v >> vec3u(5u)) == PROCEDURAL_FLAG) {
                let radial = q - frame.world.xyz;
                d = clamp((surface_height(radial) - length(radial)) / step, -1.0, 1.0);
                if (d >= 0.0) { material = u32(frame.terrain.w); }
            } else {
                let m = voxel_at(v);
                if (stops(m, true)) { d = 1.0; material = m; }
            }
        }
        density += d * 0.125;
    }
    let packed = u32(round(clamp(density * 0.5 + 0.5, 0.0, 1.0) * 65535.0));
    clip_samples[clip_address(c, level)] = packed | (material << 16u);
}
