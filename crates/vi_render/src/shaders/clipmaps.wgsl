struct ClipUpdate { min_level: vec4i, extent: vec4u };
@group(1) @binding(0) var<storage, read> updates: array<ClipUpdate>;
@group(1) @binding(1) var output: texture_storage_2d_array<rgba16float, write>;

// Filtered signed density and source normals. The procedural surface contributes a
// continuous signed radial field; explicit data contributes filtered volume occupancy.
@compute @workgroup_size(64)
fn update_clipmaps(@builtin(global_invocation_id) id: vec3u) {
    let update = updates[id.y];
    let count = update.extent.x * update.extent.y * update.extent.z;
    if (id.x >= count) { return; }
    let level = u32(update.min_level.w);
    let c = update.min_level.xyz + vec3i(i32(id.x % update.extent.x),
        i32(id.x / update.extent.x % update.extent.y), i32(id.x / (update.extent.x * update.extent.y)));
    let step = f32(frame.clip_levels[level].w);
    let p = (vec3f(c) + 0.5) * step;
    var density = 0.0;
    var values: array<f32, 8>;
    // A stratified box filter for explicit volume occupancy.
    // Hidden building hulls never become visible terrain in the density cache.
    for (var i = 0u; i < 8u; i++) {
        let offset = (vec3f(f32(i & 1u), f32((i >> 1u) & 1u), f32(i >> 2u)) - 0.5) * step * 0.5;
        let q = p + offset;
        let v = vec3i(floor(q));
        var d = -1.0;
        if (all(v >= vec3i(0)) && all(v < vec3i(world_size()))) {
            if (chunk_entry(v >> vec3u(5u)) == PROCEDURAL_FLAG) {
                let radial = q - frame.world.xyz;
                let radius = length(radial);
                if (radius < frame.terrain.x - step) { d = 1.0; }
                else if (radius > frame.terrain.y + step) { d = -1.0; }
                else { d = clamp((surface_height(radial) - radius) / step, -1.0, 1.0); }
            } else {
                let m = voxel_at(v);
                if (stops(m, true)) { d = 1.0; }
            }
        }
        density += d * 0.125;
        values[i] = d;
    }
    var normal = vec3f(
        values[0] + values[2] + values[4] + values[6] - values[1] - values[3] - values[5] - values[7],
        values[0] + values[1] + values[4] + values[5] - values[2] - values[3] - values[6] - values[7],
        values[0] + values[1] + values[2] + values[3] - values[4] - values[5] - values[6] - values[7]);
    let center_voxel = vec3i(floor(p));
    let inside = all(center_voxel >= vec3i(0)) && all(center_voxel < vec3i(world_size()));
    if (inside && chunk_entry(center_voxel >> vec3u(5u)) == PROCEDURAL_FLAG && abs(density) < 0.99) {
        normal = procedural_normal(p, step * 0.5);
    }
    if (dot(normal, normal) < 1e-6) { normal = normalize(p - frame.world.xyz + vec3f(0.0001)); }
    else { normal = normalize(normal); }
    textureStore(output, c.xy & vec2i(63), i32(level) * 64 + (c.z & 63), vec4f(density, normal));
}
