struct SmoothUpdate { min: vec4i, extent: vec4u };
@group(1) @binding(0) var<uniform> update: SmoothUpdate;
@group(1) @binding(1) var output: texture_storage_2d_array<rgba8unorm, write>;

// Ground occupancy (0..1) of the 4³ voxels centred on texel `c`, which spans voxels
// 2c .. 2c + 1. Visible manufactured voxels have their own narrow field and stay out of the
// wide blur; hidden building hulls count partly (ground_fill), so terrain meets the blocks.
fn box_occupancy(c: vec3i) -> f32 {
    let lo = c * 2 - vec3i(1);
    var s = 0.0;
    for (var z = 0; z < 4; z++) {
        for (var y = 0; y < 4; y++) {
            for (var x = 0; x < 4; x++) {
                s += ground_fill(voxel_at(lo + vec3i(x, y, z)));
            }
        }
    }
    return s / 64.0;
}

// One thread per stored texel: four texels stacked along z, one per channel.
@compute @workgroup_size(64)
fn update_smooth_volume(@builtin(global_invocation_id) id: vec3u) {
    let ex = update.extent.x;
    let ey = update.extent.y;
    let layers = update.extent.z / 4u;
    if (id.x >= ex * ey * layers) { return; }
    let base = update.min.xyz + vec3i(i32(id.x % ex), i32(id.x / ex % ey), i32(id.x / (ex * ey)) * 4);
    let value = vec4f(
        box_occupancy(base),
        box_occupancy(base + vec3i(0, 0, 1)),
        box_occupancy(base + vec3i(0, 0, 2)),
        box_occupancy(base + vec3i(0, 0, 3)));
    textureStore(output, base.xy & vec2i(127), (base.z >> 2u) & 31, value);
}
