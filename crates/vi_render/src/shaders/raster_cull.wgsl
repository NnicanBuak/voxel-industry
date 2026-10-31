// Uses raster.wgsl with writable visible_faces; cache stays camera-independent.
@group(1) @binding(6) var<storage, read> cached_draw: array<u32>;
@group(1) @binding(8) var<storage, read_write> visible_draw: array<atomic<u32>>;
@group(1) @binding(9) var<storage, read_write> cull_dispatch: array<u32>;

@compute @workgroup_size(1)
fn prepare_cull() {
    atomicStore(&visible_draw[0], 0u);
    atomicStore(&visible_draw[1], 1u);
    atomicStore(&visible_draw[2], 0u);
    atomicStore(&visible_draw[3], 0u);
    cull_dispatch[0] = (cached_draw[0] / 6u + 255u) / 256u;
    cull_dispatch[1] = 1u;
    cull_dispatch[2] = 1u;
}

@compute @workgroup_size(256)
fn cull_raster(@builtin(global_invocation_id) gid: vec3u) {
    let index = gid.x;
    if (index >= cached_draw[0] / 6u) { return; }
    if (!raster_visible(index)) { return; }
    let vertex = atomicAdd(&visible_draw[0], 6u);
    visible_faces[vertex / 6u] = index;
}
