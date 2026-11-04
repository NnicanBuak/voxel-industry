// Two dispatches: invalidate/queue, then cooperatively load each requested page's halo.
// All world reads happen here. A workgroup shares at most 12 cubed occupancy samples.
var<workgroup> normal_occupancy: array<f32, 1728>;
var<workgroup> normal_origin: vec3i;
fn normal_density(cell: vec3i) -> f32 {
    let radius = select(1, 2, normal_filter_wide());
    let edge = u32(8 + radius * 2);
    let local = vec3u(cell - normal_origin + vec3i(radius));
    return normal_occupancy[local.x + edge * (local.y + edge * local.z)];
}

@compute @workgroup_size(64)
fn prepare_normal_pages(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&voxel_normal_data)) { return; }
    if (id.x == 0u) { atomicStore(&normal_requests.counters[7], normal_requests.params.x); }
    let slot = (id.x + normal_requests.params.x * NORMAL_JOBS) & (arrayLength(&voxel_normal_data) - 1u);
    var state = atomicLoad(&normal_requests.pages[slot].state);
    if (state == 0u || state == 4u) { return; }
    // Age alone never removes usable normals. Reclaim an old slot only when a
    // colliding allocation actually needs it; camera motion must not empty the cache.
    let reclaim = atomicExchange(&normal_requests.pages[slot].reclaim,0u);
    if (reclaim != 0u && normal_requests.params.x - atomicLoad(&normal_requests.pages[slot].stamp) > 120u) {
        voxel_normal_data[slot].ready = 0u;
        atomicStore(&normal_requests.pages[slot].state, 4u);
        atomicAdd(&normal_requests.counters[6], 1u);
        return;
    }
    if (state == 3u) {
        let lo = normal_key(slot) * 8;
        let hi = lo + vec3i(7);
        var dirty = (normal_requests.params.z & 1u) != 0u;
        for (var i = 0u; i < 64u; i++) {
            let box_lo = normal_requests.edits[i * 2u];
            if (box_lo.w == 0) { break; }
            let box_hi = normal_requests.edits[i * 2u + 1u].xyz;
            dirty = dirty || (all(hi >= box_lo.xyz) && all(lo <= box_hi));
        }
        if (dirty) {
            // Keep the last published gradients while this page waits for its budget.
            // update_normal_pages writes the complete page before the next shading pass.
            state = 2u;
            atomicStore(&normal_requests.pages[slot].state, state);
            atomicAdd(&normal_requests.counters[3], 1u);
        }
    }
    if (state == 2u) {
        atomicAdd(&normal_requests.counters[5], 1u);
        let job = atomicAdd(&normal_requests.counters[0], 1u);
        if (job < NORMAL_JOBS) { normal_requests.jobs[job] = slot; }
    } else if (state == 3u) { atomicAdd(&normal_requests.counters[4], 1u); }
}

// Local derivative of a separable binomial occupancy filter. Queries use world
// coordinates, so edits and neighbouring storage chunks share the same field.
fn occupancy_gradient(cell: vec3i, radius: i32) -> vec3f {
    var gradient = vec3f(0.0);
    for (var z = -radius; z <= radius; z++) {
        for (var y = -radius; y <= radius; y++) {
            for (var x = -radius; x <= radius; x++) {
                let d = vec3f(f32(x), f32(y), f32(z));
                var w = vec3f(2.0) - abs(d);
                if (radius == 2) {
                    // [1,4,6,4,1] smoothing, [-1,-2,0,2,1] derivative.
                    w = select(vec3f(4.0),vec3f(1.0),abs(d)>vec3f(1.0));
                    w = select(w,vec3f(6.0),d==vec3f(0.0));
                }
                var derivative = d;
                if (radius == 2) { derivative = sign(d) * select(vec3f(2.0),vec3f(1.0),abs(d)>vec3f(1.0)); }
                gradient -= normal_density(cell+vec3i(x,y,z)) * derivative * vec3f(w.y*w.z,w.x*w.z,w.x*w.y);
            }
        }
    }
    return gradient;
}

// Wide terrain filtering retains the narrow response on isolated grains, thin edges and
// small protrusions. Dense surface support uses the smoother field; the continuous weight
// avoids a normal seam when a feature grows into the terrain. The factor 48 matches the
// planar-step gain of the two binomial derivative kernels, preserving interpolation weights.
fn local_voxel_normal(cell: vec3i) -> vec3f {
    let radius = select(1, 2, normal_filter_wide());
    let wide = occupancy_gradient(cell, radius);
    if (radius == 1) { return wide; }
    var support = 0.0;
    for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
        support += normal_density(cell+vec3i(x,y,z));
    } } }
    let terrain_weight = smoothstep(4.0, 12.0, support);
    if (terrain_weight >= 1.0) { return wide; }
    let narrow = occupancy_gradient(cell, 1) * 48.0;
    return mix(narrow, wide, terrain_weight);
}

@compute @workgroup_size(64)
fn update_normal_pages(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
    if (group.x >= min(atomicLoad(&normal_requests.counters[0]), NORMAL_JOBS)) { return; }
    let slot = normal_requests.jobs[group.x];
    let origin = normal_key(slot) * 8;
    if (thread == 0u) { normal_origin = origin; voxel_normal_data[slot].key = origin / 8; }
    let radius = select(1, 2, normal_filter_wide());
    let edge = u32(8 + 2 * radius);
    for (var i = thread; i < edge * edge * edge; i += 64u) {
        let local = vec3i(vec3u(i % edge, (i / edge) % edge, i / (edge * edge)));
        normal_occupancy[i] = solid_at(origin + local - vec3i(radius));
    }
    workgroupBarrier();
    for (var i = thread; i < 512u; i += 64u) {
        let local = vec3i(vec3u(i & 7u, (i >> 3u) & 7u, i >> 6u));
        voxel_normal_data[slot].gradients[i] = pack_normal_gradient(local_voxel_normal(origin + local));
    }
    storageBarrier();
    if (thread == 0u) { voxel_normal_data[slot].ready = 1u; atomicStore(&normal_requests.pages[slot].state, 3u); }
}
