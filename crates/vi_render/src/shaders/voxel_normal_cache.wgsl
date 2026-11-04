// World-coordinate pages, independent of DAG identity. At most 8.19 MiB, scaled by quality.
const NORMAL_PAGES: u32 = 4096u;
const NORMAL_JOBS: u32 = 32u;
struct NormalRequest {
    x: atomic<i32>, y: atomic<i32>, z: atomic<i32>, state: atomic<u32>,
    stamp: atomic<u32>, reclaim: atomic<u32>, padding: array<u32, 2>,
};
struct NormalControl {
    // frame, filter radius, invalidate everything, enabled
    params: vec4u,
    // Up to 64 inclusive world-space edit boxes. Min.w = 1 denotes an active box.
    edits: array<vec4i, 128>,
    // jobs, hits, misses, invalidated, ready pages, pending pages, evicted, reserved
    counters: array<atomic<u32>, 8>,
    jobs: array<u32, 32>,
    pages: array<NormalRequest>,
};
struct NormalPage { key: vec3i, ready: u32, gradients: array<u32, 512> };
@group(0) @binding(15) var<storage, read> voxel_normal_data: array<NormalPage>;
@group(0) @binding(16) var<storage, read_write> normal_requests: NormalControl;

// A rotating screen sample keeps every visible page alive without a contended write
// from every pixel covering a voxel. Other callers use a rotating world-cell sample.
var<private> normal_touch_mode: u32 = 0u;
fn normal_pixel_touch(pixel: vec2u) {
    let lane = (pixel.x & 3u) + ((pixel.y & 3u) << 2u);
    normal_touch_mode = select(2u,1u,lane == (frame.dims.z & 15u));
}
fn normal_should_touch(cell: vec3i) -> bool {
    return normal_touch_mode == 1u || (normal_touch_mode == 0u &&
        ((u32(cell.x + cell.y*17 + cell.z*13) + frame.dims.z) & 63u) == 0u);
}
fn normal_touch_slot(slot: u32, cell: vec3i) {
    if (!normal_should_touch(cell)) { return; }
    let now = normal_requests.params.x;
    if (atomicLoad(&normal_requests.pages[slot].stamp) != now) {
        atomicMax(&normal_requests.pages[slot].stamp, now);
    }
}
fn normal_diagnostics() -> bool { return (frame.dims.y & 0x10000000u) != 0u; }

fn normal_page_hash(key: vec3i) -> u32 {
    let k = vec3u(key);
    return ((k.x * 73856093u) ^ (k.y * 19349663u) ^ (k.z * 83492791u)) & (arrayLength(&voxel_normal_data) - 1u);
}
fn normal_key(slot: u32) -> vec3i {
    return vec3i(atomicLoad(&normal_requests.pages[slot].x),
        atomicLoad(&normal_requests.pages[slot].y), atomicLoad(&normal_requests.pages[slot].z));
}
// Octahedral direction in 16 bits, half-float magnitude in 16 bits. Keeping magnitude is
// essential: interpolating unit directions would change the reference density gradient.
fn pack_normal_gradient(g: vec3f) -> u32 {
    let magnitude = length(g);
    if (magnitude < 1e-6) { return 0u; }
    let n = g / (abs(g.x) + abs(g.y) + abs(g.z));
    var oct = n.xy;
    if (n.z < 0.0) { oct = (1.0 - abs(oct.yx)) * select(vec2f(-1.0), vec2f(1.0), oct >= vec2f(0.0)); }
    let q = bitcast<vec2u>(vec2i(round(clamp(oct, vec2f(-1.0), vec2f(1.0)) * 127.0)));
    return (q.x & 255u) | ((q.y & 255u) << 8u) | (pack2x16float(vec2f(magnitude, 0.0)) << 16u);
}
fn unpack_normal_gradient(word: u32) -> vec3f {
    if (word == 0u) { return vec3f(0.0); }
    let oct = vec2f(vec2i(bitcast<i32>(word << 24u) >> 24, bitcast<i32>(word << 16u) >> 24)) / 127.0;
    var n = vec3f(oct, 1.0 - abs(oct.x) - abs(oct.y));
    if (n.z < 0.0) { n = vec3f((1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)), n.z); }
    return normalize(n) * unpack2x16float(word >> 16u).x;
}
fn normal_cache_miss() -> u32 {
    if (normal_diagnostics()) { atomicAdd(&normal_requests.counters[2], 1u); }
    return 0xffffffffu;
}
fn normal_page_slot(cell: vec3i) -> u32 {
    if (!normals_enabled() || any(cell < vec3i(0)) || any(cell >= vec3i(world_size()))) { return normal_cache_miss(); }
    let key = cell >> vec3u(3u);
    let hash = normal_page_hash(key);
    var reusable = 0xffffffffu;
    var reusable_state = 0u;
    var pending = false;
    for (var probe = 0u; probe < 8u; probe++) {
        let slot = (hash + probe) & (arrayLength(&voxel_normal_data) - 1u);
        // Both hits and collisions with ready pages stay entirely read-only.
        if (voxel_normal_data[slot].ready != 0u) {
            if (all(voxel_normal_data[slot].key == key)) {
                normal_touch_slot(slot,cell);
                if (normal_diagnostics()) { atomicAdd(&normal_requests.counters[1],1u); }
                return slot;
            }
            continue;
        }
        let state = atomicLoad(&normal_requests.pages[slot].state);
        if (state == 0u || state == 4u) {
            if (reusable == 0xffffffffu) { reusable=slot; reusable_state=state; }
            // A never-used slot ends a probe chain. Evicted slots are tombstones: a
            // surviving colliding key may follow them and must be found before insertion.
            if (state == 0u) { break; }
        } else {
            pending = true;
            if (state == 2u && normal_should_touch(cell) && all(normal_key(slot) == key)) { normal_touch_slot(slot,cell); }
        }
    }
    if (!pending && reusable == 0xffffffffu) {
        // Allocation pressure, not a frame timeout, initiates eviction. Only examine
        // ages on a miss, so normal hits still use the read-only page directory.
        var candidate = 0xffffffffu;
        var oldest = 120u;
        for (var probe=0u;probe<8u;probe++) {
            let slot=(hash+probe)&(arrayLength(&voxel_normal_data)-1u);
            if (atomicLoad(&normal_requests.pages[slot].state) != 3u) { continue; }
            let age=normal_requests.params.x-atomicLoad(&normal_requests.pages[slot].stamp);
            if (age>oldest) { oldest=age; candidate=slot; }
        }
        if (candidate != 0xffffffffu) { atomicStore(&normal_requests.pages[candidate].reclaim,1u); }
    }
    if (!pending && reusable != 0xffffffffu) {
        let lock=atomicCompareExchangeWeak(&normal_requests.pages[reusable].state,reusable_state,1u);
        if (lock.exchanged) {
            atomicStore(&normal_requests.pages[reusable].x,key.x);
            atomicStore(&normal_requests.pages[reusable].y,key.y);
            atomicStore(&normal_requests.pages[reusable].z,key.z);
            atomicStore(&normal_requests.pages[reusable].stamp,normal_requests.params.x);
            atomicStore(&normal_requests.pages[reusable].reclaim,0u);
            atomicStore(&normal_requests.pages[reusable].state,2u);
        }
    }
    return normal_cache_miss();
}
fn gradient_from_page(slot: u32, cell: vec3i) -> vec3f {
    let local = vec3u(cell) & vec3u(7u);
    return unpack_normal_gradient(voxel_normal_data[slot].gradients[local.x + local.y*8u + local.z*64u]);
}
fn cached_voxel_gradient(cell: vec3i) -> vec4f {
    let slot = normal_page_slot(cell);
    if (slot == 0xffffffffu) { return vec4f(0.0); }
    return vec4f(gradient_from_page(slot, cell), 1.0);
}

// Reused G-buffer normals must follow newly published pages and option changes immediately.
fn normal_pages_updated() -> bool {
    return normal_requests.params.z != 0u || ((normal_requests.params.w & 1u) != 0u && atomicLoad(&normal_requests.counters[0]) != 0u);
}
