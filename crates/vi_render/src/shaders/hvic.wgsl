// Hierarchical Voxel Irradiance Cache (architecture stage 6).
//
// World-space cache of indirect diffuse light, independent of the geometry DAG: an entry is
// one cell of a power-of-two grid (level L: 2^L voxels) for one of six normal faces, so shared
// DAG nodes never share light. Pixels request the cells around their surface point at the level
// that keeps a cell about HVIC_CELL_PIXELS wide on screen, plus the parent cell. A budgeted pass
// traces rays for queued entries (unconverged and invalidated first, then stale refreshes);
// ray hits gather the cache at a coarser level, which carries further bounces. A resolve pass
// interpolates the eight nearest cells once per 4x4 screen tile (falling back to the parent
// level where they are empty); pixels blend the four nearest tiles that share their plane and
// look the cache up themselves only across geometry edges.

struct HvicParams {
    // capacity (power of two), ray budget, frame, flags (1: light changing, 2: reset)
    counts: vec4u,
    // invalidation boxes, refresh period (frames), maximum samples, queue capacity
    work: vec4u,
    // cell pixels, bounce weight, sky weight, ambient
    tuning: vec4f,
    // resolve tiles x, y, first tile word in hdata
    screen: vec4u,
};
@group(3) @binding(0) var<storage, read_write> hv: array<atomic<u32>>;
@group(3) @binding(1) var<storage, read_write> hdata: array<vec4f>;
@group(3) @binding(2) var<storage, read> hboxes: array<vec4i>;
@group(3) @binding(3) var<uniform> hvic: HvicParams;

// Counter words: 0 urgent queued, 1 refresh queued, 2 rays traced, 3 entries inserted,
// 4 entries evicted, 5 entries invalidated, 6 oldest served wait (frames), 7 lookups missed.
const HV_COUNTERS: u32 = 16u;
const HV_EMPTY: u32 = 0u;
const HV_NONE: u32 = 0xFFFFFFFFu;
const HV_PROBES: u32 = 12u;
// Entries unused this many frames may be replaced by a colliding insertion.
const HV_EVICT_AGE: u32 = 240u;
// Entries below this many samples are urgent (usable light first); up to HV_REFINE_SAMPLES
// they keep refining in the second queue, like stale refreshes.
const HV_URGENT_SAMPLES: f32 = 4.0;
const HV_REFINE_SAMPLES: f32 = 16.0;
const HV_MAX_LEVEL: i32 = 10;
// Every sample also enters this many ancestors, so a parent holds its children's samples.
const HV_ANCESTORS: i32 = 3;
// The gather climbs from a cell through its ancestors until it has this many samples: new or
// rarely sampled cells show coarser light instead of noise.
const HV_TARGET_SAMPLES: f32 = 64.0;
// Ancestors keep a longer average than leaves: they are the stable fallback.
const HV_ANCESTOR_SAMPLES: f32 = 256.0;

fn hv_capacity() -> u32 { return hvic.counts.x; }
fn hv_keys() -> u32 { return HV_COUNTERS; }
fn hv_key0() -> u32 { return HV_COUNTERS + hv_capacity(); }
fn hv_key1() -> u32 { return HV_COUNTERS + 2u * hv_capacity(); }
fn hv_used() -> u32 { return HV_COUNTERS + 3u * hv_capacity(); }
fn hv_queued() -> u32 { return HV_COUNTERS + 4u * hv_capacity(); }
fn hv_queue() -> u32 { return HV_COUNTERS + 5u * hv_capacity(); }
// hdata: [0, C) irradiance rgb + sample count, [C, 2C) surface point + level,
// [2C, 3C) surface normal + frame of the last ray, then three words per resolve tile:
// irradiance + weight, surface point, surface normal.
fn hd_light(s: u32) -> u32 { return s; }
fn hd_point(s: u32) -> u32 { return hv_capacity() + s; }
fn hd_normal(s: u32) -> u32 { return 2u * hv_capacity() + s; }

fn hv_mix(a: u32, b: u32) -> u32 {
    var x = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u + (a << 6u) + (a >> 2u));
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}
fn hv_random(a: u32, b: u32) -> f32 { return f32(hv_mix(a, b)) / 4294967296.0; }

// Signed axis face of a normal: 0..5 = +X, -X, +Y, -Y, +Z, -Z.
fn hv_face(n: vec3f) -> u32 {
    let a = abs(n);
    if (a.x >= a.y && a.x >= a.z) { return select(1u, 0u, n.x >= 0.0); }
    if (a.y >= a.z) { return select(3u, 2u, n.y >= 0.0); }
    return select(5u, 4u, n.z >= 0.0);
}

// Level whose cell spans about HVIC_CELL_PIXELS at `distance` from the camera.
fn hv_level(distance: f32) -> i32 {
    let footprint = max(distance * pixel_angle(), 1e-4);
    return clamp(i32(floor(log2(max(footprint * hvic.tuning.x, 1.0)))), 0, HV_MAX_LEVEL);
}

struct HvKey { k0: u32, k1: u32, hash: u32 };
fn hv_key(cell: vec3i, level: i32, face: u32) -> HvKey {
    let c = vec3u(clamp(cell, vec3i(0), vec3i(65535)));
    var key: HvKey;
    key.k0 = c.x | (c.y << 16u);
    key.k1 = c.z | (u32(level) << 16u) | (face << 20u) | 0x80000000u;
    key.hash = hv_mix(key.k0, key.k1) | 1u;
    return key;
}

// Slot of a cell, inserting it when `insert`; HV_NONE when absent or the probe window is full.
fn hv_find(key: HvKey, insert: bool) -> u32 {
    let mask = hv_capacity() - 1u;
    var s = key.hash & mask;
    let now = hvic.counts.z;
    for (var probe = 0u; probe < HV_PROBES; probe++) {
        let current = atomicLoad(&hv[hv_keys() + s]);
        if (current == key.hash && atomicLoad(&hv[hv_key0() + s]) == key.k0
            && atomicLoad(&hv[hv_key1() + s]) == key.k1) {
            return s;
        }
        if (current == HV_EMPTY) {
            if (!insert) { return HV_NONE; }
            let claim = atomicCompareExchangeWeak(&hv[hv_keys() + s], HV_EMPTY, key.hash);
            if (claim.exchanged) { return hv_claim(s, key, false); }
        } else if (insert && current != key.hash
            && now - atomicLoad(&hv[hv_used() + s]) > HV_EVICT_AGE) {
            let claim = atomicCompareExchangeWeak(&hv[hv_keys() + s], current, key.hash);
            if (claim.exchanged) { return hv_claim(s, key, true); }
        }
        s = (s + 1u) & mask;
    }
    return HV_NONE;
}

fn hv_claim(s: u32, key: HvKey, evicted: bool) -> u32 {
    atomicStore(&hv[hv_key0() + s], key.k0);
    atomicStore(&hv[hv_key1() + s], key.k1);
    atomicStore(&hv[hv_used() + s], hvic.counts.z);
    hdata[hd_light(s)] = vec4f(0.0);
    hdata[hd_normal(s)] = vec4f(0.0);
    atomicAdd(&hv[select(3u, 4u, evicted)], 1u);
    return s;
}

@compute @workgroup_size(64)
fn hvic_begin(@builtin(global_invocation_id) tid: vec3u) {
    if (tid.x < HV_COUNTERS) { atomicStore(&hv[tid.x], 0u); }
}

// Geometry edits: entries whose cell lies within the influence margin of an edited box lose
// their samples, so the next requests queue them as urgent. Other entries keep valid light.
@compute @workgroup_size(64)
fn hvic_invalidate(@builtin(global_invocation_id) tid: vec3u) {
    let s = tid.x + tid.y * 4194240u;
    if (s >= hv_capacity() || atomicLoad(&hv[hv_keys() + s]) == HV_EMPTY) { return; }
    let k0 = atomicLoad(&hv[hv_key0() + s]);
    let k1 = atomicLoad(&hv[hv_key1() + s]);
    let level = i32((k1 >> 16u) & 15u);
    let size = 1 << u32(level);
    let lo = vec3i(i32(k0 & 65535u), i32(k0 >> 16u), i32(k1 & 65535u)) * size;
    let hi = lo + vec3i(size);
    for (var b = 0u; b < hvic.work.x; b++) {
        let bmin = hboxes[b * 2u].xyz;
        let bmax = hboxes[b * 2u + 1u].xyz;
        if (all(lo < bmax) && all(hi > bmin)) {
            let light = hdata[hd_light(s)];
            // Keep the colour as a first guess with the weight of one sample.
            hdata[hd_light(s)] = vec4f(light.rgb, min(light.w, 1.0));
            atomicAdd(&hv[5u], 1u);
            return;
        }
    }
}

fn hv_enqueue(s: u32, point: vec3f, normal: vec3f, level: i32, geometric_tag: u32) {
    let now = hvic.counts.z;
    atomicStore(&hv[hv_used() + s], now);
    let light = hdata[hd_light(s)];
    let last = u32(max(hdata[hd_normal(s)].w, 0.0));
    let urgent = light.w < HV_URGENT_SAMPLES;
    let stale = light.w < HV_REFINE_SAMPLES || now - last > hvic.work.y;
    if (light.w <= 0.0 || hv_random(s, now) < 0.25) {
        // Requesting pixels take turns supplying the representative surface sample.
        hdata[hd_point(s)] = vec4f(point, f32(level)+f32(geometric_tag)/16.0);
        hdata[hd_normal(s)] = vec4f(normal, hdata[hd_normal(s)].w);
    }
    if (!(urgent || stale) || atomicExchange(&hv[hv_queued() + s], now) == now) { return; }
    let capacity = hvic.work.w;
    if (urgent) {
        let i = atomicAdd(&hv[0], 1u);
        if (i < capacity) { atomicStore(&hv[hv_queue() + i], s); }
    } else {
        let i = atomicAdd(&hv[1], 1u);
        if (i < capacity) { atomicStore(&hv[hv_queue() + capacity * 2u - 1u - i], s); }
    }
}

// One pixel in sixteen requests per frame, rotating, so every cell keeps being requested while
// visible without nine hash insertions per pixel and frame.
@compute @workgroup_size(64)
fn hvic_request(@builtin(global_invocation_id) tid: vec3u) {
    let i = cache_linear(tid);
    if (i >= cache_pixels()) { return; }
    let p = vec2u(i % cache.size.x, i / cache.size.x);
    if (((p.x & 3u) + (p.y & 3u) * 4u) != (hvic.counts.z & 15u)) { return; }
    let r = new_hits[i];
    if (!cached_surface(r)) { return; }
    let point = r.point_age.xyz;
    let normal = normalize(r.normal_lod.xyz);
    let face = hv_face(normal);
    // Far surfaces take no cache entries: no rays, no queue slots; the ambient term covers them.
    if (is_far(distance(point, frame.cam_pos.xyz))) { return; }
    let level = hv_level(distance(point, frame.cam_pos.xyz));
    let size = f32(1 << u32(level));
    let base = vec3i(floor(point / size - 0.5));
    for (var c = 0u; c < 8u; c++) {
        let cell = base + vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32(c >> 2u));
        let s = hv_find(hv_key(cell, level, face), true);
        if (s != HV_NONE) { hv_enqueue(s, point, normal, level, cached_geometry_tag(r)); }
    }
    let parent = min(level + 1, HV_MAX_LEVEL);
    let s = hv_find(hv_key(vec3i(floor(point / f32(1 << u32(parent)))), parent, face), true);
    if (s != HV_NONE) { hv_enqueue(s, point, normal, parent, cached_geometry_tag(r)); }
}

struct HvSample { light: vec3f, weight: f32 };

// Samples of one cell and its ancestors up to HV_TARGET_SAMPLES: the cell's own samples
// first, then each ancestor contributes only what is still missing (rgb sum, sample count).
// A leaf whose surface lies off the plane of `point` is skipped (no light through thin walls).
fn hv_chain(cell: vec3i, level: i32, face: u32, point: vec3f, normal: vec3f) -> vec4f {
    var sum = vec3f(0.0);
    var count = 0.0;
    var c = cell;
    for (var up = 0; up <= HV_ANCESTORS; up++) {
        let l = level + up;
        if (l > HV_MAX_LEVEL) { break; }
        let s = hv_find(hv_key(c, l, face), false);
        c = c >> vec3u(1u);
        if (s == HV_NONE) { continue; }
        let light = hdata[hd_light(s)];
        if (light.w <= 0.0) { continue; }
        if (up == 0) {
            let size = f32(1 << u32(l));
            if (abs(dot(hdata[hd_point(s)].xyz - point, normal)) > size * 1.5 + 0.5) { return vec4f(0.0); }
        }
        let k = min(light.w, HV_TARGET_SAMPLES - count);
        sum += light.rgb * k;
        count += k;
        if (count >= HV_TARGET_SAMPLES) { break; }
    }
    return vec4f(sum, count);
}

// Irradiance at a surface: trilinear over the eight nearest cells of `level`, each completed
// by its ancestors. Cells with fewer samples count less, so fresh cells do not flash.
fn hv_irradiance(point: vec3f, normal: vec3f, level: i32) -> HvSample {
    var out = HvSample(vec3f(0.0), 0.0);
    let face = hv_face(normal);
    let size = f32(1 << u32(level));
    let q = point / size - 0.5;
    let base = vec3i(floor(q));
    let f = q - vec3f(base);
    for (var c = 0u; c < 8u; c++) {
        let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32(c >> 2u));
        let chain = hv_chain(base + o, level, face, point, normal);
        if (chain.w <= 0.0) { continue; }
        let t = select(1.0 - f, f, vec3<bool>(o == vec3i(1)));
        let w = t.x * t.y * t.z * min(chain.w / HV_TARGET_SAMPLES, 1.0);
        out.light += chain.rgb / chain.w * w;
        out.weight += w;
    }
    return out;
}

// Adds one sample to an ancestor, creating it if needed; it keeps a representative surface
// so the debug view and later direct requests can use it.
fn hv_propagate(cell: vec3i, level: i32, face: u32, sample: vec3f, surface: vec3f, normal: vec3f, geometric_tag: u32, limit: f32) {
    let p = hv_find(hv_key(cell, level, face), true);
    if (p == HV_NONE) { return; }
    atomicStore(&hv[hv_used() + p], hvic.counts.z);
    let old = hdata[hd_light(p)];
    if (old.w <= 0.0) {
        hdata[hd_point(p)] = vec4f(surface, f32(level)+f32(geometric_tag)/16.0);
        hdata[hd_normal(p)] = vec4f(normal, hdata[hd_normal(p)].w);
    }
    // NOTE: concurrent rays into one ancestor may lose a sample (no atomic float add); the
    // average stays valid, only slightly slower to converge.
    let count = min(old.w + 1.0, limit);
    hdata[hd_light(p)] = vec4f(mix(old.rgb, sample, 1.0 / count), count);
}

fn hv_direction(n: vec3f, a: f32, b: f32) -> vec3f {
    let axis = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let x = normalize(cross(n, axis));
    let y = cross(n, x);
    let radius = sqrt(a);
    let angle = 6.2831853 * b;
    return normalize(x * (radius * cos(angle)) + y * (radius * sin(angle)) + n * sqrt(max(1.0 - a, 0.0)));
}

// Adaptive Ray Budget: hvic.counts.y threads, one ray each. Urgent entries come first; a
// rotating window over each queue serves entries that did not fit in earlier frames.
@compute @workgroup_size(64)
fn hvic_update(@builtin(global_invocation_id) tid: vec3u) {
    let i = tid.x + tid.y * 4194240u;
    let budget = hvic.counts.y;
    if (i >= budget) { return; }
    let capacity = hvic.work.w;
    let urgent = min(atomicLoad(&hv[0]), capacity);
    let refresh = min(atomicLoad(&hv[1]), capacity);
    let now = hvic.counts.z;
    var s = HV_NONE;
    if (i < urgent) {
        s = atomicLoad(&hv[hv_queue() + (i + now * budget) % urgent]);
    } else if (i - urgent < refresh) {
        let j = (i - urgent + now * budget) % refresh;
        s = atomicLoad(&hv[hv_queue() + capacity * 2u - 1u - j]);
    }
    if (s == HV_NONE || s >= hv_capacity()) { return; }
    let surface = hdata[hd_point(s)];
    let n = normalize(hdata[hd_normal(s)].xyz);
    let level = i32(surface.w);
    let geometric_tag = u32(fract(surface.w)*16.0+0.5);
    let geometric = tagged_geometric_normal(geometric_tag,surface.xyz);
    let size = f32(1 << u32(level));
    // Jitter across the cell plane: the entry integrates its whole cell, not one point.
    let jitter = (vec3f(hv_random(s, now * 5u + 1u), hv_random(s, now * 5u + 2u), hv_random(s, now * 5u + 3u)) - 0.5) * size;
    let origin = surface.xyz + (jitter - geometric * dot(jitter, geometric)) * 0.5 + geometric * 0.35;
    var direction = hv_direction(n, hv_random(s, now * 7u + 4u), hv_random(s, now * 7u + 5u));
    let below = dot(direction,geometric);
    if (below < 0.05) { direction = normalize(direction+geometric*(0.05-below)); }
    let camera_distance = distance(origin, frame_camera());
    let hit = trace(origin, direction, min(frame.lod_distances.w, 320.0), SHADOW_STEPS, camera_distance, false, false);
    var incoming = vec3f(0.0);
    if (hit.hit) {
        let q = origin + direction * hit.t;
        var normal = normalize(q - frame.world.xyz);
        if (hit.axis >= 0) { normal = vec3f(axis_vec(hit.axis)) * select(1.0, -1.0, direction[hit.axis] > 0.0); }
        let mat = materials[hit.mat];
        let hit_distance = distance(q, frame_camera());
        let geometric_hit = normal;
        normal = hit_shading_normal(hit, q, normal, hit_distance * pixel_angle(), mat.w < -0.5);
        let visibility = sun_shadow(q + geometric_hit * 0.35, hit_distance);
        incoming = mat.rgb * (vec3f(hvic.tuning.w) * gi_sky_visibility(q + geometric_hit * 0.35) + frame.sun_dir.w * max(dot(normal, frame.sun_dir.xyz), 0.0) * visibility);
        if (mat.w > 0.5 && mat.w < 1.5) { incoming += mat.rgb * 0.8; }
        // Final gather through the cache: the hit's own irradiance at a coarser level adds the
        // further bounces. The hit is not requested here, only read.
        let bounce = hv_irradiance(q + normal * 0.35, normal, min(hv_level(hit_distance) + 1, HV_MAX_LEVEL));
        if (bounce.weight > 0.0) { incoming += mat.rgb * bounce.light / bounce.weight * hvic.tuning.y; }
    } else {
        incoming = sky(direction) * hvic.tuning.z * gi_sky_visibility(origin);
    }
    let old = hdata[hd_light(s)];
    let moving_light = (hvic.counts.w & 1u) != 0u;
    let limit = select(f32(hvic.work.z), min(f32(hvic.work.z), 8.0), moving_light);
    let count = min(old.w + 1.0, limit);
    let sample = clamp(incoming, vec3f(0.0), vec3f(4.0));
    hdata[hd_light(s)] = vec4f(mix(old.rgb, sample, 1.0 / count), count);
    // Bottom-up: the same sample enters the ancestors of the cell, found from its key.
    let k0 = atomicLoad(&hv[hv_key0() + s]);
    let k1 = atomicLoad(&hv[hv_key1() + s]);
    let face = (k1 >> 20u) & 7u;
    let key_level = i32((k1 >> 16u) & 15u);
    var cell = vec3i(i32(k0 & 65535u), i32(k0 >> 16u), i32(k1 & 65535u));
    let ancestor_limit = select(HV_ANCESTOR_SAMPLES, 16.0, moving_light);
    for (var up = 1; up <= HV_ANCESTORS; up++) {
        if (key_level + up > HV_MAX_LEVEL) { break; }
        cell = cell >> vec3u(1u);
        hv_propagate(cell, key_level + up, face, sample, surface.xyz, n, geometric_tag, ancestor_limit);
    }
    let waited = now - u32(max(hdata[hd_normal(s)].w, 0.0));
    hdata[hd_normal(s)] = vec4f(n, f32(now));
    atomicAdd(&hv[2], 1u);
    atomicMax(&hv[6], min(waited, 1000000u));
}

fn frame_camera() -> vec3f { return frame.cam_pos.xyz; }

const HV_TILE: u32 = 4u;
fn ht_base(t: u32) -> u32 { return hvic.screen.z + t * 3u; }

// One cache lookup per 4x4 tile, at its first surface pixel nearest the tile centre.
@compute @workgroup_size(64)
fn hvic_resolve(@builtin(global_invocation_id) tid: vec3u) {
    let t = tid.x + tid.y * 4194240u;
    let tiles = hvic.screen.xy;
    if (t >= tiles.x * tiles.y) { return; }
    let origin = vec2u(t % tiles.x, t / tiles.x) * HV_TILE;
    var found = false;
    var r: CachedHit;
    for (var k = 0u; k < 16u && !found; k++) {
        // Centre first, then the rest of the tile.
        let o = (vec2u(1u, 1u) + vec2u(k % 4u, k / 4u)) % vec2u(4u);
        let p = min(origin + o, cache.size.xy - 1u);
        r = new_hits[cache_index(p)];
        found = cached_surface(r);
    }
    let b = ht_base(t);
    if (!found) { hdata[b] = vec4f(0.0); return; }
    let point = r.point_age.xyz;
    let normal = normalize(r.normal_lod.xyz);
    if (is_far(distance(point, frame.cam_pos.xyz))) { hdata[b] = vec4f(0.0); return; }
    let e = hv_irradiance(point, normal, hv_level(distance(point, frame.cam_pos.xyz)));
    // Any light makes the tile usable: convergence only weighs cells against each other inside
    // `hv_irradiance`. Scaling the tile by it sent most pixels to the per-pixel fallback.
    hdata[b] = vec4f(select(vec3f(0.0), e.light / max(e.weight, 1e-5), e.weight > 0.0), select(0.0, 1.0, e.weight > 0.0));
    hdata[b + 1u] = vec4f(point, 0.0);
    hdata[b + 2u] = vec4f(normal, 0.0);
}

// Adds indirect diffuse light to the HDR target, like the screen-space GI it replaces.
@fragment
fn fs_hvic_gather(in: FullscreenOut) -> @location(0) vec4f {
    let p = vec2u(in.pos.xy);
    let r = new_hits[cache_index(p)];
    if (!cached_surface(r)) { return vec4f(0.0); }
    let point = r.point_age.xyz;
    let normal = normalize(r.normal_lod.xyz);
    let distance_to_camera = distance(point, frame.cam_pos.xyz);
    if (is_far(distance_to_camera)) { return vec4f(0.0); }
    // Plane tolerance: a few pixels of depth at this distance, at least half a voxel.
    let tolerance = max(0.5, distance_to_camera * pixel_angle() * 3.0);
    let tiles = vec2i(hvic.screen.xy);
    let q = (vec2f(p) + 0.5) / f32(HV_TILE) - 0.5;
    let base = vec2i(floor(q));
    let f = q - vec2f(base);
    var light = vec3f(0.0);
    var weight = 0.0;
    for (var c = 0; c < 4; c++) {
        let o = vec2i(c & 1, c >> 1);
        let tile = clamp(base + o, vec2i(0), tiles - 1);
        let b = ht_base(u32(tile.x + tile.y * tiles.x));
        let sample = hdata[b];
        if (sample.w <= 0.0) { continue; }
        let n = hdata[b + 2u].xyz;
        if (dot(n, normal) < 0.9 || abs(dot(hdata[b + 1u].xyz - point, normal)) > tolerance) { continue; }
        let bilinear = select(1.0 - f, f, vec2<bool>(o == vec2i(1)));
        let w = bilinear.x * bilinear.y * sample.w;
        light += sample.rgb * w;
        weight += w;
    }
    if (weight < 0.05) {
        // Geometry edge: no neighbouring tile lies on this surface.
        let e = hv_irradiance(point, normal, hv_level(distance_to_camera));
        if (e.weight <= 0.0) { atomicAdd(&hv[7], 1u); return vec4f(0.0); }
        light = e.light / e.weight;
    } else {
        light /= weight;
    }
    let albedo = materials[cached_tags(r) & 255u].rgb;
    // Indirect light fades out over the same band as the cast shadows instead of switching off at
    // `is_far`, so crossing the far distance changes the mean brightness smoothly, not by a step.
    let near_share = 1.0 - far_shadow_fade(distance_to_camera);
    return vec4f(light * albedo * hvic.tuning.y * near_share, 0.0);
}

// HVIC debug view: irradiance of the cell under each pixel, cell borders dark, cells that got a
// ray this frame yellow, cells without light red. Replaces the image (no blending).
@fragment
fn fs_hvic_debug(in: FullscreenOut) -> @location(0) vec4f {
    let p = vec2u(in.pos.xy);
    let r = new_hits[cache_index(p)];
    if (!cached_surface(r)) { return vec4f(0.03, 0.03, 0.05, 1.0); }
    let point = r.point_age.xyz;
    let normal = normalize(r.normal_lod.xyz);
    let distance_to_camera = distance(point, frame.cam_pos.xyz);
    let level = hv_level(distance_to_camera);
    let size = f32(1 << u32(level));
    let s = hv_find(hv_key(vec3i(floor(point / size)), level, hv_face(normal)), false);
    var color = vec3f(0.5, 0.04, 0.04);
    if (s != HV_NONE) {
        let light = hdata[hd_light(s)];
        if (light.w > 0.0) {
            color = light.rgb / (light.rgb + 0.25);
            if (u32(hdata[hd_normal(s)].w) == hvic.counts.z) { color = mix(color, vec3f(1.0, 0.9, 0.0), 0.8); }
        }
    }
    let local = point - floor(point / size) * size;
    let edge = min(local, size - local);
    let width = max(distance_to_camera * pixel_angle() * 1.2, 0.03);
    for (var a = 0; a < 3; a++) {
        if (abs(normal[a]) < 0.5 && edge[a] < width) { color *= 0.35; }
    }
    return vec4f(color, 1.0);
}
