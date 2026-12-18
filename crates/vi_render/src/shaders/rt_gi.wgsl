// Indirect diffuse light on the G-buffer, after the kajiya/gvox RTDGI scheme without ReSTIR:
//  1. gi_trace: one cosine-distributed ray per 2x2 pixel quad per frame (the pixel inside the quad
//     rotates every frame), shaded at the hit with sun, shadow ray and ambient.
//  2. gi_resolve: every pixel gathers the raw samples around it, weighted by surface agreement,
//     and blends them into its reprojected history (exponential average, validated by normal and
//     distance, per-pixel sample count).
//  3. gi_spatial: a few edge-aware taps whose radius shrinks as the history fills.
// All state lives in one storage buffer, in vec2u units (see rt/gi.rs for the layout). Colours are
// stored as f16 pairs: rgb plus one more value (count, or validity for raw samples).

struct GiParams {
    prev_view_proj: mat4x4f,
    prev_cam: vec4f,
    // frame index, history parity, pixel count, half-resolution pixel count
    info: vec4u,
    // trace width, trace height, sample spacing, rays per sample
    half_size: vec4u,
};
@group(2) @binding(0) var<uniform> gi_params: GiParams;
@group(2) @binding(1) var<storage, read_write> gi_data: array<vec2u>;

// Longest indirect ray (voxels): beyond it the surface is far enough to count as open sky.
const GI_REACH: f32 = 160.0;
const GI_STEPS: i32 = 160;
const GI_MAX_COUNT: f32 = 24.0;
const GI_CLAMP: f32 = 12.0;

fn gi_raw_base(h: vec2u) -> u32 { return (h.y * gi_params.half_size.x + h.x) * 2u; }
fn gi_hist_base(parity: u32) -> u32 { return gi_params.info.w * 2u + parity * gi_params.info.z; }
fn gi_aux_base(parity: u32) -> u32 { return gi_params.info.w * 2u + (2u + parity) * gi_params.info.z; }

fn gi_pack(c: vec3f, w: f32) -> vec2u {
    return vec2u(pack2x16float(c.rg), pack2x16float(vec2f(c.b, w)));
}
fn gi_rgb(v: vec2u) -> vec3f {
    let a = unpack2x16float(v.x);
    return vec3f(a.x, a.y, unpack2x16float(v.y).x);
}
fn gi_w(v: vec2u) -> f32 { return unpack2x16float(v.y).y; }

fn oct_encode(n: vec3f) -> vec2f {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z >= 0.0) { return p; }
    return (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
}
fn oct_decode(e: vec2f) -> vec3f {
    var n = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let xy = (1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0));
        n = vec3f(xy.x, xy.y, n.z);
    }
    return normalize(n);
}

// Pixel of the sample tile that is traced in this frame.
fn gi_quad_offset(frame_index: u32) -> vec2u {
    let stride = gi_params.half_size.z;
    let sample_index = frame_index % (stride * stride);
    let x = sample_index % stride;
    return vec2u(x, (sample_index / stride) ^ (x & 1u));
}

struct GiSurface {
    ok: bool,
    p: vec3f,
    // Face normal of the voxel and the shading normal (smooth on far terrain).
    n: vec3f,
    ns: vec3f,
    t: f32,
};

fn gi_surface(px: vec2u) -> GiSurface {
    var s: GiSurface;
    s.ok = false;
    let g = rt_hits[px.y * rt_size.x + px.x];
    if (!rt_is_hit(g)) { return s; }
    let rd = pixel_ray(vec2f(px) + 0.5);
    let hit = rt_unpack(g);
    if (rt_gi_weight(hit.t) <= 0.0) { return s; }
    s.p = frame.cam_pos.xyz + rd * hit.t;
    var axis = hit.axis;
    if (axis < 0) { axis = 1; }
    s.n = vec3f(axis_vec(axis)) * select(1.0, -1.0, rd[axis] > 0.0);
    s.ns = unpack_shading_normal(g.shading_normal);
    s.t = hit.t;
    s.ok = true;
    return s;
}

// Radiance arriving along `rd` from `ro`: the lit surface it hits, or the dark sky. `hw` traces
// with hardware rays, otherwise with the software DDA; `dist` is the camera distance of `ro`.
fn gi_radiance(hw: bool, ro: vec3f, rd: vec3f, dist: f32) -> vec3f {
    let h = trace(ro, rd, GI_REACH, GI_STEPS, dist, true, false);
    let found = h.hit;
    let t = h.t;
    let cell = h.cell;
    let axis = h.axis;
    let mat = h.mat;
    if (!found) { return sky(rd) * 0.12 * gi_sky_visibility(ro); }
    let q = ro + rd * t;
    var n = normalize(q-frame.world.xyz);
    if (axis>=0) { n=vec3f(axis_vec(axis))*select(1.0,-1.0,rd[axis]>0.0); }
    let ns = hit_shading_normal(h,q,n,(dist+t)*pixel_angle(),materials[mat].w < -0.5);
    let surface = q + n * 0.35;
    let natural = materials[mat].w < -0.5;
    var shadow = 0.0;
    if (frame.params.w < 0.0) {
        shadow = sun_sky_access(surface);
    } else if (dot(n, frame.sun_dir.xyz) > 0.0) {
        let model = model_shadow_visibility(surface);
        if (model > 0.0) {
            let start = select(surface, natural_shadow_start(surface), natural);
            shadow = sun_shadow_surface(surface, start, dist + t);
        }
    }
    return secondary_lit_with_normal(mat, cell, q, ns, shadow, dist + t);
}

fn gi_trace_impl(hw: bool, gid: vec3u) {
    normal_pixel_touch(gid.xy);
    if (any(gid.xy >= gi_params.half_size.xy)) { return; }
    let px = min(gid.xy * gi_params.half_size.z + gi_quad_offset(gi_params.info.x), rt_size.xy - vec2u(1u));
    let s = gi_surface(px);
    var out_a = vec2u(0u);
    var out_b = vec2u(0u);
    if (s.ok) {
        var sum = vec3f(0.0);
        for (var ray = 0u; ray < gi_params.half_size.w; ray++) {
            let r = vec2f(pcg3(vec3u(px, gi_params.info.x ^ (ray * 0x9e3779b9u))).xy) * (1.0 / 4294967296.0);
            // Cosine-weighted hemisphere around the shading normal.
            let radius = sqrt(r.x);
            let phi = 6.2831853 * r.y;
            let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(s.ns.y) > 0.9);
            let tx = normalize(cross(up, s.ns));
            let ty = cross(s.ns, tx);
            var dir = normalize(tx * (radius * cos(phi)) + ty * (radius * sin(phi)) + s.ns * sqrt(max(1.0 - r.x, 0.0)));
            // A smooth normal can point the ray into the voxel face: fold it back above the face.
            let below = dot(dir, s.n);
            if (below < 0.05) { dir = normalize(dir + s.n * (0.05 - below)); }
            var light = gi_radiance(hw, s.p + s.n * 0.3, dir, s.t);
            // Keeps a single firefly from lingering in the history.
            let peak = max(light.r, max(light.g, light.b));
            if (peak > GI_CLAMP) { light *= GI_CLAMP / peak; }
            sum += light;
        }
        out_a = gi_pack(sum / f32(gi_params.half_size.w), 1.0);
        out_b = vec2u(pack2x16snorm(oct_encode(s.ns)), bitcast<u32>(s.t));
    }
    let base = gi_raw_base(gid.xy);
    gi_data[base] = out_a;
    gi_data[base + 1u] = out_b;
}

@compute @workgroup_size(8, 8)
fn gi_trace_rt(@builtin(global_invocation_id) gid: vec3u) { gi_trace_impl(true, gid); }

@compute @workgroup_size(8, 8)
fn gi_trace_dda(@builtin(global_invocation_id) gid: vec3u) { gi_trace_impl(false, gid); }

// Gathers the raw samples around a pixel and folds them into its reprojected history.
@compute @workgroup_size(8, 8)
fn gi_resolve(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let i = gid.y * rt_size.x + gid.x;
    let parity = gi_params.info.y;
    let hist_out = gi_hist_base(parity) + i;
    let aux_out = gi_aux_base(parity) + i;
    let s = gi_surface(gid.xy);
    if (!s.ok) {
        gi_data[hist_out] = vec2u(0u);
        gi_data[aux_out] = vec2u(0u);
        return;
    }
    let tolerance = max(0.4, s.t * pixel_angle() * 3.0);

    // Raw samples of the 3x3 trace tiles around the pixel.
    var sum = vec3f(0.0);
    var weight_sum = 0.0;
    let centre = vec2i(gid.xy / gi_params.half_size.z);
    let quad = gi_quad_offset(gi_params.info.x);
    let distance_scale = 2.0 / f32(gi_params.half_size.z);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let h = centre + vec2i(dx, dy);
            if (any(h < vec2i(0)) || any(h >= vec2i(gi_params.half_size.xy))) { continue; }
            let base = gi_raw_base(vec2u(h));
            let a = gi_data[base];
            if (gi_w(a) < 0.5) { continue; }
            let b = gi_data[base + 1u];
            let sn = oct_decode(unpack2x16snorm(b.x));
            let st = bitcast<f32>(b.y);
            let src = min(vec2u(h) * gi_params.half_size.z + quad, rt_size.xy - vec2u(1u));
            let sp = frame.cam_pos.xyz + pixel_ray(vec2f(src) + 0.5) * st;
            let off = vec2f(src) - vec2f(gid.xy);
            let plane = abs(dot(sp - s.p, s.ns)) / tolerance;
            let w = exp(-dot(off, off) * 0.18 * distance_scale * distance_scale) * exp(-plane * plane) * pow(max(dot(sn, s.ns), 0.0), 8.0);
            sum += gi_rgb(a) * w;
            weight_sum += w;
        }
    }
    let have_new = weight_sum > 1e-3;
    let current = sum / max(weight_sum, 1e-6);

    // Reproject into the previous frame and read its history with a validated bilinear fetch.
    var history = vec3f(0.0);
    var count = 0.0;
    var history_weight = 0.0;
    let rel = s.p - gi_params.prev_cam.xyz;
    let clip = gi_params.prev_view_proj * vec4f(rel, 1.0);
    if (clip.w > 0.0) {
        let ndc = clip.xy / clip.w;
        let fp = vec2f((ndc.x + 1.0) / frame.resolution.x, (1.0 - ndc.y) / frame.resolution.y) - 0.5;
        let base = floor(fp);
        let f = fp - base;
        let expected = length(rel);
        let prev_hist = gi_hist_base(1u - parity);
        let prev_aux = gi_aux_base(1u - parity);
        for (var k = 0u; k < 4u; k++) {
            let o = vec2i(i32(k & 1u), i32(k >> 1u));
            let q = vec2i(base) + o;
            if (any(q < vec2i(0)) || any(q >= vec2i(rt_size.xy))) { continue; }
            let qi = u32(q.y) * rt_size.x + u32(q.x);
            let aux = gi_data[prev_aux + qi];
            let pt = bitcast<f32>(aux.y);
            if (pt <= 0.0) { continue; }
            let pn = oct_decode(unpack2x16snorm(aux.x));
            if (dot(pn, s.ns) < 0.85 || abs(pt - expected) > max(0.5, expected * 0.04)) { continue; }
            let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
            let h = gi_data[prev_hist + qi];
            history += gi_rgb(h) * w;
            count += gi_w(h) * w;
            history_weight += w;
        }
    }
    var result = vec3f(0.0);
    var new_count = 0.0;
    if (history_weight > 0.05) {
        history /= history_weight;
        count /= history_weight;
        if (have_new) {
            let n = min(count, GI_MAX_COUNT - 1.0) + 1.0;
            result = mix(history, current, 1.0 / n);
            new_count = min(count + 1.0, GI_MAX_COUNT);
        } else {
            result = history;
            new_count = count;
        }
    } else if (have_new) {
        result = current;
        new_count = 1.0;
    }
    gi_data[hist_out] = gi_pack(result, new_count);
    gi_data[aux_out] = vec2u(pack2x16snorm(oct_encode(s.ns)), bitcast<u32>(s.t));
}

// Edge-aware smoothing of the accumulated light: wide while a pixel has few samples, narrow later.
@compute @workgroup_size(8, 8)
fn gi_spatial(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let i = gid.y * rt_size.x + gid.x;
    let parity = gi_params.info.y;
    let hist = gi_hist_base(parity);
    let aux = gi_aux_base(parity);
    let final_index = gi_params.info.w * 2u + 4u * gi_params.info.z + i;
    let centre_aux = gi_data[aux + i];
    let t = bitcast<f32>(centre_aux.y);
    if (t <= 0.0) {
        gi_data[final_index] = vec2u(0u);
        return;
    }
    let n = oct_decode(unpack2x16snorm(centre_aux.x));
    let centre = gi_data[hist + i];
    let radius = mix(9.0, 1.5, clamp(gi_w(centre) / GI_MAX_COUNT, 0.0, 1.0));
    let tolerance = max(0.4, t * pixel_angle() * 3.0);
    let p = frame.cam_pos.xyz + pixel_ray(vec2f(gid.xy) + 0.5) * t;
    var sum = gi_rgb(centre);
    var weight_sum = 1.0;
    for (var j = 0u; j < 12u; j++) {
        let angle = f32(j) * 2.3999632;
        let reach = radius * sqrt((f32(j) + 0.5) / 12.0);
        let q = vec2i(gid.xy) + vec2i(round(vec2f(cos(angle), sin(angle)) * reach));
        if (any(q < vec2i(0)) || any(q >= vec2i(rt_size.xy))) { continue; }
        let qi = u32(q.y) * rt_size.x + u32(q.x);
        let a = gi_data[aux + qi];
        let qt = bitcast<f32>(a.y);
        if (qt <= 0.0) { continue; }
        let qn = oct_decode(unpack2x16snorm(a.x));
        let qp = frame.cam_pos.xyz + pixel_ray(vec2f(q) + 0.5) * qt;
        let plane = abs(dot(qp - p, n)) / tolerance;
        let w = exp(-plane * plane) * pow(max(dot(qn, n), 0.0), 16.0);
        let h = gi_data[hist + qi];
        if (gi_w(h) <= 0.0) { continue; }
        sum += gi_rgb(h) * w;
        weight_sum += w;
    }
    gi_data[final_index] = gi_pack(sum / weight_sum, 1.0);
}
