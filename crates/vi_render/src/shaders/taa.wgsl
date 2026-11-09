// Temporal anti-aliasing and upscaling. Reads the jittered scene at internal resolution and a history
// at output resolution; writes the resolved image (rgb) and the surface distance (a) used to reject
// the history at disocclusions. Self-contained: it does not include common.wgsl.
//
// Motion comes from the camera only (depth reprojection). Surfaces that move on their own (sand,
// particles, models) are handled by the distance test and the neighbourhood clamp, not by vectors.

struct TaaParams {
    // Previous camera-relative view-projection WITHOUT jitter.
    prev_view_proj: mat4x4f,
    // Basis as in `Frame`: forward, right * tan * aspect, up * tan.
    cam_fwd: vec4f,
    cam_right: vec4f,
    cam_up: vec4f,
    // xyz = camera position - previous camera position (voxels); w = near plane.
    delta: vec4f,
    // xy = jitter in internal pixels, z = history valid (1) or not (0), w = base blend weight of the new frame.
    jitter: vec4f,
    // internal width, height, output width, height.
    sizes: vec4f,
};

@group(0) @binding(0) var<uniform> taa: TaaParams;
@group(0) @binding(1) var scene_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var viewmodel_tex: texture_depth_2d;
@group(0) @binding(4) var history_tex: texture_2d<f32>;

// Distance stored for sky pixels; first-person pixels store a sentinel instead.
const SKY_DISTANCE: f32 = 60000.0;
const VIEWMODEL_MARK: f32 = 0.5;
const CLIP_SIGMA: f32 = 1.25;

@vertex
fn vs_taa(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

// HDR values are blended in a compressed space so a bright pixel cannot dominate the average.
fn compress(c: vec3f) -> vec3f { return c / (1.0 + max(max(c.r, c.g), c.b)); }
fn expand(c: vec3f) -> vec3f { return c / max(1.0 - max(max(c.r, c.g), c.b), 1e-3); }

fn sample_ray(p: vec2f) -> vec3f {
    // `p` in internal pixels (unjittered screen position of the sample).
    let ndc = vec2f(p.x * 2.0 / taa.sizes.x - 1.0, 1.0 - p.y * 2.0 / taa.sizes.y);
    return normalize(taa.cam_fwd.xyz + taa.cam_right.xyz * ndc.x + taa.cam_up.xyz * ndc.y);
}

@fragment
fn fs_taa(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let in_size = taa.sizes.xy;
    let out_size = taa.sizes.zw;
    let jitter = taa.jitter.xy;
    let p_in = frag.xy / out_size * in_size;
    let centre = vec2i(floor(p_in - jitter));
    let hi = vec2i(in_size) - 1;

    var cur = vec3f(0.0);
    var wsum = 0.0;
    var mean = vec3f(0.0);
    var m2 = vec3f(0.0);
    var closest = 0.0;
    var closest_pos = p_in;
    var closest_px = clamp(centre, vec2i(0), hi);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let px = clamp(centre + vec2i(dx, dy), vec2i(0), hi);
            let c = compress(textureLoad(scene_tex, px, 0).rgb);
            let pos = vec2f(px) + 0.5 + jitter;
            let d = pos - p_in;
            let w = exp(-2.3 * dot(d, d));
            cur += c * w;
            wsum += w;
            mean += c;
            m2 += c * c;
            let depth = textureLoad(depth_tex, px, 0);
            if (depth > closest) {
                closest = depth;
                closest_pos = pos;
                closest_px = px;
            }
        }
    }
    cur /= max(wsum, 1e-5);
    mean /= 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));

    let first_person = textureLoad(viewmodel_tex, clamp(vec2i(p_in), vec2i(0), hi), 0) > 0.0;
    var distance = SKY_DISTANCE;
    var dir = sample_ray(closest_pos);
    if (closest > 0.0) {
        distance = min(taa.delta.w / closest / max(dot(dir, normalize(taa.cam_fwd.xyz)), 1e-4), SKY_DISTANCE);
    }
    if (first_person) { distance = VIEWMODEL_MARK; }

    // Reproject into the previous frame.
    var history = vec3f(0.0);
    var weight = 0.0;
    if (taa.jitter.z > 0.5) {
        var uv = frag.xy / out_size;
        if (!first_person) {
            let prev_rel = dir * distance + taa.delta.xyz;
            let clip = taa.prev_view_proj * vec4f(prev_rel, 1.0);
            if (clip.w > 0.0) {
                let ndc = clip.xy / clip.w;
                uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            } else {
                uv = vec2f(-1.0);
            }
        }
        let g = uv * out_size - 0.5;
        let base = vec2i(floor(g));
        let f = g - floor(g);
        let size = vec2i(out_size);
        for (var k = 0u; k < 4u; k++) {
            let o = vec2i(i32(k & 1u), i32(k >> 1u));
            let q = base + o;
            if (any(q < vec2i(0)) || any(q >= size)) { continue; }
            let h = textureLoad(history_tex, q, 0);
            let tolerance = 0.03 * distance + 0.5;
            let same = select(abs(h.a - distance) < tolerance, abs(h.a - VIEWMODEL_MARK) < 0.01, first_person);
            if (!same) { continue; }
            let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
            history += compress(h.rgb) * w;
            weight += w;
        }
    }
    var result = cur;
    if (weight > 0.25) {
        history /= weight;
        // Clip the history into the colour box of the current neighbourhood: this is what removes
        // trails behind surfaces whose colour changes without moving.
        let lo = mean - sigma * CLIP_SIGMA;
        let hi_c = mean + sigma * CLIP_SIGMA;
        history = clamp(history, lo, hi_c);
        // A partly valid history counts less.
        let blend = max(taa.jitter.w, 1.0 - clamp(weight, 0.0, 1.0));
        result = mix(history, cur, blend);
    }
    return vec4f(expand(result), distance);
}
