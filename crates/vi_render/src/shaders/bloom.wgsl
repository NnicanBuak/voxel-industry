// Bloom chain: 13-tap downsample (first step with Karis weighting and a soft threshold), then
// tent upsample added onto the next larger mip. Self-contained; reads and writes HDR colour.

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

// Scene luminance where glow starts, and the width of the soft knee below it.
const THRESHOLD: f32 = 0.9;
const KNEE: f32 = 0.6;
// Keeps the sum of the mips from overshooting the first one.
const UP_GAIN: f32 = 0.7;
// Fireflies: single HDR pixels brighter than this are clamped before filtering.
const MAX_SAMPLE: f32 = 64.0;

struct BloomOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_bloom(@builtin(vertex_index) i: u32) -> BloomOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var out: BloomOut;
    out.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2f(p.x, 1.0 - p.y);
    return out;
}

fn fetch(uv: vec2f) -> vec3f {
    return min(max(textureSampleLevel(src_tex, src_sampler, uv, 0.0).rgb, vec3f(0.0)), vec3f(MAX_SAMPLE));
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn karis(c: vec3f) -> vec3f {
    return c / (1.0 + luma(c));
}

// Soft threshold: quadratic knee so the glow fades in instead of switching on.
fn soft_threshold(c: vec3f) -> vec3f {
    let l = luma(c);
    let soft = clamp(l - THRESHOLD + KNEE, 0.0, 2.0 * KNEE);
    let contribution = max(soft * soft / (4.0 * KNEE + 1e-5), l - THRESHOLD) / max(l, 1e-5);
    return c * max(contribution, 0.0);
}

@fragment
fn fs_down_first(in: BloomOut) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(src_tex));
    let uv = in.uv;
    let a = fetch(uv + t * vec2f(-2.0, 2.0));
    let b = fetch(uv + t * vec2f(0.0, 2.0));
    let c = fetch(uv + t * vec2f(2.0, 2.0));
    let d = fetch(uv + t * vec2f(-2.0, 0.0));
    let e = fetch(uv);
    let f = fetch(uv + t * vec2f(2.0, 0.0));
    let g = fetch(uv + t * vec2f(-2.0, -2.0));
    let h = fetch(uv + t * vec2f(0.0, -2.0));
    let i = fetch(uv + t * vec2f(2.0, -2.0));
    let j = fetch(uv + t * vec2f(-1.0, 1.0));
    let k = fetch(uv + t * vec2f(1.0, 1.0));
    let l = fetch(uv + t * vec2f(-1.0, -1.0));
    let m = fetch(uv + t * vec2f(1.0, -1.0));
    // Each group is weighted by its own brightness, so one hot pixel cannot dominate the mip.
    let centre = karis((j + k + l + m) * 0.25) * 0.5;
    let g0 = karis((a + b + d + e) * 0.25) * 0.125;
    let g1 = karis((b + c + e + f) * 0.25) * 0.125;
    let g2 = karis((d + e + g + h) * 0.25) * 0.125;
    let g3 = karis((e + f + h + i) * 0.25) * 0.125;
    let weighted = centre + g0 + g1 + g2 + g3;
    // Undo the Karis weight with the brightness of the result, then cut the dark part.
    let restored = weighted * (1.0 + luma(weighted));
    return vec4f(soft_threshold(restored), 1.0);
}

@fragment
fn fs_down(in: BloomOut) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(src_tex));
    let uv = in.uv;
    let a = fetch(uv + t * vec2f(-2.0, 2.0));
    let b = fetch(uv + t * vec2f(0.0, 2.0));
    let c = fetch(uv + t * vec2f(2.0, 2.0));
    let d = fetch(uv + t * vec2f(-2.0, 0.0));
    let e = fetch(uv);
    let f = fetch(uv + t * vec2f(2.0, 0.0));
    let g = fetch(uv + t * vec2f(-2.0, -2.0));
    let h = fetch(uv + t * vec2f(0.0, -2.0));
    let i = fetch(uv + t * vec2f(2.0, -2.0));
    let j = fetch(uv + t * vec2f(-1.0, 1.0));
    let k = fetch(uv + t * vec2f(1.0, 1.0));
    let l = fetch(uv + t * vec2f(-1.0, -1.0));
    let m = fetch(uv + t * vec2f(1.0, -1.0));
    let col = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    return vec4f(col, 1.0);
}

// Output is added onto the larger mip by the pipeline's blend state.
@fragment
fn fs_up(in: BloomOut) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(src_tex));
    let uv = in.uv;
    var col = fetch(uv) * 4.0;
    col += (fetch(uv + t * vec2f(-1.0, 0.0)) + fetch(uv + t * vec2f(1.0, 0.0))
        + fetch(uv + t * vec2f(0.0, -1.0)) + fetch(uv + t * vec2f(0.0, 1.0))) * 2.0;
    col += fetch(uv + t * vec2f(-1.0, -1.0)) + fetch(uv + t * vec2f(1.0, -1.0))
        + fetch(uv + t * vec2f(-1.0, 1.0)) + fetch(uv + t * vec2f(1.0, 1.0));
    return vec4f(col * (UP_GAIN / 16.0), 0.0);
}
