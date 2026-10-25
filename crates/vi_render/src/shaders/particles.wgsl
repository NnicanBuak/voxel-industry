// Voxels in flight, drawn as cubes over the raymarched world.
// A flight's position depends only on the simulation tick counter: `age` ticks done plus
// `frame.anim.x`, the fraction of the current tick that has elapsed. Cubes are depth-tested
// against the raymarcher's distance output (no depth buffer).

struct Frame {
    cam_pos: vec4f,      // xyz, w = tan(fov_y / 2)
    cam_right: vec4f,    // xyz, w = aspect
    cam_up: vec4f,
    cam_fwd: vec4f,
    sun_dir: vec4f,      // xyz, w = intensity
    earth_dir: vec4f,
    world: vec4f,        // moon centre xyz, w = radius (voxels)
    resolution: vec4f,
    highlight: vec4i,
    preview_center: vec4f,
    preview_x: vec4f,
    preview_y: vec4f,
    preview_z: vec4f,
    dims: vec4u,
    anim: vec4f,         // x = progress through the current simulation tick (0..1)
};
// Keep Frame in sync with raymarch.wgsl and FrameUniforms in renderer.rs.

struct Flight {
    start: vec3f,
    material: u32,
    to: vec3f,
    age: f32,
    arc: vec3f,
    duration: f32,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> flights: array<Flight>;
@group(0) @binding(2) var<storage, read> materials: array<vec4f>;
@group(0) @binding(3) var scene_dist: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) material: u32,
    @location(4) @interpolate(flat) tint: f32,
};

fn hash_cell(p: vec3i) -> f32 {
    var v = bitcast<vec3u>(p) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z;
    return f32(v.x) * (1.0 / 4294967296.0);
}

const QUAD: array<u32, 6> = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let fl = flights[ii];
    let face = vi / 6u;
    let k = QUAD[vi % 6u];
    let axis = face >> 1u;
    let positive = (face & 1u) == 0u;
    // Corner on the cube face, counter-clockwise seen from outside.
    var u = f32(k & 1u);
    let v = f32(k >> 1u);
    if (!positive) {
        u = 1.0 - u;
    }
    var corner = vec3f(0.0);
    corner[axis] = select(0.0, 1.0, positive);
    corner[(axis + 1u) % 3u] = u;
    corner[(axis + 2u) % 3u] = v;
    var n = vec3f(0.0);
    n[axis] = select(-1.0, 1.0, positive);

    let p = clamp((fl.age + frame.anim.x) / fl.duration, 0.0, 1.0);
    let origin = mix(fl.start, fl.to, p) + fl.arc * (4.0 * p * (1.0 - p));
    let w = origin + corner;

    let rel = w - frame.cam_pos.xyz;
    let x = dot(rel, frame.cam_right.xyz);
    let y = dot(rel, frame.cam_up.xyz);
    let z = dot(rel, frame.cam_fwd.xyz);
    let tan_half = frame.cam_pos.w;
    let aspect = frame.cam_right.w;

    var o: VsOut;
    o.pos = vec4f(x / (tan_half * aspect), y / tan_half, 0.5 * z, z);
    o.world = w;
    o.normal = n;
    o.uv = vec2f(u, v);
    o.material = fl.material;
    o.tint = hash_cell(vec3i(floor(fl.start)));
    return o;
}

fn aces(x: vec3f) -> vec3f {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let dist = length(in.world - frame.cam_pos.xyz);
    let scene = textureLoad(scene_dist, vec2i(in.pos.xy), 0).r;
    if (dist > scene + 0.02) {
        discard;
    }

    let mat = materials[in.material];
    let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    var albedo = mat.rgb * (0.80 + 0.32 * in.tint);
    albedo *= mix(0.84, 1.0, smoothstep(0.0, 0.07, edge));

    let sun = frame.sun_dir.xyz;
    let up = normalize(in.world - frame.world.xyz);
    let ndl = max(dot(in.normal, sun), 0.0);
    let day = smoothstep(-0.15, 0.25, dot(up, sun));
    let hemi = 0.55 + 0.45 * dot(in.normal, up);
    let ambient = vec3f(0.24, 0.25, 0.27) * hemi * day + vec3f(0.02, 0.03, 0.05);
    let sun_col = vec3f(1.0, 0.98, 0.95) * frame.sun_dir.w;
    // No shadow rays here: flying grains are lit by the sun even inside a pit.
    var col = albedo * (sun_col * ndl + ambient * 0.85);
    if (mat.w > 0.5) {
        col += mat.rgb * 0.8;
    }
    return vec4f(aces(col * 1.1), 1.0);
}
