// World-space procedural ribbons. Vertex/index topology is shared and never rebuilt.
struct Camera {
    view_proj: mat4x4f,
    eye_near: vec4f,
    forward_time: vec4f,
};
struct Vortex {
    mouth: vec4f,
    axis: vec4f,
    right: vec4f,
    motion: vec4f,
    shape: vec4f,
    influence: vec4f,
    color: vec4f,
    counts: vec4u,
    curve: array<vec4f, 17>,
    targets: array<vec4f, 32>,
    velocities: array<vec4f, 32>,
};
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> vortices: array<Vortex>;
@group(1) @binding(0) var scene_depth: texture_depth_2d;
@group(1) @binding(1) var depth_sampler: sampler;
const TAU: f32 = 6.28318530718;
fn random(seed: f32) -> f32 { return fract(sin(seed * 12.9898 + 78.233) * 43758.5453); }
fn safe_normal(v: vec3f, fallback: vec3f) -> vec3f {
    return select(fallback, v * inverseSqrt(max(dot(v, v), 1e-12)), dot(v, v) > 1e-10);
}
// Catmull-Rom interpolation keeps curvature smooth between the sparse CPU axis samples.
fn flow(vortex: u32, s: f32) -> vec4f {
    let t = clamp(s, 0.0, 1.0) * 16.0;
    let i = min(i32(floor(t)), 15);
    let u = t - f32(i);
    let a = vortices[vortex].curve[max(i - 1, 0)];
    let b = vortices[vortex].curve[i];
    let c = vortices[vortex].curve[i + 1];
    let d = vortices[vortex].curve[min(i + 2, 16)];
    return 0.5 * (2.0*b + (-a+c)*u + (2.0*a-5.0*b+4.0*c-d)*u*u + (-a+3.0*b-3.0*c+d)*u*u*u);
}
struct Strand { phase: f32, cycle: f32, head: f32, span: f32, turns: f32, seed: f32 };
fn strand_parameters(vortex: u32, ribbon: u32) -> Strand {
    let seed = f32(ribbon) + vortices[vortex].influence.w * 29.0;
    let motion = vortices[vortex].motion;
    let lifetime = mix(motion.z, motion.w, random(seed + 2.0));
    let cycle = fract(camera.forward_time.w / lifetime + random(seed + 13.0));
    var result: Strand;
    result.phase = TAU * random(seed + 4.0);
    result.cycle = cycle;
    result.span = mix(0.30, 0.74, random(seed + 7.0));
    result.head = 1.0 - cycle * (1.0 + result.span);
    result.turns = mix(motion.x, motion.y, random(seed + 9.0));
    result.seed = seed;
    return result;
}
fn ribbon_position(vortex: u32, strand: Strand, u: f32) -> vec3f {
    let s = clamp(strand.head + strand.span * u, 0.0, 1.0);
    let shape = vortices[vortex].shape;
    let influence = vortices[vortex].influence;
    let time = camera.forward_time.w;
    let center = flow(vortex, s);
    let tangent = safe_normal(flow(vortex, min(s + 0.005, 1.0)).xyz - flow(vortex, max(s - 0.005, 0.0)).xyz, vortices[vortex].axis.xyz);
    let base_right = vortices[vortex].right.xyz;
    let right = safe_normal(base_right - tangent * dot(base_right, tangent), base_right);
    let up = cross(tangent, right);
    let noise = shape.z * (sin(s * 9.0 - time * 0.9 + strand.phase) + 0.4 * sin(s * 17.0 + time * 0.6 + strand.seed));
    let angle = strand.phase + TAU * strand.turns * s + shape.w * time * mix(0.7, 1.3, random(strand.seed + 21.0)) + noise;
    let radial = right * cos(angle) + up * sin(angle);
    let irregular = mix(0.72, 1.13, random(strand.seed + 17.0)) + 0.10 * sin(s * 7.0 + time * 0.7 + strand.phase);
    var point = center.xyz + radial * max(center.w, 0.01) * irregular;
    var offset = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < 32u; i++) {
        let grain = vortices[vortex].targets[i];
        if (grain.w < 0.001) { continue; }
        let delta = grain.xyz - point;
        let d2 = dot(delta, delta);
        let w = exp(-0.5 * d2 / (influence.x * influence.x)) * grain.w;
        let lead = vortices[vortex].velocities[i].xyz * 0.012;
        // Local attraction follows trajectories; the close repulsion opens space around a cube.
        let repulsion = safe_normal(-delta, radial) * exp(-d2 / 2.0) * 1.1;
        offset += ((delta * 0.26 + lead) * w + repulsion * grain.w);
        weight += w;
    }
    point += offset / max(1.0, weight) * influence.y * smoothstep(0.0, 0.15, s);
    return point;
}
struct RibbonOut {
    @builtin(position) position: vec4f,
    @location(0) edge: f32,
    @location(1) opacity: f32,
    @location(2) forward_depth: f32,
    @location(3) @interpolate(flat) vortex: u32,
};
@vertex
fn vs_vortex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> RibbonOut {
    let vortex = instance / 24u;
    let ribbon = instance % 24u;
    let strand = strand_parameters(vortex, ribbon);
    let segments = f32(vortices[vortex].counts.y);
    let u = f32(vertex / 2u) / segments;
    let s = strand.head + strand.span * u;
    let point = ribbon_position(vortex, strand, u);
    let tangent = safe_normal(ribbon_position(vortex, strand, min(u + 0.003, 1.0)) - ribbon_position(vortex, strand, max(u - 0.003, 0.0)), vortices[vortex].axis.xyz);
    let toward_eye = safe_normal(camera.eye_near.xyz - point, -camera.forward_time.xyz);
    let side = safe_normal(cross(tangent, toward_eye), vortices[vortex].right.xyz);
    let edge = select(-1.0, 1.0, (vertex & 1u) != 0u);
    let taper = pow(max(sin(3.14159265 * u), 0.0), 0.65);
    let width = vortices[vortex].shape.x * mix(0.65, 1.35, random(strand.seed + 5.0)) * taper * mix(0.55, 1.0, clamp(s, 0.0, 1.0));
    let world = point + side * width * edge;
    let life = smoothstep(0.0, 0.12, strand.cycle) * (1.0 - smoothstep(0.78, 1.0, strand.cycle));
    let ends = smoothstep(0.0, 0.04, s) * (1.0 - smoothstep(0.88, 1.0, s));
    let uneven = 0.72 + 0.28 * sin(u * 8.0 + strand.phase);
    var out: RibbonOut;
    out.position = camera.view_proj * vec4f(world - camera.eye_near.xyz, 1.0);
    out.edge = edge;
    out.opacity = vortices[vortex].shape.y * life * ends * taper * uneven;
    out.forward_depth = dot(world - camera.eye_near.xyz, camera.forward_time.xyz);
    out.vortex = vortex;
    return out;
}
@fragment
fn fs_vortex(in: RibbonOut) -> @location(0) vec4f {
    let uv = in.position.xy / vec2f(textureDimensions(scene_depth));
    let depth = textureSampleLevel(scene_depth, depth_sampler, uv, 0);
    // The read-only depth attachment performs the actual per-pixel GreaterEqual test.
    // Sampling the same depth only adds a soft intersection on the visible side.
    let surface = select(1e9, camera.eye_near.w / max(depth, 1e-10), depth > 0.0);
    let soft = smoothstep(0.0, vortices[in.vortex].influence.z, surface - in.forward_depth);
    let feather = 1.0 - smoothstep(0.12, 1.0, abs(in.edge));
    let alpha = clamp(in.opacity * feather * soft, 0.0, 0.7);
    return vec4f(vortices[in.vortex].color.rgb * alpha, alpha);
}
