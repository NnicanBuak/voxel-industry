// Voxels in flight, drawn as cubes over the raymarched world and depth-tested against it.
// A flight's position depends only on the simulation tick counter: `age` ticks done plus
// `frame.anim.x`, the fraction of the current tick that has elapsed.

struct Flight {
    start: vec3f,
    material: u32,
    to: vec3f,
    age: f32,
    arc: vec3f,
    duration: f32,
};

@group(0) @binding(11) var<storage, read> flights: array<Flight>;

struct ParticleOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) material: u32,
    @location(4) @interpolate(flat) tint: f32,
};

const QUAD: array<u32, 6> = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ParticleOut {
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

    var o: ParticleOut;
    o.pos = frame.view_proj * vec4f(w - frame.cam_pos.xyz, 1.0);
    o.world = w;
    o.normal = n;
    o.uv = vec2f(u, v);
    o.material = fl.material;
    o.tint = hash3f(vec3i(floor(fl.start))).x;
    return o;
}

@fragment
fn fs_particle(in: ParticleOut) -> @location(0) vec4f {
    let mat = materials[in.material];
    let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    var albedo = mat.rgb * (0.80 + 0.32 * in.tint);
    albedo *= mix(0.84, 1.0, smoothstep(0.0, 0.07, edge));

    // No shadow rays here: flying grains are lit by the sun even inside a pit.
    var col = albedo * lighting(in.world, in.normal, 1.0, 0.85);
    if (mat.w > 0.5 && mat.w < 1.5) {
        col += mat.rgb * 0.8;
    }
    return vec4f(col, 1.0);
}
