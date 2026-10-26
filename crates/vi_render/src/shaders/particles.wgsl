// Voxels in flight, drawn as cubes over the raymarched world and depth-tested against it.
// A flight's position depends only on the simulation tick counter: `age` ticks done plus
// `frame.anim.x`, the fraction of the current tick that has elapsed.

struct Flight {
    start: vec3f,
    material: u32,
    to: vec3f,
    age: f32,
    pad: vec3f,
    duration: f32,
};

@group(0) @binding(11) var<storage, read> flights: array<Flight>;

struct ParticleOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) material: u32,
    // Cube centre, world voxels.
    @location(4) @interpolate(flat) center: vec3f,
};

const QUAD: array<u32, 6> = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ParticleOut {
    let fl = flights[ii];
    let p = clamp((fl.age + frame.anim.x) / fl.duration, 0.0, 1.0);
    let origin = mix(fl.start, fl.to, p);
    // One face per axis, the one on the camera's side. The opposite face is back-facing and
    // culled anyway; with the camera between both planes neither is visible.
    let axis = vi / 6u;
    let positive = frame.cam_pos[axis] > origin[axis] + 0.5;
    let k = QUAD[vi % 6u];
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

    let w = origin + corner;

    var o: ParticleOut;
    o.pos = frame.view_proj * vec4f(w - frame.cam_pos.xyz, 1.0);
    o.world = w;
    o.normal = n;
    o.uv = vec2f(u, v);
    o.material = fl.material;
    o.center = origin + 0.5;
    return o;
}

@fragment
fn fs_particle(in: ParticleOut) -> @location(0) vec4f {
    let mat = materials[in.material];
    let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    let natural = mat.w < -0.5;
    let dist = length(in.world - frame.cam_pos.xyz);
    let footprint = dist * pixel_angle();
    // Same albedo and shading rules as the ground the grain left, so moving sand does not
    // change brightness: the source voxel's patches, no outline, two-scale AO.
    var albedo = mat.rgb;
    if (natural) {
        albedo *= natural_blotch(vec3i(floor(in.center)), footprint);
    } else {
        albedo *= mix(0.84, 1.0, smoothstep(0.0, 0.07, edge));
    }
    let up = normalize(in.center - frame.world.xyz);
    let ao = 0.85 * wide_ao(in.center, up, footprint);
    // Grains take the smooth normal of the ground around them, like static natural voxels;
    // away from solid mass that is the radial up vector.
    var ns = in.normal;
    if (natural) {
        let sf = smooth_field(in.center);
        let sn = natural_mass_normal(sf.xyz, in.center, sf.w);
        ns = normalize(mix(in.normal, sn, NATURAL_SMOOTH_NORMAL));
    }

    var shadow = 0.0;
    if (dot(ns, frame.sun_dir.xyz) > -TERMINATOR_WRAP) {
        // The grain's own cell is hidden from shadow rays; start just off its face.
        let start = in.world + in.normal * 0.05 + up * 0.5;
        if (natural) { shadow = natural_shadow(start, dist, in.pos.xy); }
        else { shadow = soft_shadow(start, dist, in.pos.xy); }
    }
    var col = albedo * lighting(in.world, ns, shadow * mix(1.0, ao, AO_DIRECT), ao);
    if (mat.w > 0.5 && mat.w < 1.5) {
        col += mat.rgb * 0.8;
    }
    return vec4f(col, 1.0);
}
