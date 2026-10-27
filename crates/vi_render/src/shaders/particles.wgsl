// Voxels in flight, drawn independently until landing: cubes normally, spheres in Smooth.
// Their actual surface depth is tested against the raymarched world.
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
// Sphere with the volume of one voxel. The grid and mass ledger remain unchanged.
const GRAIN_RADIUS: f32 = 0.6203505;

fn particle_vertex(vi: u32, ii: u32) -> ParticleOut {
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

    let extent = select(1.0, GRAIN_RADIUS * 2.0, (frame.dims.y & SMOOTH_VOXELS) != 0u);
    let w = origin + 0.5 + (corner - 0.5) * extent;

    var o: ParticleOut;
    o.pos = frame.view_proj * vec4f(w - frame.cam_pos.xyz, 1.0);
    o.world = w;
    o.normal = n;
    o.uv = vec2f(u, v);
    o.material = fl.material;
    o.center = origin + 0.5;
    return o;
}

struct ParticleSurface {
    world: vec3f,
    normal: vec3f,
    depth: f32,
};

struct ParticleColor {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
};

struct ParticleSample {
    @location(0) color: vec4f,
    @location(1) aux: vec2f,
    @builtin(frag_depth) depth: f32,
};

fn particle_surface(in: ParticleOut) -> ParticleSurface {
    var surface: ParticleSurface;
    surface.world = in.world;
    surface.normal = in.normal;
    surface.depth = in.pos.z;
    if ((frame.dims.y & SMOOTH_VOXELS) != 0u) {
        let rd = normalize(in.world - frame.cam_pos.xyz);
        let oc = frame.cam_pos.xyz - in.center;
        let along = dot(oc, rd);
        // Closest approach avoids subtracting two large squared distances far from a grain.
        let closest = oc - rd * along;
        let d = GRAIN_RADIUS * GRAIN_RADIUS - dot(closest, closest);
        if (d < 0.0) { discard; }
        let t = -along - sqrt(d);
        if (t <= 0.0) { discard; }
        surface.world = frame.cam_pos.xyz + rd * t;
        surface.normal = normalize(surface.world - in.center);
        surface.depth = depth_of(t, rd);
    }
    return surface;
}

@fragment
fn fs_particle_fast(in: ParticleOut) -> ParticleColor {
    let surface = particle_surface(in);
    let mat = materials[in.material];
    var out: ParticleColor;
    out.color = vec4f(mat.rgb * lighting(surface.world, surface.normal, 1.0, 0.85), 1.0);
    out.depth = surface.depth;
    return out;
}

fn shade_particle(in: ParticleOut, surface: ParticleSurface, pixel: vec2f) -> SurfaceShade {
    let mat = materials[in.material];
    let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    let natural = mat.w < -0.5;
    let rounded = (frame.dims.y & SMOOTH_VOXELS) != 0u;
    let dist = length(surface.world - frame.cam_pos.xyz);
    let footprint = dist * pixel_angle();
    // Same albedo and shading rules as the ground the grain left, so moving sand does not
    // change brightness: the source voxel's patches, no outline, two-scale AO.
    var albedo = mat.rgb;
    if (natural) {
        albedo *= natural_blotch(vec3i(floor(in.center)), footprint);
    } else if (!rounded) {
        albedo *= mix(0.84, 1.0, smoothstep(0.0, 0.07, edge));
    }
    let up = normalize(in.center - frame.world.xyz);
    let ao = 0.85 * wide_ao(in.center, up, footprint);
    // Grains take the smooth normal of the ground around them, like static natural voxels;
    // away from solid mass that is the radial up vector.
    var ns = surface.normal;
    if (natural && !rounded) {
        let sf = smooth_field(in.center);
        let sn = natural_mass_normal(sf.xyz, in.center, sf.w);
        ns = normalize(mix(in.normal, sn, NATURAL_SMOOTH_NORMAL));
    }

    var shadow = 0.0;
    if (!EVALUATE_SHADOWS) {
        shadow = 1.0;
    } else if (dot(ns, frame.sun_dir.xyz) > -TERMINATOR_WRAP) {
        // The grain's own cell is hidden from shadow rays; start just off its face.
        let start = surface.world + surface.normal * 0.05 + up * select(0.5, 0.0, rounded);
        if (natural) { shadow = natural_shadow(start, dist, pixel); }
        else { shadow = soft_shadow(start, dist, pixel); }
    }
    var col = albedo * lighting(surface.world, ns, shadow * mix(1.0, ao, AO_DIRECT), ao);
    var emission = vec3f(0.0);
    if (mat.w > 0.5 && mat.w < 1.5) {
        emission = mat.rgb * 0.8;
        col += emission;
    }
    var out: SurfaceShade;
    out.color = vec4f(col, 1.0);
    out.normal = ns;
    out.ao = ao;
    out.emission = emission;
    return out;
}

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ParticleOut {
    return particle_vertex(vi, ii);
}

@vertex
fn vs_particle_samples(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ParticleOut {
    var out = particle_vertex(vi % 18u, ii);
    out.pos = sample_project(out.pos, vi / 18u);
    return out;
}

@fragment
fn fs_particle(in: ParticleOut) -> ParticleColor {
    let surface = particle_surface(in);
    var out: ParticleColor;
    out.color = shade_particle(in, surface, in.pos.xy).color;
    out.depth = surface.depth;
    return out;
}

@fragment
fn fs_particle_samples(in: ParticleOut) -> ParticleSample {
    let surface = particle_surface(in);
    var out: ParticleSample;
    out.color = shade_particle(in, surface, sample_pixel(in.pos.xy)).color;
    out.aux = vec2f(surface.depth, frame.anim.w);
    out.depth = surface.depth;
    return out;
}

@fragment
fn fs_particle_geometry(in: ParticleOut) -> GBufferOut {
    let surface = particle_surface(in);
    let n = abs(surface.normal);
    var axis = 0u;
    if (n.y > n.x) { axis = 1u; }
    if (n.z > n[axis]) { axis = 2u; }
    return surface_buffer(shade_particle(in, surface, in.pos.xy), in.material, 2u, axis,
        (frame.dims.y & SMOOTH_VOXELS) != 0u, surface.depth);
}
