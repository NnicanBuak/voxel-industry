// Voxels in flight always remain cubes. Optional dust is an additional transparent pass.
// Their actual surface depth is tested against the raymarched world.
// A flight's position depends only on the simulation tick counter: `age` ticks done plus
// `frame.anim.x`, the fraction of the current tick that has elapsed.

struct Flight {
    start: vec3f,
    material: u32,
    to: vec3f,
    age: f32,
    radius: f32,
    vertices: u32,
    normal_and_tag: u32,
    duration: f32,
};

@group(0) @binding(11) var<storage, read> flights: array<Flight>;

struct ParticleOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) material: u32,
    // Surface voxel centre, world voxels.
    @location(4) @interpolate(flat) center: vec3f,
    @location(5) bary: vec3f,
    @location(6) @interpolate(flat) radius: f32,
    @location(7) @interpolate(flat) source_normal: vec3f,
};

const QUAD: array<u32, 6> = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);

fn particle_vertex(vi: u32, ii: u32) -> ParticleOut {
    let fl = flights[ii];
    let t = clamp((fl.age + frame.anim.x) / fl.duration, 0.0, 1.0);
    // Receiver flights accelerate toward the mouth, as do the vortex influences.
    let receiver = fl.normal_and_tag >> 24u == 2u;
    let p = select(t, t * t, receiver);
    var origin = mix(fl.start, fl.to, p);
    if (receiver) {
        let path = fl.to - fl.start;
        let distance = length(path);
        if (distance > 0.01) {
            let direction = path / distance;
            let helper = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(direction.y) > 0.9);
            let side = normalize(cross(direction, helper));
            let other = cross(direction, side);
            let seed = fract(sin(dot(fl.start, vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
            let angle = seed * 6.2831853 + t * 4.712389;
            let radius = min(distance * 0.08, 1.5) * sin(t * 3.14159265);
            origin += (side * cos(angle) + other * sin(angle)) * radius;
        }
    }
    // One face per axis, the one on the camera's side. The opposite face is back-facing and
    // culled anyway; with the camera between both planes neither is visible.
    let axis = (vi % 18u) / 6u;
    let positive = frame.cam_pos[axis] > origin[axis] + 0.5;
    let k = QUAD[vi % 6u];
    // Corner on the cube face, counter-clockwise seen from outside.
    var u = f32(k & 1u);
    let v = f32(k >> 1u);
    if (!positive) {
        u = 1.0 - u;
    }
    let corner = select(vec3f(0.0), vec3f(select(0.0, 1.0, positive)), axis_mask(axis))
        + select(vec3f(0.0), vec3f(u), axis_mask((axis + 1u) % 3u))
        + select(vec3f(0.0), vec3f(v), axis_mask((axis + 2u) % 3u));
    let n = select(vec3f(0.0), vec3f(select(-1.0, 1.0, positive)), axis_mask(axis));

    var w = origin + corner;
    var normal = n;
    var center = origin + 0.5;
    if (fl.radius > 0.0) {
        // A solid voxel sphere has one exposed face at either end of each axis column.
        // Emit only that shell: no interior cubes, separate particles or smooth normals.
        let r = max(fl.radius - 0.5, 0.0);
        let half = floor(r);
        let side = u32(half) * 2u + 1u;
        let tile = vi / 6u;
        let face = tile / (side * side);
        let column = tile % (side * side);
        let a = f32(column % side) - half;
        let b = f32(column / side) - half;
        let remaining = r * r - a * a - b * b;
        let height = floor(sqrt(max(remaining, 0.0)));
        let axis = face / 2u;
        let positive = face % 2u == 1u;
        let sign = select(-1.0, 1.0, positive);
        var cu = f32(k & 1u);
        if (!positive) { cu = 1.0 - cu; }
        let u_axis = (axis + 1u) % 3u;
        let v_axis = (axis + 2u) % 3u;
        let offset = select(vec3f(0.0), vec3f(sign * height), axis_mask(axis))
            + select(vec3f(0.0), vec3f(a), axis_mask(u_axis))
            + select(vec3f(0.0), vec3f(b), axis_mask(v_axis));
        center = origin + fl.radius + offset;
        normal = select(vec3f(0.0), vec3f(sign), axis_mask(axis));
        w = center + normal * 0.5
            + select(vec3f(0.0), vec3f(cu - 0.5), axis_mask(u_axis))
            + select(vec3f(0.0), vec3f(v - 0.5), axis_mask(v_axis));
        // Empty columns collapse to degenerate triangles before rasterization.
        if (remaining < 0.0) { w = center; }
        u = cu;
    }

    var o: ParticleOut;
    o.pos = frame.view_proj * vec4f(w - frame.cam_pos.xyz, 1.0);
    o.world = w;
    o.normal = normal;
    o.uv = vec2f(u, v);
    o.material = fl.material;
    o.center = center;
    o.radius = fl.radius;
    o.source_normal = unpack4x8snorm(fl.normal_and_tag).xyz;
    o.bary = triangle_bary(vi);
    return o;
}

struct ParticleSurface {
    world: vec3f,
    normal: vec3f,
    depth: f32,
};

// Particle surfaces are rasterized cube faces: their depth already is the hardware
// depth. Do not export frag_depth just to write that value back; keeping it implicit
// allows depth rejection before the expensive surface shading.
struct ParticleColor {
    @location(0) color: vec4f,
};

struct ParticleSample {
    @location(0) color: vec4f,
    @location(1) aux: vec2f,
};

struct ParticleGeometry {
    @location(0) base: vec4f,
    @location(1) normal: vec4f,
    @location(2) emission: vec4f,
};

fn particle_surface(in: ParticleOut) -> ParticleSurface {
    var surface: ParticleSurface;
    surface.world = in.world;
    surface.normal = normalize(in.normal);
    surface.depth = in.pos.z;
    return surface;
}

fn particle_shading_normal(in: ParticleOut, geometric: vec3f, natural: bool) -> vec3f {
    if (in.radius != 0.0 || flat_shading() || !normals_enabled() || exact_voxels()) { return geometric; }
    if (dot(in.source_normal, in.source_normal) > 0.0) {
        let source = normalize(in.source_normal);
        let blended = mix(geometric, source, normal_strength());
        // Opposite normals at exactly half strength can cancel; retain a valid direction.
        if (dot(blended, blended) <= 1e-8) { return geometric; }
        return normalize(blended);
    }
    if (natural) { return local_surface_normal(in.center, geometric); }
    return geometric;
}

@fragment
fn fs_particle_fast(in: ParticleOut) -> ParticleColor {
    let surface = particle_surface(in);
    let mat = materials[in.material];
    var out: ParticleColor;
    let ns = particle_shading_normal(in, surface.normal, mat.w < -0.5);
    // Keep the preview independent of the full particle AO/shadow traversal, even in diagnostics.
    if (normals_debug()) {
        out.color = normal_color(ns);
        return out;
    }
    let ao = 0.85;
    let visible = select(0.0,1.0,dot(surface.normal,frame.sun_dir.xyz)>0.0);
    out.color = vec4f(mat.rgb * lighting(surface.world, ns, visible, ao), 1.0);
    return out;
}

fn shade_particle(in: ParticleOut, surface: ParticleSurface, pixel: vec2f) -> SurfaceShade {
    let mat = materials[in.material];
    let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    let natural = mat.w < -0.5;
    let ns = particle_shading_normal(in, surface.normal, natural);
    if (normals_debug()) {
        var out: SurfaceShade; out.color = normal_color(ns); out.normal = ns; out.ao = 1.0;
        return out;
    }
    let dist = length(surface.world - frame.cam_pos.xyz);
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
    // Smooth mode has no ambient occlusion, like the smoothed ground the grains land on.
    var ao = 1.0;
    if (true) { ao = 0.85 * wide_ao(in.center, up, footprint); }
    var shadow = 0.0;
    if (!EVALUATE_SHADOWS) {
        shadow = sun_sky_access(surface.world);
    } else if (dot(surface.normal, frame.sun_dir.xyz) > 0.0 && dot(ns, frame.sun_dir.xyz) > -TERMINATOR_WRAP) {
        // The grain's own cell is hidden from shadow rays; start just off its face.
        var start = surface.world + surface.normal * 0.05 + up * 0.5;
        if (natural) { start = natural_shadow_start(start); }
        shadow = sun_shadow_surface(surface.world + surface.normal * 0.05, start, dist);
    }
    shadow *= select(0.0,1.0,dot(surface.normal,frame.sun_dir.xyz)>0.0);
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
    let vertices = select(18u, flights[ii].vertices, flights[ii].radius > 0.0);
    var out = particle_vertex(vi % vertices, ii);
    out.pos = sample_project(out.pos, vi / vertices);
    return out;
}

@fragment
fn fs_particle(in: ParticleOut) -> ParticleColor {
    let surface = particle_surface(in);
    var out: ParticleColor;
    out.color = shade_particle(in, surface, in.pos.xy).color;
    return out;
}

@fragment
fn fs_particle_samples(in: ParticleOut) -> ParticleSample {
    let surface = particle_surface(in);
    var out: ParticleSample;
    out.color = shade_particle(in, surface, sample_pixel(in.pos.xy)).color;
    out.aux = vec2f(surface.depth, frame.anim.w);
    return out;
}

@fragment
fn fs_particle_geometry(in: ParticleOut) -> ParticleGeometry {
    let surface = particle_surface(in);
    let n = abs(surface.normal);
    var axis = 0u;
    if (n.y > n.x) { axis = 1u; }
    if (n.z > n[axis]) { axis = 2u; }
    let buffers = surface_buffer(shade_particle(in, surface, in.pos.xy), in.material, 2u, axis,
        false, surface.depth);
    var out: ParticleGeometry;
    out.base = buffers.base;
    out.normal = buffers.normal;
    out.emission = buffers.emission;
    return out;
}

// Independent, short-lived dust accompanying opaque voxel flights. The volume integral
// stops at scene depth, so both terrain and flying cubes occlude the dust.
@group(1) @binding(0) var smoke_scene_depth: texture_depth_2d;
struct DustPuff {
    center: vec3f,
    material: u32,
    born: f32,
    seed: f32,
    pad: vec2f,
};
@group(1) @binding(1) var<storage, read> dust_puffs: array<DustPuff>;
const DUST_LIFETIME: f32 = 0.75;

// Gaussian radius of a puff, voxels; the drawn box reaches SMOKE_REACH radii.
const SMOKE_RADIUS: f32 = 1.8;
const SMOKE_REACH: f32 = 2.2;
// Optical depth through the puff centre.
const SMOKE_DENSITY: f32 = 0.055;

struct SmokeOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) center: vec3f,
    @location(1) @interpolate(flat) color: vec3f,
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) fade: f32,
};

// Abramowitz-Stegun style approximation, absolute error below 2e-4.
fn erf_approx(x: f32) -> f32 {
    let x2 = x * x;
    let a = 0.147;
    return sign(x) * sqrt(1.0 - exp(-x2 * (1.2732395 + a * x2) / (1.0 + a * x2)));
}

@vertex
fn vs_smoke(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SmokeOut {
    let puff = dust_puffs[ii];
    let age = clamp(frame.resolution.z - puff.born, 0.0, DUST_LIFETIME);
    let life = age / DUST_LIFETIME;
    let up = normalize(puff.center - frame.world.xyz);
    let drift = normalize(cross(up, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(up.x) > 0.9)));
    let center = puff.center + up * (age * 9.0) + drift * ((puff.seed - 0.5) * age * 4.0);
    let radius = SMOKE_RADIUS * (1.0 + life * 1.4);
    // All six faces, counter-clockwise seen from outside; the pipeline keeps the back faces,
    // so every covered pixel is shaded once, also with the camera inside the box.
    let axis = vi / 12u;
    let positive = (vi / 6u) % 2u == 1u;
    let k = QUAD[vi % 6u];
    var u = f32(k & 1u);
    let v = f32(k >> 1u);
    if (!positive) { u = 1.0 - u; }
    let corner = select(vec3f(0.0), vec3f(select(0.0, 1.0, positive)), axis_mask(axis))
        + select(vec3f(0.0), vec3f(u), axis_mask((axis + 1u) % 3u))
        + select(vec3f(0.0), vec3f(v), axis_mask((axis + 2u) % 3u));
    let w = center + (corner - 0.5) * (2.0 * SMOKE_REACH * radius);
    var o: SmokeOut;
    o.pos = frame.view_proj * vec4f(w - frame.cam_pos.xyz, 1.0);
    o.center = center;
    // Lighting depends only on this puff, not on its covered pixel. Flat output keeps
    // exactly one colour for all faces, including when the camera is inside the box.
    let normal = normalize(center - frame.world.xyz);
    o.color = materials[puff.material].rgb * lighting(center, normal, sun_sky_access(center), 1.0);
    o.radius = radius;
    o.fade = (1.0 - life) * (1.0 - life);
    return o;
}

@fragment
fn fs_smoke(in: SmokeOut) -> @location(0) vec4f {
    let rd = pixel_ray(in.pos.xy);
    let t_far = distance_of(textureLoad(smoke_scene_depth, vec2i(in.pos.xy), 0), rd);
    let oc = frame.cam_pos.xyz - in.center;
    let tc = -dot(oc, rd);
    let closest = oc + rd * tc;
    let r = in.radius;
    // Line integral of exp(-|x - c|² / r²) from the camera to the scene surface.
    let along = 0.88622693 * r * (erf_approx((t_far - tc) / r) - erf_approx(-tc / r));
    let line = exp(-dot(closest, closest) / (r * r)) * along;
    // Low-frequency drift keeps neighbouring puffs from looking identical.
    let at = frame.cam_pos.xyz + rd * clamp(tc, 0.0, t_far);
    let wisp = mix(0.6, 1.4, value_noise(at * 0.35 + vec3f(0.0, frame.resolution.z * 0.5, 0.0)));
    let tau = SMOKE_DENSITY / (1.7724539 * r) * line * wisp * in.fade;
    let alpha = 1.0 - exp(-tau);
    if (alpha < 0.0005) { discard; }
    return vec4f(in.color * alpha, alpha);
}

@fragment
fn fs_particle_wire(in: ParticleOut) -> @location(0) vec4f {
    return triangle_wire_color(in.bary);
}
