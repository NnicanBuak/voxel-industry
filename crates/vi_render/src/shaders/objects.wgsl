// Building pass: instanced oriented boxes (building blocks, belt segments, belt items) drawn
// with their own geometry, independent of the planet's voxel grid. Shadows come from the voxel
// world, where each building also has an invisible hull.

struct Instance {
    @location(0) center: vec3f,
    // Edge of the block grid drawn on the faces, voxels; 0 for plain boxes.
    @location(1) block: f32,
    @location(2) half: vec3f,
    @location(3) material: u32,
    @location(4) rotation: vec4f,
};

struct ObjectOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    // Position on the box in its own frame, voxels from the minimum corner.
    @location(2) local: vec3f,
    @location(3) @interpolate(flat) local_axis: u32,
    @location(4) @interpolate(flat) material: u32,
    @location(5) @interpolate(flat) block: f32,
    @location(6) bary: vec3f,
    @location(7) wake: f32,
};

fn object_vertex(face: u32, corner: u32, inst: Instance) -> ObjectOut {
    let axis = face / 2u;
    let sign = select(-1.0, 1.0, (face & 1u) == 0u);
    var uv = vec2f(0.0);
    switch corner {
        case 0u: { uv = vec2f(-1.0, -1.0); }
        case 1u: { uv = vec2f(1.0, -1.0); }
        case 2u: { uv = vec2f(1.0, 1.0); }
        case 3u: { uv = vec2f(-1.0, -1.0); }
        case 4u: { uv = vec2f(1.0, 1.0); }
        default: { uv = vec2f(-1.0, 1.0); }
    }
    // Outward winding on both the positive and negative faces.
    var unit = vec3f(sign, uv.x * sign, uv.y);
    if (axis == 1u) { unit = vec3f(uv.y, sign, uv.x * sign); }
    if (axis == 2u) { unit = vec3f(uv.x * sign, uv.y, sign); }
    var n_local = vec3f(axis_vec(i32(axis))) * sign;

    // Meteor plasma boxes put their wide end toward the rock (positive local Z).
    let plasma = (inst.material >> 12u) & 3u;
    let wake = unit.z * 0.5 + 0.5;
    let taper = select(1.0, mix(0.055, 1.0, wake), plasma != 0u);
    if (plasma != 0u && axis < 2u) {
        n_local.z = -0.4725 * inst.half[axis] / max(inst.half.z, 0.001);
        n_local = normalize(n_local);
    }
    let local = unit * inst.half * vec3f(vec2f(taper), 1.0);
    let world = inst.center + quat_rotate(inst.rotation, local);
    var out: ObjectOut;
    out.pos = frame.view_proj * vec4f(world - frame.cam_pos.xyz, 1.0);
    out.world = world;
    out.normal = quat_rotate(inst.rotation, n_local);
    out.local = local + inst.half;
    out.local_axis = axis;
    out.material = (inst.material & 255u) | (plasma << 8u);
    out.block = inst.block;
    out.bary = triangle_bary(corner);
    out.wake = wake;
    return out;
}

@vertex
fn vs_object(@builtin(vertex_index) vi: u32, inst: Instance) -> ObjectOut {
    // One camera-facing face per local axis: 3 faces instead of 6.
    let axis = vi / 6u;
    let positive = ((inst.material >> (8u + axis)) & 1u) != 0u;
    let face = axis * 2u + select(1u, 0u, positive);
    return object_vertex(face, vi % 6u, inst);
}

@vertex
fn vs_object_inside(@builtin(vertex_index) vi: u32, inst: Instance) -> ObjectOut {
    return object_vertex(vi / 6u, vi % 6u, inst);
}

// Tileable 4x4 rock texture: one tile per voxel on every face. Each texel is a hash of
// its coordinates inside the tile, so the pattern is identical on every block and seamless.
const ROCK_TILE_VOXELS: f32 = 1.0;
const ROCK_TEXELS: f32 = 4.0;

fn rock_texel(face_uv: vec2f) -> f32 {
    let t = vec2i(floor(fract(face_uv / ROCK_TILE_VOXELS) * ROCK_TEXELS));
    // 2x2-texel patches give the grain a larger structure than single pixels.
    let grain = hash3f(vec3i(t / 2, 3)).x;
    let texel = hash3f(vec3i(t, 11)).x;
    let fleck = step(0.94, hash3f(vec3i(t, 29)).x);
    return (0.55 + 0.5 * grain + 0.3 * texel) * (1.0 + fleck * 2.2);
}

fn meteor_emission(in: ObjectOut) -> vec3f {
    let kind = in.material >> 8u;
    let tip = in.wake * in.wake;
    let cobalt = vec3f(0.025, 0.16, 1.65);
    let cyan = vec3f(0.05, 2.4, 5.2);
    let hot = vec3f(2.4, 6.1, 8.0);
    var color = mix(cobalt * 0.065, cobalt, tip);
    if (kind == 2u) { color = mix(cobalt * 0.24, cyan, tip); }
    if (kind == 3u) { color = mix(cyan, hot, tip); }
    return color * select(0.77, 1.0, in.local_axis != 1u);
}

@fragment
fn fs_object_fast(in: ObjectOut) -> @location(0) vec4f {
    if (normals_debug()) { return normal_color(in.normal); }
    if (in.material > 255u) { return vec4f(meteor_emission(in), 1.0); }
    let mat = materials[in.material & 255u];
    var col = mat.rgb * lighting(in.world, normalize(in.normal), sun_sky_access(in.world), 0.9);
    if (mat.w > 0.5 && mat.w < 1.5) { col += mat.rgb * 1.2; }
    return vec4f(col, 1.0);
}

fn shade_object(in: ObjectOut, pixel: vec2f) -> SurfaceShade {
    let mat = materials[in.material & 255u];
    let n = normalize(in.normal);
    if (normals_debug()) {
        var out: SurfaceShade; out.color = normal_color(n); out.normal = n; out.ao = 1.0;
        return out;
    }
    var rock = 1.0;
    if (mat.w < -1.5) {
        let axis = in.local_axis;
        rock = rock_texel(vec2f(in.local[(axis + 1u) % 3u], in.local[(axis + 2u) % 3u]));
    }
    var albedo = mat.rgb * rock;
    var ao = 0.9;
    let a = in.local_axis;
    let g = vec2f(in.local[(a + 1u) % 3u], in.local[(a + 2u) % 3u]) / max(in.block, 1.0);
    let aa = max(fwidth(g), vec2f(0.0001));
    if (in.material > 255u) {
        var out: SurfaceShade;
        out.emission = meteor_emission(in);
        out.color = vec4f(out.emission, 1.0);
        out.normal = n;
        out.ao = 1.0;
        return out;
    }
    if (in.block > 0.0) {
        // Narrow, antialiased joints; broad painted bevels made flat walls look dented.
        let d = min(fract(g), 1.0 - fract(g));
        let line = 1.0 - smoothstep(vec2f(0.008), vec2f(0.008) + aa, d);
        let seam = max(line.x, line.y) * (1.0 - smoothstep(0.2, 0.5, max(aa.x, aa.y)));
        albedo *= 1.0 - 0.18 * seam;
        ao = mix(0.9, 0.86, seam);
    }

    let dist = length(in.world - frame.cam_pos.xyz);
    // Primary world rays skip invisible hulls, so they cannot keep a visible building's
    // shadow data resident. Request the region just inside the rendered face here.
    request_detail(vec3i(floor(in.world - n * 0.5)), dist);
    var shadow = 0.0;
    if (!EVALUATE_SHADOWS) {
        shadow = sun_sky_access(in.world);
    } else if (dot(n, frame.sun_dir.xyz) > 0.0) {
        // Start past this building's own hull voxels.
        let start = in.world + n * 1.5;
        shadow = sun_shadow_surface_object(start, start, dist);
    }
    var col = albedo * lighting(in.world, n, shadow * mix(1.0, ao, AO_DIRECT), ao);
    var emission = vec3f(0.0);
    if (mat.w > 0.5 && mat.w < 1.5) {
        emission = mat.rgb * 1.2;
        col += emission;
    }
    var out: SurfaceShade;
    out.color = vec4f(col, 1.0);
    out.normal = n;
    out.ao = ao;
    out.emission = emission;
    return out;
}

@vertex
fn vs_object_samples(@builtin(vertex_index) vi: u32, inst: Instance) -> ObjectOut {
    let vertex = vi % 18u;
    let axis = vertex / 6u;
    let positive = ((inst.material >> (8u + axis)) & 1u) != 0u;
    var out = object_vertex(axis * 2u + select(1u, 0u, positive), vertex % 6u, inst);
    out.pos = sample_project(out.pos, vi / 18u);
    return out;
}

@vertex
fn vs_object_inside_samples(@builtin(vertex_index) vi: u32, inst: Instance) -> ObjectOut {
    let vertex = vi % 36u;
    var out = object_vertex(vertex / 6u, vertex % 6u, inst);
    out.pos = sample_project(out.pos, vi / 36u);
    return out;
}

@fragment
fn fs_object(in: ObjectOut) -> @location(0) vec4f { return shade_object(in, in.pos.xy).color; }

@fragment
fn fs_object_samples(in: ObjectOut) -> SceneSampleOut {
    var out: SceneSampleOut;
    out.color = shade_object(in, sample_pixel(in.pos.xy)).color;
    out.aux = vec2f(in.pos.z, frame.anim.w);
    return out;
}

@fragment
fn fs_object_geometry(in: ObjectOut) -> GBufferOut {
    return surface_buffer(shade_object(in, in.pos.xy), in.material & 255u, 1u, in.local_axis, false, in.pos.z);
}

@fragment
fn fs_object_wire(in: ObjectOut) -> @location(0) vec4f {
    return triangle_wire_color(in.bary);
}

// The marker is unlit and drawn after the 3D scene, with a distinct occluded tint.
@fragment
fn fs_marker_visible() -> @location(0) vec4f { return vec4f(1.0, 0.8, 0.06, 1.0); }

@fragment
fn fs_marker_occluded() -> @location(0) vec4f { return vec4f(0.65, 0.19, 0.01, 1.0); }

// ---------------------------------------------------------------- ray-marched rock fragments
//
// A fragment is one oriented box carrying its own small voxel grid (see debris_gpu.rs). The box
// only bounds the work: the fragment shader moves the camera ray into the grid's local space,
// walks the cells with a DDA and shades the first solid cell like a world voxel. Grids sit behind
// the light fields in `materials`; every word is an f32 holding three 8-bit cells.

const DEBRIS_BASE: u32 = 131328u;
const DEBRIS_HEADER_WORDS: u32 = 1024u;

struct DebrisOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) center: vec3f,
    @location(2) @interpolate(flat) rot: vec4f,
    @location(3) @interpolate(flat) half: vec3f,
    @location(4) @interpolate(flat) slot: u32,
    @location(5) @interpolate(flat) seed: u32,
    // 1 when the camera is inside (or within a hair of) the box: back faces are then the ones shaded.
    @location(6) @interpolate(flat) camera_inside: u32,
    @location(7) bary: vec3f,
    @location(8) @interpolate(flat) owner: u32,
};

fn debris_vertex(vi: u32, inst: Instance) -> DebrisOut {
    let base = object_vertex(vi / 6u, vi % 6u, inst);
    var out: DebrisOut;
    out.pos = base.pos;
    out.world = base.world;
    out.center = inst.center;
    out.rot = inst.rotation;
    out.half = inst.half;
    out.slot = ((inst.material >> 16u) & 0x7fffu) - 1u;
    out.seed = u32(inst.block);
    let cam_local = quat_rotate(vec4f(-inst.rotation.xyz, inst.rotation.w), frame.cam_pos.xyz - inst.center);
    out.camera_inside = select(0u, 1u, all(abs(cam_local) <= inst.half + vec3f(0.25)));
    out.bary = base.bary;
    return out;
}

@vertex
fn vs_debris(@builtin(vertex_index) vi: u32, inst: Instance, @builtin(instance_index) index: u32) -> DebrisOut {
    var out = debris_vertex(vi, inst);
    out.owner = index;
    return out;
}

@vertex
fn vs_debris_samples(@builtin(vertex_index) vi: u32, inst: Instance) -> DebrisOut {
    var out = debris_vertex(vi % 36u, inst);
    out.pos = sample_project(out.pos, vi / 36u);
    return out;
}

fn debris_value(i: u32) -> u32 {
    return u32(materials[DEBRIS_BASE + (i >> 2u)][i & 3u]);
}

struct DebrisGrid {
    offset: u32,
    size: vec3i,
};

fn debris_grid(slot: u32) -> DebrisGrid {
    let packed = debris_value(slot * 2u + 1u);
    var g: DebrisGrid;
    g.offset = DEBRIS_HEADER_WORDS + debris_value(slot * 2u);
    g.size = vec3i(i32(packed & 255u), i32((packed >> 8u) & 255u), i32((packed >> 16u) & 255u));
    return g;
}

fn debris_cell(g: DebrisGrid, c: vec3i) -> u32 {
    if (any(c < vec3i(0)) || any(c >= g.size)) { return 0u; }
    let idx = u32(c.x + c.y * g.size.x + c.z * g.size.x * g.size.y);
    return (debris_value(g.offset + idx / 3u) >> ((idx % 3u) * 8u)) & 255u;
}

fn debris_solid(g: DebrisGrid, c: vec3i) -> f32 {
    return select(0.0, 1.0, debris_cell(g, c) != 0u);
}

fn debris_inv(d: f32) -> f32 {
    return select(1.0 / d, 1e30, abs(d) < 1e-12);
}

struct DebrisHit {
    hit: bool,
    cell: vec3i,
    mat: u32,
    // Outward normal of the face that was entered, in the grid's local frame.
    normal: vec3f,
    axis: u32,
    // Hit point in the grid's local frame (cell p spans p..p + 1).
    local: vec3f,
    grid: DebrisGrid,
};

// Mirrors `first_hit` in debris_gpu.rs.
fn debris_trace(in: DebrisOut) -> DebrisHit {
    var h: DebrisHit;
    h.hit = false;
    let g = debris_grid(in.slot);
    h.grid = g;
    let inv_q = vec4f(-in.rot.xyz, in.rot.w);
    let cam = frame.cam_pos.xyz;
    let ro = quat_rotate(inv_q, cam - in.center) + in.half;
    let rd = quat_rotate(inv_q, normalize(in.world - cam));
    let size_f = vec3f(g.size);
    let inv = vec3f(debris_inv(rd.x), debris_inv(rd.y), debris_inv(rd.z));
    let a = (vec3f(0.0) - ro) * inv;
    let b = (size_f - ro) * inv;
    let lo = min(a, b);
    let hi = max(a, b);
    let enter = max(max(lo.x, lo.y), lo.z);
    let leave = min(min(hi.x, hi.y), hi.z);
    let t0 = max(enter, 0.0);
    if (leave < t0) { return h; }
    var axis = select(select(2u, 1u, lo.y >= lo.z), 0u, lo.x >= lo.y && lo.x >= lo.z);

    let p0 = ro + rd * (t0 + 1e-4);
    var cell = clamp(vec3i(floor(p0)), vec3i(0), g.size - vec3i(1));
    let step = select(vec3i(-1), vec3i(1), rd >= vec3f(0.0));
    var t_max = (vec3f(cell) + select(vec3f(0.0), vec3f(1.0), rd >= vec3f(0.0)) - ro) * inv;
    let t_delta = abs(inv);
    var t = t0;
    let limit = g.size.x + g.size.y + g.size.z + 3;
    for (var i = 0; i < limit; i += 1) {
        let m = debris_cell(g, cell);
        if (m != 0u) {
            h.hit = true;
            h.cell = cell;
            h.mat = m;
            h.axis = axis;
            var n = vec3f(0.0);
            n[axis] = -f32(step[axis]);
            h.normal = n;
            h.local = ro + rd * t;
            return h;
        }
        axis = select(select(2u, 1u, t_max.y <= t_max.z), 0u, t_max.x <= t_max.y && t_max.x <= t_max.z);
        t = t_max[axis];
        t_max[axis] += t_delta[axis];
        cell[axis] += step[axis];
        if (any(cell < vec3i(0)) || any(cell >= g.size)) { return h; }
    }
    return h;
}

// Outward occupancy gradient of the fragment's own grid around cell `c` (3x3x3 Sobel): the local
// counterpart of the world's cached voxel gradients, so smoothing follows the same options.
fn debris_gradient(g: DebrisGrid, c: vec3i) -> vec3f {
    var grad = vec3f(0.0);
    for (var dz = -1; dz <= 1; dz += 1) {
        for (var dy = -1; dy <= 1; dy += 1) {
            for (var dx = -1; dx <= 1; dx += 1) {
                let s = debris_solid(g, c + vec3i(dx, dy, dz));
                let w = select(1.0, 2.0, dx == 0) * select(1.0, 2.0, dy == 0) * select(1.0, 2.0, dz == 0);
                grad -= vec3f(f32(dx), f32(dy), f32(dz)) * (s * w);
            }
        }
    }
    return grad;
}

// Smoothed shading normal in the grid's local frame, as `local_surface_normal` for the world:
// per-cell gradient, trilinearly blended when the interpolated option is on, bounded by the face.
fn debris_local_normal(g: DebrisGrid, local: vec3f, geometric: vec3f) -> vec3f {
    let inside = local - geometric * 0.001;
    var gradient = vec3f(0.0);
    if (normal_interpolated()) {
        let q = inside - 0.5;
        let base = vec3i(floor(q));
        let f = fract(q);
        for (var z = 0; z < 2; z += 1) {
            for (var y = 0; y < 2; y += 1) {
                for (var x = 0; x < 2; x += 1) {
                    let o = vec3i(x, y, z);
                    let w = select(vec3f(1.0) - f, f, o == vec3i(1));
                    gradient += debris_gradient(g, base + o) * (w.x * w.y * w.z);
                }
            }
        }
    } else {
        gradient = debris_gradient(g, vec3i(floor(inside)));
    }
    return bounded_voxel_normal(gradient, geometric, normal_strength());
}

struct DebrisShade {
    surface: SurfaceShade,
    depth: f32,
    mat: u32,
    axis: u32,
    // World-space cell face normal.
    face: vec3f,
};

// Shades a hit with the world's treatment of natural ground: per-cell corner AO, material tint
// and detail, sun and sky lighting, glowing ore. The shading normal is the cell face.
fn debris_ice(in: DebrisOut, h: DebrisHit, rd: vec3f, ns: vec3f, albedo: vec3f, shadow: f32, lit: vec3f, dark: vec3f, dist: f32) -> vec3f {
    let dir = normalize(refract(rd, ns, 0.76) + rd * 0.001);
    let local_dir = quat_rotate(vec4f(-in.rot.xyz, in.rot.w), dir);
    var interior: IceInterior;
    interior.transmit = vec3f(1.0);
    interior.behind = vec3f(0.012, 0.05, 0.095) * (dark + lit * 0.15);
    for (var i = 0; i < ICE_STEPS; i++) {
        let local = h.local + local_dir * (0.05 + (f32(i) + 0.5) * ICE_STEP);
        let cell = vec3i(floor(local));
        let outside = any(cell < vec3i(0)) || any(cell >= h.grid.size);
        var next_mat = 0u;
        if (!outside) { next_mat = debris_cell(h.grid, cell); }
        if (outside || next_mat != h.mat) {
            // Air on either side of the grid uses the same world ray. Opaque material
            // inside a fragment supplies its colour directly.
            if (next_mat == 0u) {
                interior.trace_exit = true;
                interior.exit_origin = in.center + quat_rotate(in.rot, local - in.half);
                interior.exit_distance = dist + f32(i) * ICE_STEP;
            } else {
                interior.behind = materials[next_mat].rgb * mix(dark, lit, 0.3);
            }
            break;
        }
        let inc = ice_inclusion(local);
        interior.scatter += interior.transmit * inc.rgb * inc.a * lit * 0.55;
        interior.transmit *= exp(-ICE_ABSORB * ICE_STEP) * (1.0 - inc.a * 0.55);
    }
    let p = in.center + quat_rotate(in.rot, h.local - in.half);
    return ice_finish(albedo, p, rd, ns, shadow, lit, dark, dist, interior);
}

fn debris_shade(in: DebrisOut, h: DebrisHit, visibility: f32) -> DebrisShade {
    let mat = materials[h.mat];
    let natural = mat.w < -0.5;
    let p = in.center + quat_rotate(in.rot, h.local - in.half);
    // `n` is the cell face (geometry, shadow offsets); `ns` the shading normal, smoothed like natural
    // ground when the normal options ask for it.
    let n = normalize(quat_rotate(in.rot, h.normal));
    let smooth_normals = natural && !exact_voxels() && !flat_shading() && normals_enabled();
    var ns = n;
    if (smooth_normals) { ns = normalize(quat_rotate(in.rot, debris_local_normal(h.grid, h.local, h.normal))); }
    let dist = length(p - frame.cam_pos.xyz);
    let footprint = dist * pixel_angle();
    let fine = select(1.0 - smoothstep(0.35, 1.0, footprint), 1.0 - smoothstep(0.1, DETAIL_SHADING_FADE, footprint), natural);
    let look = material_look(mat.w);

    var out: DebrisShade;
    out.mat = h.mat;
    out.axis = h.axis;
    out.face = n;
    let clip = frame.view_proj * vec4f(p - frame.cam_pos.xyz, 1.0);
    out.depth = clip.z / clip.w;
    if (normals_debug()) {
        out.surface.color = normal_color(ns);
        out.surface.normal = ns;
        out.surface.ao = 1.0;
        out.surface.emission = vec3f(0.0);
        return out;
    }

    // Corner AO from the fragment's own cells, as the world does for exposed faces.
    let n_i = vec3i(h.normal);
    let ua = (h.axis + 1u) % 3u;
    let va = (h.axis + 2u) % 3u;
    var u_v = vec3i(0);
    u_v[ua] = 1;
    var v_v = vec3i(0);
    v_v[va] = 1;
    let f = vec2f(fract(h.local[ua]), fract(h.local[va]));
    var near_ao = 0.85;
    let detailed = !flat_shading();
    if (detailed && fine > 0.0) {
        let front = h.cell + n_i;
        let s_u0 = debris_solid(h.grid, front - u_v);
        let s_u1 = debris_solid(h.grid, front + u_v);
        let s_v0 = debris_solid(h.grid, front - v_v);
        let s_v1 = debris_solid(h.grid, front + v_v);
        let ao00 = vertex_ao(s_u0, s_v0, debris_solid(h.grid, front - u_v - v_v));
        let ao10 = vertex_ao(s_u1, s_v0, debris_solid(h.grid, front + u_v - v_v));
        let ao01 = vertex_ao(s_u0, s_v1, debris_solid(h.grid, front - u_v + v_v));
        let ao11 = vertex_ao(s_u1, s_v1, debris_solid(h.grid, front + u_v + v_v));
        let fs = f * f * (3.0 - 2.0 * f);
        let ao = mix(mix(ao00, ao10, fs.x), mix(ao01, ao11, fs.x), fs.y);
        near_ao = mix(0.85, select(0.4 + 0.6 * ao, 0.5 + 0.5 * ao, natural), fine);
    }
    var ao_term = near_ao;
    if (detailed) { ao_term *= wide_ao(p, ns, footprint); }

    // The body has no world cell: its own cell plus a per-body offset keeps the tint stable while it
    // tumbles and varies between bodies.
    let tint_cell = h.cell + vec3i(i32(in.seed & 1023u) * 53, i32((in.seed >> 5u) & 1023u) * 29, 7);
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    var albedo = mat.rgb;
    if (detailed) {
        if (natural) {
            albedo *= natural_blotch(tint_cell, footprint);
            if (look == LOOK_STONE && material_detail()) {
                albedo = stone_albedo(albedo, vec3f(tint_cell) + h.local, footprint);
            }
        } else {
            let blotch = fbm3(vec3f(tint_cell) * 0.045, 3);
            let blotch_fine = 1.0 - smoothstep(6.0, 20.0, footprint);
            albedo *= mix(0.93, 0.72 + 0.45 * smoothstep(0.25, 0.65, blotch), blotch_fine);
            albedo *= mix(1.0, mix(0.84, 1.0, smoothstep(0.0, 0.07, edge)), fine);
        }
    }

    request_detail(vec3i(floor(p - n * 0.5)), dist);
    let shadow = visibility;
    // Ice reuses the same light field and cave lift as the opaque surface.
    let channels = light_channels(p, ns, 1.0 - 0.5 * gi_share);
    let camera_distance = length(p - frame.cam_pos.xyz);
    let lit = cave_ambient_lift(apply_light_channels(channels, shadow * mix(1.0, ao_term, AO_DIRECT), ao_term), camera_distance);
    var col = albedo * lit;
    var emission = vec3f(0.0);
    if (mat.w > 0.5 && mat.w < 1.5) {
        emission = mat.rgb * 0.8;
        col += emission;
    }
    if (look == LOOK_GLOW_ORE) {
        emission = ore_emission(mat.rgb);
        col += emission;
    } else if (detailed && look == LOOK_ICE && material_detail()) {
        let ice_detail = 1.0 - smoothstep(0.25, 0.7, footprint);
        if (ice_detail > 0.0) {
            let rd = normalize(p - frame.cam_pos.xyz);
            let dark = cave_ambient_lift(apply_light_channels(channels, 0.0, ao_term), camera_distance);
            col = mix(col, debris_ice(in, h, rd, ns, albedo, shadow, lit, dark, dist), ice_detail);
        }
    }
    out.surface.color = vec4f(col, 1.0);
    out.surface.normal = ns;
    out.surface.ao = ao_term;
    out.surface.emission = emission;
    return out;
}

// Only the faces towards the viewer start a march: the front faces from outside the box, the
// back faces from inside it. Everything else would repeat the same ray.
fn debris_skip(in: DebrisOut, front: bool) -> bool {
    return front == (in.camera_inside != 0u);
}

struct DebrisFastOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
};

struct DebrisSampleOut {
    @location(0) color: vec4f,
    @location(1) aux: vec2f,
    @builtin(frag_depth) depth: f32,
};

fn debris_visibility(in: DebrisOut, h: DebrisHit, trace_shadows: bool) -> f32 {
    if (normals_debug()) { return 1.0; }
    let mat = materials[h.mat];
    let natural = mat.w < -0.5;
    let p = in.center + quat_rotate(in.rot, h.local - in.half);
    // `n` is the cell face (geometry, shadow offsets); `ns` the shading normal, smoothed like natural
    // ground when the normal options ask for it.
    let n = normalize(quat_rotate(in.rot, h.normal));
    let smooth_normals = natural && !exact_voxels() && !flat_shading() && normals_enabled();
    var ns = n;
    if (smooth_normals) { ns = normalize(quat_rotate(in.rot, debris_local_normal(h.grid, h.local, h.normal))); }
    let dist = length(p - frame.cam_pos.xyz);
    let footprint = dist * pixel_angle();
    // Same sun-ray setup as `hit_shadow_setup` in world.wgsl: terrain-like ground is gated by the
    // shading normal, bounded by the terminator wrap, and starts above the surface.
    var shadow = 0.0;
    if (!trace_shadows || !EVALUATE_SHADOWS) {
        shadow = 1.0;
    } else {
        let needed = (smooth_normals || dot(n, frame.sun_dir.xyz) > 0.0) && dot(ns, frame.sun_dir.xyz) > -TERMINATOR_WRAP;
        if (needed) {
            let lift = n * 0.05;
            var start = p + lift + n * max(footprint * 1.5, 0.0);
            if (natural) { start = natural_shadow_start(p + lift + n * max(1.25, footprint * 1.5)); }
            shadow = sun_shadow_surface(p + lift, start, dist);
        }
    }
    if (!smooth_normals) {
        shadow *= select(0.0, 1.0, dot(n, frame.sun_dir.xyz) > 0.0);
    }
    return shadow;
}

// Keep the terrain sun traversal separate from the ice reflection/refraction
// path. Integer attachments preserve the exact local coordinates and sun term.
struct DebrisVisibility {
    @location(0) point: vec4u,
    @location(1) detail: vec2u,
    @builtin(frag_depth) depth: f32,
};

fn debris_store(in: DebrisOut, index: u32, h: DebrisHit, shadow: f32) -> DebrisVisibility {
    let p = in.center + quat_rotate(in.rot, h.local - in.half);
    let clip = frame.view_proj * vec4f(p - frame.cam_pos.xyz, 1.0);
    // Each dimension fits a byte in the grid header. Keep the actual DDA
    // cell because a face at an integer coordinate can belong to either cell.
    let cell = vec3u(h.cell);
    let packed_face = cell.x | (cell.y << 8u) | (cell.z << 16u) | (h.axis << 24u)
        | (u32(h.normal[h.axis] > 0.0) << 26u);
    return DebrisVisibility(vec4u(bitcast<vec3u>(h.local), index + 1u),
        vec2u(packed_face, bitcast<u32>(shadow)), clip.z / clip.w);
}

@fragment
fn fs_debris_fast(in: DebrisOut, @builtin(front_facing) front: bool) -> DebrisVisibility {
    if (debris_skip(in, front)) { discard; }
    let h = debris_trace(in);
    if (!h.hit) { discard; }
    return debris_store(in, in.owner, h, debris_visibility(in, h, false));
}

@fragment
fn fs_debris(in: DebrisOut, @builtin(front_facing) front: bool) -> DebrisVisibility {
    if (debris_skip(in, front)) { discard; }
    let h = debris_trace(in);
    if (!h.hit) { discard; }
    return debris_store(in, in.owner, h, debris_visibility(in, h, true));
}

@group(1) @binding(0) var debris_points: texture_2d<u32>;
@group(1) @binding(1) var debris_details: texture_2d<u32>;

// Rasterize only the bounds again. The winning instance owns the pixel even
// when multiple boxes overlap, share a grid, or have exactly equal depths.
@fragment
fn fs_debris_resolve(in: DebrisOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if (debris_skip(in, front)) { discard; }
    let pixel = vec2i(in.pos.xy);
    let point = textureLoad(debris_points, pixel, 0);
    if (point.w != in.owner + 1u) { discard; }
    let detail = textureLoad(debris_details, pixel, 0);
    let packed_face = detail.x;
    var h: DebrisHit;
    h.hit = true;
    h.local = bitcast<vec3f>(point.xyz);
    h.grid = debris_grid(in.slot);
    h.cell = vec3i(vec3u(packed_face, packed_face >> 8u, packed_face >> 16u) & vec3u(255u));
    h.mat = debris_cell(h.grid, h.cell);
    h.axis = (packed_face >> 24u) & 3u;
    h.normal[h.axis] = select(-1.0, 1.0, (packed_face & (1u << 26u)) != 0u);
    return debris_shade(in, h, bitcast<f32>(detail.y)).surface.color;
}

@fragment
fn fs_debris_samples(in: DebrisOut, @builtin(front_facing) front: bool) -> DebrisSampleOut {
    if (debris_skip(in, front)) { discard; }
    let h = debris_trace(in);
    if (!h.hit) { discard; }
    let s = debris_shade(in, h, debris_visibility(in, h, true));
    var out: DebrisSampleOut;
    out.color = s.surface.color;
    out.aux = vec2f(s.depth, frame.anim.w);
    out.depth = s.depth;
    return out;
}

@fragment
fn fs_debris_geometry(in: DebrisOut, @builtin(front_facing) front: bool) -> GBufferOut {
    if (debris_skip(in, front)) { discard; }
    let h = debris_trace(in);
    if (!h.hit) { discard; }
    let s = debris_shade(in, h, debris_visibility(in, h, false));
    // Kind 0: the lighting pass treats the piece as ground (shading normal, terminator, sun start).
    // Its axis is the world axis nearest the face, only used for a small ray offset there.
    let f = abs(s.face);
    let axis = select(select(2u, 1u, f.y >= f.z), 0u, f.x >= f.y && f.x >= f.z);
    return surface_buffer(s.surface, s.mat, 0u, axis, false, s.depth);
}

@fragment
fn fs_debris_wire(in: DebrisOut) -> @location(0) vec4f {
    return triangle_wire_color(in.bary);
}
