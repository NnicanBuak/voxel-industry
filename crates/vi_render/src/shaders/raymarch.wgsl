// Full-screen voxel raymarcher.
// World layout (see voxel_buffers.rs): grid (per 32³ chunk) -> tables (64 entries per dense
// chunk, one per 8³ brick) -> bricks (512 u8 voxels packed into 128 u32).
// An entry with UNIFORM_FLAG stores a material for the whole cell, otherwise a slot index.

struct Frame {
    cam_pos: vec4f,      // xyz, w = tan(fov_y / 2)
    cam_right: vec4f,    // xyz, w = aspect
    cam_up: vec4f,
    cam_fwd: vec4f,
    sun_dir: vec4f,      // xyz, w = intensity
    earth_dir: vec4f,    // xyz, w = angular radius, radians
    world: vec4f,        // moon centre xyz, w = radius (voxels)
    resolution: vec4f,   // width, height, time (s), sun visibility 0..1
    highlight: vec4i,    // cell xyz, w = 1 when shown
    preview_center: vec4f, // oriented ghost box centre, w = 0 hidden / 1 valid / 2 blocked
    preview_x: vec4f,      // unit box axis xyz, half extent w (voxels)
    preview_y: vec4f,
    preview_z: vec4f,
    dims: vec4u,         // chunks per axis, debug flags, hidden table mask, hidden cell count
    anim: vec4f,         // x = progress through the current simulation tick (0..1)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read> tables: array<u32>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
@group(0) @binding(4) var<storage, read> materials: array<vec4f>;
@group(0) @binding(5) var<storage, read> chunk_flags: array<u32>;
@group(0) @binding(6) var<storage, read> brick_lod: array<vec4u>;
// Open-addressing table of cells whose voxel is drawn as a moving cube (see particles.wgsl).
@group(0) @binding(7) var<storage, read> hidden_cells: array<vec4i>;

const UNIFORM_FLAG: u32 = 0x80000000u;
const MAX_STEPS: i32 = 1400;
const SHADOW_STEPS: i32 = 600;
const DEBUG_ACTIVE_CHUNKS: u32 = 1u;

struct VsOut {
    @builtin(position) pos: vec4f,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VsOut;
    o.pos = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

// ---------------------------------------------------------------- hashing / noise

fn pcg3(v_in: vec3u) -> vec3u {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

fn hash3f(p: vec3i) -> vec3f {
    return vec3f(pcg3(bitcast<vec3u>(p))) * (1.0 / 4294967296.0);
}

fn value_noise(p: vec3f) -> f32 {
    let i = vec3i(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash3f(i).x;
    let b = hash3f(i + vec3i(1, 0, 0)).x;
    let c = hash3f(i + vec3i(0, 1, 0)).x;
    let d = hash3f(i + vec3i(1, 1, 0)).x;
    let e = hash3f(i + vec3i(0, 0, 1)).x;
    let f1 = hash3f(i + vec3i(1, 0, 1)).x;
    let g = hash3f(i + vec3i(0, 1, 1)).x;
    let h = hash3f(i + vec3i(1, 1, 1)).x;
    return mix(mix(mix(a, b, u.x), mix(c, d, u.x), u.y), mix(mix(e, f1, u.x), mix(g, h, u.x), u.y), u.z);
}

fn fbm3(p: vec3f, octaves: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < octaves; i++) {
        sum += value_noise(q) * amp;
        q = q * 2.03 + vec3f(17.1, 3.7, 9.2);
        amp *= 0.5;
    }
    return sum;
}

// ---------------------------------------------------------------- voxel access

fn world_size() -> i32 {
    return i32(frame.dims.x) * 32;
}

fn chunk_entry(c: vec3i) -> u32 {
    let n = i32(frame.dims.x);
    return grid[u32(c.x + c.y * n + c.z * n * n)];
}

fn brick_voxel(slot: u32, local: vec3i) -> u32 {
    let li = u32(local.x + local.y * 8 + local.z * 64);
    return (bricks[slot * 128u + (li >> 2u)] >> ((li & 3u) * 8u)) & 0xFFu;
}

fn voxel_at(p: vec3i) -> u32 {
    if (any(p < vec3i(0)) || any(p >= vec3i(world_size()))) {
        return 0u;
    }
    let e = chunk_entry(p >> vec3u(5u));
    if ((e & UNIFORM_FLAG) != 0u) {
        return e & 0xFFu;
    }
    let l = p & vec3i(31);
    let b = l >> vec3u(3u);
    let be = tables[e * 64u + u32(b.x + b.y * 4 + b.z * 16)];
    if ((be & UNIFORM_FLAG) != 0u) {
        return be & 0xFFu;
    }
    return brick_voxel(be, l & vec3i(7));
}

// Fraction of non-air voxels in the 8³ brick with brick coordinate `b`.
fn brick_fill(b: vec3i) -> f32 {
    let p = b * 8;
    if (any(p < vec3i(0)) || any(p >= vec3i(world_size()))) {
        return 0.0;
    }
    let e = chunk_entry(p >> vec3u(5u));
    if ((e & UNIFORM_FLAG) != 0u) {
        return select(0.0, 1.0, (e & 0xFFu) != 0u);
    }
    let lb = b & vec3i(3);
    let be = tables[e * 64u + u32(lb.x + lb.y * 4 + lb.z * 16)];
    if ((be & UNIFORM_FLAG) != 0u) {
        return select(0.0, 1.0, (be & 0xFFu) != 0u);
    }
    return f32(brick_lod[be].w) / 512.0;
}

// Surface normal of the brick-fill density field (trilinear between brick centres) at `p`.
// Far away, voxel faces alternate between lit tops and dark sides faster than pixels can
// resolve, which shows up as contour ripples; this normal shades the generalized surface.
fn smooth_normal(p: vec3f) -> vec3f {
    let g = p / 8.0 - 0.5;
    let b = vec3i(floor(g));
    let f = g - floor(g);
    let c000 = brick_fill(b);
    let c100 = brick_fill(b + vec3i(1, 0, 0));
    let c010 = brick_fill(b + vec3i(0, 1, 0));
    let c110 = brick_fill(b + vec3i(1, 1, 0));
    let c001 = brick_fill(b + vec3i(0, 0, 1));
    let c101 = brick_fill(b + vec3i(1, 0, 1));
    let c011 = brick_fill(b + vec3i(0, 1, 1));
    let c111 = brick_fill(b + vec3i(1, 1, 1));
    let dx = mix(mix(c100 - c000, c110 - c010, f.y), mix(c101 - c001, c111 - c011, f.y), f.z);
    let dy = mix(mix(c010 - c000, c110 - c100, f.x), mix(c011 - c001, c111 - c101, f.x), f.z);
    let dz = mix(mix(c001 - c000, c101 - c100, f.x), mix(c011 - c010, c111 - c110, f.x), f.y);
    let grad = vec3f(dx, dy, dz);
    if (dot(grad, grad) < 1e-6) {
        return vec3f(0.0);
    }
    return -normalize(grad);
}

// Must match the CPU table build in renderer.rs.
fn hidden_hash(c: vec3i) -> u32 {
    let u = bitcast<vec3u>(c);
    return (u.x * 73856093u) ^ (u.y * 19349663u) ^ (u.z * 83492791u);
}

// True for a voxel that already moved this tick but is still drawn on its way by the particle pass.
fn is_hidden(c: vec3i) -> bool {
    if (frame.dims.w == 0u) {
        return false;
    }
    var i = hidden_hash(c) & frame.dims.z;
    for (var k = 0; k < 64; k++) {
        let e = hidden_cells[i];
        if (e.w == 0) {
            return false;
        }
        if (all(e.xyz == c)) {
            return true;
        }
        i = (i + 1u) & frame.dims.z;
    }
    return false;
}

fn solid_at(p: vec3i) -> f32 {
    return select(0.0, 1.0, voxel_at(p) != 0u && !is_hidden(p));
}

// ---------------------------------------------------------------- traversal

struct Hit {
    hit: bool,
    t: f32,
    mat: u32,
    cell: vec3i,
    axis: i32,
    // Edge of the cell that was hit, voxels (1 at full detail).
    lod: i32,
};

// Moves the ray out of the cell [cmin, cmin + size) and returns the exit parameter.
// The next voxel is derived with integers: the exit axis steps explicitly and the other axes
// are clamped into the cell. Re-deriving it from floor(position) alone is not robust for rays
// nearly parallel to a face, where f32 error exceeds any epsilon and the ray stalls.
fn advance(ro: vec3f, rd: vec3f, inv: vec3f, cmin: vec3i, size: i32, vox: ptr<function, vec3i>, axis: ptr<function, i32>) -> f32 {
    let bound = vec3f(cmin) + select(vec3f(0.0), vec3f(f32(size)), inv > vec3f(0.0));
    let tt = (bound - ro) * inv;
    var t = tt.x;
    var a = 0;
    if (tt.y < t) { t = tt.y; a = 1; }
    if (tt.z < t) { t = tt.z; a = 2; }
    var v = clamp(vec3i(floor(ro + rd * t)), cmin, cmin + vec3i(size - 1));
    v[a] = select(cmin[a] - 1, cmin[a] + size, rd[a] > 0.0);
    *vox = v;
    *axis = a;
    return t;
}

fn safe_dir(rd: vec3f) -> vec3f {
    let tiny = vec3f(1e-7);
    return select(rd, select(-tiny, tiny, rd >= vec3f(0.0)), abs(rd) < tiny);
}

// Angle covered by one pixel, radians.
fn pixel_angle() -> f32 {
    return 2.0 * frame.cam_pos.w / frame.resolution.y;
}

// Render-only level of detail: once a voxel covers less than a pixel, dense bricks are traced
// with 2³, 4³ or whole 8³ cells (half-filled = solid, see brick_lod in voxel_buffers.rs), so
// distant terrain is generalized instead of shimmering. `dist` is the distance from the camera.
fn lod_cell(dist: f32) -> i32 {
    let footprint = dist * pixel_angle();
    if (footprint >= 8.0) { return 8; }
    if (footprint >= 4.0) { return 4; }
    if (footprint >= 2.0) { return 2; }
    return 1;
}

// Hierarchical DDA: chunk (32) -> brick (8) -> LOD cell (1, 2, 4 or 8). `vox` is the current
// voxel; each level derives its cell from it, so leaving an inner loop resumes the outer one.
// `t_base` is the camera distance of the ray origin, so secondary rays use the same LOD.
fn trace(ro: vec3f, rd_in: vec3f, tmax: f32, max_steps: i32, t_base: f32) -> Hit {
    var hit: Hit;
    hit.hit = false;
    hit.axis = -1;
    hit.lod = 1;
    let rd = safe_dir(rd_in);
    let inv = 1.0 / rd;
    let size_i = world_size();
    let size = f32(size_i);

    let ta = (vec3f(0.0) - ro) * inv;
    let tb = (vec3f(size) - ro) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(tlo.x, tlo.y), tlo.z);
    let t_exit = min(min(thi.x, thi.y), thi.z);
    if (t_exit < max(t_enter, 0.0)) {
        return hit;
    }
    var t = max(t_enter, 0.0);
    var axis = -1;
    var vox = clamp(vec3i(floor(ro + rd * t)), vec3i(0), vec3i(size_i - 1));
    if (t_enter > 0.0) {
        axis = select(select(2, 1, tlo.y >= tlo.z), 0, tlo.x >= tlo.y && tlo.x >= tlo.z);
        vox[axis] = select(size_i - 1, 0, rd[axis] > 0.0);
    }
    let t_end = min(t_exit, tmax);
    var steps = 0;

    loop {
        if (t > t_end || steps > max_steps) { break; }
        if (any(vox < vec3i(0)) || any(vox >= vec3i(size_i))) { break; }
        steps++;
        let cc = vox >> vec3u(5u);
        let e = chunk_entry(cc);
        if ((e & UNIFORM_FLAG) != 0u) {
            let m = e & 0xFFu;
            if (m != 0u) {
                if (is_hidden(vox)) {
                    t = advance(ro, rd, inv, vox, 1, &vox, &axis);
                    continue;
                }
                hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis; hit.lod = lod_cell(t + t_base);
                return hit;
            }
            t = advance(ro, rd, inv, cc * 32, 32, &vox, &axis);
            continue;
        }
        loop {
            if (t > t_end || steps > max_steps) { break; }
            if (any((vox >> vec3u(5u)) != cc)) { break; }
            steps++;
            let bc = vox >> vec3u(3u);
            let lb = bc & vec3i(3);
            let be = tables[e * 64u + u32(lb.x + lb.y * 4 + lb.z * 16)];
            if ((be & UNIFORM_FLAG) != 0u) {
                let m = be & 0xFFu;
                if (m != 0u) {
                    if (is_hidden(vox)) {
                        t = advance(ro, rd, inv, vox, 1, &vox, &axis);
                        continue;
                    }
                    hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis; hit.lod = lod_cell(t + t_base);
                    return hit;
                }
                t = advance(ro, rd, inv, bc * 8, 8, &vox, &axis);
                continue;
            }
            // Dense brick: step through cells of the LOD size for the current distance.
            let info = brick_lod[be];
            let dominant = (info.z >> 8u) & 0xFFu;
            loop {
                if (t > t_end || steps > max_steps) { break; }
                if (any((vox >> vec3u(3u)) != bc)) { break; }
                steps++;
                let s = lod_cell(t + t_base);
                if (s >= 8) {
                    if (((info.z >> 16u) & 1u) != 0u) {
                        hit.hit = true; hit.t = t; hit.mat = dominant; hit.cell = vox; hit.axis = axis; hit.lod = 8;
                        return hit;
                    }
                    t = advance(ro, rd, inv, bc * 8, 8, &vox, &axis);
                    continue;
                }
                let local = vox & vec3i(7);
                var m = 0u;
                if (s == 1) {
                    m = brick_voxel(be, local);
                } else if (s == 2) {
                    let c = local >> vec3u(1u);
                    let bit = u32(c.x + c.y * 4 + c.z * 16);
                    let word = select(info.x, info.y, bit >= 32u);
                    m = select(0u, dominant, ((word >> (bit & 31u)) & 1u) != 0u);
                } else {
                    let c = local >> vec3u(2u);
                    let bit = u32(c.x + c.y * 2 + c.z * 4);
                    m = select(0u, dominant, ((info.z >> bit) & 1u) != 0u);
                }
                if (m != 0u && s == 1 && is_hidden(vox)) {
                    m = 0u;
                }
                if (m != 0u) {
                    hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis; hit.lod = s;
                    return hit;
                }
                // -s is the mask that rounds down to a multiple of s (a power of two).
                t = advance(ro, rd, inv, vox & vec3i(-s), s, &vox, &axis);
            }
        }
    }
    return hit;
}

// ---------------------------------------------------------------- sky

fn earth_color(rd: vec3f, sun: vec3f) -> vec4f {
    let e = frame.earth_dir.xyz;
    let ang = frame.earth_dir.w;
    let c = dot(rd, e);
    let s_ang = sin(ang);
    let off = rd - e * c;
    // Basis on the Earth disk.
    let ex = normalize(cross(e, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(e.y) > 0.9)));
    let ey = cross(ex, e);
    let x = dot(off, ex) / s_ang;
    let y = dot(off, ey) / s_ang;
    let r2 = x * x + y * y;
    if (c <= 0.0 || r2 > 1.14) {
        return vec4f(0.0);
    }
    if (r2 > 1.0) {
        // Atmospheric halo just outside the limb.
        let k = 1.0 - (r2 - 1.0) / 0.14;
        let lit = clamp(dot(normalize(x * ex + y * ey), sun) * 0.7 + 0.4, 0.0, 1.0);
        return vec4f(vec3f(0.25, 0.5, 1.0) * k * k * lit * 0.6, 0.0);
    }
    let z = sqrt(1.0 - r2);
    let n = normalize(x * ex + y * ey - z * e);
    // Fixed tilt so continents don't line up with world axes.
    let q = vec3f(n.x * 0.8 + n.z * 0.6, n.y, n.z * 0.8 - n.x * 0.6);
    let land_n = fbm3(q * 2.2 + vec3f(3.1, 1.7, 8.4), 5);
    let cloud_n = fbm3(q * 4.5 + vec3f(11.0, 5.0, 2.0), 5);
    var col = vec3f(0.02, 0.09, 0.32);
    if (land_n > 0.53) {
        let dry = fbm3(q * 6.0, 3);
        col = mix(vec3f(0.08, 0.22, 0.06), vec3f(0.42, 0.33, 0.18), smoothstep(0.4, 0.6, dry));
    }
    if (abs(q.y) > 0.86) {
        col = vec3f(0.85, 0.88, 0.92);
    }
    col = mix(col, vec3f(0.95), smoothstep(0.52, 0.68, cloud_n));
    let ndl = dot(n, sun);
    let light = smoothstep(-0.15, 0.25, ndl) * (0.4 + 0.6 * max(ndl, 0.0));
    let rim = pow(1.0 - z, 3.0);
    col = col * light * 1.6 + vec3f(0.2, 0.45, 1.0) * rim * light * 0.8;
    return vec4f(col, 1.0);
}

fn sky(rd: vec3f) -> vec3f {
    let sun = frame.sun_dir.xyz;
    var col = vec3f(0.0);

    // Stars: one candidate per cell of a cube lattice intersected by the unit sphere.
    let q = rd * 260.0;
    let cell = vec3i(floor(q));
    let h = hash3f(cell);
    if (h.x > 0.965) {
        let star = vec3f(cell) + vec3f(0.5) + (hash3f(cell + vec3i(7, 3, 1)) - 0.5) * 0.6;
        let d = length(q - star);
        let tint = mix(vec3f(0.8, 0.85, 1.0), vec3f(1.0, 0.9, 0.75), h.y);
        col += tint * smoothstep(0.32, 0.0, d) * (0.4 + 2.5 * pow(h.z, 6.0));
    }

    let earth = earth_color(rd, sun);
    col = mix(col, earth.rgb, earth.a) + select(earth.rgb, vec3f(0.0), earth.a > 0.5);
    // The sun itself is composited after tone mapping (see sun_disk / sun_glare).
    return col;
}

// ---------------------------------------------------------------- sun
// The disk and glare are composited after tone mapping so the disk stays a crisp white circle
// and the halo a soft gradient, instead of everything clipping under the tone curve.
// Without an atmosphere the sun is white; the halo is lens bloom, slightly cool.

// Apparent angular radius, radians (real sun: 0.0047; enlarged for readability).
// Keep in sync with SUN_ANGULAR_RADIUS in renderer.rs.
const SUN_RADIUS: f32 = 0.010;

// Disk with faint limb darkening; returns rgb and coverage.
fn sun_disk(rd: vec3f, pixel_angle: f32) -> vec4f {
    let ang = acos(clamp(dot(rd, frame.sun_dir.xyz), -1.0, 1.0));
    if (ang > SUN_RADIUS + pixel_angle * 2.0) {
        return vec4f(0.0);
    }
    let r = min(ang / SUN_RADIUS, 1.0);
    let mu = sqrt(max(1.0 - r * r, 0.0));
    let rgb = mix(vec3f(0.93, 0.93, 0.92), vec3f(1.0), pow(mu, 0.4));
    let coverage = 1.0 - smoothstep(SUN_RADIUS - pixel_angle, SUN_RADIUS + pixel_angle, ang);
    return vec4f(rgb, coverage);
}

// Soft bloom around the sun: bright rim glow, wide halo and a faint veil.
// `visibility` (0..1) is how much of the disk the camera sees, computed on the CPU.
fn sun_glare(rd: vec3f, visibility: f32) -> vec3f {
    if (visibility <= 0.0) {
        return vec3f(0.0);
    }
    let ang = acos(clamp(dot(rd, frame.sun_dir.xyz), -1.0, 1.0));
    let outside = max(ang - SUN_RADIUS, 0.0);
    let glare = vec3f(1.0) * exp(-outside / 0.006) * 0.75
        + vec3f(0.80, 0.84, 0.92) * exp(-outside / 0.035) * 0.28
        + vec3f(0.60, 0.65, 0.75) * exp(-ang / 0.16) * 0.10;
    return glare * visibility;
}

// ---------------------------------------------------------------- shading

fn aces(x: vec3f) -> vec3f {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn vertex_ao(side1: f32, side2: f32, corner: f32) -> f32 {
    if (side1 > 0.5 && side2 > 0.5) { return 0.0; }
    return (3.0 - side1 - side2 - corner) / 3.0;
}

fn axis_vec(axis: i32) -> vec3i {
    if (axis == 0) { return vec3i(1, 0, 0); }
    if (axis == 1) { return vec3i(0, 1, 0); }
    return vec3i(0, 0, 1);
}

fn chunk_flagged(cell: vec3i) -> bool {
    let n = i32(frame.dims.x);
    let c = cell >> vec3u(5u);
    let i = u32(c.x + c.y * n + c.z * n * n);
    return ((chunk_flags[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}

// Ray/box slab test; returns (t_near, t_far).
fn box_hit(ro: vec3f, inv: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
    let ta = (bmin - ro) * inv;
    let tb = (bmax - ro) * inv;
    let lo = min(ta, tb);
    let hi = max(ta, tb);
    return vec2f(max(max(lo.x, lo.y), lo.z), min(min(hi.x, hi.y), hi.z));
}

struct FsOut {
    @location(0) color: vec4f,
    // Distance from the camera to the surface, for depth-testing the particle pass.
    @location(1) dist: f32,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let res = frame.resolution.xy;
    let ndc = vec2f(in.pos.x / res.x * 2.0 - 1.0, 1.0 - in.pos.y / res.y * 2.0);
    let tan_half = frame.cam_pos.w;
    let aspect = frame.cam_right.w;
    let ro = frame.cam_pos.xyz;
    let rd = normalize(frame.cam_fwd.xyz + frame.cam_right.xyz * ndc.x * tan_half * aspect + frame.cam_up.xyz * ndc.y * tan_half);

    let hit = trace(ro, rd, 1e6, MAX_STEPS, 0.0);
    var col: vec3f;
    var hit_t = 1e9;

    if (!hit.hit) {
        col = sky(rd);
    } else {
        hit_t = hit.t;
        let mat = materials[hit.mat];
        let p = ro + rd * hit.t;
        var axis = hit.axis;
        if (axis < 0) { axis = 1; }
        let av = axis_vec(axis);
        let face_sign = select(1, -1, rd[axis] > 0.0);
        let n_i = av * face_sign;
        let n = vec3f(n_i);

        // Detail that would alias at this distance fades out: `fine` is per-voxel detail,
        // `cell_fine` detail at the size of the cell that was hit.
        let footprint = hit.t * pixel_angle();
        let lod = f32(hit.lod);
        let fine = 1.0 - smoothstep(0.35, 1.0, footprint);
        let cell_fine = 1.0 - smoothstep(0.35, 1.0, footprint / lod);

        // Shading normal: the voxel face up close, the smooth brick-density normal once voxels
        // shrink below a pixel (shadow rays also start above sub-pixel steps).
        var ns = n;
        let smooth_w = smoothstep(0.6, 1.5, footprint);
        if (smooth_w > 0.0) {
            let sn = smooth_normal(p);
            if (dot(sn, sn) > 0.5) {
                ns = normalize(mix(n, sn, smooth_w));
            }
        }

        // Face-local coordinates for AO and edge shading.
        let ua = (axis + 1) % 3;
        let va = (axis + 2) % 3;
        let u_v = axis_vec(ua);
        let v_v = axis_vec(va);
        let f = vec2f(fract(p[ua] / lod), fract(p[va] / lod));

        var ao_term = 0.85;
        if (fine > 0.0) {
            let front = hit.cell + n_i;
            let s_u0 = solid_at(front - u_v);
            let s_u1 = solid_at(front + u_v);
            let s_v0 = solid_at(front - v_v);
            let s_v1 = solid_at(front + v_v);
            let ao00 = vertex_ao(s_u0, s_v0, solid_at(front - u_v - v_v));
            let ao10 = vertex_ao(s_u1, s_v0, solid_at(front + u_v - v_v));
            let ao01 = vertex_ao(s_u0, s_v1, solid_at(front - u_v + v_v));
            let ao11 = vertex_ao(s_u1, s_v1, solid_at(front + u_v + v_v));
            let ao = mix(mix(ao00, ao10, f.x), mix(ao01, ao11, f.x), f.y);
            ao_term = mix(0.85, 0.45 + 0.55 * ao, fine);
        }

        // Per-cell tint plus low-frequency dark patches, as on real regolith.
        let shade_cell = hit.cell / vec3i(hit.lod);
        let hv = hash3f(shade_cell);
        let blotch = fbm3(vec3f(hit.cell) * 0.045, 3);
        let blotch_fine = 1.0 - smoothstep(6.0, 20.0, footprint);
        var albedo = mat.rgb * mix(0.96, 0.80 + 0.32 * hv.x, cell_fine)
            * mix(0.93, 0.72 + 0.45 * smoothstep(0.25, 0.65, blotch), blotch_fine);
        let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
        albedo *= mix(1.0, mix(0.84, 1.0, smoothstep(0.0, 0.07, edge)), cell_fine);

        let sun = frame.sun_dir.xyz;
        let up = normalize(p - frame.world.xyz);
        let ndl = max(dot(ns, sun), 0.0);
        var shadow = 0.0;
        if (ndl > 0.0) {
            let sh = trace(p + n * 0.01 + ns * (footprint * 1.5), sun, 2.0 * frame.world.w, SHADOW_STEPS, hit.t);
            shadow = select(1.0, 0.0, sh.hit);
        }
        // Day-side ambient stands in for light bounced off surrounding regolith; night side keeps
        // a faint blue earthshine.
        let day = smoothstep(-0.15, 0.25, dot(up, sun));
        let hemi = 0.55 + 0.45 * dot(ns, up);
        let ambient = vec3f(0.24, 0.25, 0.27) * hemi * day + vec3f(0.02, 0.03, 0.05);
        let sun_col = vec3f(1.0, 0.98, 0.95) * frame.sun_dir.w;
        col = albedo * (sun_col * ndl * shadow + ambient * ao_term);

        // Indicator voxels glow slightly.
        if (mat.w > 0.5) {
            col += mat.rgb * 0.8;
        }

        if ((frame.dims.y & DEBUG_ACTIVE_CHUNKS) != 0u && chunk_flagged(hit.cell)) {
            col = mix(col, vec3f(1.0, 0.15, 0.1), 0.35);
        }

        if (frame.highlight.w == 1 && all(hit.cell == frame.highlight.xyz)) {
            let outline = 1.0 - smoothstep(0.04, 0.09, edge);
            col = mix(col * 1.25 + vec3f(0.03), vec3f(1.0, 1.0, 1.0), outline * 0.8);
        }
    }

    // Build limit: faint grid on the world box faces, fading in as the camera approaches.
    if (!hit.hit) {
        let size = f32(world_size());
        let b = box_hit(ro, 1.0 / safe_dir(rd), vec3f(0.0), vec3f(size));
        if (b.x <= 0.0 && b.y > 0.0) {
            let fade = 1.0 - smoothstep(24.0, 192.0, b.y);
            if (fade > 0.0) {
                let pe = ro + rd * b.y;
                let edge = min(pe, vec3f(size) - pe);
                var face = 0;
                if (edge.y < edge.x && edge.y <= edge.z) { face = 1; }
                if (edge.z < edge.x && edge.z < edge.y) { face = 2; }
                let cell = abs(fract(pe / 8.0) - 0.5) * 8.0;
                var lines = 0.0;
                let width = max(0.08, b.y * 0.003);
                for (var a = 0; a < 3; a++) {
                    if (a != face) {
                        lines = max(lines, smoothstep(4.0 - width, 4.0, cell[a]));
                    }
                }
                col = col + vec3f(0.02, 0.05, 0.08) * fade + vec3f(0.25, 0.7, 1.0) * lines * fade * 0.6;
            }
        }
    }

    // Translucent oriented placement ghost: the ray is moved into the box's local frame.
    if (frame.preview_center.w > 0.5) {
        let ax = frame.preview_x.xyz;
        let ay = frame.preview_y.xyz;
        let az = frame.preview_z.xyz;
        let h = vec3f(frame.preview_x.w, frame.preview_y.w, frame.preview_z.w);
        let o = ro - frame.preview_center.xyz;
        let lo = vec3f(dot(o, ax), dot(o, ay), dot(o, az));
        let ld = vec3f(dot(rd, ax), dot(rd, ay), dot(rd, az));
        let b = box_hit(lo, 1.0 / safe_dir(ld), -h, h);
        if (b.x < b.y && b.y > 0.0 && b.x < hit_t) {
            let tint = select(vec3f(1.0, 0.2, 0.15), vec3f(0.2, 1.0, 0.45), frame.preview_center.w < 1.5);
            // Grid every 3 voxels (0.5 m) in the machine's own axes, plus the box edges.
            let pe = lo + ld * max(b.x, 0.0) + h;
            let g = abs(fract(pe / 3.0) - 0.5);
            let grid_line = 1.0 - smoothstep(0.42, 0.48, max(max(min(g.x, g.y), min(g.y, g.z)), min(g.x, g.z)));
            let e = min(pe, 2.0 * h - pe);
            let edge = 1.0 - smoothstep(0.15, 0.4, max(max(min(e.x, e.y), min(e.y, e.z)), min(e.x, e.z)));
            col = mix(col, tint, clamp(0.2 + 0.2 * grid_line + 0.5 * edge, 0.0, 0.85));
        }
    }

    var ldr = aces(col * 1.1);
    var disk = vec4f(0.0);
    if (!hit.hit) {
        disk = sun_disk(rd, 2.0 * tan_half / res.y);
        ldr = mix(ldr, disk.rgb, disk.a);
    }
    // Screen blend keeps the glare from clipping into flat white; the disk keeps its own color.
    let glare = clamp(sun_glare(rd, frame.resolution.w), vec3f(0.0), vec3f(1.0)) * (1.0 - disk.a * 0.6);
    ldr = 1.0 - (1.0 - ldr) * (1.0 - glare);
    return FsOut(vec4f(ldr, 1.0), hit_t);
}
