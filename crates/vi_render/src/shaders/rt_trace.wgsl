// Trace and shadow passes of the ray tracing path. One AABB per non-empty 8³ chunk sits in a
// per-region BLAS under a single TLAS; hardware traversal finds the chunks along the ray and a
// short DDA over the chunk's 512-bit occupancy mask finds the voxel (see rt/accel.rs). Only
// resident voxels exist here, the same geometry as the DDA in exact-voxels mode.

@group(1) @binding(0) var rt_tlas: acceleration_structure;
// Per chunk: vec3 min, vec3 max (voxel coordinates), lod, spare.
@group(1) @binding(1) var<storage, read> rt_aabbs: array<f32>;
// 16 words per chunk; bit x + 8y + 64z.
@group(1) @binding(2) var<storage, read> rt_masks: array<u32>;
@group(1) @binding(3) var<storage, read_write> rt_hits: array<RtHit>;
// Width and height of the G-buffer.
@group(1) @binding(4) var<uniform> rt_size: vec4u;

const RT_CHUNK_STEPS: i32 = 28;

struct RtResult {
    found: bool,
    t: f32,
    cell: vec3i,
    axis: i32,
    mat: u32,
    lod: i32,
};

// Material of a resident voxel; procedural regions are air here.
fn rt_material(cell: vec3i) -> u32 {
    let e = chunk_entry(cell >> vec3u(5u));
    if (e == PROCEDURAL_FLAG) { return 0u; }
    if ((e & UNIFORM_FLAG) != 0u) { return e & 0xFFu; }
    let be = region_chunk(e, cell).word;
    if ((be & UNIFORM_FLAG) != 0u) { return be & 0xFFu; }
    return brick_voxel(be, cell & vec3i(7));
}

fn rt_bit(base: u32, local: vec3i) -> bool {
    let i = u32(local.x + local.y * 8 + local.z * 64);
    return ((rt_masks[base + (i >> 5u)] >> (i & 31u)) & 1u) != 0u;
}

// First voxel of chunk `index` that stops the ray before `t_hi`.
fn rt_chunk(o: vec3f, d: vec3f, inv: vec3f, index: u32, t_hi: f32, skip_hidden: bool) -> RtResult {
    var r: RtResult;
    r.found = false;
    r.axis = -1;
    // Coarse proxies stand for far terrain; the hybrid DDA draws that with its smooth far field.
    if (rt_hybrid() && rt_aabbs[index * 8u + 6u] > 1.5) { return r; }
    let bmin = vec3f(rt_aabbs[index * 8u], rt_aabbs[index * 8u + 1u], rt_aabbs[index * 8u + 2u]);
    let bmax = vec3f(rt_aabbs[index * 8u + 3u], rt_aabbs[index * 8u + 4u], rt_aabbs[index * 8u + 5u]);
    let org = vec3i(floor(bmin / 8.0)) * 8;
    let t0 = (bmin - o) * inv;
    let t1 = (bmax - o) * inv;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    let enter = max(max(tn.x, tn.y), tn.z);
    let te = max(enter, 0.0);
    let tx = min(min(min(tf.x, tf.y), tf.z), t_hi);
    if (te > tx) { return r; }

    let lo = vec3i(bmin);
    let hi = vec3i(bmax) - vec3i(1);
    var cell = clamp(vec3i(floor(o + d * te)), lo, hi);
    let step = vec3i(select(vec3f(-1.0), vec3f(1.0), d > vec3f(0.0)));
    let next = vec3f(cell + select(vec3i(0), vec3i(1), step > vec3i(0)));
    var t_max = (next - o) * inv;
    var t_cur = te;
    // The face the ray entered the box through; -1 when it starts inside.
    var axis = -1;
    if (enter > 0.0) {
        axis = select(select(2, 1, tn.y >= tn.z), 0, tn.x >= tn.y && tn.x >= tn.z);
    }
    let base = index * 16u;
    for (var i = 0; i < RT_CHUNK_STEPS; i++) {
        if (rt_bit(base, cell - org)) {
            let m = rt_material(cell);
            if (stops(m, skip_hidden)) {
                r.found = true;
                r.t = t_cur;
                r.cell = cell;
                r.axis = axis;
                r.mat = m;
                r.lod = i32(rt_aabbs[index * 8u + 6u]);
                return r;
            }
        }
        if (t_max.x <= t_max.y && t_max.x <= t_max.z) {
            t_cur = t_max.x; cell.x += step.x; t_max.x += abs(inv.x); axis = 0;
        } else if (t_max.y <= t_max.z) {
            t_cur = t_max.y; cell.y += step.y; t_max.y += abs(inv.y); axis = 1;
        } else {
            t_cur = t_max.z; cell.z += step.z; t_max.z += abs(inv.z); axis = 2;
        }
        if (t_cur > tx || any(cell < lo) || any(cell > hi)) { break; }
    }
    return r;
}

// First voxel along the ray up to `tmax`. `first_only` stops at the first confirmed hit, which
// is all a shadow ray needs.
fn rt_trace(ro: vec3f, rd_in: vec3f, tmax: f32, skip_hidden: bool, first_only: bool) -> RtResult {
    let rd = safe_dir(rd_in);
    let inv = 1.0 / rd;
    var best: RtResult;
    best.found = false;
    best.t = tmax;
    best.axis = -1;
    best.lod = 1;
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_tlas, RayDesc(0u, 0xFFu, 0.0, tmax, ro, rd));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (c.kind != RAY_QUERY_INTERSECTION_AABB) { continue; }
        let h = rt_chunk(ro, rd, inv, c.instance_custom_data + c.primitive_index, best.t, skip_hidden);
        // Copied out first: naga rejects reusing a value first evaluated inside the && operand.
        let found = h.found;
        let t = h.t;
        if (found && t < best.t) {
            best = h;
            rayQueryGenerateIntersection(&rq, t);
            if (first_only) { break; }
        }
    }
    return best;
}

fn rt_store(gid: vec3u, found: bool, t: f32, cell: vec3i, axis: i32, mat: u32, lod: i32) {
    var h: RtHit;
    h.t = t;
    h.tags = 0u;
    h.cell_lo = 0u;
    h.cell_hi = 0u;
    if (found) {
        h.tags = mat | (u32(axis + 1) << 8u) | (u32(lod) << 10u);
        let packed = rt_pack_cell(cell);
        h.cell_lo = packed.x;
        h.cell_hi = packed.y;
    }
    rt_hits[gid.y * rt_size.x + gid.x] = h;
}

@compute @workgroup_size(8, 8)
fn rt_primary(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let ro = frame.cam_pos.xyz;
    let rd = pixel_ray(vec2f(gid.xy) + 0.5);
    // Hybrid: hardware rays reach as far as exact voxels are drawn; the far field takes over there.
    let reach = select(1e6, EXACT_DETAIL_LIMIT / max(pixel_angle(), 1e-7), rt_hybrid());
    let r = rt_trace(ro, rd, reach, true, false);
    if (rt_hybrid()) {
        // The DDA covers the regions without explicit voxels, up to the hardware hit.
        let rt_found = r.found;
        let rt_t = r.t;
        let far = trace(ro, rd, select(1e6, rt_t, rt_found), MAX_STEPS, 0.0, true, true);
        let far_hit = far.hit;
        let far_t = far.t;
        let nearer = !rt_found || far_t < rt_t;
        if (far_hit && nearer) {
            rt_store(gid, true, far_t, far.cell, far.axis, far.mat, far.lod);
            return;
        }
    }
    rt_store(gid, r.found, r.t, r.cell, r.axis, r.mat, r.lod);
}

// The same stage with the software DDA: it fills the identical G-buffer, so the two tracers can
// be timed and compared with everything else equal.
@compute @workgroup_size(8, 8)
fn dda_primary(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let h = world_hit(vec2f(gid.xy) + 0.5);
    rt_store(gid, h.hit, h.t, h.cell, h.axis, h.mat, h.lod);
}

// A pixel's sun ray: where it starts, or why there is none.
struct ShadowJob {
    // 0: no G-buffer hit (lit), 1: facing away from the sun (dark), 2: trace the ray.
    kind: u32,
    surface: vec3f,
    start: vec3f,
    t: f32,
};

fn shadow_job(gid: vec3u) -> ShadowJob {
    var job: ShadowJob;
    let g = rt_hits[gid.y * rt_size.x + gid.x];
    if (!rt_is_hit(g)) {
        job.kind = 0u;
        return job;
    }
    let rd = pixel_ray(vec2f(gid.xy) + 0.5);
    let hit = rt_unpack(g);
    let p = frame.cam_pos.xyz + rd * hit.t;
    // A ray that starts inside a voxel has no entry face; shade_hit uses the Y axis then.
    var axis = hit.axis;
    if (axis < 0) { axis = 1; }
    let n = vec3f(axis_vec(axis)) * select(1.0, -1.0, rd[axis] > 0.0);
    let natural = materials[hit.mat].w < -0.5;
    // The same shading normal as shade_hit, so far smooth terrain does not shadow itself.
    let footprint = hit.t * pixel_angle();
    let ns = hit_shading_normal(hit, p, n, footprint, natural);
    let setup = hit_shadow_setup(p, n, ns, footprint, natural);
    job.kind = select(1u, 2u, setup.needed);
    job.surface = setup.surface;
    job.start = setup.start;
    job.t = hit.t;
    return job;
}

// Stores the sun visibility of a pixel (8 bits) in its G-buffer record.
fn rt_store_shadow(gid: vec3u, shadow: f32) {
    let i = gid.y * rt_size.x + gid.x;
    let tags = rt_hits[i].tags & ~RT_SHADOW_MASK;
    rt_hits[i].tags = tags | (u32(clamp(shadow, 0.0, 1.0) * 255.0 + 0.5) << RT_SHADOW_SHIFT);
}

// Sun elevation (sine, over the local horizon) above which far terrain cannot reach the ray:
// the DDA over the far field is skipped there, it is most of the shadow pass cost.
const RT_FAR_SHADOW_MAX_SIN: f32 = 0.3;

fn rt_far_shadow_possible(surface: vec3f) -> bool {
    let up = normalize(surface - frame.world.xyz);
    return dot(up, frame.sun_dir.xyz) < RT_FAR_SHADOW_MAX_SIN;
}

// Sun visibility from the hardware-traced hit.
@compute @workgroup_size(8, 8)
fn rt_shadow(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let job = shadow_job(gid);
    var shadow = select(0.0, 1.0, job.kind == 0u);
    if (job.kind == 2u) {
        shadow = 1.0;
        if (frame.params.w >= 0.0) {
            let model = model_shadow_visibility(job.surface);
            if (model <= 0.0) {
                shadow = 0.0;
            } else {
                let r = rt_trace(job.start, frame.sun_dir.xyz, frame.lod_distances.w, hulls_hidden(), true);
                shadow = model * select(1.0, 0.0, r.found);
                // Far terrain and coarse proxies shade the near ground too; only the DDA knows them.
                if (rt_hybrid() && shadow > 0.0 && rt_far_shadow_possible(job.surface)) {
                    shadow = min(shadow, sun_shadow_surface(job.surface, job.start, job.t));
                }
            }
        }
    }
    rt_store_shadow(gid, shadow);
}

// Sun visibility with the DDA, as shade_hit computes it without a G-buffer.
@compute @workgroup_size(8, 8)
fn dda_shadow(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let job = shadow_job(gid);
    var shadow = select(0.0, 1.0, job.kind == 0u);
    if (job.kind == 2u) {
        shadow = sun_shadow_surface(job.surface, job.start, job.t);
    }
    rt_store_shadow(gid, shadow);
}
