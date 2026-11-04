// Trace and shadow passes of the ray tracing path. One AABB per non-empty 8Р’С– chunk sits in a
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

fn rt_store(gid: vec3u, found: bool, t: f32, cell: vec3i, axis: i32, mat: u32, lod: i32) {
    normal_pixel_touch(gid.xy);
    var h: RtHit;
    h.t = t;
    h.tags = 0u;
    h.cell_lo = 0u;
    h.cell_hi = 0u;
    h.shading_normal = 0u;
    if (found) {
        h.tags = mat | (u32(axis + 1) << 8u) | (u32(lod) << 10u);
        let packed = rt_pack_cell(cell);
        h.cell_lo = packed.x;
        h.cell_hi = packed.y;
        let rd = pixel_ray(vec2f(gid.xy)+0.5);
        let p = frame.cam_pos.xyz+rd*t;
        let face_axis = max(axis,0);
        // Match shade_hit's no-entry-face fallback exactly.
        let a = select(face_axis,1,axis<0);
        let n = vec3f(axis_vec(a))*select(1.0,-1.0,rd[a]>0.0);
        let hit = rt_unpack(h);
        h.shading_normal = pack_shading_normal(hit_shading_normal(hit,p,n,t*pixel_angle(),materials[mat].w < -0.5));
    }
    rt_hits[gid.y * rt_size.x + gid.x] = h;
}

@compute @workgroup_size(8, 8)
fn rt_primary(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let h = world_hit(vec2f(gid.xy) + 0.5);
    rt_store(gid, h.hit, h.t, h.cell, h.axis, h.mat, h.lod);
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
    let ns = unpack_shading_normal(g.shading_normal);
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

// Sun visibility from the hardware-traced hit.
@compute @workgroup_size(8, 8)
fn rt_shadow(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rt_size.xy)) { return; }
    let job = shadow_job(gid);
    var shadow = select(0.0, 1.0, job.kind == 0u);
    if (job.kind == 2u) {
        shadow = sun_shadow_surface(job.surface, job.start, job.t);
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
