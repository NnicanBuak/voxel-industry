enable wgpu_ray_query;

// Probe tracer: first solid voxel along each ray through the region TLAS, for the startup self-test
// and the GPU tests.
@group(0) @binding(0) var acc: acceleration_structure;
@group(0) @binding(1) var<storage, read> aabbs: array<f32>;
@group(0) @binding(2) var<storage, read> masks: array<u32>;
@group(0) @binding(3) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hits: array<vec4<i32>>;

struct ChunkHit {
    hit: bool,
    t: f32,
    cell: vec3<i32>,
}

fn bit_set(base: u32, local: vec3<i32>) -> bool {
    let i = u32(local.x + local.y * 8 + local.z * 64);
    return ((masks[base + (i >> 5u)] >> (i & 31u)) & 1u) != 0u;
}

fn trace_chunk(o: vec3<f32>, d: vec3<f32>, idx: u32, t_hi: f32) -> ChunkHit {
    var r: ChunkHit;
    r.hit = false;
    let bmin = vec3<f32>(aabbs[idx * 8u], aabbs[idx * 8u + 1u], aabbs[idx * 8u + 2u]);
    let bmax = vec3<f32>(aabbs[idx * 8u + 3u], aabbs[idx * 8u + 4u], aabbs[idx * 8u + 5u]);
    let org = vec3<i32>(floor(bmin / 8.0)) * 8;
    let inv = 1.0 / d;
    let t0 = (bmin - o) * inv;
    let t1 = (bmax - o) * inv;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    let te = max(max(max(tn.x, tn.y), tn.z), 0.0);
    let tx = min(min(min(tf.x, tf.y), tf.z), t_hi);
    if te > tx {
        return r;
    }
    let ibmin = vec3<i32>(bmin);
    let ibmax = vec3<i32>(bmax) - vec3<i32>(1);
    var cell = clamp(vec3<i32>(floor(o + d * te)), ibmin, ibmax);
    let step = vec3<i32>(select(vec3<f32>(-1.0), vec3<f32>(1.0), d > vec3<f32>(0.0)));
    let nxt = vec3<f32>(cell + select(vec3<i32>(0), vec3<i32>(1), step > vec3<i32>(0)));
    var t_max = (nxt - o) * inv;
    var t_cur = te;
    for (var i = 0; i < 28; i++) {
        if bit_set(idx * 16u, cell - org) {
            r.hit = true;
            r.t = t_cur;
            r.cell = cell;
            return r;
        }
        if t_max.x <= t_max.y && t_max.x <= t_max.z {
            t_cur = t_max.x; cell.x += step.x; t_max.x += abs(inv.x);
        } else if t_max.y <= t_max.z {
            t_cur = t_max.y; cell.y += step.y; t_max.y += abs(inv.y);
        } else {
            t_cur = t_max.z; cell.z += step.z; t_max.z += abs(inv.z);
        }
        if t_cur > tx { break; }
        if any(cell < ibmin) || any(cell > ibmax) { break; }
    }
    return r;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&hits) { return; }
    let o = rays[gid.x * 2u].xyz;
    var d = rays[gid.x * 2u + 1u].xyz;
    d = select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    var rq: ray_query;
    rayQueryInitialize(&rq, acc, RayDesc(0u, 0xFFu, 0.0, 1.0e6, o, d));
    var best = 1.0e30;
    var best_cell = vec3<i32>(0);
    var found = 0;
    while rayQueryProceed(&rq) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if c.kind == RAY_QUERY_INTERSECTION_AABB {
            let h = trace_chunk(o, d, c.instance_custom_data + c.primitive_index, best);
            let ht = h.t;
            let hc = h.cell;
            let hit = h.hit;
            if hit && ht < best {
                best = ht;
                best_cell = hc;
                found = 1;
                rayQueryGenerateIntersection(&rq, ht);
            }
        }
    }
    hits[gid.x] = vec4<i32>(best_cell, found);
}
