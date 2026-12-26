// Exact posed triangle visibility for reflections on glTF surfaces.
struct ModelReflectionRecord {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    emission: vec4f,
    plane: vec4f,
};
@group(3) @binding(0) var<storage, read> model_reflection_bvh: array<ModelReflectionRecord>;

fn model_reflection_box(ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f, limit: f32) -> bool {
    var near = 0.0;
    var far = limit;
    for (var k = 0u; k < 3u; k += 1u) {
        if (abs(rd[k]) < 1e-8) {
            if (ro[k] < lo[k] || ro[k] > hi[k]) { return false; }
        } else {
            let a = (lo[k] - ro[k]) / rd[k];
            let b = (hi[k] - ro[k]) / rd[k];
            near = max(near, min(a,b));
            far = min(far, max(a,b));
            if (far < near) { return false; }
        }
    }
    return true;
}

fn model_reflection_triangle(ro: vec3f, rd: vec3f, tri: ModelReflectionRecord, limit: f32) -> f32 {
    let edge1 = tri.b.xyz - tri.a.xyz;
    let edge2 = tri.c.xyz - tri.a.xyz;
    let p = cross(rd, edge2);
    let det = dot(edge1, p);
    // A non-finite or collapsed triangle cannot produce a valid hit.
    if (!(abs(det) >= 1e-9 && abs(det) < 3.0e38)) { return limit; }
    let v = ro - tri.a.xyz;
    let u = dot(v,p) / det;
    if (!(u >= 0.0 && u <= 1.0)) { return limit; }
    let q = cross(v,edge1);
    let w = dot(rd,q) / det;
    if (!(w >= 0.0 && u+w <= 1.0)) { return limit; }
    let t = dot(edge2,q) / det;
    if (!(t > 0.001 && t < limit)) { return limit; }
    // Construction holograms above the solid scan plane do not occlude.
    if (floor(dot(ro+rd*t,tri.plane.xyz)-tri.plane.w) >= tri.c.w) { return limit; }
    return t;
}

fn model_reflection_candidate(ro: vec3f, rd: vec3f) -> ModelMirror {
    let header = model_reflection_bvh[0].a;
    // Do not show the voxel world through omitted geometry when the scene exceeds the budget.
    if (header.y < 0.5) { return ModelMirror(); }
    let scale = select(0.5, select(1.0, 1.5, frame.helmet.z >= 3.0), frame.helmet.z >= 2.0);
    let reach = min(frame.lod_distances.w, REFLECTION_REACH * scale);
    var best = reach;
    var index = 1u;
    var best_index = 0u;
    let count = min(u32(header.x), arrayLength(&model_reflection_bvh));
    loop {
        if (index >= count) { break; }
        let rec = model_reflection_bvh[index];
        if (rec.a.w < 0.5) {
            if (!model_reflection_box(ro,rd,rec.a.xyz,rec.b.xyz,best)) {
                index = max(index+1u,u32(rec.b.w));
                continue;
            }
        } else {
            let t = model_reflection_triangle(ro,rd,rec,best);
            if (t < best) { best = t; best_index = index; }
        }
        index += 1u;
    }
    var candidate: ModelMirror;
    candidate.enabled = true;
    candidate.limit = best;
    candidate.steps = i32(f32(REFLECTION_STEPS) * scale);
    if (best_index == 0u) { return candidate; }
    let rec = model_reflection_bvh[best_index];
    candidate.triangle = true;
    candidate.unlit = rec.emission.w > 0.5;
    candidate.base = rec.base.rgb;
    candidate.emission = rec.emission.rgb;
    let n = model_unit_or(cross(rec.b.xyz-rec.a.xyz,rec.c.xyz-rec.a.xyz),
        model_unit_or(-rd, vec3f(0.0,1.0,0.0)));
    candidate.normal = n * select(-1.0, 1.0, dot(n,-rd) >= 0.0);
    return candidate;
}
