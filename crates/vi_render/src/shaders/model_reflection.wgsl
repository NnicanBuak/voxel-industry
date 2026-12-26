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

fn model_reflection_radiance(ro: vec3f, rd: vec3f, t_base: f32) -> vec3f {
    let header = model_reflection_bvh[0].a;
    // Do not show the voxel world through omitted geometry when the scene exceeds the budget.
    if (header.y < 0.5) { return vec3f(0.0); }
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
    // With no triangle, best is the original reflection reach. Share the voxel
    // traversal and its shadow ray across both cases, retaining triangle tie priority.
    let hit = trace(ro, rd, best, i32(f32(REFLECTION_STEPS) * scale), t_base, hulls_hidden(), false);
    if (hit.hit && (best_index == 0u || hit.t < best)) {
        return reflection_voxel_radiance(ro, rd, t_base, hit);
    }
    if (best_index == 0u) { return sky(rd) * sky_miss_scale(ro); }
    let rec = model_reflection_bvh[best_index];
    if (rec.emission.w > 0.5) { return rec.base.rgb; }
    let pos = ro+rd*best;
    var n = model_unit_or(cross(rec.b.xyz-rec.a.xyz,rec.c.xyz-rec.a.xyz),
        model_unit_or(-rd, vec3f(0.0,1.0,0.0)));
    n *= select(-1.0,1.0,dot(n,-rd)>=0.0);
    let surface = pos+n*0.05;
    let shadow = sun_shadow_surface_object(surface,pos+n*0.35,t_base+best);
    return rec.base.rgb * lighting_with(pos,n,shadow,1.0,1.0) + rec.emission.rgb;
}
