// A candidate describes the entire spatial region, never tight exact-voxel bounds:
// aggregated LOD cells can extend beyond fine occupied voxels. Geometry lives in group 0.
var exit_vox = start.vox;
var exit_axis = start.axis;
let cc = start.vox >> vec3u(5u);
let exit_t = advance(ro, rd, inv, cc * 32, 32, &exit_vox, &exit_axis);
let region_end = min(t_end, exit_t);
if (region_end > start.t) {
    var query: ray_query;
    rayQueryInitialize(&query, rt_tlas, RayDesc(0u, 0xFFu, max(start.t, 0.0), region_end, ro, rd));
    while (rayQueryProceed(&query)) {
        let candidate = rayQueryGetCandidateIntersection(&query);
        if (candidate.kind != RAY_QUERY_INTERSECTION_AABB) { continue; }
        let index = candidate.instance_custom_data + candidate.primitive_index;
        let base = index * 8u;
        let lo = vec3i(vec3f(rt_aabbs[base], rt_aabbs[base + 1u], rt_aabbs[base + 2u]));
        if (all((lo >> vec3u(5u)) == cc)) {
            rayQueryTerminate(&query);
            return trace_resident(ro, rd, inv, cell, t_end, max_steps, t_base, skip_hidden, resident_far, start);
        }
    }
}
// A newly resident region can precede its queued BLAS build. Only its unvisited
// interval falls back; stale bounds never supply stale materials or skip geometry.
// When every queued update has been built, a missing candidate proves this interval empty.
if (region_end > start.t && frame.lod_distances.z > 0.5) {
    var result = start;
    result.t = exit_t;
    result.vox = exit_vox;
    result.axis = exit_axis;
    result.seeking_air = false;
    result.steps++;
    return result;
}
