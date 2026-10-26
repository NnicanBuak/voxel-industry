struct CameraCull {
    planes: array<vec4f,6>, position: vec4f, toward_camera: vec4f, counts: vec4u,
};
struct Indirect {
    vertex_count: u32, instance_count: atomic<u32>, first_vertex: u32, first_instance: u32,
    frustum_faces: atomic<u32>, frustum_regions: atomic<u32>, reserved0: u32, reserved1: u32,
};
@group(0) @binding(0) var<storage, read> faces: array<PackedFace>;
@group(0) @binding(1) var<storage, read> regions: array<RegionMeta>;
@group(0) @binding(2) var<storage, read_write> visible_faces: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: Indirect;
@group(0) @binding(4) var<uniform> camera: CameraCull;
var<workgroup> region_visible: u32;
var<workgroup> batch_count: atomic<u32>;
var<workgroup> batch_base: u32;

@compute @workgroup_size(1)
fn reset() {
    args.vertex_count = 6u; atomicStore(&args.instance_count, 0u);
    args.first_vertex = 0u; args.first_instance = 0u;
    atomicStore(&args.frustum_faces, 0u); atomicStore(&args.frustum_regions, 0u);
    args.reserved0 = 0u; args.reserved1 = 0u;
}

@compute @workgroup_size(64)
fn cull(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let region_id = group.x + group.y * camera.counts.y;
    if (region_id >= camera.counts.x) { return; }
    let region = regions[region_id];
    if (lane == 0u) {
        region_visible = select(0u, 1u, region.range.w != 0u && region.range.y != 0u);
        if (camera.counts.z == 0u) {
            // Test the AABB before reading ANY face. View/frustum are camera-relative.
            let low = vec3f(region.origin.xyz) - camera.position.xyz;
            let high = low + 32.0;
            for (var i = 0u; i < 6u; i++) {
                let plane = camera.planes[i];
                let vertex = select(low, high, plane.xyz >= vec3f(0.0));
                if (dot(plane.xyz, vertex) + plane.w < -camera.toward_camera.w) { region_visible = 0u; }
            }
        }
        if (region_visible != 0u) {
            atomicAdd(&args.frustum_faces, region.range.y);
            atomicAdd(&args.frustum_regions, 1u);
        }
    }
    workgroupBarrier();
    // This condition is uniform for the entire workgroup.
    if (region_visible == 0u) { return; }
    for (var first = 0u; first < region.range.y; first += 64u) {
        if (lane == 0u) { atomicStore(&batch_count, 0u); }
        workgroupBarrier();
        let local_id = first + lane;
        var keep = local_id < region.range.y;
        var face_id = 0u;
        if (keep) {
            face_id = region.range.x + local_id;
            let face = faces[face_id];
            let normal = face_normal((face.word0 >> 25u) & 7u);
            let relative_plane = (vec3f(region.origin.xyz) - camera.position.xyz) + face_base(face);
            var facing = dot(normal, -relative_plane);
            if (camera.position.w != 0.0) { facing = dot(normal, camera.toward_camera.xyz); }
            if (camera.counts.z == 0u && facing < -camera.toward_camera.w) { keep = false; }
        }
        var output_lane = 0u;
        if (keep) { output_lane = atomicAdd(&batch_count, 1u); }
        workgroupBarrier();
        if (lane == 0u) { batch_base = atomicAdd(&args.instance_count, atomicLoad(&batch_count)); }
        workgroupBarrier();
        // The ID buffer has at least the capacity of the face arena, and every live face
        // belongs to exactly one active region. No atomic overflow or unwritten draw IDs.
        if (keep) { visible_faces[batch_base + output_lane] = face_id; }
        workgroupBarrier();
    }
}
