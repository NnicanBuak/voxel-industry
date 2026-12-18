// Standard software traversal, decoupled from ray-query and acceleration structures.
// A pixel keeps full-precision shading normal and sun visibility. Material/LOD/cell
// are packed identically to the hardware G-buffer.
@group(1) @binding(0) var<storage, read_write> dda_hits: array<DdaHit>;
@group(1) @binding(1) var<uniform> dda_size: vec4u;
@group(1) @binding(2) var<storage, read_write> dda_reflections: array<vec4f>;

@compute @workgroup_size(8, 8)
fn dda_primary(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= dda_size.xy)) { return; }
    normal_pixel_touch(gid.xy);
    let pos = vec2f(gid.xy) + 0.5;
    let hit = world_hit(pos);
    var g: DdaHit;
    g.t = hit.t;
    g.shadow = 1.0;
    if (hit.hit) {
        g.tags = hit.mat | (u32(hit.axis + 1) << 8u) | (u32(hit.lod) << 10u);
        let packed = rt_pack_cell(hit.cell);
        g.cell_lo = packed.x;
        g.cell_hi = packed.y;
        let rd = primary_ray(pos);
        let p = frame.cam_pos.xyz + rd * hit.t;
        let axis = select(hit.axis, 1, hit.axis < 0);
        let n = vec3f(axis_vec(axis)) * select(1.0, -1.0, rd[axis] > 0.0);
        let ns = hit_shading_normal(hit, p, n, hit.t * pixel_angle(), materials[hit.mat].w < -0.5);
        g.nx = ns.x;
        g.ny = ns.y;
        g.nz = ns.z;
        request_detail(hit.cell, hit.t);
    }
    dda_hits[gid.y * dda_size.x + gid.x] = g;
}

@compute @workgroup_size(8, 8)
fn dda_sun(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= dda_size.xy)) { return; }
    let i = gid.y * dda_size.x + gid.x;
    let g = dda_hits[i];
    let hit = dda_unpack(g);
    if (!hit.hit) { return; }
    let rd = primary_ray(vec2f(gid.xy) + 0.5);
    let p = frame.cam_pos.xyz + rd * hit.t;
    let axis = select(hit.axis, 1, hit.axis < 0);
    let n = vec3f(axis_vec(axis)) * select(1.0, -1.0, rd[axis] > 0.0);
    let setup = hit_shadow_setup(p, n, dda_normal(g), hit.t * pixel_angle(), materials[hit.mat].w < -0.5,
        procedural_shell_sky_receiver(hit, p));
    var shadow = 0.0;
    if (setup.needed) { shadow = sun_shadow_setup(setup, hit.t); }
    dda_hits[i].shadow = shadow;
}

// Trace only the secondary rays that the detailed ice material will actually use.
// The material pass still calculates its original scattering, Fresnel and final colour.
@compute @workgroup_size(8, 8)
fn dda_reflect(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= dda_size.xy)) { return; }
    let i = gid.y * dda_size.x + gid.x;
    let hit = dda_unpack(dda_hits[i]);
    if (!hit.hit || hit.lod != 1 || flat_shading() || !material_detail()
        || material_look(materials[hit.mat].w) != LOOK_ICE
        || 1.0 - smoothstep(0.25, 0.7, hit.t * pixel_angle()) <= 0.0) { return; }
    let ns = dda_normal(dda_hits[i]);
    let rd = primary_ray(vec2f(gid.xy) + 0.5);
    let p = frame.cam_pos.xyz + rd * hit.t;
    let cosv = clamp(dot(-rd, ns), 0.0, 1.0);
    let mirror = reflect(rd, ns);
    let trace_mirror = 0.03 + 0.97 * pow(1.0 - cosv, 5.0) > 0.07;
    // The exit point depends only on geometry, not the illumination used by the volume march.
    let dir = normalize(refract(rd, ns, 0.76) + rd * 0.001);
    var trace_exit = false;
    var exit_origin = p;
    var exit_distance = hit.t;
    for (var j = 0; j < ICE_STEPS; j++) {
        let q = p + dir * (0.05 + (f32(j) + 0.5) * ICE_STEP);
        let m = voxel_at(vec3i(floor(q)));
        if (m != hit.mat) {
            trace_exit = m == 0u;
            exit_origin = q;
            exit_distance = hit.t + f32(j) * ICE_STEP;
            break;
        }
    }
    var a = vec3f(0.0);
    var b = vec3f(0.0);
    for (var j = 0u; j < u32(trace_exit) + u32(trace_mirror); j++) {
        let exit_ray = trace_exit && j == 0u;
        let origin = select(p + ns * 0.35, exit_origin, exit_ray);
        let direction = select(mirror, rd, exit_ray);
        let distance = select(hit.t, exit_distance, exit_ray);
        let radiance = reflection_radiance(origin, direction, distance);
        if (exit_ray) { a = radiance; } else { b = radiance; }
    }
    dda_reflections[i * 2u] = vec4f(a, 0.0);
    dda_reflections[i * 2u + 1u] = vec4f(b, 0.0);
}
