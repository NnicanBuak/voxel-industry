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
    let n_local = vec3f(axis_vec(i32(axis))) * sign;

    let local = unit * inst.half;
    let world = inst.center + quat_rotate(inst.rotation, local);
    var out: ObjectOut;
    out.pos = frame.view_proj * vec4f(world - frame.cam_pos.xyz, 1.0);
    out.world = world;
    out.normal = quat_rotate(inst.rotation, n_local);
    out.local = local + inst.half;
    out.local_axis = axis;
    out.material = inst.material & 255u;
    out.block = inst.block;
    out.bary = triangle_bary(corner);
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

@fragment
fn fs_object_fast(in: ObjectOut) -> @location(0) vec4f {
    if (normals_debug()) { return normal_color(in.normal); }
    let mat = materials[in.material];
    var col = mat.rgb * lighting(in.world, normalize(in.normal), sun_sky_access(in.world), 0.9);
    if (mat.w > 0.5 && mat.w < 1.5) { col += mat.rgb * 1.2; }
    return vec4f(col, 1.0);
}

fn shade_object(in: ObjectOut, pixel: vec2f) -> SurfaceShade {
    let mat = materials[in.material];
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
    return surface_buffer(shade_object(in, in.pos.xy), in.material, 1u, in.local_axis, false, in.pos.z);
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
