// Voxel world pass: raymarches the planet into the HDR target and writes reversed-Z depth so
// rasterized buildings composite against it. Building hulls are skipped by primary rays.
// Progressive mode traces one pixel per block each frame into a compact target, merges
// it into a persistent history and fills the scene targets from that; a still camera
// converges to the full image after blockР’Р† frames.

struct WorldOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
};

// One shaded primary ray; `hit` false lets the sky show through.
struct SampleWorldOut {
    @location(0) color: vec4f,
    @location(1) aux: vec2f,
    @builtin(frag_depth) depth: f32,
};

struct WorldShade {
    hit: bool,
    color: vec4f,
    depth: f32,
    normal: vec3f,
    ao: f32,
    emission: vec3f,
    // Surface colour before lighting; the G-buffer GI pass multiplies its irradiance by it.
    albedo: vec3f,
};

// Progressive history: shaded colour, and reversed-Z depth (0 = sky) with the view stamp.
struct HistoryOut {
    @location(0) color: vec4f,
    @location(1) aux: vec2f,
};

// Group 1 of the progressive passes: the merge pass reads this frame's compact samples,
// the fill pass the full-resolution history.
@group(1) @binding(0) var progressive_color: texture_2d<f32>;
@group(1) @binding(1) var progressive_aux: texture_2d<f32>;

// Keep the background independent of the volume traversal and its register pressure.
@fragment
fn fs_sky(in: FullscreenOut) -> WorldOut {
    var out: WorldOut;
    out.color = vec4f(sky(primary_ray(in.pos.xy)), 1.0);
    if (normals_debug()) { out.color = vec4f(0.0,0.0,0.0,1.0); }
    out.depth = 0.0;
    return out;
}

// Ray cost debug view: green = exact voxels, blue = coarse far field, red = the ray hit nothing.
// Brightness grows with log2 of the ray's traversal iterations: dark = 1, full = 512 or more.
fn ray_cost_color(hit: Hit) -> vec3f {
    let level = clamp(log2(f32(hit.steps) + 1.0) / 9.0, 0.0, 1.0);
    var c = vec3f(1.0, 0.08, 0.08);
    if (hit.hit) { c = select(vec3f(0.15, 0.3, 1.0), vec3f(0.08, 1.0, 0.15), hit.lod < 16); }
    // Rasterized near hits skip traversal entirely.
    if (hit.hit && hit.steps == 0) { return vec3f(0.0, 0.35, 0.45); }
    // Stays below the bright end of the tone curve, so step counts remain distinguishable.
    return c * (0.04 + 0.9 * level * level);
}

// Debug colour of the traversal node a ray stopped in, by edge length: 1 green, 2 cyan, 4 yellow,
// 8 orange, 16 red, 32 magenta; analytic surface blue.
fn tree_color(size: i32) -> vec3f {
    let colors = array<vec3f, 6>(vec3f(0.1, 0.85, 0.2), vec3f(0.1, 0.8, 0.95), vec3f(0.95, 0.85, 0.1),
        vec3f(1.0, 0.5, 0.05), vec3f(0.95, 0.15, 0.1), vec3f(0.85, 0.2, 0.9));
    return colors[clamp(i32(round(log2(f32(size)))), 0, 5)];
}

// Edge of the largest aligned uniform block (4, 2 or 1) around voxel `cell` of a dense brick.
// Dense bricks store every voxel, so generated 2³/4³ blocks are no tree nodes; this shows them.
fn dense_block_size(slot: u32, cell: vec3i) -> i32 {
    let local = cell & vec3i(7);
    let m = brick_voxel(slot, local);
    let b4 = local & vec3i(-4);
    var same4 = true;
    for (var i = 0; i < 64; i++) {
        if (brick_voxel(slot, b4 + vec3i(i & 3, (i >> 2) & 3, i >> 4)) != m) { same4 = false; break; }
    }
    if (same4) { return 4; }
    let b2 = local & vec3i(-2);
    for (var i = 0; i < 8; i++) {
        if (brick_voxel(slot, b2 + vec3i(i & 1, (i >> 1) & 1, i >> 2)) != m) { return 1; }
    }
    return 2;
}

// Traversal tree and residency views. The tree view outlines the node (cell) the ray stopped
// in and every region border, so the hierarchy depth is visible in place.
fn structure_color(hit: Hit, rd: vec3f) -> vec3f {
    if (!hit.hit) { return vec3f(0.02, 0.02, 0.03); }
    let p = frame.cam_pos.xyz + rd * hit.t;
    let e = chunk_entry(hit.cell >> vec3u(5u));
    var color = vec3f(0.5);
    var size = 1;
    if (structure_mode() == 1u) {
        if (hit.lod >= 16 && hit.lod < 32) {
            size = 1 << u32(hit.lod - 16);
            color = vec3f(0.2, 0.45, 1.0);
        } else if (hit.lod >= 32) {
            size = 1 << u32(hit.lod - 32);
            color = tree_color(size);
        } else if ((e & UNIFORM_FLAG) != 0u) {
            size = 32;
            color = tree_color(size);
        } else if (e != PROCEDURAL_FLAG) {
            let chunk = region_chunk(e, hit.cell);
            let uniform = (chunk.word & UNIFORM_FLAG) != 0u;
            size = select(1, chunk.size, uniform);
            if (!uniform && !hashdag_enabled()) { size = dense_block_size(chunk.word, hit.cell); }
            color = tree_color(size);
        }
    } else {
        // Residency: exact green, far tier / coarse orange, 32Р’С– fallback magenta, analytic blue.
        // Bright with a level-1 page, dim without; HashDAG tints by root so shared roots match.
        if (e == PROCEDURAL_FLAG) {
            color = vec3f(0.2, 0.45, 1.0);
        } else if ((e & UNIFORM_FLAG) != 0u) {
            color = select(vec3f(0.6), vec3f(0.9, 0.2, 0.9), (e & COARSE_FLAG) != 0u);
        } else {
            color = select(vec3f(0.15, 0.9, 0.25), vec3f(1.0, 0.55, 0.1), (e & COARSE_FLAG) != 0u);
            let slot = lod_slot(e);
            if (tables[slot * LOD_TABLE_WORDS + LOD_HEADER] == NO_LOD_PAGE) { color *= 0.5; }
            if (hashdag_enabled() && (e & COARSE_FLAG) == 0u) {
                let root = tables[(e & NODE_MASK) * LOD_TABLE_WORDS];
                let h = vec3f(pcg3(vec3u(root, 7u, 11u))) / 4294967296.0;
                color = mix(color, h, 0.45);
            }
        }
        size = 32;
    }
    // Outline the node and the region on the two axes along the face.
    let n = select(vec3f(0.0), vec3f(axis_vec(hit.axis)), hit.axis >= 0);
    let local = p - floor(p / f32(size)) * f32(size);
    let edge = min(local, f32(size) - local);
    let region = min(p - floor(p / 32.0) * 32.0, 32.0 - (p - floor(p / 32.0) * 32.0));
    let width = max(hit.t * pixel_angle() * 1.2, 0.03);
    var line = 1.0;
    var border = false;
    for (var a = 0; a < 3; a++) {
        if (abs(n[a]) > 0.5) { continue; }
        if (edge[a] < width) { line = 0.35; }
        if (region[a] < width * 1.5) { border = true; }
    }
    let shade = 0.6 + 0.4 * abs(dot(n, normalize(vec3f(0.4, 0.8, 0.45))));
    if (border) { return vec3f(1.0); }
    return color * shade * line;
}

const DEBUG_SURFACE_GRID: u32 = 32u;

// The G-buffer path computes sun visibility in its own pass; shade_hit then reads it from
// `shadow_in` instead of tracing.
override SHADOW_FROM_BUFFER: bool = false;
var<private> shadow_in: f32 = 1.0;

// Where the sun ray of a hit starts. `needed` is false for faces turned away from the sun: they
// stay unlit without a ray.
struct ShadowSetup {
    needed: bool,
    surface: vec3f,
    sky_receiver: vec4f,
    start: vec3f,
    // The true hit position anchors the Smooth stencil in the plane perpendicular to the sun.
    point: vec3f,
    natural: bool,
};

fn terrain_sun_uses_shading_normal(natural: bool) -> bool {
    return natural && !exact_voxels() && !flat_shading() && normals_enabled();
}

fn hit_shadow_setup(p: vec3f, n: vec3f, ns: vec3f, footprint: f32, natural: bool, sky_receiver: vec4f) -> ShadowSetup {
    var s: ShadowSetup;
    // Terrain uses the same normal for the solar terminator and the lighting lobe.
    // Gating it by the cube face would light every tread and cut out every riser.
    s.needed = (terrain_sun_uses_shading_normal(natural) || dot(n, frame.sun_dir.xyz) > 0.0)
        && dot(ns, frame.sun_dir.xyz) > -TERMINATOR_WRAP;
    if (!s.needed) { return s; }
    // Exclude voxel-scale self-shadow acne while retaining larger occluders and
    // cast shadows. This changes shading only, never geometry or simulation.
    // Use the actual face for the bias; a shading normal must not move the ray into solid matter.
    let lift = n * 0.05;
    s.surface = p + lift;
    s.sky_receiver = sky_receiver;
    s.point = p;
    s.natural = natural;
    if (frame.params.w >= 0.5) {
        s.start = s.surface + n * max(footprint * 1.5, 0.0);
        if (natural) {
            // Moving along the light keeps the projected sample fixed across treads and risers.
            s.start = natural_shadow_start(p) + frame.sun_dir.xyz * max(1.25, footprint * 1.5);
        }
        return s;
    }
    // Voxel shadows: the ray starts at the centre of the hit face, so a face is lit or shadowed
    // as a whole and the shadow edge follows the voxel grid.
    let an = abs(n);
    var face = vec3f(0.0, 0.0, select(-1.0, 1.0, n.z >= 0.0));
    if (an.x >= an.y && an.x >= an.z) { face = vec3f(select(-1.0, 1.0, n.x >= 0.0), 0.0, 0.0); }
    else if (an.y >= an.z) { face = vec3f(0.0, select(-1.0, 1.0, n.y >= 0.0), 0.0); }
    let snapped = floor(p - face * 0.02) + vec3f(0.5) + face * 0.5;
    s.start = snapped + lift + n * max(footprint * 1.5, 0.0);
    if (natural) {
        s.start = natural_shadow_start(snapped + lift + n * max(1.25, footprint * 1.5));
    }
    return s;
}

// The same four parallel rays sample a projected patch across every receiver face.
fn sun_shadow_setup(setup: ShadowSetup, t_base: f32) -> f32 {
    let sky_surface = select(setup.surface, setup.sky_receiver.xyz, setup.sky_receiver.w > 0.0);
    if (frame.params.w < 0.0) { return untraced_sun_sky_access(sky_surface, t_base); }
    let smooth_shadows = frame.params.w >= 0.5;
    var u = vec3f(0.0);
    var v = vec3f(0.0);
    var fraction = vec2f(0.0);
    var start = setup.start;
    var surface = setup.surface;
    if (smooth_shadows) {
        let sun = frame.sun_dir.xyz;
        // Transport the XY basis onto the light plane. It rotates continuously except at the pole.
        let a = 1.0 / max(1.0 + sun.z, 1e-6);
        let b = -sun.x * sun.y * a;
        u = vec3f(1.0 - sun.x * sun.x * a, b, -sun.x);
        v = vec3f(b, 1.0 - sun.y * sun.y * a, -sun.y);
        if (sun.z < -0.9999) {
            u = normalize(cross(sun, vec3f(0.0, 1.0, 0.0)));
            v = cross(sun, u);
        }
        let point = setup.point - frame.world.xyz;
        fraction = fract(vec2f(dot(point, u), dot(point, v)) / SUBVOXEL - 0.5);
        start = setup.point + sun * dot(setup.start - setup.point, sun);
        surface = setup.point + sun * dot(setup.surface - setup.point, sun);
    }
    var samples: array<f32, 4>;
    // Keep the expensive traversal at one call site for driver compilation.
    let sample_count = select(1u, 4u, smooth_shadows);
    for (var i = 0u; i < sample_count; i++) {
        var ray_start = start;
        var model = 1.0;
        if (smooth_shadows) {
            let offset = (vec2f(f32(i & 1u), f32(i >> 1u)) - fraction) * SUBVOXEL;
            let shift = u * offset.x + v * offset.y;
            ray_start += shift;
            // A nearby manufactured face can overlap its own stencil.
            if (!setup.natural && stops(voxel_at(vec3i(floor(ray_start))), hulls_hidden())) {
                ray_start = setup.start;
            }
            if (scene_shadow_projection.params.x >= 0.5) {
                model = model_shadow_tap(surface + shift, 0.0);
            }
        } else {
            model = model_shadow_visibility_margin(surface, 0.0);
        }
        samples[i] = sun_shadow_with_model(model, ray_start, t_base, sky_surface);
    }
    if (!smooth_shadows) { return samples[0]; }
    let visibility = mix(mix(samples[0], samples[1], fraction.x),
        mix(samples[2], samples[3], fraction.x), fraction.y);
    // Fill small holes in predominantly occluded patches while keeping the transition smooth.
    return mix(smoothstep(0.3, 1.0, visibility), visibility, far_shadow_fade(t_base));
}

fn world_hit(pos: vec2f) -> Hit {
    return trace(frame.cam_pos.xyz, primary_ray(pos), 1e6, MAX_STEPS, 0.0, true, true);
}

fn shade_world(pos: vec2f) -> WorldShade {
    return shade_hit(pos, world_hit(pos));
}

// Shades the primary hit of the ray through `pos`.
fn same_resource_surface(cell: vec3i, up: vec3i, material: u32) -> bool {
    // Follow the nearest surface in the neighbouring column. A face-relative search
    // mistakes the rock under a stair step for a change of surface material. The span
    // is one small chunk in either direction, including across chunk boundaries.
    var surface = voxel_at(cell);
    if (voxel_at(cell + up) == 0u) {
        if (surface != 0u) { return surface == material; }
        for (var offset = 1; offset <= 8; offset += 1) {
            let below = voxel_at(cell - up * offset);
            if (below != 0u) { return below == material; }
        }
        return false;
    }
    for (var offset = 1; offset <= 8; offset += 1) {
        let above = voxel_at(cell + up * offset);
        if (above == 0u) { return surface == material; }
        surface = above;
    }
    return surface == material;
}

fn shade_hit_with_normal(pos: vec2f, hit: Hit, prepared_normal: vec4f) -> WorldShade {
    let ro = frame.cam_pos.xyz;
    let rd = primary_ray(pos);
    var out: WorldShade;

    if ((frame.dims.y & DEBUG_RAY_COST) != 0u) {
        if (hit.hit) { request_detail(hit.cell, hit.t); }
        out.hit = true;
        out.color = vec4f(select(ray_cost_color(hit), structure_color(hit, rd), structure_mode() != 0u), 1.0);
        // Misses get a tiny depth so the composite does not paint Earth or the sun over them.
        out.depth = select(1e-9, depth_of(hit.t, rd), hit.hit);
        return out;
    }
    if (!hit.hit) {
        out.hit = false;
        return out;
    }

    let mat = materials[hit.mat];
    let natural = mat.w < -0.5;
    request_detail(hit.cell, hit.t);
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
    let lod = exp2(f32(hit_lod_level(hit.lod)));
    let fine = select(1.0 - smoothstep(0.35, 1.0, footprint), 1.0 - smoothstep(0.1, DETAIL_SHADING_FADE, footprint), natural);
    let cell_fine = 1.0 - smoothstep(0.35, 1.0, footprint / lod);

    var ns = prepared_normal.xyz;
    if (prepared_normal.w == 0.0) { ns = hit_shading_normal(hit, p, n, footprint, natural); }
    if (normals_debug() && light_channel() == 0u) {
        out.hit = true; out.color = normal_color(ns);
        out.depth = depth_of(hit.t,rd); out.normal = ns; out.ao = 1.0;
        return out;
    }

    let look = material_look(mat.w);

    // Face-local coordinates for AO and edge shading.
    let ua = (axis + 1) % 3;
    let va = (axis + 2) % 3;
    let u_v = axis_vec(ua);
    let v_v = axis_vec(va);
    let f = vec2f(fract(p[ua] / lod), fract(p[va] / lod));

    // Two-scale ambient occlusion replaces per-voxel random tints: corner AO gives every
    // face a gradient towards its occluded edges, the density cache darkens larger hollows.
    var near_ao = 0.85;
    let detailed = !flat_shading();

    if (fine > 0.0 && detailed && hit.lod == 1) {
        let front = hit.cell + n_i;
        let s_u0 = solid_at(front - u_v);
        let s_u1 = solid_at(front + u_v);
        let s_v0 = solid_at(front - v_v);
        let s_v1 = solid_at(front + v_v);
        let ao00 = vertex_ao(s_u0, s_v0, solid_at(front - u_v - v_v));
        let ao10 = vertex_ao(s_u1, s_v0, solid_at(front + u_v - v_v));
        let ao01 = vertex_ao(s_u0, s_v1, solid_at(front - u_v + v_v));
        let ao11 = vertex_ao(s_u1, s_v1, solid_at(front + u_v + v_v));
        // Smoothstep keeps the gradient continuous across neighbouring faces' shared corners.
        let fs = f * f * (3.0 - 2.0 * f);
        let ao = mix(mix(ao00, ao10, fs.x), mix(ao01, ao11, fs.x), fs.y);
        near_ao = mix(0.85, select(0.4 + 0.6 * ao, 0.5 + 0.5 * ao, natural), fine);
    }
    var ao_term = near_ao;
    if (detailed) { ao_term *= wide_ao(p, ns, footprint); }

    // Low-frequency patches only, as on real regolith; no per-voxel noise that would
    // sparkle when grains move.
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    var albedo = mat.rgb;
    if (detailed) {
        albedo = lod_color(hit, mat.rgb);
        if (natural) {
            // Keep material hues legible through broad variations in ground tone.
            albedo = saturate_color(albedo, 1.18) * natural_blotch(hit.cell, footprint);
            // A soft slope response keeps relief visible even in diffuse light.
            // Use the shading normal, never the voxel face or camera direction.
            let slope = 1.0 - clamp(dot(ns, normalize(p - frame.world.xyz)), 0.0, 1.0);
            albedo *= 1.04 - 0.21 * slope;
            if (look == LOOK_STONE && material_detail()) { albedo = stone_albedo(albedo, p, footprint); }
        } else {
            let blotch = fbm3(vec3f(hit.cell) * 0.045, 3);
            let blotch_fine = 1.0 - smoothstep(6.0, 20.0, footprint);
            albedo *= mix(0.93, 0.72 + 0.45 * smoothstep(0.25, 0.65, blotch), blotch_fine);
            albedo *= mix(1.0, mix(0.84, 1.0, smoothstep(0.0, 0.07, edge)), cell_fine);
        }
    }

    let sky_receiver = procedural_shell_sky_receiver(hit, p);
    let sun_sky_surface = select(p + n * 0.05, sky_receiver.xyz, sky_receiver.w > 0.0);
    let ambient_sky_surface = select(vec4f(p + ns * 0.05, 0.0), sky_receiver, sky_receiver.w > 0.0);
    let ambient_n = terrain_ambient_normal(hit, p, ns, footprint, sky_receiver);
    var shadow = 0.0;
    if (SHADOW_FROM_BUFFER) {
        shadow = shadow_in;
        if (frame.params.w < 0.0) { shadow *= untraced_sun_sky_access(sun_sky_surface, hit.t); }
    } else if (!EVALUATE_SHADOWS) {
        shadow = 1.0;
    } else if (frame.params.w < 0.0) {
        // Off uses only sky access. Skip face snapping and the terrain ray origin.
        shadow = untraced_sun_sky_access(sun_sky_surface, hit.t);
    } else {
        let setup = hit_shadow_setup(p, n, ns, footprint, natural, sky_receiver);
        if (setup.needed) {
            shadow = sun_shadow_setup(setup, hit.t);
        }
    }
    if (!terrain_sun_uses_shading_normal(natural) && frame.params.w >= 0.0) {
        shadow *= select(0.0, 1.0, dot(n, frame.sun_dir.xyz) > 0.0);
    }
    if (light_channel() != 0u) {
        // Channel view rides on the normals debug path (no TAA, no history); AO is the final term.
        out.hit = true; out.color = vec4f(light_channel_color_with_sky(p, ns, ambient_n, shadow, ao_term, ambient_sky_surface), 1.0);
        out.depth = depth_of(hit.t, rd); out.normal = ns; out.ao = 1.0;
        return out;
    }
    var col = albedo * terrain_lighting(p, ns, ambient_n, shadow * mix(1.0, ao_term, AO_DIRECT), ao_term, ambient_sky_surface);
    var emission = vec3f(0.0);

    // Indicator voxels glow slightly.
    if (mat.w > 0.5 && mat.w < 1.5) {
        emission = mat.rgb * 0.8;
        col += emission;
    }

    // Glowing ore voxels are self-lit (and feed bloom); ice shows its volume while material
    // detail is on, fading out with distance.
    if (look == LOOK_GLOW_ORE) {
        emission = ore_emission(mat.rgb);
        col += emission;
    } else if (detailed && look == LOOK_ICE && hit.lod == 1 && material_detail()) {
        let ice_detail = 1.0 - smoothstep(0.25, 0.7, footprint);
        if (ice_detail > 0.0) {
            // The two ice samples differ only in direct sun visibility.
            let channels = light_channels(p, ns, 1.0 - 0.5 * gi_share);
            let distance = length(p - frame.cam_pos.xyz);
            let lit = cave_ambient_lift(apply_light_channels(channels, shadow * mix(1.0, ao_term, AO_DIRECT), ao_term), distance);
            let dark = cave_ambient_lift(apply_light_channels(channels, 0.0, ao_term), distance);
            col = mix(col, ice_surface(albedo, p, rd, ns, hit.mat, shadow, lit, dark, hit.t), ice_detail);
        }
    }

    if ((frame.dims.y & DEBUG_ACTIVE_CHUNKS) != 0u && chunk_flagged(hit.cell)) {
        col = mix(col, vec3f(1.0, 0.15, 0.1), 0.35);
        emission = mix(emission, vec3f(1.0, 0.15, 0.1), 0.35);
    }

    if (frame.highlight.w >= 1 && all(hit.cell == frame.highlight.xyz)) {
        let outline = 1.0 - smoothstep(0.04, 0.09, edge);
        col = mix(col * 1.25 + vec3f(0.03), vec3f(1.0), outline * 0.8);
        emission = mix(emission * 1.25 + vec3f(0.03), vec3f(1.0), outline * 0.8);
    }

    // Compare terrain columns in the local tangent plane, independently of the face
    // hit by the camera. Stair risers are internal geometry, not patch boundaries.
    if (frame.highlight.w >= 2 && hit.mat == u32(frame.highlight.w - 2)) {
        let material = hit.mat;
        // LOD hits may represent an entire block rather than one voxel. Recover the
        // intersected cell from the surface point; never use the block origin as a voxel.
        let cell = select(hit.cell, vec3i(floor(p - n * 0.05)), hit.lod != 1);
        let radial = vec3f(cell) + 0.5 - frame.world.xyz;
        let ar = abs(radial);
        let up_axis = select(select(2, 1, ar.y >= ar.z), 0, ar.x >= max(ar.y, ar.z));
        let up = axis_vec(up_axis) * select(-1, 1, radial[up_axis] >= 0.0);
        {
            let ta = (up_axis + 1) % 3;
            let tb = (up_axis + 2) % 3;
            let t_u = axis_vec(ta);
            let t_v = axis_vec(tb);
            // Unlike fract(p), this also gives 1 on the positive face of a voxel.
            let local = clamp(p - vec3f(cell), vec3f(0.0), vec3f(1.0));
            let uv = vec2f(local[ta], local[tb]);
            // Give the perimeter a substantial world-space width. At a distance, allow it
            // to extend into a second voxel so it does not collapse to a single pixel.
            let pulse = 1.5 + 0.5 * sin(frame.resolution.z * 3.14159265);
            let width = clamp(footprint, 0.65, 0.9) * pulse;
            let directions = array<vec3i, 4>(-t_u, t_u, -t_v, t_v);
            let low_edges = vec4f(uv.x, -uv.x, uv.y, -uv.y);
            var boundary = 0.0;
            // Keep the column search at a single call site even when width spans two cells.
            let reach = select(1u, 2u, width > 1.0);
            for (var step = 0u; step < reach; step++) {
                for (var edge_index = 0u; edge_index < 4u; edge_index++) {
                    let distance = f32(step + (edge_index & 1u)) + low_edges[edge_index];
                    if (distance < width
                        && !same_resource_surface(cell + directions[edge_index] * i32(step + 1u), up, material)) {
                        boundary = 1.0;
                        break;
                    }
                }
                if (boundary > 0.0) { break; }
            }
            let gold = vec3f(1.0, 0.65, 0.04);
            col = mix(col, gold, boundary);
            emission = mix(emission, gold, boundary);
        }
    }

    // Follow the exposed voxel faces rather than the mesh's merged triangles. Fade out
    // subpixel cells to keep distant terrain from becoming a solid blue patch.
    if ((frame.dims.y & DEBUG_SURFACE_GRID) != 0u && hit.lod == 1) {
        let uv = vec2f(p[(axis + 1) % 3], p[(axis + 2) % 3]);
        let grid_uv = fract(uv);
        let border = min(grid_uv, vec2f(1.0) - grid_uv);
        let width = clamp(footprint, 0.015, 0.12);
        let grid = (1.0 - smoothstep(width, width * 2.0, min(border.x, border.y)))
            * (1.0 - smoothstep(0.2, 0.7, footprint));
        let blue = vec3f(0.01, 0.08, 1.2);
        col = mix(col, blue, grid);
        emission = mix(emission, blue, grid);
    }

    out.hit = true;
    out.color = vec4f(col, 1.0);
    out.albedo = albedo;
    out.normal = ns;
    out.ao = ao_term;
    out.emission = emission;
    out.depth = depth_of(hit.t, rd);
    return out;
}

@fragment
fn fs_world(in: FullscreenOut) -> WorldOut {
    normal_pixel_touch(vec2u(in.pos.xy));
    let shade = shade_world(in.pos.xy);
    if (!shade.hit) {
        discard;
    }
    var out: WorldOut;
    out.color = shade.color;
    out.depth = shade.depth;
    return out;
}

// First actual voxel frame: the same primary geometry, with inexpensive lighting while
// the selected shadow/sampling pipeline compiles. No stand-in sphere or world-detail loss.
@fragment
fn fs_world_fast(in: FullscreenOut) -> WorldOut {
    normal_pixel_touch(vec2u(in.pos.xy));
    let rd = primary_ray(in.pos.xy);
    let hit = world_hit(in.pos.xy);
    let debug = (frame.dims.y & DEBUG_RAY_COST) != 0u;
    if (!hit.hit && !debug) { discard; }
    var out: WorldOut;
    if (debug) {
        out.color = vec4f(select(ray_cost_color(hit), structure_color(hit, rd), structure_mode() != 0u), 1.0);
        out.depth = select(1e-9, depth_of(hit.t, rd), hit.hit);
        return out;
    }
    request_detail(hit.cell, hit.t);
    let p = frame.cam_pos.xyz + rd * hit.t;
    let mat = materials[hit.mat];
    let axis = max(hit.axis, 0);
    let n = vec3f(axis_vec(axis)) * select(1.0, -1.0, rd[axis] > 0.0);
    let ns = hit_shading_normal(hit, p, n, hit.t * pixel_angle(), mat.w < -0.5);
    let ao = 0.85;
    let visible = select(0.0, 1.0, dot(n,frame.sun_dir.xyz)>0.0);
    out.color = vec4f(mat.rgb * lighting(p, ns, visible, ao), 1.0);
    out.depth = depth_of(hit.t, rd);
    return out;
}

// Ordered 2x2 position: the first samples of a block are spread before neighbours fill in.
fn bayer2(i: u32) -> vec2u {
    return vec2u(u32(i == 1u || i == 2u), u32(i == 1u || i == 3u));
}

// Pixel of a progressive block traced at `phase` (block edge 2 or 4).
fn progressive_offset(phase: u32, block: u32) -> vec2u {
    if (block == 2u) { return bayer2(phase & 3u); }
    return bayer2(phase & 3u) * 2u + bayer2((phase >> 2u) & 3u);
}

struct ProgressiveIn {
    @builtin(position) pos: vec4f,
    // Instance 1 draws edited tiles at full resolution.
    @location(0) @interpolate(flat) direct: u32,
};

@vertex
fn vs_progressive(@builtin(vertex_index) i: u32, @builtin(instance_index) direct: u32) -> ProgressiveIn {
    // Same triangle as vs_fullscreen, which as an entry point cannot be called.
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var out: ProgressiveIn;
    out.pos = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
    out.direct = direct;
    return out;
}

// Instance 0: one fragment per block of the internal resolution. Discarding the other pixels
// of a full-size pass would leave most shader lanes idle while the traced lane runs.
// Instance 1: full-resolution trace into the history, scissored to screen tiles over edited
// voxels: moving material updates at once instead of one pixel per block per frame.
// One entry point, so the shading code is compiled once for both.
@fragment
fn fs_world_progressive(in: ProgressiveIn) -> HistoryOut {
    var pos = in.pos.xy;
    if (in.direct == 0u) {
        let block = u32(frame.anim.y);
        let px = vec2u(in.pos.xy) * block + progressive_offset(u32(frame.anim.z), block);
        // Same pixel centre as the full-resolution pass, so a converged image is identical.
        pos = vec2f(px) + 0.5;
    }
    let shade = shade_world(pos);
    var out: HistoryOut;
    out.color = select(vec4f(0.0), shade.color, shade.hit);
    out.aux = vec2f(select(0.0, shade.depth, shade.hit), frame.anim.w);
    return out;
}

// Samples trace a contiguous compact batch. Its order first spreads one ray over every
// 8x8 tile, then refines the tile in a Bayer order. No full-resolution ray pass is needed.
@fragment
fn fs_world_samples(in: FullscreenOut) -> SampleWorldOut {
    let tile_size = vec2u(frame.samples.z, frame.samples.w / frame.samples.z);
    let atlas = vec2u(in.pos.xy) / tile_size;
    let local = vec2u(in.pos.xy) % tile_size;
    let index = (atlas.y * 8u + atlas.x) * frame.samples.w + local.y * frame.samples.z + local.x;
    if (index >= frame.samples.y) { discard; }
    let rank = frame.samples.x + index;
    let tile = rank % frame.samples.w;
    let px = vec2u(tile % frame.samples.z, tile / frame.samples.z) * 8u
        + sample_offset(rank / frame.samples.w);
    let size = vec2u(round(2.0 / frame.resolution.xy));
    if (any(px >= size)) { discard; }
    let shade = shade_world(vec2f(px) + 0.5);
    var out: SampleWorldOut;
    out.color = select(vec4f(0.0), shade.color, shade.hit);
    out.aux = vec2f(select(0.0, shade.depth, shade.hit), frame.anim.w);
    out.depth = select(0.0, shade.depth, shade.hit);
    return out;
}

@fragment
fn fs_world_samples_merge(in: FullscreenOut) -> HistoryOut {
    let px = vec2u(in.pos.xy);
    let tile = (px.y / 8u) * frame.samples.z + px.x / 8u;
    let rank = sample_rank(px % vec2u(8u)) * frame.samples.w + tile;
    if (rank < frame.samples.x || rank >= frame.samples.x + frame.samples.y) { discard; }
    let index = rank - frame.samples.x;
    let phase = index / frame.samples.w;
    let tile_size = vec2u(frame.samples.z, frame.samples.w / frame.samples.z);
    let source = vec2i(vec2u(tile % frame.samples.z, tile / frame.samples.z)
        + vec2u(phase % 8u, phase / 8u) * tile_size);
    var out: HistoryOut;
    out.color = textureLoad(progressive_color, source, 0);
    out.aux = textureLoad(progressive_aux, source, 0).xy;
    return out;
}

// Writes this frame's compact samples into the history; other pixels keep theirs.
@fragment
fn fs_world_merge(in: FullscreenOut) -> HistoryOut {
    let block = u32(frame.anim.y);
    let px = vec2u(in.pos.xy);
    if (any(px % block != progressive_offset(u32(frame.anim.z), block))) {
        discard;
    }
    let sample = vec2i(px / block);
    var out: HistoryOut;
    out.color = textureLoad(progressive_color, sample, 0);
    out.aux = textureLoad(progressive_aux, sample, 0).xy;
    return out;
}

// Copies the history into the scene targets. A pixel not traced since the view last changed
// takes the nearest fresh sample of its block, so a moving camera sees a coarser image
// instead of stale smears.
@fragment
fn fs_world_fill(in: FullscreenOut) -> WorldOut {
    let px = vec2i(in.pos.xy);
    let block = i32(frame.anim.y);
    let stamp = frame.anim.w;
    var source = px;
    var aux = textureLoad(progressive_aux, px, 0).xy;
    if (aux.y != stamp) {
        if ((frame.dims.y & ACCUMULATE_SAMPLES) != 0u) { discard; }
        let size = vec2i(textureDimensions(progressive_aux));
        let base = px - px % vec2i(block);
        var best = 1 << 30;
        for (var y = 0; y < block; y++) {
            for (var x = 0; x < block; x++) {
                let q = base + vec2i(x, y);
                if (any(q >= size)) { continue; }
                let a = textureLoad(progressive_aux, q, 0).xy;
                let d = dot(q - px, q - px);
                if (a.y == stamp && d < best) {
                    best = d;
                    source = q;
                    aux = a;
                }
            }
        }
    }
    if (aux.x <= 0.0) {
        discard;
    }
    var out: WorldOut;
    out.color = textureLoad(progressive_color, source, 0);
    out.depth = aux.x;
    return out;
}

@fragment
fn fs_world_geometry(in: FullscreenOut) -> GBufferOut {
    normal_pixel_touch(vec2u(in.pos.xy));
    let hit = world_hit(in.pos.xy);
    let shade = shade_hit(in.pos.xy, hit);
    if (!shade.hit) { discard; }
    var surface: SurfaceShade;
    surface.color = shade.color;
    surface.normal = shade.normal;
    surface.ao = shade.ao;
    surface.emission = shade.emission;
    return surface_buffer(surface, hit.mat, 0u, u32(max(hit.axis, 0)), false, shade.depth);
}

fn shade_hit(pos: vec2f, hit: Hit) -> WorldShade {
    return shade_hit_with_normal(pos,hit,vec4f(0.0));
}
