// One indirect voxel surface draw. Lighting/AO/shadows are evaluated at the actual fragment
// position, so greedy merging never interpolates incompatible per-voxel light or stretches UV.

@group(1) @binding(0) var<storage, read> surface_faces: array<PackedFace>;
@group(1) @binding(1) var<storage, read> surface_regions: array<RegionMeta>;
@group(1) @binding(2) var<storage, read> surface_visible: array<u32>;

struct SurfaceOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) direction: u32,
    @location(2) @interpolate(flat) material: u32,
    @location(3) @interpolate(flat) lod: u32,
    @location(4) quad_uv: vec2f,
};

@vertex
fn vs_world(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> SurfaceOut {
    let face = surface_faces[surface_visible[instance]];
    let region = surface_regions[face.region];
    let direction = (face.word0 >> 25u) & 7u;
    let axis = direction / 2u;
    let width = f32(((face.word0 >> 15u) & 31u) + 1u);
    let height = f32(((face.word0 >> 20u) & 31u) + 1u);
    let corners = array<vec2f,6>(vec2f(0,0), vec2f(1,0), vec2f(0,1), vec2f(0,1), vec2f(1,0), vec2f(1,1));
    var uv = corners[vertex];
    // Cyclic tangent axes have cross(U,V)=+axis. Reverse U on the negative face.
    if ((direction & 1u) != 0u) { uv.x = 1.0 - uv.x; }
    var local = face_base(face);
    local[(axis+1u)%3u] += uv.x * width;
    local[(axis+2u)%3u] += uv.y * height;
    let relative = (vec3f(region.origin.xyz) - frame.cam_pos.xyz) + local;
    var out: SurfaceOut;
    out.pos = frame.view_proj * vec4f(relative,1.0);
    out.world = vec3f(region.origin.xyz) + local;
    out.direction = direction;
    out.material = (face.word0 >> 28u) | ((face.word1 & 15u) << 4u);
    out.lod = 1u << ((face.word1 >> 4u) & 7u);
    out.quad_uv = uv;
    return out;
}

struct WorldOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
};

// Keep the background independent of the volume traversal and its register pressure.
@fragment
fn fs_sky(in: FullscreenOut) -> WorldOut {
    var out: WorldOut;
    out.color = vec4f(sky(pixel_ray(in.pos.xy)), 1.0);
    out.depth = 0.0;
    return out;
}

@fragment
fn fs_world(in: SurfaceOut) -> WorldOut {
    let ro = frame.cam_pos.xyz;
    let p = in.world;
    let rd = normalize(p - ro);
    let normal = face_normal(in.direction);
    let lod_size = i32(in.lod);
    let cell = vec3i(floor((p - normal * 0.01) / f32(lod_size))) * lod_size;
    let hit = Hit(true, length(p-ro), in.material, cell, i32(in.direction/2u), lod_size);
    var out: WorldOut;

    let mat = materials[hit.mat];
    let natural = mat.w < -0.5;
    request_detail(hit.cell, hit.t);
    var axis = hit.axis;
    if (axis < 0) { axis = 1; }
    let av = axis_vec(axis);
    let face_sign = select(-1, 1, (in.direction & 1u) == 0u);
    let n_i = av * face_sign;
    let n = vec3f(n_i);

    // Detail that would alias at this distance fades out: `fine` is per-voxel detail,
    // `cell_fine` detail at the size of the cell that was hit.
    let footprint = pixel_footprint(hit.t);
    let lod = f32(hit.lod);
    let fine = 1.0 - smoothstep(0.35, 1.0, footprint);
    let cell_fine = 1.0 - smoothstep(0.35, 1.0, footprint / lod);

    // Shading normal: the voxel face up close, the smooth brick-density normal once voxels
    // shrink below a pixel (shadow rays also start above sub-pixel steps).
    var ns = n;
    // Natural ground is lit mostly by the smooth normal at every distance: lighting each 2.5 cm
    // step by its own face made bright treads, black risers and a visible border where the
    // smooth far shading begins. Voxel shapes stay readable through the corner AO. Coarse
    // clipmap hits have no voxels to show and are shaded entirely from the density field.
    var smooth_w = select(smoothstep(0.15, 0.65, footprint), 1.0, natural && hit.lod == 16);
    if (natural) { smooth_w = max(smooth_w, NATURAL_SMOOTH_NORMAL); }
    if (smooth_w > 0.0) {
        var sn = vec3f(0.0);
        if (hit.lod == 16) { sn = procedural_normal(p, footprint); }
        else { sn = smooth_normal(p); }
        if (natural) {
            let field = clip_field(p);
            let strength = length(field.gradient);
            if (strength > 3e-3) {
                // Continuous overlap between clipmap levels; exact nearby geometry keeps
                // its existing normal until the density cache's footprint is appropriate.
                // The cache normal fades where the height map replaces coarse levels.
                let weight = select(smoothstep(0.25, 1.0, footprint), 1.0, hit.lod == 16) * min(strength, 1.0);
                let cached = -field.gradient / strength;
                if (dot(sn, sn) < 0.5) { sn = cached; }
                else { sn = normalize(mix(sn, cached, weight)); }
            }
        }
        if (natural && hit.lod != 16 && dot(sn, sn) > 0.5) {
            // Far exact terraces alias with the 8³ fill grid and shade as contour rings.
            // Where the voxels still follow the generator's surface, its height-map normal
            // (filtered to the pixel) is the same surface without the moiré; edits and
            // boulders depart from it and keep their voxel normal.
            let agree = (1.0 - smoothstep(1.0, 3.0, abs(analytic_density(p))))
                * smoothstep(0.5, 1.5, footprint);
            if (agree > 0.0) { sn = normalize(mix(sn, procedural_normal(p, footprint), agree)); }
        }
        if (dot(sn, sn) > 0.5) {
            ns = normalize(mix(n, sn, smooth_w));
        }
    }

    // Face-local coordinates for AO and edge shading.
    let ua = (axis + 1) % 3;
    let va = (axis + 2) % 3;
    let u_v = axis_vec(ua);
    let v_v = axis_vec(va);
    let f = vec2f(fract(p[ua] / lod), fract(p[va] / lod));

    // Two-scale ambient occlusion replaces per-voxel random tints: corner AO gives every
    // face a gradient towards its occluded edges, the density cache darkens larger hollows.
    var near_ao = 0.85;
    if (fine > 0.0) {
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
    let ao_term = near_ao * wide_ao(p, ns, footprint);

    // Low-frequency patches only, as on real regolith; no per-voxel noise that would
    // sparkle when grains move.
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    var albedo = mat.rgb;
    if (natural) {
        albedo *= natural_blotch(hit.cell, footprint);
    } else {
        let blotch = fbm3(vec3f(hit.cell) * 0.045, 3);
        let blotch_fine = 1.0 - smoothstep(6.0, 20.0, footprint);
        albedo *= mix(0.93, 0.72 + 0.45 * smoothstep(0.25, 0.65, blotch), blotch_fine);
        albedo *= mix(1.0, mix(0.84, 1.0, smoothstep(0.0, 0.07, edge)), cell_fine);
    }

    var shadow = 0.0;
    if (dot(ns, frame.sun_dir.xyz) > -TERMINATOR_WRAP) {
        // Exclude voxel-scale self-shadow acne while retaining larger occluders and
        // cast shadows. This changes shading only, never geometry or simulation.
        if (natural) {
            shadow = natural_shadow(p + n * 0.05 + ns * max(1.25, footprint * 1.5), hit.t, in.pos.xy);
        } else {
            shadow = soft_shadow(p + n * 0.05 + ns * footprint * 1.5, hit.t, in.pos.xy);
        }
    }
    var col = albedo * lighting(p, ns, shadow * mix(1.0, ao_term, AO_DIRECT), ao_term);

    // Indicator voxels glow slightly.
    if (mat.w > 0.5 && mat.w < 1.5) {
        col += mat.rgb * 0.8;
    }

    if ((frame.dims.y & DEBUG_ACTIVE_CHUNKS) != 0u && chunk_flagged(hit.cell)) {
        col = mix(col, vec3f(1.0, 0.15, 0.1), 0.35);
    }

    if (frame.highlight.w == 1 && all(hit.cell == frame.highlight.xyz)) {
        let outline = 1.0 - smoothstep(0.04, 0.09, edge);
        col = mix(col * 1.25 + vec3f(0.03), vec3f(1.0, 1.0, 1.0), outline * 0.8);
    }

    if (frame.params.w > 0.5) {
        let edge_uv = min(in.quad_uv, 1.0-in.quad_uv);
        let aa = max(fwidth(in.quad_uv), vec2f(1e-5));
        let border = min(edge_uv.x/aa.x, edge_uv.y/aa.y);
        let diagonal = abs(in.quad_uv.x+in.quad_uv.y-1.0) / max(aa.x+aa.y, 1e-5);
        col = mix(vec3f(0.03,0.9,0.2), col, smoothstep(0.5,1.2,min(border,diagonal)));
    }
    out.color = vec4f(col, 1.0);
    out.depth = in.pos.z;
    return out;
}
