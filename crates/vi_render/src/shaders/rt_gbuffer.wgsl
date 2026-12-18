// G-buffer of the ray tracing path: the first hit of every primary ray, as written by the trace
// pass and read by the shadow and lighting passes. Position and normal follow from the distance,
// the entry face and the pixel ray; the cell and material feed `shade_hit` unchanged. One record
// is 20 bytes; the final shading normal is computed once and reused by shadows, lighting and GI.

struct RtHit {
    t: f32,
    // Bits 0-7 material (0 = miss), 8-9 entry axis + 1, 10-15 lod, 16-23 the share of the sun that
    // reaches the point, 0-255 (written by the shadow pass).
    tags: u32,
    // The cell as three 21-bit coordinates: x and the low 11 bits of y, then the rest of y and z.
    cell_lo: u32,
    cell_hi: u32,
    shading_normal: u32,
};

const RT_SHADOW_SHIFT: u32 = 16u;
const RT_SHADOW_MASK: u32 = 0xFFu << 16u;

fn rt_is_hit(h: RtHit) -> bool {
    return (h.tags & 0xFFu) != 0u;
}

fn rt_pack_cell(c: vec3i) -> vec2u {
    let v = vec3u(c) & vec3u(0x1FFFFFu);
    return vec2u(v.x | (v.y << 21u), (v.y >> 11u) | (v.z << 10u));
}

fn rt_unpack_cell(lo: u32, hi: u32) -> vec3i {
    return vec3i(
        i32(lo & 0x1FFFFFu),
        i32((lo >> 21u) | ((hi & 0x3FFu) << 11u)),
        i32(hi >> 10u),
    );
}

fn rt_unpack(h: RtHit) -> Hit {
    var hit: Hit;
    hit.hit = rt_is_hit(h);
    hit.t = h.t;
    hit.mat = h.tags & 0xFFu;
    hit.cell = rt_unpack_cell(h.cell_lo, h.cell_hi);
    hit.axis = i32((h.tags >> 8u) & 3u) - 1;
    hit.lod = max(i32((h.tags >> 10u) & 63u), 1);
    hit.steps = 1;
    return hit;
}

// The diffuse bounce has a bounded screen-space range independent of geometry LOD.
fn rt_gi_weight(t: f32) -> f32 {
    if (exact_voxels()) { return 1.0; }
    return 1.0 - smoothstep(0.25, DETAIL_SHADING_FADE, t * pixel_angle());
}

// Full-precision normal and shadow for the standard software path (32 bytes).
struct DdaHit {
    t: f32,
    tags: u32,
    cell_lo: u32,
    cell_hi: u32,
    nx: f32,
    ny: f32,
    nz: f32,
    shadow: f32,
};

fn dda_unpack(g: DdaHit) -> Hit {
    return rt_unpack(RtHit(g.t, g.tags, g.cell_lo, g.cell_hi, 0u));
}

fn dda_normal(g: DdaHit) -> vec3f {
    return vec3f(g.nx, g.ny, g.nz);
}
