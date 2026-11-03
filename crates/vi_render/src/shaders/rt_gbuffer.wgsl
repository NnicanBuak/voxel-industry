// G-buffer of the ray tracing path: the first hit of every primary ray, as written by the trace
// pass and read by the shadow and lighting passes. Position and normal follow from the distance,
// the entry face and the pixel ray; the cell and material feed `shade_hit` unchanged.

struct RtHit {
    t: f32,
    // 0 for a miss, otherwise material | (entry axis + 1) << 8 | lod << 10.
    tags: u32,
    cx: i32,
    cy: i32,
    cz: i32,
};

fn rt_unpack(h: RtHit) -> Hit {
    var hit: Hit;
    hit.hit = h.tags != 0u;
    hit.t = h.t;
    hit.mat = h.tags & 0xFFu;
    hit.cell = vec3i(h.cx, h.cy, h.cz);
    hit.axis = i32((h.tags >> 8u) & 3u) - 1;
    hit.lod = max(i32((h.tags >> 10u) & 63u), 1);
    hit.steps = 1;
    return hit;
}
