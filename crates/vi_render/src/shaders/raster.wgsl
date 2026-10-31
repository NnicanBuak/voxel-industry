// Near-zone rasterization of packed rectangles built by mesh.wgsl (format described there).
// Vertices are pulled from the face buffer by vertex index, six per face; there is no vertex
// or index buffer. Each fragment stores its face index + 1, and the world pass rebuilds the
// primary hit from it instead of tracing the ray. Lighting and shadows still use rays.

const RASTER_PAGE: u32 = 32u;
const RASTER_EMPTY: u32 = 0xFFFFFFFFu;
const PAGE_FREE: u32 = 0xFFFFFFFFu;

@group(1) @binding(2) var<storage, read> raster_faces: array<vec2u>;
// Owner region slot of each page, or PAGE_FREE.
@group(1) @binding(3) var<storage, read> raster_pages: array<u32>;
@group(1) @binding(4) var<storage, read> raster_regions: array<vec4i>;
@group(1) @binding(7) var<storage, read> visible_faces: array<u32>;

struct RasterFace {
    // Solid voxel owning the face, world voxels.
    cell: vec3i,
    axis: i32,
    // Faces the positive axis direction.
    positive: bool,
    mat: u32,
    coarse: bool,
    extent: vec2i,
};

// `slot` is the owner of the face's page.
fn raster_face(slot: u32, packed: vec2u) -> RasterFace {
    var f: RasterFace;
    let word = packed.x;
    let origin = raster_regions[slot].xyz;
    f.cell = origin + vec3i(vec3u(word & 31u, (word >> 5u) & 31u, (word >> 10u) & 31u));
    let direction = (word >> 15u) & 7u;
    f.axis = i32(direction / 2u);
    f.positive = (direction & 1u) == 0u;
    f.mat = (word >> 18u) & 255u;
    f.coarse = ((word >> 26u) & 1u) != 0u;
    f.extent = vec2i(i32(packed.y & 31u) + 1, i32((packed.y >> 5u) & 31u) + 1);
    return f;
}

// Coordinate of the face plane along its axis, world voxels.
fn raster_plane(f: RasterFace) -> i32 {
    return f.cell[f.axis] + select(0, 1, f.positive);
}

struct RasterOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) face: u32,
    @location(1) bary: vec3f,
    @location(2) relative: vec3f,
};

const RASTER_QUAD = array<vec2i, 6>(
    vec2i(0, 0), vec2i(1, 0), vec2i(0, 1),
    vec2i(0, 1), vec2i(1, 0), vec2i(1, 1),
);

// Called once per cached face by compute, before building the indirect draw.
// Area is measured in internal render pixels, including perspective foreshortening.
fn raster_visible(index: u32) -> bool {
    let slot = raster_pages[index / RASTER_PAGE];
    if (slot == PAGE_FREE) { return false; }
    let word = raster_faces[index];
    if (word.x == RASTER_EMPTY) { return false; }
    let f = raster_face(slot, word);
    let axis = u32(f.axis);
    let plane = raster_plane(f);
    let cam = frame.cam_pos.xyz;
    let side = cam[f.axis] - f32(plane);
    if (select(side >= 0.0, side <= 0.0, f.positive)) { return false; }
    let lo = select(vec3f(f.cell), vec3f(f32(plane)), axis_mask(axis));
    var size = vec3f(0.0);
    size[(axis + 1u) % 3u] = f32(f.extent.x);
    size[(axis + 2u) % 3u] = f32(f.extent.y);
    let hi = lo + size;
    let nearest = clamp(cam, lo, hi) - cam;
    if (dot(nearest, nearest) > frame.lod_distances.x * frame.lod_distances.x) { return false; }
    var projected: array<vec2f, 4>;
    var clips: array<vec4f, 4>;
    let base = vec3i(floor(cam));
    for (var i = 0u; i < 4u; i++) {
        let uv = vec2u(i & 1u, i >> 1u) * vec2u(f.extent);
        var corner = select(f.cell, vec3i(plane), axis_mask(axis));
        corner += select(vec3i(0), vec3i(i32(uv.x)), axis_mask((axis + 1u) % 3u));
        corner += select(vec3i(0), vec3i(i32(uv.y)), axis_mask((axis + 2u) % 3u));
        let rel = vec3f(corner - base) - (cam - vec3f(base));
        clips[i] = frame.view_proj * vec4f(rel, 1.0);
    }
    // Keep near-plane intersections; perspective division there cannot bound area.
    var behind = 0u;
    var crossing = false;
    for (var i = 0u; i < 4u; i++) {
        behind += u32(clips[i].w <= 0.0);
        crossing = crossing || clips[i].w < frame.params.x;
    }
    if (behind == 4u) { return false; }
    if (crossing) { return true; }
    var lower = vec2f(1e30);
    var upper = vec2f(-1e30);
    for (var i = 0u; i < 4u; i++) {
        let ndc = clips[i].xy / clips[i].w;
        lower = min(lower, ndc);
        upper = max(upper, ndc);
        projected[i] = ndc / frame.resolution.xy;
    }
    if (any(lower > vec2f(1.0)) || any(upper < vec2f(-1.0))) { return false; }
    let a = projected[1] - projected[0];
    let b = projected[2] - projected[0];
    let c = projected[1] - projected[3];
    let d = projected[2] - projected[3];
    let area = 0.5 * (abs(a.x * b.y - a.y * b.x) + abs(c.x * d.y - c.y * d.x));
    return area >= 2.0;
}

@vertex
fn vs_raster(@builtin(vertex_index) vi: u32) -> RasterOut {
    var out: RasterOut;
    out.face = visible_faces[vi / 6u];
    out.bary = triangle_bary(vi);
    let slot = raster_pages[out.face / RASTER_PAGE];
    let word = raster_faces[out.face];
    let f = raster_face(slot, word);
    let plane = raster_plane(f);
    let cam = frame.cam_pos.xyz;
    // Visibility was evaluated once per face by compute, rather than six times here.
    let uv = RASTER_QUAD[vi % 6u] * f.extent;
    let axis = u32(f.axis);
    var corner = select(f.cell, vec3i(plane), axis_mask(axis));
    corner += select(vec3i(0), vec3i(uv.x), axis_mask((axis + 1u) % 3u));
    corner += select(vec3i(0), vec3i(uv.y), axis_mask((axis + 2u) % 3u));
    // Integer offset first: world coordinates reach thousands of voxels.
    let base = vec3i(floor(cam));
    let rel = vec3f(corner - base) - (cam - vec3f(base));
    out.relative = rel;
    out.pos = frame.view_proj * vec4f(rel, 1.0);
    return out;
}

@fragment
fn fs_raster(in: RasterOut) -> @location(0) u32 {
    // A face may cross the sphere: keep its near part and trace the rest.
    if (dot(in.relative, in.relative) > frame.lod_distances.x * frame.lod_distances.x) { discard; }
    return in.face + 1u;
}

@fragment
fn fs_raster_wire(in: RasterOut) -> @location(0) vec4f {
    if (dot(in.relative, in.relative) > frame.lod_distances.x * frame.lod_distances.x) { discard; }
    let slot = raster_pages[in.face / RASTER_PAGE];
    let f = raster_face(slot, raster_faces[in.face]);
    request_detail(f.cell, distance(vec3f(f.cell), frame.cam_pos.xyz));
    return triangle_wire_color(in.bary);
}
