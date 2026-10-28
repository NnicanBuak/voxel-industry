// Near-zone rasterization of the 32-bit faces built by mesh.wgsl (format described there).
// Vertices are pulled from the face buffer by vertex index, six per face; there is no vertex
// or index buffer. Each fragment stores its face index + 1, and the world pass rebuilds the
// primary hit from it instead of tracing the ray. Lighting and shadows still use rays.

const RASTER_PAGE: u32 = 32u;
const RASTER_EMPTY: u32 = 0xFFFFFFFFu;
const PAGE_FREE: u32 = 0xFFFFFFFFu;

@group(1) @binding(2) var<storage, read> raster_faces: array<u32>;
// Owner region slot of each page, or PAGE_FREE.
@group(1) @binding(3) var<storage, read> raster_pages: array<u32>;
@group(1) @binding(4) var<storage, read> raster_regions: array<vec4i>;

struct RasterFace {
    // Solid voxel owning the face, world voxels.
    cell: vec3i,
    axis: i32,
    // Faces the positive axis direction.
    positive: bool,
    mat: u32,
    coarse: bool,
};

// `slot` is the owner of the face's page.
fn raster_face(slot: u32, word: u32) -> RasterFace {
    var f: RasterFace;
    let origin = raster_regions[slot].xyz;
    f.cell = origin + vec3i(vec3u(word & 31u, (word >> 5u) & 31u, (word >> 10u) & 31u));
    let direction = (word >> 15u) & 7u;
    f.axis = i32(direction / 2u);
    f.positive = (direction & 1u) == 0u;
    f.mat = (word >> 18u) & 255u;
    f.coarse = ((word >> 26u) & 1u) != 0u;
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

@vertex
fn vs_raster(@builtin(vertex_index) vi: u32) -> RasterOut {
    var out: RasterOut;
    out.face = vi / 6u;
    out.bary = triangle_bary(vi);
    // Every vertex of a rejected face lands on one point; zero-area triangles are dropped.
    out.pos = vec4f(0.0, 0.0, -1.0, 1.0);
    out.relative = vec3f(0.0);
    let slot = raster_pages[out.face / RASTER_PAGE];
    if (slot == PAGE_FREE) { return out; }
    let word = raster_faces[out.face];
    if (word == RASTER_EMPTY) { return out; }
    let f = raster_face(slot, word);
    let plane = raster_plane(f);
    let cam = frame.cam_pos.xyz;
    // The mesh cache includes a travel margin and whole regions. Reject faces wholly
    // outside the actual near sphere before rasterization, not just in raster_hit.
    // Wireframe has its own diagnostic coverage, even with near rasterization off.
    if ((frame.dims.y & DEBUG_WIREFRAME) == 0u) {
        let lo = select(vec3f(f.cell), vec3f(f32(plane)), axis_mask(u32(f.axis)));
        let hi = select(vec3f(f.cell) + 1.0, vec3f(f32(plane)), axis_mask(u32(f.axis)));
        let nearest = clamp(cam, lo, hi) - cam;
        if (dot(nearest, nearest) > frame.lod_distances.x * frame.lod_distances.x) { return out; }
    }
    // Faces turned away from the camera are rejected here, so winding does not matter.
    let side = cam[f.axis] - f32(plane);
    if (select(side >= 0.0, side <= 0.0, f.positive)) { return out; }
    let uv = RASTER_QUAD[vi % 6u];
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
    let slot = raster_pages[in.face / RASTER_PAGE];
    let f = raster_face(slot, raster_faces[in.face]);
    request_detail(f.cell, distance(vec3f(f.cell), frame.cam_pos.xyz));
    return triangle_wire_color(in.bary);
}
