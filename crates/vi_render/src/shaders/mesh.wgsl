// Near-zone meshing: packed rectangles built from the GPU copy of the
// world, so rasterized hits see exactly what primary rays see (hidden flights, building hulls,
// procedural silhouette). Regions are meshed independently into pages of RASTER_PAGE faces;
// a page records its region slot, so the face word needs no region bits. Changed regions free
// their pages and are meshed again; the rest of the near set is untouched.
//
// Face word: bits 0..14 region-local xyz (5 bits each), 15..17 direction (axis * 2, +1 when
// facing the negative axis), 18..25 material, 26 coarse region (rays report lod 8 there).
// Second word: width - 1 in bits 0..4, height - 1 in bits 5..9 (zero for voxel faces).
// Unused tail entries of a page hold RASTER_EMPTY. Mirrors raster.wgsl and near_raster.rs.

const RASTER_PAGE: u32 = 32u;
const RASTER_EMPTY: u32 = 0xFFFFFFFFu;
const PAGE_FREE: u32 = 0xFFFFFFFFu;
// Layout of `mesh_alloc`: draw_indirect arguments (the vertex count is the high-water mark of
// used pages), free stack height, overflow flag, the free page stack, faces per region slot.
const ALLOC_TOP: u32 = 4u;
const ALLOC_OVERFLOW: u32 = 5u;
const ALLOC_STACK: u32 = 8u;

@group(1) @binding(0) var<storage, read_write> mesh_faces: array<vec2u>;
// Owner region slot of each page, or PAGE_FREE.
@group(1) @binding(1) var<storage, read_write> mesh_pages: array<u32>;
// xyz: region origin, world voxels.
@group(1) @binding(2) var<storage, read> mesh_regions: array<vec4i>;
@group(1) @binding(3) var<storage, read_write> mesh_alloc: array<atomic<u32>>;
// Release flag per region slot, then the slots to mesh in this dispatch.
@group(1) @binding(4) var<storage, read> mesh_work: array<u32>;

fn page_count() -> u32 {
    return arrayLength(&mesh_pages);
}

fn slot_count() -> u32 {
    return arrayLength(&mesh_regions);
}

// Returns the pages of released slots to the free stack.
@compute @workgroup_size(64)
fn release_near(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i < slot_count() && mesh_work[i] != 0u) {
        atomicStore(&mesh_alloc[ALLOC_STACK + page_count() + i], 0u);
    }
    if (i < page_count()) {
        let owner = mesh_pages[i];
        if (owner != PAGE_FREE && mesh_work[owner] != 0u) {
            mesh_pages[i] = PAGE_FREE;
            let top = atomicAdd(&mesh_alloc[ALLOC_TOP], 1u);
            atomicStore(&mesh_alloc[ALLOC_STACK + top], i);
        }
    }
}

var<workgroup> group_count: atomic<u32>;
var<workgroup> group_top: u32;
var<workgroup> group_pages: array<u32, 96>;

const FACE_DIRS = array<vec3i, 6>(
    vec3i(1, 0, 0), vec3i(-1, 0, 0),
    vec3i(0, 1, 0), vec3i(0, -1, 0),
    vec3i(0, 0, 1), vec3i(0, 0, -1),
);

fn exposed_sides(p: vec3i) -> u32 {
    var mask = 0u;
    if (stops(voxel_at(p), true)) {
        for (var d = 0u; d < 6u; d++) {
            if (!stops(voxel_at(p + FACE_DIRS[d]), true)) { mask |= 1u << d; }
        }
    }
    return mask;
}

fn emit(mask: u32, head: u32, first: u32) {
    var k = first;
    for (var d = 0u; d < 6u; d++) {
        if ((mask & (1u << d)) != 0u) {
            mesh_faces[group_pages[k / RASTER_PAGE] * RASTER_PAGE + k % RASTER_PAGE] = vec2u(head | (d << 15u), 0u);
            k++;
        }
    }
}

// One workgroup covers 8x8x8 voxels, two per thread; 64 workgroups (4 x 4 x 4) cover a region.
@compute @workgroup_size(8, 8, 4)
fn mesh_near(
    @builtin(workgroup_id) wg: vec3u,
    @builtin(local_invocation_id) lid: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let slot = mesh_work[slot_count() + wg.z / 4u];
    let origin = mesh_regions[slot].xyz;
    let local0 = vec3u(wg.x * 8u, wg.y * 8u, (wg.z % 4u) * 8u) + lid;
    let local1 = local0 + vec3u(0u, 0u, 4u);
    let mask0 = exposed_sides(origin + vec3i(local0));
    let mask1 = exposed_sides(origin + vec3i(local1));
    let count0 = countOneBits(mask0);
    let count = count0 + countOneBits(mask1);
    var offset = 0u;
    if (count > 0u) { offset = atomicAdd(&group_count, count); }
    workgroupBarrier();
    if (li == 0u) {
        let total = atomicLoad(&group_count);
        let pages = (total + RASTER_PAGE - 1u) / RASTER_PAGE;
        var top = 0u;
        if (pages > 0u) {
            top = atomicSub(&mesh_alloc[ALLOC_TOP], pages);
            // An exhausted stack wraps; restore it and let the world pass trace instead.
            if (top < pages || top > page_count()) {
                atomicAdd(&mesh_alloc[ALLOC_TOP], pages);
                atomicStore(&mesh_alloc[ALLOC_OVERFLOW], 1u);
                top = RASTER_EMPTY;
            } else {
                atomicAdd(&mesh_alloc[ALLOC_STACK + page_count() + slot], total);
            }
        }
        group_top = top;
    }
    let top = workgroupUniformLoad(&group_top);
    if (top == RASTER_EMPTY) { return; }
    let total = atomicLoad(&group_count);
    let pages = (total + RASTER_PAGE - 1u) / RASTER_PAGE;
    if (li < pages) {
        let page = atomicLoad(&mesh_alloc[ALLOC_STACK + top - 1u - li]);
        group_pages[li] = page;
        mesh_pages[page] = slot;
        atomicMax(&mesh_alloc[0], (page + 1u) * RASTER_PAGE * 6u);
    }
    workgroupBarrier();
    for (var i = total + li; i < pages * RASTER_PAGE; i += 256u) {
        mesh_faces[group_pages[i / RASTER_PAGE] * RASTER_PAGE + i % RASTER_PAGE] = vec2u(RASTER_EMPTY, 0u);
    }
    if (count == 0u) { return; }
    let e = chunk_entry(origin >> vec3u(5u));
    let coarse = e != PROCEDURAL_FLAG && (e & UNIFORM_FLAG) == 0u && (e & COARSE_FLAG) != 0u;
    let flags = u32(coarse) << 26u;
    if (mask0 != 0u) {
        let p = origin + vec3i(local0);
        emit(mask0, local0.x | (local0.y << 5u) | (local0.z << 10u) | (voxel_at(p) << 18u) | flags, offset);
    }
    if (mask1 != 0u) {
        let p = origin + vec3i(local1);
        emit(mask1, local1.x | (local1.y << 5u) | (local1.z << 10u) | (voxel_at(p) << 18u) | flags, offset + count0);
    }
}

// One 32x32 slice per workgroup, one direction and region. Only coplanar faces
// of the same material/LOD merge. Edits rebuild the affected regions and halo.
var<workgroup> greedy_mask: array<u32, 1024>;
var<workgroup> greedy_rects: array<vec2u, 1024>;

@compute @workgroup_size(256)
fn mesh_greedy(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
    let slot = mesh_work[slot_count() + wg.z];
    let origin = mesh_regions[slot].xyz;
    let direction = wg.x;
    let axis = direction / 2u;
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let e = chunk_entry(origin >> vec3u(5u));
    let coarse = e != PROCEDURAL_FLAG && (e & UNIFORM_FLAG) == 0u && (e & COARSE_FLAG) != 0u;
    let flags = u32(coarse) << 26u;
    for (var i = li; i < 1024u; i += 256u) {
        var local = vec3u(0u);
        local[axis] = wg.y;
        local[u] = i % 32u;
        local[v] = i / 32u;
        let p = origin + vec3i(local);
        let m = voxel_at(p);
        var mask = 0u;
        if (stops(m, true) && !stops(voxel_at(p + FACE_DIRS[direction]), true)) { mask = m + 1u; }
        greedy_mask[i] = mask;
    }
    workgroupBarrier();
    if (li == 0u) {
        var total = 0u;
        for (var y = 0u; y < 32u; y++) {
            for (var x = 0u; x < 32u; x++) {
                let m = greedy_mask[y * 32u + x];
                if (m == 0u) { continue; }
                var width = 1u;
                while (x + width < 32u) {
                    if (greedy_mask[y * 32u + x + width] != m) { break; }
                    width++;
                }
                var height = 1u;
                while (y + height < 32u) {
                    var matching = true;
                    for (var dx = 0u; dx < width; dx++) {
                        if (greedy_mask[(y + height) * 32u + x + dx] != m) { matching = false; break; }
                    }
                    if (!matching) { break; }
                    height++;
                }
                for (var dy = 0u; dy < height; dy++) {
                    for (var dx = 0u; dx < width; dx++) { greedy_mask[(y + dy) * 32u + x + dx] = 0u; }
                }
                var local = vec3u(0u);
                local[axis] = wg.y;
                local[u] = x;
                local[v] = y;
                let head = local.x | (local.y << 5u) | (local.z << 10u) | (direction << 15u) | ((m - 1u) << 18u) | flags;
                greedy_rects[total] = vec2u(head, (width - 1u) | ((height - 1u) << 5u));
                total++;
            }
        }
        atomicStore(&group_count, total);
        let pages = (total + RASTER_PAGE - 1u) / RASTER_PAGE;
        var top = 0u;
        if (pages > 0u) {
            top = atomicSub(&mesh_alloc[ALLOC_TOP], pages);
            if (top < pages || top > page_count()) {
                atomicAdd(&mesh_alloc[ALLOC_TOP], pages);
                atomicStore(&mesh_alloc[ALLOC_OVERFLOW], 1u);
                top = RASTER_EMPTY;
            } else { atomicAdd(&mesh_alloc[ALLOC_STACK + page_count() + slot], total); }
        }
        group_top = top;
    }
    let top = workgroupUniformLoad(&group_top);
    if (top == RASTER_EMPTY) { return; }
    let total = atomicLoad(&group_count);
    let pages = (total + RASTER_PAGE - 1u) / RASTER_PAGE;
    if (li < pages) {
        let page = atomicLoad(&mesh_alloc[ALLOC_STACK + top - 1u - li]);
        group_pages[li] = page;
        mesh_pages[page] = slot;
        atomicMax(&mesh_alloc[0], (page + 1u) * RASTER_PAGE * 6u);
    }
    workgroupBarrier();
    for (var i = li; i < pages * RASTER_PAGE; i += 256u) {
        var face = vec2u(RASTER_EMPTY, 0u);
        if (i < total) { face = greedy_rects[i]; }
        mesh_faces[group_pages[i / RASTER_PAGE] * RASTER_PAGE + i % RASTER_PAGE] = face;
    }
}
