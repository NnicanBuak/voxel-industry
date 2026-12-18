// Persistent primary intersections. Colour/lighting never determine geometry validity.
struct CachedHit { point_age: vec4f, normal_lod: vec4f, cell_tags: vec4i };
struct CacheParams { size: vec4u, state: vec4u, previous_camera: vec4f, budget: vec4f };
@group(2) @binding(0) var<storage, read> old_hits: array<CachedHit>;
@group(2) @binding(1) var<storage, read_write> new_hits: array<CachedHit>;
@group(2) @binding(2) var<storage, read_write> cache_work: array<atomic<u32>>;
@group(2) @binding(3) var<uniform> cache: CacheParams;
@group(2) @binding(4) var<storage, read> dirty_tiles: array<u32>;
// Work header: coverage, rays, reused, fallback, GI rays, max age, reserved x10.
fn cache_linear(tid: vec3u) -> u32 { return tid.x + tid.y*4194240u; }
fn cache_pixels() -> u32 { return cache.size.x * cache.size.y; }
fn cache_tile(p: vec2u) -> u32 { return (p.y / 8u) * cache.size.z + p.x / 8u; }
fn cache_index(p: vec2u) -> u32 { return p.y * cache.size.x + p.x; }
fn cached_tags(r: CachedHit) -> u32 { return bitcast<u32>(r.cell_tags.w); }
fn cached_valid(r: CachedHit) -> bool { return (cached_tags(r) & 0x1000000u) != 0u; }
fn cached_surface(r: CachedHit) -> bool { return (cached_tags(r) & 0x2000000u) != 0u; }

// Three axis bits (axis 3 = radial) plus a sign bit. The shading normal never biases geometry.
fn cached_geometry_tag(r: CachedHit) -> u32 {
    let axis = (cached_tags(r) >> 8u) & 3u;
    if (axis == 3u) { return axis; }
    return axis | select(0u,4u,r.point_age[axis] > frame.cam_pos[axis]);
}
fn tagged_geometric_normal(tag: u32, point: vec3f) -> vec3f {
    let axis = tag & 3u;
    if (axis == 3u) { return normalize(point-frame.world.xyz); }
    return vec3f(axis_vec(i32(axis)))*select(1.0,-1.0,(tag & 4u)!=0u);
}
fn cached_geometric_normal(r: CachedHit) -> vec3f {
    return tagged_geometric_normal(cached_geometry_tag(r),r.point_age.xyz);
}

@compute @workgroup_size(64)
fn cache_clear(@builtin(global_invocation_id) tid: vec3u) {
    let i = cache_linear(tid); let n = cache_pixels();
    if (i < 16u) { atomicStore(&cache_work[i], 0u); }
    if (i < cache.size.z*cache.size.w) { atomicStore(&cache_work[16u+2u*n+i],0u); }
    if (i >= n) { return; }
    atomicStore(&cache_work[16u+i], 0xffffffffu);
    atomicStore(&cache_work[16u+n+i], 0xffffffffu);
}

struct ProjectedHit { pixel: vec2i, depth: u32, valid: bool };
fn project_cached(i: u32) -> ProjectedHit {
    var out: ProjectedHit;
    let r = old_hits[i];
    if (cache.state.y != 0u || !cached_valid(r)) { return out; }
    let surface = cached_surface(r);
    let relative = select(r.point_age.xyz, r.point_age.xyz-frame.cam_pos.xyz, surface);
    let clip = frame.view_proj * vec4f(relative, select(0.0, 1.0, surface));
    if (clip.w <= 0.0) { return out; }
    let ndc = clip.xy / clip.w;
    out.pixel = vec2i(floor((ndc * vec2f(0.5,-0.5) + 0.5) * vec2f(cache.size.xy)));
    out.depth = bitcast<u32>(select(1e30, length(relative), surface));
    out.valid = true;
    return out;
}

// Separate depth and owner arbitration avoids a race between two independent atomics.
@compute @workgroup_size(64)
fn cache_depth(@builtin(global_invocation_id) tid: vec3u) {
    if (cache_linear(tid) >= cache_pixels()) { return; }
    let q = project_cached(cache_linear(tid)); if (!q.valid) { return; }
    for (var y=0; y<select(1,2,cache.state.z!=0u); y++) { for (var x=0; x<select(1,2,cache.state.z!=0u); x++) {
        let p = q.pixel + vec2i(x,y);
        if (any(p < vec2i(0)) || any(p >= vec2i(cache.size.xy))) { continue; }
        atomicMin(&cache_work[16u+cache_index(vec2u(p))], q.depth);
    }}
}
@compute @workgroup_size(64)
fn cache_owner(@builtin(global_invocation_id) tid: vec3u) {
    if (cache_linear(tid) >= cache_pixels()) { return; }
    let q = project_cached(cache_linear(tid)); if (!q.valid) { return; }
    for (var y=0; y<select(1,2,cache.state.z!=0u); y++) { for (var x=0; x<select(1,2,cache.state.z!=0u); x++) {
        let p = q.pixel + vec2i(x,y);
        if (any(p < vec2i(0)) || any(p >= vec2i(cache.size.xy))) { continue; }
        let i = cache_index(vec2u(p));
        if (atomicLoad(&cache_work[16u+i]) == q.depth) {
            atomicMin(&cache_work[16u+cache_pixels()+i], cache_linear(tid));
        }
    }}
}
@compute @workgroup_size(64)
fn cache_coverage(@builtin(global_invocation_id) tid: vec3u) {
    if (cache_linear(tid) >= cache_pixels()) { return; }
    if (atomicLoad(&cache_work[16u+cache_pixels()+cache_linear(tid)]) != 0xffffffffu) {
        atomicAdd(&cache_work[0],1u);
    }
}

// High-priority silhouette/disocclusion tiles. No full ray march is needed here.
@compute @workgroup_size(64)
fn cache_classify(@builtin(global_invocation_id) tid: vec3u) {
    let i=cache_linear(tid); if (i>=cache_pixels() || cache.state.z==0u) { return; }
    let p=vec2u(i%cache.size.x,i/cache.size.x);
    let owner=atomicLoad(&cache_work[16u+cache_pixels()+i]);
    var urgent=owner==0xffffffffu;
    if (!urgent) {
        let hit=old_hits[owner];
        for (var a=0u;a<2u;a++) {
            let q=p+select(vec2u(0u,1u),vec2u(1u,0u),a==0u);
            if (any(q>=cache.size.xy)) {continue;}
            let other=atomicLoad(&cache_work[16u+cache_pixels()+cache_index(q)]);
            if (other==0xffffffffu) {urgent=true;continue;}
            let neighbour=old_hits[other];
            if (cached_surface(hit)!=cached_surface(neighbour) || (cached_surface(hit) &&
                (dot(hit.normal_lod.xyz,neighbour.normal_lod.xyz)<0.7 ||
                length(hit.point_age.xyz-neighbour.point_age.xyz)>max(2.0,distance(hit.point_age.xyz,frame.cam_pos.xyz)*pixel_angle()*4.0)))) {urgent=true;}
        }
    }
    if (urgent) {atomicStore(&cache_work[16u+2u*cache_pixels()+cache_tile(p)],1u);}
}

fn unpack_cached(r: CachedHit, pixel: vec2f) -> Hit {
    var h: Hit;
    h.axis = -1; h.lod = 1;
    if (!cached_surface(r)) { return h; }
    let tags = cached_tags(r);
    h.hit = true; h.mat = tags & 255u;
    h.axis = i32((tags >> 8u) & 3u);
    if (h.axis==3) { h.axis = -1; }
    h.lod = i32((tags >> 10u) & 63u);
    h.cell = r.cell_tags.xyz;
    let rd = pixel_ray(pixel);
    // Shading normals cannot tilt the plane of a cubic face.
    let n = cached_geometric_normal(r);
    let denom = dot(rd,n);
    if (abs(denom) < 1e-5) { h.hit = false; return h; }
    h.t = dot(r.point_age.xyz-frame.cam_pos.xyz,n) / denom;
    let p = frame.cam_pos.xyz + rd*h.t;
    // Do not extrapolate a cached face beyond its voxel or through a silhouette.
    let error = length(p-r.point_age.xyz);
    let reach = select(1.5, max(1.5,h.t*pixel_angle()*1.5), h.lod >= 16);
    if (h.t < 0.0 || error > reach) { h.hit = false; }
    let level = hit_lod_level(h.lod);
    let size = 1 << u32(level);
    let lo = vec3f(h.cell & vec3i(-size));
    let hi = lo + f32(size);
    if (!exact_voxels()) {
        let e = chunk_entry(h.cell >> vec3u(5u));
        var expected = 1;
        if (e == PROCEDURAL_FLAG) {
            let leaf = svo_cell(h.cell);
            var current = voxel_lod_level(h.cell, 0);
            if (leaf.size > 32) {
                let cap = min(i32(firstTrailingBit(u32(leaf.size))), LOD_SUPER_MAX_LEVEL);
                current = voxel_lod_level_capped(h.cell, 0, cap);
            }
            if (current > 0) { expected = 16 + current; }
        } else {
            let current = resident_cell_level(e, h.cell);
            if (current > 0) { expected = 32 + current; }
        }
        if (h.lod != expected) { h.hit = false; }
    }
    for (var a=0; a<3; a++) {
        if (a != h.axis && (p[a] < lo[a]-0.001 || p[a] > hi[a]+0.001)) { h.hit=false; }
    }
    return h;
}

struct CachedPixel { record: CachedHit, h: Hit };

// Primary hit of this pixel, reusing the cache when it is still valid; stored in `new_hits`.
fn cached_resolve(in: FullscreenOut) -> CachedPixel {
    normal_pixel_touch(vec2u(in.pos.xy));
    let p = vec2u(in.pos.xy); let i = cache_index(p);
    let owner = atomicLoad(&cache_work[16u+cache_pixels()+i]);
    var record: CachedHit; var h: Hit;
    var reuse = false;
    let tile = cache_tile(p);
    let full = cache.state.y != 0u || (cache.state.w & 2u)!=0u || atomicLoad(&cache_work[0])*2u < cache_pixels();
    if (owner != 0xffffffffu && !full && dirty_tiles[tile] == 0u && atomicLoad(&cache_work[16u+2u*cache_pixels()+tile])==0u) {
        record = old_hits[owner];
        let age = cache.state.x - u32(record.point_age.w);
        // Tiles rotate through four deadlines; the budget can bring extra work forward.
        let due = cache.state.z != 0u && (age >= 4u || ((tile+cache.state.x)&3u)==0u
            || f32((tile*1664525u+cache.state.x*1013904223u)&65535u)/65536.0 < cache.budget.x);
        if (!due) {
            h = unpack_cached(record,in.pos.xy);
            reuse = h.hit || !cached_surface(record);
        }
    }
    if (!reuse) {
        h = world_hit(in.pos.xy);
        atomicAdd(&cache_work[1],1u);
        var normal = vec3f(0.0);
        if (h.hit) {
            let ray = pixel_ray(in.pos.xy);
            let point = frame.cam_pos.xyz + ray * h.t;
            if (h.axis >= 0) { normal=vec3f(axis_vec(h.axis))*select(1.0,-1.0,ray[h.axis]>0.0); }
            else { normal=normalize(point-frame.world.xyz); }
            normal = hit_shading_normal(h, point, normal, h.t * pixel_angle(), materials[h.mat].w < -0.5);
        }
        record.point_age = vec4f(select(pixel_ray(in.pos.xy),frame.cam_pos.xyz+pixel_ray(in.pos.xy)*h.t,h.hit),f32(cache.state.x));
        record.normal_lod = vec4f(normal,f32(h.lod));
        let tags = h.mat | (select(u32(max(h.axis,0)),3u,h.axis<0)<<8u) | (u32(max(h.lod,1))<<10u)
            | 0u | 0x1000000u | select(0u,0x2000000u,h.hit);
        record.cell_tags = vec4i(h.cell,bitcast<i32>(tags));
    } else {
        atomicAdd(&cache_work[2],1u);
        if (h.hit) {
            let ray = pixel_ray(in.pos.xy);
            let point = frame.cam_pos.xyz+ray*h.t;
            record.point_age=vec4f(point,record.point_age.w);
            if (normal_pages_updated()) {
                var geometric = normalize(point-frame.world.xyz);
                if (h.axis>=0) { geometric=vec3f(axis_vec(h.axis))*select(1.0,-1.0,ray[h.axis]>0.0); }
                record.normal_lod=vec4f(hit_shading_normal(h,point,geometric,h.t*pixel_angle(),materials[h.mat].w < -0.5),record.normal_lod.w);
            }
        }
    }
    atomicMax(&cache_work[5],cache.state.x-u32(record.point_age.w));
    new_hits[i]=record;
    return CachedPixel(record, h);
}

@fragment
fn fs_cached(in: FullscreenOut) -> WorldOut {
    let resolved = cached_resolve(in);
    let record = resolved.record;
    let h = resolved.h;
    var out: WorldOut;
    if (!h.hit && (frame.dims.y & DEBUG_RAY_COST)==0u) {
        out.color=vec4f(sky(pixel_ray(in.pos.xy)),1.0); out.depth=0.0; return out;
    }
    let shade=shade_hit_with_normal(in.pos.xy,h,vec4f(record.normal_lod.xyz,1.0));
    out.color=shade.color; out.depth=shade.depth;
    return out;
}

// Smoothness Quality "Screen" splits the cached pass in two: this one only resolves hits, so the
// next one can read every neighbour's hit before shading.
@fragment
fn fs_cached_hits(in: FullscreenOut) -> @location(0) vec4f {
    let resolved = cached_resolve(in);
    return vec4f(0.0);
}

// Taps of the screen-space normal blur per side; 5x5 in total.
const SMOOTH_TAPS: i32 = 2;
// Largest tap spacing in pixels, which keeps the kernel local for close voxels.
const SMOOTH_MAX_STEP: f32 = 8.0;

// Teardown-style smoothing of the lighting normal; geometry keeps its flat voxel faces. Taps are
// spaced about half a voxel apart, so the blur reaches roughly one voxel at any distance. A tap
// counts only if it lies near the centre face plane (and the centre near its own): this rejects
// depth steps and thin silhouettes. Opposing normals are weighted out.
fn smoothed_cached_normal(px: vec2u, r: CachedHit, h: Hit) -> vec3f {
    let n0 = r.normal_lod.xyz;
    let p0 = r.point_age.xyz;
    let footprint = h.t * pixel_angle();
    let step = clamp(0.5 / max(footprint, 1e-4), 1.0, SMOOTH_MAX_STEP);
    // About one voxel of distance from the face plane, wider far away where a pixel spans several.
    let reach = max(1.25, footprint * 3.0);
    let size = vec2i(cache.size.xy);
    var sum = n0;
    var weight = 1.0;
    for (var y = -SMOOTH_TAPS; y <= SMOOTH_TAPS; y++) {
        for (var x = -SMOOTH_TAPS; x <= SMOOTH_TAPS; x++) {
            if (x == 0 && y == 0) { continue; }
            let q = vec2i(px) + vec2i(round(vec2f(f32(x), f32(y)) * step));
            if (any(q < vec2i(0)) || any(q >= size)) { continue; }
            let rq = new_hits[cache_index(vec2u(q))];
            if (!cached_surface(rq) || dot(rq.normal_lod.xyz, rq.normal_lod.xyz) < 0.5) { continue; }
            let offset = rq.point_age.xyz - p0;
            let plane = min(abs(dot(offset, n0)), abs(dot(offset, rq.normal_lod.xyz)));
            if (plane > reach) { continue; }
            let facing = smoothstep(-0.3, 0.1, dot(n0, rq.normal_lod.xyz));
            let w = facing * exp(-0.35 * f32(x * x + y * y));
            sum += rq.normal_lod.xyz * w;
            weight += w;
        }
    }
    let blended = sum / weight;
    return select(n0, normalize(blended), dot(blended, blended) > 1e-6);
}

@fragment
fn fs_cached_smooth(in: FullscreenOut) -> WorldOut {
    let px = vec2u(in.pos.xy);
    let record = new_hits[cache_index(px)];
    let h = unpack_cached(record, in.pos.xy);
    var out: WorldOut;
    if (!h.hit && (frame.dims.y & DEBUG_RAY_COST)==0u) {
        out.color=vec4f(sky(pixel_ray(in.pos.xy)),1.0); out.depth=0.0; return out;
    }
    let shade = shade_hit_with_normal(in.pos.xy, h, vec4f(smoothed_cached_normal(px, record, h), 1.0));
    out.color=shade.color; out.depth=shade.depth;
    return out;
}
