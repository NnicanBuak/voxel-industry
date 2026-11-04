// Natural voxel shading normals: local filters, distant fields and LOD selection.
// Included after common.wgsl (see `shader_src::COMMON`); everything that knows how the normal
// options are packed or how a normal is derived from the occupancy field lives here, so a
// precomputed cache can replace `local_surface_normal` without touching lighting callers.
// `hit_shading_normal` is the shared entry point for primary, shadow and GI hits.
// Occupancy derivatives are produced by voxel_normal_update.wgsl, never in a lighting hit.
// Options arrive in `frame.dims.y`; the packing is defined by `VoxelNormalCache::frame_flags`.

fn normal_filter_wide() -> bool { return (frame.dims.y & 256u) != 0u; }
fn normal_interpolated() -> bool { return (frame.dims.y & 512u) != 0u; }
// 0..1; zero keeps the geometric face normal.
fn normal_strength() -> f32 { return f32((frame.dims.y >> 16u) & 255u) / 255.0; }
fn normals_enabled() -> bool { return ((frame.dims.y >> 16u) & 255u) != 0u; }

// Keep the density direction on terrace risers instead of abruptly replacing tangent
// gradients with a vertical face normal. A face contribution bounds grazing directions;
// genuinely opposing gradients fade continuously to the geometric fallback. Geometry and
// shadow-ray offsets still use the original face normal in world.wgsl.
fn bounded_voxel_normal(gradient: vec3f, geometric: vec3f, strength: f32) -> vec3f {
    if (dot(gradient, gradient) < 1e-6) { return geometric; }
    let n = normalize(gradient);
    let facing = dot(n, geometric);
    let limited = normalize(n + geometric * max(0.18 - facing, 0.0));
    let trust = smoothstep(-0.25, 0.0, facing);
    return normalize(mix(geometric, limited, strength * trust));
}

fn local_surface_normal(p: vec3f, geometric: vec3f) -> vec3f {
    let inside = p - geometric * 0.001;
    var gradient = vec3f(0.0);
    if (!normal_interpolated()) {
        let cached = cached_voxel_gradient(vec3i(floor(inside)));
        if (cached.w == 0.0) { return geometric; }
        gradient = cached.xyz;
    }
    if (normal_interpolated()) {
        let q = inside - 0.5;
        let base = vec3i(floor(q));
        let f = fract(q);
        let first = normal_page_slot(base);
        if (first == 0xffffffffu) { return geometric; }
        if (all((base & vec3i(7)) < vec3i(7))) {
            // Most interpolation footprints fit one page: hash/validate it just once.
            for (var z=0; z<2; z++) { for (var y=0; y<2; y++) { for (var x=0; x<2; x++) {
                let w = select(vec3f(1.0)-f,f,vec3i(x,y,z)==vec3i(1));
                gradient += gradient_from_page(first,base+vec3i(x,y,z))*w.x*w.y*w.z;
            } } }
        } else {
            var pages = array<u32,8>(first,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu);
            for (var z=0; z<2; z++) { for (var y=0; y<2; y++) { for (var x=0; x<2; x++) {
                let cell = base+vec3i(x,y,z);
                let delta = vec3u((cell >> vec3u(3u)) - (base >> vec3u(3u)));
                let index = delta.x + delta.y*2u + delta.z*4u;
                var slot = pages[index];
                if (slot == 0xffffffffu) { slot = normal_page_slot(cell); pages[index] = slot; }
                if (slot == 0xffffffffu) { return geometric; }
                let w = select(vec3f(1.0)-f,f,vec3i(x,y,z)==vec3i(1));
                gradient += gradient_from_page(slot,cell)*w.x*w.y*w.z;
            } } }
        }
    }
    return bounded_voxel_normal(gradient, geometric, normal_strength());
}


// Minimum weight of the smooth density normal in natural-surface shading (0 = voxel faces).
const NATURAL_SMOOTH_NORMAL: f32 = 0.8;
// Fill of the fullest neighbouring chunk (0..1) below which the smooth normal of natural
// material gives way to the radial up vector, and above which it is used unchanged.
const NATURAL_MASS_MIN: f32 = 0.55;
const NATURAL_MASS_FULL: f32 = 0.9;

// A pixel-sized derivative of the coarse height field avoids shading subpixel voxel faces
// from orbit. Edited chunks continue to use their own brick-density normals.
fn procedural_normal(p: vec3f, footprint: f32) -> vec3f {
    let radial = p - frame.world.xyz;
    let up = normalize(radial);
    let axis = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(up.y) > 0.9);
    let x = normalize(cross(up, axis));
    let y = cross(up, x);
    let step = max(2.0 * heightmap_texel(), footprint * 2.0);
    let dx = (surface_height(radial + x * step) - surface_height(radial - x * step)) / (2.0 * step);
    let dy = (surface_height(radial + y * step) - surface_height(radial - y * step)) / (2.0 * step);
    return normalize(up - x * dx - y * dy);
}

// Smooth normal (xyz, zero where the field is flat) and the fill of the fullest chunk the
// gradient reads, up to one chunk outside the surrounding 2Р вЂ™РЎвЂ“ (w, 0..1). A low w means the field
// has no solid mass here: thin sand on a raised belt or grains in the air are smaller than a
// chunk, and their gradient direction is meaningless. Ground always has a full chunk in reach.
fn smooth_field(p: vec3f) -> vec4f {
    let g = p / 8.0 - 0.5;
    let b = vec3i(floor(g));
    let f = g - floor(g);
    var c: array<f32, 8>;
    var mass = 0.0;
    for (var i = 0; i < 8; i++) {
        c[i] = brick_fill(b + vec3i(i & 1, (i >> 1) & 1, i >> 2));
        mass = max(mass, c[i]);
    }
    var grad = vec3f(0.0);
    for (var i = 0; i < 8; i++) {
        let o = vec3i(i & 1, (i >> 1) & 1, i >> 2);
        // Opposite corner along each axis, and the brick one step outside the 2Р вЂ™РЎвЂ“ block.
        let side = select(vec3i(-1), vec3i(1), o == vec3i(1));
        let ox = brick_fill(b + o + vec3i(side.x, 0, 0));
        let oy = brick_fill(b + o + vec3i(0, side.y, 0));
        let oz = brick_fill(b + o + vec3i(0, 0, side.z));
        mass = max(mass, max(ox, max(oy, oz)));
        let gx = select(c[i ^ 1] - ox, ox - c[i ^ 1], o.x == 1);
        let gy = select(c[i ^ 2] - oy, oy - c[i ^ 2], o.y == 1);
        let gz = select(c[i ^ 4] - oz, oz - c[i ^ 4], o.z == 1);
        let w = select(1.0 - f, f, o == vec3i(1));
        grad += vec3f(gx, gy, gz) * (w.x * w.y * w.z);
    }
    if (dot(grad, grad) < 1e-6) {
        return vec4f(0.0, 0.0, 0.0, mass);
    }
    return vec4f(-normalize(grad), mass);
}

// Natural shading normal `sn` faded to the radial up vector where the density field has no solid
// mass (`mass` from smooth_field): such sand is lit like the ground it came from instead of by a
// sideways or downward gradient that left it nearly black. Bulky piles and the ground keep `sn`.
fn natural_mass_normal(sn: vec3f, p: vec3f, mass: f32) -> vec3f {
    let up = normalize(p - frame.world.xyz);
    let w = smoothstep(NATURAL_MASS_MIN, NATURAL_MASS_FULL, mass);
    if (dot(sn, sn) < 0.5) { return up; }
    let m = mix(up, sn, w);
    return select(up, normalize(m), dot(m, m) > 1e-4);
}

fn lod_normal(hit: Hit, fallback: vec3f) -> vec3f {
    if (hit.lod != 32) { return fallback; }
    let level = region_lod_level(chunk_entry(hit.cell >> vec3u(5u)), hit.t*pixel_angle());
    if (level == 0) { return fallback; }
    let a = resident_lod(hit.cell,level);
    let n = vec3f(vec3i(vec3u(a.z<<22u,a.z<<12u,a.z<<2u))>>vec3u(22u));
    if (dot(n,n)<1.0 || dot(n,fallback)<=0.0) { return fallback; }
    return normalize(n);
}

// Shading normal of a hit: the voxel face `n` up close, blended to the smooth surface normal as
// voxels shrink below a pixel. Shared with the G-buffer shadow pass, which starts its rays from it.
fn hit_shading_normal(hit: Hit, p: vec3f, n: vec3f, footprint: f32, natural: bool) -> vec3f {
    if (flat_shading()) { return n; }
    if (hit.lod == 32 && natural && !exact_voxels()) { return lod_normal(hit,n); }
    if (!natural || exact_voxels() || !normals_enabled()) { return n; }
    if (hit.lod == 1 && footprint <= 0.15) { return local_surface_normal(p,n); }
    // Shading normal: the voxel face up close, the smooth brick-density normal once voxels
    // shrink below a pixel (shadow rays also start above sub-pixel steps).
    var ns = n;
    // Natural ground is lit mostly by the smooth normal at every distance: lighting each 2.5 cm
    // step by its own face made bright treads, black risers and a visible border where the
    // smooth far shading begins. Voxel shapes stay readable through the corner AO. Coarse
    // clipmap hits have no voxels to show and are shaded entirely from the density field.
    var smooth_w = select(smoothstep(0.15, 0.65, footprint), 1.0, natural && hit.lod >= 16);
    if (natural) { smooth_w = max(smooth_w, NATURAL_SMOOTH_NORMAL); }
    if (exact_voxels()) { smooth_w = 0.0; }

    if (smooth_w > 0.0) {
        var sn = vec3f(0.0);
        var mass = 1.0;
        if (hit.lod == 16) { sn = procedural_normal(p, footprint); }
        else {
            let sf = smooth_field(p);
            sn = sf.xyz;
            mass = sf.w;
        }
        if (natural && hit.lod != 32) {
            let field = clip_field(p);
            let strength = length(field.gradient);
            if (strength > 3e-3) {
                // Continuous overlap between clipmap levels; exact nearby geometry keeps
                // its existing normal until the density cache's footprint is appropriate.
                // The cache normal fades where the height map replaces coarse levels.
                let weight = select(smoothstep(0.25, 1.0, footprint), 1.0, hit.lod >= 16) * min(strength, 1.0);
                let cached = -field.gradient / strength;
                if (dot(sn, sn) < 0.5) { sn = cached; }
                else { sn = normalize(mix(sn, cached, weight)); }
            }
        }
        if (natural && hit.lod < 16 && dot(sn, sn) > 0.5) {
            // Far exact terraces alias with the 8Р вЂ™РЎвЂ“ fill grid and shade as contour rings.
            // Where the voxels still follow the generator's surface, its height-map normal
            // (filtered to the pixel) is the same surface without the moirР вЂњР’В©; edits and
            // boulders depart from it and keep their voxel normal.
            let agree = (1.0 - smoothstep(1.0, 3.0, abs(analytic_density(p))))
                * smoothstep(0.15, EXACT_DETAIL_LIMIT, footprint);
            if (agree > 0.0) { sn = normalize(mix(sn, procedural_normal(p, footprint), agree)); }
        }
        if (natural && hit.lod < 16 && mass < NATURAL_MASS_FULL) {
            sn = natural_mass_normal(sn, p, mass);
        }
        if (dot(sn, sn) > 0.5) {
            ns = normalize(mix(n, sn, smooth_w));
        }
    }
    if (hit.lod == 1 && footprint < 0.65) {
        let local = local_surface_normal(p,n);
        if (dot(ns,n) <= 0.0) { return local; }
        return normalize(mix(local,ns,smoothstep(0.15,0.65,footprint)));
    }
    return ns;
}

// Higher-precision direction for reusing the final shading normal in the RT G-buffer.
fn pack_shading_normal(n: vec3f) -> u32 {
    let p = n / (abs(n.x)+abs(n.y)+abs(n.z));
    var oct = p.xy;
    if (p.z < 0.0) { oct = (1.0-abs(oct.yx))*select(vec2f(-1.0),vec2f(1.0),oct>=vec2f(0.0)); }
    return pack2x16snorm(oct);
}
fn unpack_shading_normal(word: u32) -> vec3f {
    let oct = unpack2x16snorm(word);
    var n = vec3f(oct,1.0-abs(oct.x)-abs(oct.y));
    if (n.z < 0.0) { n = vec3f((1.0-abs(n.yx))*select(vec2f(-1.0),vec2f(1.0),n.xy>=vec2f(0.0)),n.z); }
    return normalize(n);
}
