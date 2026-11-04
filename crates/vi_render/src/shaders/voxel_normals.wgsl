// Local per-voxel normals of natural ground: the shading normal of an exact surface voxel.
// Included after common.wgsl (see `shader_src::COMMON`); everything that knows how the normal
// options are packed or how a normal is derived from the occupancy field lives here, so a
// precomputed cache can replace `local_surface_normal` without touching the shading code.
// Options arrive in `frame.dims.y`; the packing is defined by `VoxelNormalCache::frame_flags`.

fn normal_filter_wide() -> bool { return (frame.dims.y & 256u) != 0u; }
fn normal_interpolated() -> bool { return (frame.dims.y & 512u) != 0u; }
// 0..1; zero keeps the geometric face normal.
fn normal_strength() -> f32 { return f32((frame.dims.y >> 16u) & 255u) / 255.0; }
fn normals_enabled() -> bool { return ((frame.dims.y >> 16u) & 255u) != 0u; }

// Local derivative of a separable binomial occupancy filter. Queries use world
// coordinates, so edits and neighbouring storage chunks share the same field.
fn local_voxel_normal(cell: vec3i) -> vec3f {
    var gradient = vec3f(0.0);
    let radius = select(1, 2, normal_filter_wide());
    for (var z = -radius; z <= radius; z++) {
        for (var y = -radius; y <= radius; y++) {
            for (var x = -radius; x <= radius; x++) {
                let d = vec3f(f32(x), f32(y), f32(z));
                var w = vec3f(2.0) - abs(d);
                if (radius == 2) {
                    // [1,4,6,4,1] smoothing, [-1,-2,0,2,1] derivative.
                    w = select(vec3f(4.0),vec3f(1.0),abs(d)>vec3f(1.0));
                    w = select(w,vec3f(6.0),d==vec3f(0.0));
                }
                var derivative = d;
                if (radius == 2) { derivative = sign(d) * select(vec3f(2.0),vec3f(1.0),abs(d)>vec3f(1.0)); }
                gradient -= solid_at(cell+vec3i(x,y,z)) * derivative * vec3f(w.y*w.z,w.x*w.z,w.x*w.y);
            }
        }
    }
    return gradient;
}
fn local_surface_normal(p: vec3f, geometric: vec3f) -> vec3f {
    let inside = p - geometric * 0.001;
    var gradient = local_voxel_normal(vec3i(floor(inside)));
    if (normal_interpolated()) {
        let q = inside - 0.5;
        let base = vec3i(floor(q));
        let f = fract(q);
        gradient = vec3f(0.0);
        for (var z=0; z<2; z++) { for (var y=0; y<2; y++) { for (var x=0; x<2; x++) {
            let w = select(vec3f(1.0)-f,f,vec3i(x,y,z)==vec3i(1));
            gradient += local_voxel_normal(base+vec3i(x,y,z))*w.x*w.y*w.z;
        } } }
    }
    if (dot(gradient,gradient)<1e-6) { return geometric; }
    let n = normalize(gradient);
    if (dot(n,geometric)<=0.0) { return geometric; }
    let strength = normal_strength();
    return normalize(mix(geometric,n,strength));
}

