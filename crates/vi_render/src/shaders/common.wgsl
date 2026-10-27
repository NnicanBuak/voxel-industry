// Shared by every pass: frame uniforms, the voxel world, ray traversal, sky and sun.
// World layout (see voxel_buffers.rs): grid (per 32³ chunk) -> tables (64 entries per dense
// chunk, one per 8³ brick) -> bricks (512 u8 voxels packed into 128 u32).
// An entry with UNIFORM_FLAG stores a material for the whole cell, otherwise a slot index.
// All positions and ray distances use world voxels: one voxel is exactly one unit.
// Frame-wide conversions and camera/sky constants are prepared on the CPU.

struct Frame {
    view_proj: mat4x4f,  // camera-relative: clip = view_proj * (world - cam_pos)
    cam_pos: vec4f,      // xyz (voxels), w = angle covered by one pixel
    cam_right: vec4f,    // xyz = camera right * tan(fov_y / 2) * aspect
    cam_up: vec4f,       // xyz = camera up * tan(fov_y / 2)
    cam_fwd: vec4f,
    sun_dir: vec4f,      // xyz, w = intensity
    earth_dir: vec4f,    // xyz, w = reciprocal sine of angular radius
    earth_x: vec4f,      // unit axes of the Earth disk, prepared on CPU
    earth_y: vec4f,
    world: vec4f,        // moon centre xyz, w = radius (voxels)
    resolution: vec4f,   // 2/width, 2/height, time (s), sun visibility 0..1
    highlight: vec4i,    // cell xyz, w = 1 when shown
    preview_center: vec4f, // oriented ghost box centre, w = 0 hidden / 1 valid / 2 blocked
    preview_x: vec4f,      // unit box axis xyz, half extent w (voxels)
    preview_y: vec4f,
    preview_z: vec4f,
    params: vec4f,       // near plane (voxels), internal/output resolution x and y, shadow softness (-1 off, 0 hard, 1 soft)
    lod_distances: vec4f, // xyz reserved, w shadow reach (world voxels)
    terrain: vec4f,      // min/max surface radius, height-map resolution, surface material
    dims: vec4u,         // regions per axis, debug flags, feedback seed, macro cells per axis
    anim: vec4f,         // x = progress through the current simulation tick (0..1),
                         // y = progressive block edge (1 = off), z = block phase, w = view stamp
    samples: vec4u,      // sparse sample cursor, count, tiles per row, total tiles
    clip_levels: array<vec4i, 8>, // toroidal origins (sample coordinates), voxel spacing
    previous_view_proj: mat4x4f,
    previous_cam_pos: vec4f,
    history_state: vec4u, // temporal motion/change, first still frame, reserved
    fog: vec4f, // start distance, extinction per voxel, outer sphere radius, scale height
    fog_color: vec4f, // linear RGB scattering tint
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read> tables: array<u32>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
// rgb albedo, w: -1 natural surface, 0 manufactured, 1 self-lit, 2 invisible (building hull).
@group(0) @binding(4) var<storage, read> materials: array<vec4f>;
@group(0) @binding(5) var<storage, read> chunk_flags: array<u32>;
@group(0) @binding(6) var<storage, read> brick_lod: array<vec4u>;
@group(0) @binding(7) var<storage, read_write> visible_chunks: array<atomic<u32>>;
@group(0) @binding(8) var height_map: texture_2d_array<f32>;
@group(0) @binding(9) var clip_samples: texture_2d_array<f32>;
@group(0) @binding(10) var clip_sampler: sampler;
// Four z-texels per texel, one per channel; see smooth_volume.rs.
@group(0) @binding(12) var smooth_volume: texture_2d_array<f32>;

const UNIFORM_FLAG: u32 = 0x80000000u;
const PROCEDURAL_FLAG: u32 = 0x40000000u;
const COARSE_FLAG: u32 = 0x20000000u;
const MAX_STEPS: i32 = 2400;
const SHADOW_STEPS: i32 = 600;
const DEBUG_ACTIVE_CHUNKS: u32 = 1u;
// Shows the class and traversal cost of every primary ray instead of the shaded world.
const DEBUG_RAY_COST: u32 = 2u;
// Frames are accumulated samples: shadow taps move to a new low-discrepancy position each frame
// (`frame.anim.z` is the sample index) and the history averages them.
const ACCUMULATE_SAMPLES: u32 = 4u;
// Experimental smooth voxels: near surfaces follow the iso level of a strongly smoothed
// occupancy field instead of cube faces. Flying grains remain cubes.
const SMOOTH_VOXELS: u32 = 8u;
// Pipeline-specialized so the normal renderer can drop the smooth tracing call graph.
override ENABLE_SMOOTH_VOXELS: bool = false;
override EVALUATE_SHADOWS: bool = true;
// NOTE: naga 25 SPIR-V output panics ("Expression is not cached") on overrides inside
// select(); test them in plain `if` branches only.
const SMOOTH_ISO: f32 = 0.5;
// Ray step while searching the smooth terrain surface, voxels.
const SMOOTH_STEP: f32 = 0.4;
// Thin manufactured surfaces keep a one-voxel filter; only their contact with terrain blends.
const SMOOTH_CONTACT: f32 = 0.08;
// Weight of invisible building hulls in the ground's smoothed occupancy. Terrain runs up to a
// building block and fillets into its base; the field's own surface stays about a third of a
// voxel inside the block, behind its rasterized faces.
const HULL_GROUND_FILL: f32 = 0.85;
// Ground occupancy of one voxel material: natural matter, or a hull at HULL_GROUND_FILL.
fn ground_fill(m: u32) -> f32 {
    if (m == 0u) { return 0.0; }
    let kind = materials[m].w;
    return select(select(0.0, HULL_GROUND_FILL, kind > 1.5), 1.0, kind < -0.5);
}
// Smooth occupancy window (smooth_volume.rs): texel edge in voxels and texels per axis.
const SMOOTH_SPACING: i32 = 2;
const SMOOTH_TEXELS: i32 = 128;
// Shadow rays are spread over a cone of this half-angle (tangent) around the sun direction.
// Far wider than the real sun: the penumbra grows with the distance to the occluder, so
// one-voxel steps blur into a gradient while large shadows keep their shape.
const SHADOW_CONE: f32 = 0.10;
// Taps per pixel; far away voxel-scale detail is already averaged out, so fewer are enough.
const SHADOW_TAPS_NEAR: i32 = 3;
const SHADOW_TAPS_FAR: i32 = 1;
const TERMINATOR_WRAP: f32 = 0.2;
// Natural surfaces ignore occluders lower than this above the local ground (voxels): single
// grains and the steps of a sliding slope would otherwise cast shadows that ripple every tick.
const SHADOW_MIN_HEIGHT: f32 = 3.0;
// Clipmap levels coarser than this many height-map texels give way to the height map.
const CLIP_ANALYTIC_TEXELS: f32 = 4.0;
// Upper bound of the skipped shadow-ray segment for a low sun, voxels.
const SHADOW_MAX_SKIP: f32 = 16.0;
// Share of ambient occlusion also applied to direct sunlight, so the gradient stays visible
// on lit ground instead of only in shade.
const AO_DIRECT: f32 = 0.35;
// Minimum weight of the smooth density normal in natural-surface shading (0 = voxel faces).
const NATURAL_SMOOTH_NORMAL: f32 = 0.8;
// Fill of the fullest neighbouring chunk (0..1) below which the smooth normal of natural
// material gives way to the radial up vector, and above which it is used unchanged.
const NATURAL_MASS_MIN: f32 = 0.55;
const NATURAL_MASS_FULL: f32 = 0.9;

struct FullscreenOut {
    @builtin(position) pos: vec4f,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) i: u32) -> FullscreenOut {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var o: FullscreenOut;
    o.pos = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

// Primary ray through a pixel centre given in framebuffer coordinates.
fn pixel_ray(frag: vec2f) -> vec3f {
    let ndc = vec2f(frag.x * frame.resolution.x - 1.0, 1.0 - frag.y * frame.resolution.y);
    return normalize(frame.cam_fwd.xyz + frame.cam_right.xyz * ndc.x + frame.cam_up.xyz * ndc.y);
}

// Reversed-Z depth of a point at ray distance `t` along unit direction `rd`, matching the
// infinite reversed perspective used for rasterized objects.
fn depth_of(t: f32, rd: vec3f) -> f32 {
    let near = frame.params.x;
    return near / max(t * dot(rd, frame.cam_fwd.xyz), near);
}

// Ray distance along `rd` for a reversed-Z depth value (0 = sky).
fn distance_of(depth: f32, rd: vec3f) -> f32 {
    if (depth <= 0.0) {
        return 1e9;
    }
    return frame.params.x / depth / max(dot(rd, frame.cam_fwd.xyz), 1e-4);
}

// ---------------------------------------------------------------- hashing / noise

fn pcg3(v_in: vec3u) -> vec3u {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

fn hash3f(p: vec3i) -> vec3f {
    return vec3f(pcg3(bitcast<vec3u>(p))) * (1.0 / 4294967296.0);
}

fn value_noise(p: vec3f) -> f32 {
    let i = vec3i(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash3f(i).x;
    let b = hash3f(i + vec3i(1, 0, 0)).x;
    let c = hash3f(i + vec3i(0, 1, 0)).x;
    let d = hash3f(i + vec3i(1, 1, 0)).x;
    let e = hash3f(i + vec3i(0, 0, 1)).x;
    let f1 = hash3f(i + vec3i(1, 0, 1)).x;
    let g = hash3f(i + vec3i(0, 1, 1)).x;
    let h = hash3f(i + vec3i(1, 1, 1)).x;
    return mix(mix(mix(a, b, u.x), mix(c, d, u.x), u.y), mix(mix(e, f1, u.x), mix(g, h, u.x), u.y), u.z);
}

fn fbm3(p: vec3f, octaves: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < octaves; i++) {
        sum += value_noise(q) * amp;
        q = q * 2.03 + vec3f(17.1, 3.7, 9.2);
        amp *= 0.5;
    }
    return sum;
}

// Rotates `v` by unit quaternion `q` (xyz vector part, w scalar).
fn quat_rotate(q: vec4f, v: vec3f) -> vec3f {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// ---------------------------------------------------------------- voxel access

fn world_size() -> i32 {
    return i32(frame.dims.x) * 32;
}

fn chunk_entry(c: vec3i) -> u32 {
    let n = i32(frame.dims.w);
    let root = c >> vec3u(3u);
    let page = grid[u32(root.x + root.y * n + root.z * n * n)];
    if (page == PROCEDURAL_FLAG) { return PROCEDURAL_FLAG; }
    let local = c & vec3i(7);
    return grid[page + u32(local.x + local.y * 8 + local.z * 64)];
}

fn brick_voxel(slot: u32, local: vec3i) -> u32 {
    let li = u32(local.x + local.y * 8 + local.z * 64);
    return (bricks[slot * 128u + (li >> 2u)] >> ((li & 3u) * 8u)) & 0xFFu;
}

struct CubeTexel {
    face: i32,
    // Height-map texel coordinate before clamping (texel centres at integers).
    p: vec2f,
};

// The same cube-map orientation as vi_world::CubeMap.
fn cube_texel(d: vec3f) -> CubeTexel {
    let a = abs(d);
    var face = 0;
    var uv = vec2f(0.0);
    if (a.x >= a.y && a.x >= a.z) {
        if (d.x > 0.0) { face = 0; uv = vec2f(-d.z, d.y) / a.x; }
        else { face = 1; uv = vec2f(d.z, d.y) / a.x; }
    } else if (a.y >= a.z) {
        if (d.y > 0.0) { face = 2; uv = vec2f(d.x, -d.z) / a.y; }
        else { face = 3; uv = vec2f(d.x, d.z) / a.y; }
    } else {
        if (d.z > 0.0) { face = 4; uv = vec2f(d.x, d.y) / a.z; }
        else { face = 5; uv = vec2f(-d.x, d.y) / a.z; }
    }
    var texel: CubeTexel;
    texel.face = face;
    texel.p = (uv * 0.5 + 0.5) * frame.terrain.z - 0.5;
    return texel;
}

// Bilinear surface radius in direction `d`, the same sampling as vi_world::CubeMap.
fn surface_height(d: vec3f) -> f32 {
    let texel = cube_texel(d);
    let face = texel.face;
    let limit = i32(frame.terrain.z) - 1;
    let p = clamp(texel.p, vec2f(0.0), vec2f(f32(limit)));
    let lo = vec2i(floor(p));
    let hi = min(lo + vec2i(1), vec2i(limit));
    let f = fract(p);
    return mix(mix(textureLoad(height_map, lo, face, 0).x, textureLoad(height_map, vec2i(hi.x, lo.y), face, 0).x, f.x),
        mix(textureLoad(height_map, vec2i(lo.x, hi.y), face, 0).x, textureLoad(height_map, hi, face, 0).x, f.x), f.y);
}

fn procedural_material(p: vec3f) -> u32 {
    let d = p - frame.world.xyz;
    let r = length(d);
    if (r > frame.terrain.y) { return 0u; }
    if (r < frame.terrain.x) { return u32(frame.terrain.w); }
    return select(0u, u32(frame.terrain.w), r < surface_height(d));
}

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

// ---------------------------------------------------------------- 3D clipmaps
// Eight fixed 64³ windows, spacing 4..512 voxels. World-aligned toroidal addresses keep
// retained samples unchanged when a window moves; only entering slabs are regenerated.
struct ClipField {
    density: f32, // positive inside; world-voxel scale, not a safe sphere-tracing distance
    gradient: vec3f,
    level: u32,
};

// Edge of one height-map texel on the mean surface, voxels. Scales with the moon radius
// and the configured height-map resolution.
fn heightmap_texel() -> f32 {
    return frame.world.w * 1.5707963 / frame.terrain.z;
}

// Weight (0..1) of the exact height-map field over a clipmap level. A cache level much
// coarser than the height map smooths the moon into a blob and swells above exact nearby
// regions; the height map already is the generalized relief, so it takes over there. The
// threshold follows the world size, so small and large moons switch at the same relief scale.
fn clip_analytic_weight(level: u32) -> f32 {
    return smoothstep(CLIP_ANALYTIC_TEXELS, 2.0 * CLIP_ANALYTIC_TEXELS,
        f32(frame.clip_levels[level].w) / heightmap_texel());
}

// Signed height above the procedural surface field (positive inside), voxels.
fn analytic_density(p: vec3f) -> f32 {
    let radial = p - frame.world.xyz;
    return surface_height(radial) - length(radial);
}

// ---------------------------------------------------------------- empty space skipping
// Mip m of `height_map` holds the highest surface radius over 2^m x 2^m base texels.

// First clipmap level the height map replaces entirely, and every coarser one with it;
// 8 when there is none. Beyond the finer windows the density field is purely analytic.
fn first_analytic_level() -> u32 {
    for (var level = 0u; level < 8u; level++) {
        if (clip_analytic_weight(level) >= 1.0) { return level; }
    }
    return 8u;
}

// Highest surface radius in the cone of directions the segment p0..p1 spans (world voxels);
// the global maximum where the cone leaves its cube face.
fn max_surface_radius(p0: vec3f, p1: vec3f) -> f32 {
    let u0 = normalize(p0 - frame.world.xyz);
    let u1 = normalize(p1 - frame.world.xyz);
    let cosine = dot(u0, u1);
    if (cosine < 0.5) { return frame.terrain.y; }
    let half_angle = 0.5 * acos(clamp(cosine, -1.0, 1.0));
    let texel = cube_texel(u0 + u1);
    let res = frame.terrain.z;
    // A texel spans at least (2 / res) / 3 radians anywhere on the cube; one more texel
    // covers bilinear filtering.
    let reach = half_angle * res * 1.5 + 1.0;
    if (any(texel.p - reach < vec2f(0.0)) || any(texel.p + reach > vec2f(res - 1.0))) {
        return frame.terrain.y;
    }
    let levels = textureNumLevels(height_map);
    let m = min(u32(ceil(log2(max(2.0 * reach, 1.0)))), levels - 1u);
    let size = vec2i(textureDimensions(height_map, m));
    let tile = f32(1u << m);
    // The span is at most one tile long, so it touches at most 2 x 2 tiles.
    let lo = clamp(vec2i(floor((texel.p - reach) / tile)), vec2i(0), size - 1);
    let hi = clamp(vec2i(floor((texel.p + reach) / tile)), vec2i(0), size - 1);
    var highest = 0.0;
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            highest = max(highest, textureLoad(height_map, vec2i(x, y), texel.face, i32(m)).x);
        }
    }
    return highest;
}

// Closest distance of the segment p0..p1 to the moon centre, voxels.
fn segment_min_radius(p0: vec3f, p1: vec3f) -> f32 {
    let d = p1 - p0;
    let s = clamp(dot(frame.world.xyz - p0, d) / max(dot(d, d), 1e-6), 0.0, 1.0);
    return distance(p0 + d * s, frame.world.xyz);
}

fn segment_hits_box(p0: vec3f, p1: vec3f, lo: vec3f, hi: vec3f) -> bool {
    let inv = 1.0 / safe_dir(p1 - p0);
    let ta = (lo - p0) * inv;
    let tb = (hi - p0) * inv;
    let enter = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z));
    let leave = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    return leave >= max(enter, 0.0) && enter <= 1.0;
}

fn clip_contains(p: vec3f, level: u32) -> bool {
    let info = frame.clip_levels[level];
    let g = p / f32(info.w) - vec3f(info.xyz);
    return all(g >= vec3f(2.0)) && all(g < vec3f(61.0));
}

// Positive cubic B-spline weights: continuous slopes across texel boundaries without
// overshooting occupancy. XY pairs use hardware bilinear filtering; Z stays in its layer.
fn cubic_weights(f: f32) -> vec4f {
    let a = 1.0 - f;
    return vec4f(a * a * a, 3.0 * f * f * f - 6.0 * f * f + 4.0,
        -3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0, f * f * f) / 6.0;
}

struct CubicXY {
    low: vec2f,
    high: vec2f,
    high_weight: vec2f,
};

fn cubic_xy(g: vec2f) -> CubicXY {
    let x = cubic_weights(fract(g.x));
    let y = cubic_weights(fract(g.y));
    let low_weight = vec2f(x.x + x.y, y.x + y.y);
    let high_weight = vec2f(x.z + x.w, y.z + y.w);
    var kernel: CubicXY;
    kernel.low = floor(g) - 0.5 + vec2f(x.y, y.y) / low_weight;
    kernel.high = floor(g) + 1.5 + vec2f(x.w, y.w) / high_weight;
    kernel.high_weight = high_weight;
    return kernel;
}

fn cubic_clip_sample(p: vec3f, level: u32) -> vec4f {
    let g = p / f32(frame.clip_levels[level].w) - 0.5;
    let kernel = cubic_xy(g.xy);
    let z_weights = cubic_weights(fract(g.z));
    var result = vec4f(0.0);
    for (var z = 0; z < 4; z++) {
        var plane = vec4f(0.0);
        for (var i = 0; i < 4; i++) {
            let high = vec2i(i & 1, (i >> 1) & 1) == vec2i(1);
            let uv = select(kernel.low, kernel.high, high) / 64.0;
            let weight = select(1.0 - kernel.high_weight, kernel.high_weight, high);
            plane += textureSampleLevel(clip_samples, clip_sampler, uv,
                i32(level) * 64 + ((i32(floor(g.z)) + z - 1) & 63), 0.0) * weight.x * weight.y;
        }
        result += plane * z_weights[z];
    }
    return result;
}

fn clip_level_field(p: vec3f, level: u32) -> ClipField {
    let step = f32(frame.clip_levels[level].w);
    let g = p / step - 0.5;
    let z = i32(floor(g.z));
    let uv = p.xy / (step * 64.0);
    // Hardware bilinear XY, explicit wrapped Z. Layer filtering never crosses into
    // another clipmap level, including when the toroidal Z origin wraps through zero.
    let a = textureSampleLevel(clip_samples, clip_sampler, uv, i32(level) * 64 + (z & 63), 0.0);
    let b = textureSampleLevel(clip_samples, clip_sampler, uv, i32(level) * 64 + ((z + 1) & 63), 0.0);
    var sample = mix(a, b, fract(g.z));
    if ((frame.dims.y & SMOOTH_VOXELS) != 0u) { sample = cubic_clip_sample(p, level); }
    var field: ClipField;
    field.density = sample.x * step;
    field.gradient = -sample.yzw;
    field.level = level;
    let exact = clip_analytic_weight(level);
    if (exact > 0.0) {
        // Normals fade with the weight; callers fall back to height-map or voxel normals.
        field.density = mix(field.density, analytic_density(p), exact);
        field.gradient *= 1.0 - exact;
    }
    return field;
}

fn clip_field(p: vec3f) -> ClipField {
    for (var level = 0u; level < 8u; level++) {
        if (!clip_contains(p, level)) { continue; }
        // The height map fully replaces this level and every coarser one (the weight grows
        // with spacing), so their cache samples would be mixed away: skip the fetches.
        if (clip_analytic_weight(level) >= 1.0) {
            var analytic: ClipField;
            analytic.density = analytic_density(p);
            analytic.gradient = vec3f(0.0);
            analytic.level = level;
            return analytic;
        }
        var fine = clip_level_field(p, level);
        let info = frame.clip_levels[level];
        // Continuous camera position controls blending; the snapped cache origin only
        // controls residency. Crossing a slab boundary cannot shift the blend band.
        let offset = abs((p - frame.cam_pos.xyz) / f32(info.w));
        let radius = max(max(offset.x, offset.y), offset.z);
        // Wide overlap, smooth in both position and camera motion. No binary selection
        // of occupancy masks, screen-space dithering or transparent double surfaces.
        let blend = smoothstep(18.0, 28.0, radius);
        if (level < 7u && blend > 0.0 && clip_contains(p, level + 1u)) {
            let coarse = clip_level_field(p, level + 1u);
            fine.density = mix(fine.density, coarse.density, blend);
            fine.gradient = mix(fine.gradient, coarse.gradient, blend);
        } else if (level == 7u && blend > 0.0) {
            fine.density = mix(fine.density, analytic_density(p), blend);
            fine.gradient *= 1.0 - blend;
        }
        return fine;
    }
    var field: ClipField;
    field.density = analytic_density(p);
    field.gradient = vec3f(0.0);
    field.level = 8u;
    return field;
}

// A trilinear field is a convex combination of its corners. All-negative corners
// prove this entire interpolation cell empty, independently of its stored normals.
fn clip_cell_empty(p: vec3f, level: u32) -> bool {
    let step = f32(frame.clip_levels[level].w);
    let c = vec3i(floor(p / step - 0.5));
    for (var i = 0u; i < 8u; i++) {
        let q = c + vec3i(i32(i & 1u), i32((i >> 1u) & 1u), i32(i >> 2u));
        if (textureLoad(clip_samples, q.xy & vec2i(63), i32(level) * 64 + (q.z & 63), 0).x >= 0.0) { return false; }
    }
    return true;
}

fn request_detail(cell: vec3i, distance: f32) {
    if (distance * pixel_angle() > 4.0) { return; }
    if (any(cell < vec3i(0)) || any(cell >= vec3i(world_size()))) { return; }
    let c = cell >> vec3u(5u);
    let n = frame.dims.x;
    let id = u32(c.x) + u32(c.y) * n + u32(c.z) * n * n + 1u;
    var candidate = id;
    // Mix all address bits before selecting a slot. Masking the low product bits made
    // regions 65536 addresses apart collide forever. Rotate the seed each render frame
    // so bounded-table overflow can retry even while simulation is paused.
    var key = id ^ frame.dims.z;
    key = (key ^ (key >> 16u)) * 0x7feb352du;
    key = (key ^ (key >> 15u)) * 0x846ca68bu;
    var slot = (key ^ (key >> 16u)) & 65535u;
    for (var probe = 0; probe < 4; probe++) {
        // Keep the larger id and carry the displaced smaller id to the next slot.
        // Atomic max is supported by the Vulkan, HLSL and GLSL shader translators.
        // Like the original bounded probe table, overflow drops a detail request;
        // an unstreamed surface requests its detail again on subsequent frames.
        let old = atomicMax(&visible_chunks[slot], candidate);
        if (old == 0u || old == candidate) { return; }
        candidate = min(old, candidate);
        slot = (slot + 1u) & 65535u;
    }
}

// A material the ray stops at. Primary rays pass through building hulls (the buildings are
// drawn as objects); shadow rays and AO treat hulls as solid.
fn stops(m: u32, skip_hidden: bool) -> bool {
    return m != 0u && !(skip_hidden && materials[m].w > 1.5);
}

fn voxel_at(p: vec3i) -> u32 {
    if (any(p < vec3i(0)) || any(p >= vec3i(world_size()))) {
        return 0u;
    }
    let e = chunk_entry(p >> vec3u(5u));
    if (e == PROCEDURAL_FLAG) { return procedural_material(vec3f(p) + 0.5); }
    if ((e & UNIFORM_FLAG) != 0u) {
        return e & 0xFFu;
    }
    let l = p & vec3i(31);
    let b = l >> vec3u(3u);
    let be = tables[(e & ~COARSE_FLAG) * 64u + u32(b.x + b.y * 4 + b.z * 16)];
    if ((be & UNIFORM_FLAG) != 0u) {
        return be & 0xFFu;
    }
    return brick_voxel(be, l & vec3i(7));
}

// Voxels drawn as moving cubes are already air in the GPU copy (see `GpuWorld::set_hidden`).
fn solid_at(p: vec3i) -> f32 {
    return select(0.0, 1.0, voxel_at(p) != 0u);
}

// Fraction of non-air voxels in the 8³ brick with brick coordinate `b`.
fn brick_fill(b: vec3i) -> f32 {
    let p = b * 8;
    if (any(p < vec3i(0)) || any(p >= vec3i(world_size()))) {
        return 0.0;
    }
    let e = chunk_entry(p >> vec3u(5u));
    if (e == PROCEDURAL_FLAG) { return select(0.0, 1.0, procedural_material(vec3f(p) + 4.0) != 0u); }
    if ((e & UNIFORM_FLAG) != 0u) {
        return select(0.0, 1.0, (e & 0xFFu) != 0u);
    }
    let lb = b & vec3i(3);
    let be = tables[(e & ~COARSE_FLAG) * 64u + u32(lb.x + lb.y * 4 + lb.z * 16)];
    if ((be & UNIFORM_FLAG) != 0u) {
        return select(0.0, 1.0, (be & 0xFFu) != 0u);
    }
    return f32(brick_lod[be].w) / 512.0;
}

// Representative material of a chunk sample, without individual voxel reads.
fn field_material(b: vec3i) -> u32 {
    let p = b * 8;
    if (any(p < vec3i(0)) || any(p >= vec3i(world_size()))) { return 0u; }
    let e = chunk_entry(p >> vec3u(5u));
    if (e == PROCEDURAL_FLAG) { return procedural_material(vec3f(p) + 4.0); }
    if ((e & UNIFORM_FLAG) != 0u) { return e & 255u; }
    let l = b & vec3i(3);
    let be = tables[(e & ~COARSE_FLAG) * 64u + u32(l.x + l.y * 4 + l.z * 16)];
    if ((be & UNIFORM_FLAG) != 0u) { return be & 255u; }
    return (brick_lod[be].z >> 8u) & 255u;
}

// Continuous far field of resident terrain, including edits outside camera clipmaps.
// Residency belongs to simulation/streaming; it must never force exact distant geometry.
fn resident_field(p: vec3f) -> f32 {
    let g = p / 8.0 - 0.5;
    let b = vec3i(floor(g));
    let f = fract(g);
    var density = 0.0;
    for (var i = 0; i < 8; i++) {
        let o = vec3i(i & 1, (i >> 1) & 1, i >> 2);
        let w = select(1.0 - f, f, o == vec3i(1));
        // Hulls are rasterized separately and must not inflate terrain.
        if (stops(field_material(b + o), true)) {
            density += brick_fill(b + o) * w.x * w.y * w.z;
        }
    }
    return (density - 0.5) * 8.0;
}

// Whether `p` lies in a region with explicit GPU data (edited, streamed or a coarse proxy).
fn resident_at(p: vec3f) -> bool {
    let v = vec3i(floor(p));
    return all(v >= vec3i(0)) && all(v < vec3i(world_size())) && chunk_entry(v >> vec3u(5u)) != PROCEDURAL_FLAG;
}

fn terrain_field(p: vec3f, resident: bool) -> ClipField {
    if (!resident) { return clip_field(p); }
    var field: ClipField;
    field.density = resident_field(p);
    field.gradient = vec3f(0.0);
    field.level = 0u;
    return field;
}

fn far_material(p: vec3f) -> u32 {
    let b = vec3i(floor(p / 8.0 - 0.5));
    var best = 0.0;
    var material = u32(frame.terrain.w);
    for (var i = 0; i < 8; i++) {
        let q = b + vec3i(i & 1, (i >> 1) & 1, i >> 2);
        let m = field_material(q);
        let fill = brick_fill(q);
        if (fill > best && stops(m, true)) { best = fill; material = m; }
    }
    return material;
}

// Surface normal of the brick-fill density field at `p`. Far away, voxel faces alternate
// between lit tops and dark sides faster than pixels can resolve, which shows up as contour
// ripples; this normal shades the generalized surface. Gradients are taken by central
// differences at the eight surrounding brick centres and interpolated, so the normal is
// continuous across 8³ chunk borders (the plain trilinear gradient jumps there and shades
// curved ground as flat panels).
fn smooth_normal(p: vec3f) -> vec3f {
    return smooth_field(p).xyz;
}

// Smooth normal (xyz, zero where the field is flat) and the fill of the fullest chunk the
// gradient reads, up to one chunk outside the surrounding 2³ (w, 0..1). A low w means the field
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
        // Opposite corner along each axis, and the brick one step outside the 2³ block.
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

// ---------------------------------------------------------------- traversal

struct Hit {
    hit: bool,
    t: f32,
    mat: u32,
    cell: vec3i,
    axis: i32,
    // 1/8: voxel cells; 16: procedural field; 32: resident edited field.
    lod: i32,
    // Traversal iterations spent by the ray, for the ray cost view.
    steps: i32,
    // `t` lies on the smooth voxel surface rather than on a cube face.
    smooth_surface: bool,
};

// Moves the ray out of the cell [cmin, cmin + size) and returns the exit parameter.
// The next voxel is derived with integers: the exit axis steps explicitly and the other axes
// are clamped into the cell. Re-deriving it from floor(position) alone is not robust for rays
// nearly parallel to a face, where f32 error exceeds any epsilon and the ray stalls.
fn advance(ro: vec3f, rd: vec3f, inv: vec3f, cmin: vec3i, size: i32, vox: ptr<function, vec3i>, axis: ptr<function, i32>) -> f32 {
    let bound = vec3f(cmin) + select(vec3f(0.0), vec3f(f32(size)), inv > vec3f(0.0));
    let tt = (bound - ro) * inv;
    var t = tt.x;
    var a = 0;
    if (tt.y < t) { t = tt.y; a = 1; }
    if (tt.z < t) { t = tt.z; a = 2; }
    var v = clamp(vec3i(floor(ro + rd * t)), cmin, cmin + vec3i(size - 1));
    let next = select(cmin[a] - 1, cmin[a] + size, rd[a] > 0.0);
    v = select(v, vec3i(next), vec3i(0, 1, 2) == vec3i(a));
    *vox = v;
    *axis = a;
    return t;
}

fn safe_dir(rd: vec3f) -> vec3f {
    let tiny = vec3f(1e-7);
    return select(rd, select(-tiny, tiny, rd >= vec3f(0.0)), abs(rd) < tiny);
}

// Angle covered by one pixel, radians.
fn pixel_angle() -> f32 {
    return frame.cam_pos.w;
}

// Hierarchical DDA: region (32) -> chunk (8) -> exact voxel (1). `vox` is the current
// voxel; each level derives its cell from it, so leaving an inner loop resumes the outer one.
// `t_base` is the camera distance of the ray origin, so secondary rays use the same LOD.
fn trace(ro: vec3f, rd_in: vec3f, tmax: f32, max_steps: i32, t_base: f32, skip_hidden: bool) -> Hit {
    var hit: Hit;
    hit.hit = false;
    hit.axis = -1;
    hit.lod = 1;
    hit.smooth_surface = false;
    let rd = safe_dir(rd_in);
    let inv = 1.0 / rd;
    let size_i = world_size();
    let size = f32(size_i);

    let ta = (vec3f(0.0) - ro) * inv;
    let tb = (vec3f(size) - ro) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(tlo.x, tlo.y), tlo.z);
    let t_exit = min(min(thi.x, thi.y), thi.z);
    if (t_exit < max(t_enter, 0.0)) {
        return hit;
    }
    var t = max(t_enter, 0.0);
    var axis = -1;
    var vox = clamp(vec3i(floor(ro + rd * t)), vec3i(0), vec3i(size_i - 1));
    if (t_enter > 0.0) {
        axis = select(select(2, 1, tlo.y >= tlo.z), 0, tlo.x >= tlo.y && tlo.x >= tlo.z);
        let entered = select(size_i - 1, 0, rd[axis] > 0.0);
        vox = select(vox, vec3i(entered), vec3i(0, 1, 2) == vec3i(axis));
    }
    // Primary rays inside solid terrain must leave the initial solid volume first.
    // Internal solid/solid boundaries are hidden faces; shadow rays still hit solid origins.
    var seeking_air = false;
    if (skip_hidden && all(ro >= vec3f(0.0)) && all(ro < vec3f(size))) {
        // A restarted Smooth search is still the same camera ray. Its new origin can be
        // inside a candidate cube but outside the smoothed surface; skipping that solid
        // volume would jump over the actual surface and leave holes on grazing slopes.
        seeking_air = stops(voxel_at(vox), true)
            && ((frame.dims.y & SMOOTH_VOXELS) == 0u || t_base <= 0.0);
    }
    let t_end = min(t_exit, tmax);
    var steps = 0;
    // Field at the current `t` when the previous iteration ended a procedural interval here.
    var carried = false;
    var carry: ClipField;
    // Outside the window of the last cache-blended level, the field is the height map alone.
    let analytic_from = first_analytic_level();
    // Last coarse proxy region that requested its detail, so each crossing asks only once.
    var requested_region = vec3i(-1);
    var window_lo = vec3f(0.0);
    var window_hi = vec3f(0.0);
    if (analytic_from > 0u && analytic_from < 8u) {
        let info = frame.clip_levels[analytic_from - 1u];
        let spacing = f32(info.w);
        window_lo = (vec3f(info.xyz) + 1.0) * spacing;
        window_hi = (vec3f(info.xyz) + 62.0) * spacing;
    }

    loop {
        if (t > t_end || steps > max_steps) { break; }
        if (any(vox < vec3i(0)) || any(vox >= vec3i(size_i))) { break; }
        steps++;
        let use_carry = carried;
        carried = false;
        let cc = vox >> vec3u(5u);
        let e = chunk_entry(cc);
        // A coarse proxy keeps one sample per chunk, so grates, thin decks and small rocks can
        // be missing and the ray crosses the region without a hit. Visibility of the crossing
        // itself requests the exact data; otherwise lost detail could never be loaded again.
        if (skip_hidden && (e & (COARSE_FLAG | UNIFORM_FLAG)) == COARSE_FLAG && any(cc != requested_region)) {
            requested_region = cc;
            request_detail(vox, t + t_base);
        }
        let resident_far = e != PROCEDURAL_FLAG && (t + t_base) * pixel_angle() > 1.0;
        if (e == PROCEDURAL_FLAG || resident_far) {
            // Skip a whole unallocated macro cell if it cannot intersect the moon.
            let macro_cell = cc >> vec3u(3u);
            let mn = i32(frame.dims.w);
            let root = grid[u32(macro_cell.x + macro_cell.y * mn + macro_cell.z * mn * mn)];
            let macro_min = vec3f(macro_cell * 256);
            let nearest = clamp(frame.world.xyz, macro_min, macro_min + 256.0);
            if (!resident_far && root == PROCEDURAL_FLAG && distance(nearest, frame.world.xyz) > frame.terrain.y) {
                seeking_air = false;
                t = advance(ro, rd, inv, macro_cell * 256, 256, &vox, &axis);
                continue;
            }
            // A coarse cell can be empty where the exact surface is slightly higher.
            // Request the crossed surface region as well as the final hit, otherwise
            // that hole never asks for its own data. Shadow rays do not enqueue work.
            let requesting = !resident_far && skip_hidden && (t + t_base) * pixel_angle() <= 4.0;
            if (requesting) {
                let region_center = vec3f(cc * 32) + 16.0;
                let radial = region_center - frame.world.xyz;
                if (abs(length(radial) - surface_height(radial)) <= 48.0) {
                    request_detail(vox, t + t_base);
                }
            }
            // Empty space above the height map: cross a whole procedural region or macro cell
            // without sampling when the segment stays above the highest surface under it.
            // Only the analytic field applies there, so no surface is skipped. While detail is
            // requested, the margin keeps every skipped region at least 68 voxels from the
            // surface, beyond the 48-voxel request band.
            if (!resident_far && analytic_from < 8u) {
                let margin = select(1.0, 96.0, requesting);
                var size = select(32, 256, root == PROCEDURAL_FLAG);
                var skipped = false;
                loop {
                    var skip_vox = vox;
                    var skip_axis = axis;
                    let exit_t = advance(ro, rd, inv, vox & vec3i(-size), size, &skip_vox, &skip_axis);
                    let p0 = ro + rd * t;
                    let p1 = ro + rd * exit_t;
                    // Cheap rejections first: no longer than a normal interval, inside a cache
                    // window, or below the lowest surface. Above the highest one no fetch is needed.
                    var clear = exit_t > t + 16.0
                        && !(analytic_from > 0u && segment_hits_box(p0, p1, window_lo, window_hi));
                    var lowest = 0.0;
                    if (clear) {
                        lowest = segment_min_radius(p0, p1) - margin;
                        clear = lowest > frame.terrain.x;
                    }
                    if (clear && lowest <= frame.terrain.y) {
                        clear = lowest > max_surface_radius(p0, p1);
                    }
                    if (clear) {
                        seeking_air = false;
                        t = exit_t;
                        vox = skip_vox;
                        axis = skip_axis;
                        skipped = true;
                        break;
                    }
                    if (size <= 32) { break; }
                    size = 32;
                }
                if (skipped) { continue; }
            }
            // A missing region inside the near zone is not a far-field surface. Filtered
            // density can swell into that gap from its resident neighbours and briefly
            // occlude LOD0 while asynchronous streaming catches up. Traverse the generator's
            // voxel silhouette here, requesting full detail above, until that data arrives.
            if (!resident_far && (t + t_base) * pixel_angle() <= 1.0) {
                loop {
                    if (t > t_end || steps > max_steps || any((vox >> vec3u(5u)) != cc)) { break; }
                    if ((t + t_base) * pixel_angle() > 1.0) { break; }
                    steps++;
                    let m = procedural_material(vec3f(vox) + 0.5);
                    if (!stops(m, skip_hidden)) { seeking_air = false; }
                    if (stops(m, skip_hidden) && !seeking_air) {
                        hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox;
                        hit.axis = axis; hit.lod = 1; hit.steps = steps;
                        return hit;
                    }
                    t = advance(ro, rd, inv, vox, 1, &vox, &axis);
                }
                continue;
            }
            var field: ClipField;
            if (use_carry && !resident_far) { field = carry; } else { field = terrain_field(ro + rd * t, resident_far); }
            let level = field.level;
            // Empty-cell proofs come from cache samples, so they hold only while the cache,
            // not the height map, defines both blended levels.
            // The eight-corner empty proof bounds the linear field only; cubic Smooth
            // also reads neighbouring cells, so it cannot use that proof to skip them.
            if ((frame.dims.y & SMOOTH_VOXELS) == 0u && !resident_far && level >= 3u && level < 7u && clip_analytic_weight(level + 1u) <= 0.0) {
                let step = frame.clip_levels[level].w;
                let point = ro + rd * t;
                if (field.density < -f32(step) * 0.75 && clip_cell_empty(point, level) && clip_cell_empty(point, level + 1u)) {
                    // Both levels are empty, so every weight in their overlap is safe.
                    // Bound by both interpolation cells and the current unedited region
                    // or macro cell: a cache skip must never jump over explicit edits.
                    var next_vox = vox;
                    var next_axis = axis;
                    let cap_size = select(32, 256, root == PROCEDURAL_FLAG);
                    var next_t = advance(ro, rd, inv, vox & vec3i(-cap_size), cap_size, &next_vox, &next_axis);
                    for (var k = 0; k < 2; k++) {
                        let s = step << u32(k);
                        let cell = vec3i(floor(point / f32(s) - 0.5)) * s + vec3i(s / 2);
                        var candidate_vox = vox;
                        var candidate_axis = axis;
                        let candidate_t = advance(ro, rd, inv, cell, s, &candidate_vox, &candidate_axis);
                        if (candidate_t < next_t) { next_t = candidate_t; next_vox = candidate_vox; next_axis = candidate_axis; }
                    }
                    if (next_t > t) { seeking_air = false; t = next_t; vox = next_vox; axis = next_axis; continue; }
                }
            }
            // Reconstruct a continuous isosurface. Bound each interval by its current
            // region, so a step cannot skip an edited cave or an explicit building.
            let interval = select(16, 4, resident_far);
            let coarse = vox & vec3i(-interval);
            let previous_axis = axis;
            let next_t = min(advance(ro, rd, inv, coarse, interval, &vox, &axis), t_end);
            let d0 = field.density;
            let mid_t = (t + next_t) * 0.5;
            let dm = terrain_field(ro + rd * mid_t, resident_far).density;
            let end_field = terrain_field(ro + rd * next_t, resident_far);
            let d1 = end_field.density;
            if (seeking_air) {
                // Exit surfaces face away from the camera. Continue from an air sample,
                // so a later entrance is still visible, including across field regions.
                if (d0 < 0.0) { seeking_air = false; }
                else {
                    if (dm < 0.0) {
                        t = mid_t;
                        vox = vec3i(floor(ro + rd * t));
                    } else {
                        t = next_t;
                        if (t >= t_end) { break; }
                    }
                    continue;
                }
            }
            if (d0 >= 0.0 || dm >= 0.0 || d1 >= 0.0) {
                var lo = t;
                var hi = select(next_t, mid_t, dm >= 0.0);
                if (d0 >= 0.0) { hi = t; }
                for (var refine = 0; refine < 8; refine++) {
                    let middle = (lo + hi) * 0.5;
                    if (terrain_field(ro + rd * middle, resident_far).density >= 0.0) { hi = middle; }
                    else { lo = middle; }
                }
                hit.hit = true; hit.t = hi; hit.mat = u32(frame.terrain.w);
                if (resident_far) { hit.mat = far_material(ro + rd * hi); }
                hit.cell = clamp(vec3i(floor(ro + rd * hi)), cc * 32, cc * 32 + vec3i(31));
                hit.axis = previous_axis; hit.lod = select(16, 32, resident_far); hit.steps = steps;
                return hit;
            }
            if (next_t >= t_end) { break; }
            t = next_t;
            carry = end_field;
            carried = !resident_far;
            continue;
        }
        if ((e & UNIFORM_FLAG) != 0u) {
            let m = e & 0xFFu;
            if (!stops(m, skip_hidden)) { seeking_air = false; }
            if (stops(m, skip_hidden) && !seeking_air) {
                hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis; hit.lod = 1; hit.steps = steps;
                return hit;
            }
            t = advance(ro, rd, inv, cc * 32, 32, &vox, &axis);
            continue;
        }
        loop {
            if (t > t_end || steps > max_steps) { break; }
            if (any((vox >> vec3u(5u)) != cc)) { break; }
            steps++;
            let bc = vox >> vec3u(3u);
            let lb = bc & vec3i(3);
            let be = tables[(e & ~COARSE_FLAG) * 64u + u32(lb.x + lb.y * 4 + lb.z * 16)];
            if ((be & UNIFORM_FLAG) != 0u) {
                let m = be & 0xFFu;
                if (!stops(m, skip_hidden)) { seeking_air = false; }
                if (stops(m, skip_hidden) && !seeking_air) {
                    hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis;
                    hit.lod = select(1, 8, (e & COARSE_FLAG) != 0u); hit.steps = steps;
                    return hit;
                }
                t = advance(ro, rd, inv, bc * 8, 8, &vox, &axis);
                continue;
            }
            // Only nearby surfaces descend to exact voxels, regardless of machine activity.
            loop {
                if (t > t_end || steps > max_steps || any((vox >> vec3u(3u)) != bc)) { break; }
                steps++;
                let m = brick_voxel(be, vox & vec3i(7));
                if (!stops(m, skip_hidden)) { seeking_air = false; }
                if (stops(m, skip_hidden) && !seeking_air) {
                    hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis; hit.lod = 1; hit.steps = steps;
                    return hit;
                }
                t = advance(ro, rd, inv, vox, 1, &vox, &axis);
            }
        }
    }
    hit.steps = steps;
    return hit;
}

// @smooth-voxel-functions-start
fn smooth_voxels() -> bool {
    return ENABLE_SMOOTH_VOXELS && (frame.dims.y & SMOOTH_VOXELS) != 0u;
}

// Minimum texel of the smooth occupancy window; the same formula as SmoothVolume::prepare.
fn smooth_origin() -> vec3f {
    return floor(frame.cam_pos.xyz / f32(SMOOTH_SPACING * 8)) * 8.0 - f32(SMOOTH_TEXELS / 2);
}

// Occupancy (0..1) of the strongly smoothed world at `p`. Inside the window around the camera
// it reads the 4³-box occupancy cache with trilinear filtering; farther out the density
// clipmaps, which smooth over four voxels and more. The two blend over the window's border.
fn smooth_density(p: vec3f) -> f32 {
    var corners = far_corners();
    return smooth_density_cached(p, &corners);
}

// Chunk fills around the last far sample. A surface search steps a fraction of a voxel at a
// time, so consecutive samples mostly share their eight chunks.
struct FarCorners {
    cell: vec3i,
    fill: array<f32, 8>,
};

fn far_corners() -> FarCorners {
    var corners: FarCorners;
    corners.cell = vec3i(-0x7fffffff);
    return corners;
}

fn smooth_density_cached(p: vec3f, corners: ptr<function, FarCorners>) -> f32 {
    var near = 0.0;
    let w = smooth_window_weight(p);
    if (w > 0.0) {
        let g = p / f32(SMOOTH_SPACING) - 0.5;
        let kernel = cubic_xy(g.xy);
        let z_weights = cubic_weights(fract(g.z));
        for (var z = 0; z < 4; z++) {
            let plane = i32(floor(g.z)) + z - 1;
            for (var i = 0; i < 4; i++) {
                let high = vec2i(i & 1, (i >> 1) & 1) == vec2i(1);
                let uv = select(kernel.low, kernel.high, high) / f32(SMOOTH_TEXELS);
                let weight = select(1.0 - kernel.high_weight, kernel.high_weight, high);
                near += textureSampleLevel(smooth_volume, clip_sampler, uv, (plane >> 2u) & 31, 0.0)[plane & 3]
                    * weight.x * weight.y * z_weights[z];
            }
        }
        if (w >= 1.0) { return near; }
    }
    return mix(smooth_far_density(p, corners), near, w);
}

// Occupancy (0..1) of the smooth field outside the near window. Edited regions use their own
// chunk fill, like distant resident rays: coarse clipmap levels hand over to the height map,
// which is the moon before any digging, so piles and pits there would find no surface and
// vanish. Natural matter and building hulls count as in the near window.
fn smooth_far_density(p: vec3f, corners: ptr<function, FarCorners>) -> f32 {
    if (resident_at(p)) {
        let g = p / 8.0 - 0.5;
        let b = vec3i(floor(g));
        let f = g - floor(g);
        if (any(b != (*corners).cell)) {
            (*corners).cell = b;
            for (var i = 0; i < 8; i++) {
                (*corners).fill[i] = natural_brick_fill(b + vec3i(i & 1, (i >> 1) & 1, i >> 2));
            }
        }
        var occupancy = 0.0;
        for (var i = 0; i < 8; i++) {
            let w = select(1.0 - f, f, vec3i(i & 1, (i >> 1) & 1, i >> 2) == vec3i(1));
            occupancy += (*corners).fill[i] * w.x * w.y * w.z;
        }
        return occupancy;
    }
    let field = clip_field(p);
    let step = select(f32(frame.clip_levels[min(field.level, 7u)].w), 4.0, field.level > 7u);
    return clamp(0.5 + 0.5 * field.density / step, 0.0, 1.0);
}

// Ground fill (0..1) of the 8³ brick `b` by its dominant material (ground_fill). One storage
// walk instead of separate `field_material` and `brick_fill` reads: this runs at every step of
// a smooth surface search outside the near window.
fn natural_brick_fill(b: vec3i) -> f32 {
    let p = b * 8;
    if (any(p < vec3i(0)) || any(p >= vec3i(world_size()))) { return 0.0; }
    let e = chunk_entry(p >> vec3u(5u));
    var m = 0u;
    var fill = 1.0;
    if (e == PROCEDURAL_FLAG) {
        m = procedural_material(vec3f(p) + 4.0);
    } else if ((e & UNIFORM_FLAG) != 0u) {
        m = e & 0xFFu;
    } else {
        let l = b & vec3i(3);
        let be = tables[(e & ~COARSE_FLAG) * 64u + u32(l.x + l.y * 4 + l.z * 16)];
        if ((be & UNIFORM_FLAG) != 0u) {
            m = be & 0xFFu;
        } else {
            let lod = brick_lod[be];
            m = (lod.z >> 8u) & 0xFFu;
            fill = f32(lod.w) / 512.0;
        }
    }
    return fill * ground_fill(m);
}

struct StructureField {
    density: f32,
    material: u32,
    cell: vec3i,
};

// Interpolate manufactured occupancy at voxel centres instead of feeding thin bars and
// grates into the terrain's wide blur. Hidden collision hulls participate in shadows only.
fn structure_field(p: vec3f, skip_hidden: bool) -> StructureField {
    let g = p - 0.5;
    let lo = vec3i(floor(g));
    let f = fract(g);
    var field: StructureField;
    var strongest = 0.0;
    for (var z = 0; z < 2; z++) {
        for (var y = 0; y < 2; y++) {
            for (var x = 0; x < 2; x++) {
                let cell = lo + vec3i(x, y, z);
                let m = voxel_at(cell);
                if (!stops(m, skip_hidden) || materials[m].w < -0.5) { continue; }
                let w = select(1.0 - f, f, vec3i(x, y, z) == vec3i(1));
                let weight = w.x * w.y * w.z;
                field.density += weight;
                if (weight > strongest) {
                    strongest = weight;
                    field.material = m;
                    field.cell = cell;
                }
            }
        }
    }
    return field;
}

// Smooth each model independently, then join them over a narrow contact band. The maximum
// displacement from this union is a fraction of a voxel, preserving the deck's open cells.
fn smooth_field_at(p: vec3f, skip_hidden: bool) -> f32 {
    var corners = far_corners();
    return smooth_field_cached(p, skip_hidden, &corners);
}

fn smooth_field_cached(p: vec3f, skip_hidden: bool, corners: ptr<function, FarCorners>) -> f32 {
    let ground = smooth_density_cached(p, corners);
    let structure = structure_field(p, skip_hidden).density;
    let h = max(SMOOTH_CONTACT - abs(ground - structure), 0.0) / SMOOTH_CONTACT;
    return max(ground, structure) + h * h * SMOOTH_CONTACT * 0.25;
}

// Outward normal of the smoothed surface. Differences one texel (two voxels) to each side
// span the creases of the trilinear field, which would otherwise shade as bands. Outside the
// near window the chunk-fill field creases at every chunk centre, which on a long slope shades
// as stripes a metre apart; the interpolated chunk gradient of `smooth_field` is continuous.
fn smooth_voxel_normal(p: vec3f, fallback: vec3f) -> vec3f {
    let thin = smoothstep(0.2, 0.45, structure_field(p, true).density);
    let near = max(smooth_window_weight(p), thin);
    var far = vec3f(0.0);
    if (near < 1.0) {
        far = smooth_field(p).xyz;
        if (near <= 0.0 && dot(far, far) > 0.5) { return far; }
    }
    let h = mix(2.0, 0.25, thin);
    // One call site in a loop: each smooth_field_at call inlines both occupancy filters.
    var samples: array<f32, 6>;
    for (var k = 0; k < 6; k++) {
        let offset = select(vec3f(0.0), vec3f(select(h, -h, (k & 1) == 1)), axis_mask(u32(k / 2)));
        samples[k] = smooth_field_at(p + offset, true);
    }
    let g = vec3f(samples[0] - samples[1], samples[2] - samples[3], samples[4] - samples[5]);
    var n = fallback;
    if (dot(g, g) >= 1e-8) { n = -normalize(g); }
    if (dot(far, far) < 0.5) { return n; }
    return normalize(mix(far, n, near));
}

// Reach (0..1) of the near occupancy window at `p`; beyond it the clipmaps smooth twice as wide.
fn smooth_window_weight(p: vec3f) -> f32 {
    let g = p / f32(SMOOTH_SPACING) - smooth_origin();
    let edge = min(min(min(g.x, g.y), g.z), f32(SMOOTH_TEXELS) - max(max(g.x, g.y), g.z));
    return smoothstep(2.0, 10.0, edge);
}

// First crossing of the smoothed surface near an exact voxel hit at `t0`, or -1. The filter
// moves surfaces by up to about one filter width from the cube faces: hollows fill in front
// of them, ridges and corners are cut behind. `scale` widens the search for coarser fields.
fn smooth_crossing(ro: vec3f, rd: vec3f, t0: f32, scale: f32, tmax: f32, skip_hidden: bool) -> f32 {
    var t = max(t0 - 2.5 * scale, 0.0);
    var corners = far_corners();
    let end = min(t0 + 3.5 * scale, tmax);
    // Even a terrain candidate can have a thin structure immediately behind it.
    let step = min(SMOOTH_STEP * scale, 0.4);
    // The start sample, the march and five bisection steps share one field evaluation, so
    // the occupancy filters are inlined once. `refine` is -2 at the start, -1 while marching,
    // then the bisection step.
    var refine = -2;
    var sample_t = t;
    var lo = 0.0;
    var hi = 0.0;
    loop {
        let inside = smooth_field_cached(ro + rd * sample_t, skip_hidden, &corners) >= SMOOTH_ISO;
        if (refine == -2) {
            if (inside) { return t; }
            refine = -1;
        } else if (refine == -1) {
            if (inside) {
                lo = t;
                hi = sample_t;
                refine = 0;
            } else {
                t = sample_t;
            }
        } else {
            if (inside) { hi = sample_t; } else { lo = sample_t; }
            refine++;
            if (refine == 5) { return hi; }
        }
        if (refine == -1) {
            if (t >= end) { return -1.0; }
            sample_t = min(t + step, end);
        } else {
            sample_t = (lo + hi) * 0.5;
        }
    }
    return -1.0;
}

// @smooth-voxel-functions-end

// Primary and shadow rays. In smooth mode voxel traversal only supplies candidate distances:
// every visible hit must come from the smoothed occupancy field or an already smooth clipmap
// surface; exact voxel faces are never returned as geometry.
// NOTE: this is the only call of `trace`, and callers reach it through one call each. The
// driver inlines every call site, so each extra one multiplied cold compile time.
fn trace_surface(ro: vec3f, rd: vec3f, tmax: f32, max_steps: i32, t_base: f32, skip_hidden: bool, smoothed: bool) -> Hit {
    var hit: Hit;
    var offset = 0.0;
    var steps = 0;
    for (var attempt = 0; attempt < 16; attempt++) {
        hit = trace(ro + rd * offset, rd, tmax - offset, max_steps - steps, t_base + offset, skip_hidden);
        if (!smoothed) { return hit; }
        // @smooth-voxel-surface-start
        steps += hit.steps;
        if (!hit.hit) { break; }
        // Clipmap hits are already continuous isosurfaces, not cube faces.
        if (hit.lod >= 16) {
            hit.t += offset;
            hit.smooth_surface = true;
            hit.steps = steps;
            return hit;
        }
        let t0 = offset + hit.t;
        let scale = max(f32(hit.lod), mix(2.0, 1.0, smooth_window_weight(ro + rd * t0)));
        let t = smooth_crossing(ro, rd, t0, scale, tmax, skip_hidden);
        if (t >= 0.0) {
            hit.t = t;
            let point = ro + rd * t;
            let structure = structure_field(point, skip_hidden);
            if (structure.density > smooth_density(point) && structure.material != 0u) {
                hit.mat = structure.material;
                hit.cell = structure.cell;
            } else if (materials[hit.mat].w >= -0.5) {
                // A manufactured candidate may lead to terrain behind it; do not paint
                // that terrain with the candidate's metal material.
                hit.mat = u32(frame.terrain.w);
                hit.cell = vec3i(floor(point));
            }
            hit.smooth_surface = true;
            hit.steps = steps;
            return hit;
        }
        offset = t0 + 3.5 * scale;
        if (offset >= tmax || steps >= max_steps) { break; }
        // @smooth-voxel-surface-end
    }
    // No smooth crossing was found. Do not fall back to the candidate cube: that would put
    // voxel-shaped patches back into the smooth mode.
    hit.hit = false;
    hit.smooth_surface = false;
    hit.steps = steps;
    return hit;
}

fn shadow_hit(p: vec3f, direction: vec3f, t_base: f32) -> bool {
    var smoothed = false;
    // @smooth-voxel-shadow-start
    // Scene objects share a pipeline between modes, so use the frame flag here.
    smoothed = (frame.dims.y & SMOOTH_VOXELS) != 0u;
    // @smooth-voxel-shadow-end
    return trace_surface(p, direction, frame.lod_distances.w, SHADOW_STEPS, t_base, false, smoothed).hit;
}

// Whether the sun is blocked from `p` (world voxels); `t_base` is the camera distance of `p`.
fn in_shadow(p: vec3f, t_base: f32) -> bool {
    return shadow_hit(p, frame.sun_dir.xyz, t_base);
}

// Fraction of the sun visible from `p`. Rays are spread over a cone far wider than the real
// sun: the penumbra grows with the distance to the occluder, so one-voxel steps blur into a
// gradient while large shadows keep their shape. Taps follow a spiral rotated per pixel
// (interleaved gradient noise), leaving fine grain instead of bands. Far away voxel-scale
// detail is averaged out already, so fewer taps are used.
fn soft_shadow(p: vec3f, t_base: f32, frag: vec2f) -> f32 {
    let sun = frame.sun_dir.xyz;
    // The user selects shadow softness independently of resolution and progressive mode.
    let softness = frame.params.w;
    // Shadows off: no sun rays at all, the most expensive part of shading a pixel.
    if (softness < 0.0) {
        return 1.0;
    }
    let tx = normalize(cross(sun, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(sun.y) > 0.9)));
    let ty = cross(sun, tx);
    let accumulate = (frame.dims.y & ACCUMULATE_SAMPLES) != 0u;
    let sample_index = select(0.0, frame.anim.z, accumulate);
    // Golden-ratio steps rotate the spiral and shift its radii each frame, so the taps of
    // successive frames interleave instead of repeating.
    let rot = 6.2831853 * fract(52.9829189 * fract(dot(frag, vec2f(0.06711056, 0.00583715)))
        + sample_index * 0.61803399);
    let radial = select(0.5, fract(0.5 + sample_index * 0.75487767), accumulate);
    // Hard shadows trace one ray along the sun itself, through the same single call site.
    let taps = select(select(SHADOW_TAPS_NEAR, SHADOW_TAPS_FAR, t_base * pixel_angle() > 0.5), 1, softness == 0.0);
    var lit = 0.0;
    for (var i = 0; i < taps; i++) {
        var d = sun;
        if (softness != 0.0) {
            // A single far tap follows the sun itself: a rotated cone offset would turn every
            // distant penumbra into per-pixel dither.
            let r = select(sqrt((f32(i) + radial) / f32(taps)), 0.0, taps == 1);
            let a = rot + f32(i) * 2.3999632;
            d = normalize(sun + (tx * cos(a) + ty * sin(a)) * (r * SHADOW_CONE * softness));
        }
        lit += select(1.0, 0.0, shadow_hit(p, d, t_base));
    }
    return lit / f32(taps);
}

// Shadow ray start of a natural surface or grain. The first part of the ray is skipped so that
// only occluders taller than SHADOW_MIN_HEIGHT above the ground cast shadows. The skip uses
// the radial up vector, not the voxel face, so it is identical for neighbouring voxels.
// Large rocks and buildings closer than the skip still shadow: the ray then starts inside them.
// Callers pass the result to their single soft_shadow call.
fn natural_shadow_start(p: vec3f) -> vec3f {
    // Smoothed terrain no longer needs to skip cube-sized occluders near its surface.
    if ((frame.dims.y & SMOOTH_VOXELS) != 0u) { return p; }
    let sun = frame.sun_dir.xyz;
    let up = normalize(p - frame.world.xyz);
    let skip = min(SHADOW_MIN_HEIGHT / max(dot(up, sun), 0.05), SHADOW_MAX_SKIP);
    return p + sun * skip;
}

// Albedo factor of natural ground at `cell`, summed in stops over three scales: bright and
// dark provinces (~600 voxels), patches (~110 voxels) and mottling (~22 voxels). Each scale
// fades to neutral once the pixel footprint (voxels) would alias it. Still no per-voxel noise,
// so moving grains do not sparkle. Shared by the world and by grains in flight so both match.
fn natural_blotch(cell: vec3i, footprint: f32) -> f32 {
    let p = vec3f(cell);
    let province = fbm3(p * 0.0017 + vec3f(31.7, 5.3, 12.9), 2);
    var stops = 0.6 * (smoothstep(0.3, 0.6, province) * 2.0 - 1.0);
    let patch_fade = 1.0 - smoothstep(20.0, 60.0, footprint);
    if (patch_fade > 0.0) {
        let patches = fbm3(p * 0.009 + vec3f(4.1, 27.3, 8.6), 2);
        stops += patch_fade * 0.55 * (smoothstep(0.25, 0.6, patches) * 2.0 - 1.0);
    }
    let fine = 1.0 - smoothstep(6.0, 20.0, footprint);
    if (fine > 0.0) {
        let blotch = fbm3(p * 0.045, 3);
        stops += fine * 0.3 * (smoothstep(0.25, 0.65, blotch) * 2.0 - 1.0);
    }
    // Where all scales agree the factor would reach 0.37..2.7; clamp so bright ground stays
    // below anorthosite and dark ground above basalt.
    return clamp(exp2(stops), 0.5, 1.9);
}

// Solid fraction (0..1) of the density field around `p`, sampled `reach` voxels off the
// surface. Cache levels store density saturated at one sample step, the height map an exact
// distance: normalizing by the smaller of the two keeps open flat ground at zero for both.
fn clip_occupancy(p: vec3f, reach: f32) -> f32 {
    let field = clip_field(p);
    // Once the height map enters the blend, the field shows the moon before any digging: a
    // crater wall would be occluded by the ground removed in front of it. Edited regions use
    // their own chunk fill there.
    if ((field.level > 6u || clip_analytic_weight(field.level + 1u) > 0.0) && resident_at(p)) {
        return clamp(resident_field(p) / 8.0 + 0.5, 0.0, 1.0);
    }
    let step = select(f32(frame.clip_levels[min(field.level, 7u)].w), reach, field.level > 7u);
    return clamp(0.5 + 0.5 * field.density / min(step, reach), 0.0, 1.0);
}

// Wide-radius ambient occlusion (1 = open) from the smooth density field: samples along the
// shading normal at 4, 8 and 16 voxels, scaled up with the pixel footprint so sub-pixel
// voxel steps never modulate it. Pits, crevices and the feet of slopes darken in continuous
// gradients that do not change by whole voxels while sand moves. Building hulls are not
// part of the cache; their contact darkening comes from the per-voxel corner AO.
fn wide_ao(p: vec3f, n: vec3f, footprint: f32) -> f32 {
    let k = 4.0 * max(1.0, footprint);
    let occ = 0.45 * clip_occupancy(p + n * k, k)
        + 0.35 * clip_occupancy(p + n * (2.0 * k), 2.0 * k)
        + 0.25 * clip_occupancy(p + n * (4.0 * k), 4.0 * k);
    return clamp(1.0 - occ, 0.25, 1.0);
}

// ---------------------------------------------------------------- sky

fn earth_color(rd: vec3f, sun: vec3f) -> vec4f {
    let e = frame.earth_dir.xyz;
    let c = dot(rd, e);
    let off = rd - e * c;
    // Basis on the Earth disk.
    let ex = frame.earth_x.xyz;
    let ey = frame.earth_y.xyz;
    let x = dot(off, ex) * frame.earth_dir.w;
    let y = dot(off, ey) * frame.earth_dir.w;
    let r2 = x * x + y * y;
    if (c <= 0.0 || r2 > 1.14) {
        return vec4f(0.0);
    }
    if (r2 > 1.0) {
        // Atmospheric halo just outside the limb.
        let k = 1.0 - (r2 - 1.0) / 0.14;
        let lit = clamp(dot(normalize(x * ex + y * ey), sun) * 0.7 + 0.4, 0.0, 1.0);
        return vec4f(vec3f(0.25, 0.5, 1.0) * k * k * lit * 0.6, 0.0);
    }
    let z = sqrt(1.0 - r2);
    let n = normalize(x * ex + y * ey - z * e);
    // Fixed tilt so continents don't line up with world axes.
    let q = vec3f(n.x * 0.8 + n.z * 0.6, n.y, n.z * 0.8 - n.x * 0.6);
    let land_n = fbm3(q * 2.2 + vec3f(3.1, 1.7, 8.4), 5);
    let cloud_n = fbm3(q * 4.5 + vec3f(11.0, 5.0, 2.0), 5);
    var col = vec3f(0.02, 0.09, 0.32);
    if (land_n > 0.53) {
        let dry = fbm3(q * 6.0, 3);
        col = mix(vec3f(0.08, 0.22, 0.06), vec3f(0.42, 0.33, 0.18), smoothstep(0.4, 0.6, dry));
    }
    if (abs(q.y) > 0.86) {
        col = vec3f(0.85, 0.88, 0.92);
    }
    col = mix(col, vec3f(0.95), smoothstep(0.52, 0.68, cloud_n));
    let ndl = dot(n, sun);
    let light = smoothstep(-0.15, 0.25, ndl) * (0.4 + 0.6 * max(ndl, 0.0));
    let rim = pow(1.0 - z, 3.0);
    col = col * light * 1.6 + vec3f(0.2, 0.45, 1.0) * rim * light * 0.8;
    return vec4f(col, 1.0);
}

fn sky(rd: vec3f) -> vec3f {
    let sun = frame.sun_dir.xyz;
    var col = vec3f(0.0);

    // Stars: one candidate per cell of a cube lattice intersected by the unit sphere. Sparse on
    // purpose: tiny moving points cost video bitrate. The spot radius follows the render pixel
    // (>= ~1.5 px), so a downscaled frame gets a soft blob instead of a sub-pixel point that
    // flickers under camera motion; wider spots are dimmed to keep the total energy similar.
    const STAR_SCALE: f32 = 120.0;
    let q = rd * STAR_SCALE;
    let cell = vec3i(floor(q));
    let h = hash3f(cell);
    if (h.x > 0.996) {
        // Radius in cell units; jitter (+-0.1) + radius (<= 0.4) stays inside the cell.
        let radius = clamp(pixel_angle() * STAR_SCALE * 1.5, 0.12, 0.4);
        let star = vec3f(cell) + vec3f(0.5) + (hash3f(cell + vec3i(7, 3, 1)) - 0.5) * 0.2;
        let d = length(q - star);
        let tint = mix(vec3f(0.8, 0.85, 1.0), vec3f(1.0, 0.9, 0.75), h.y);
        let falloff = smoothstep(radius, 0.0, d);
        col += tint * falloff * falloff * (0.5 + 2.0 * pow(h.z, 6.0)) * min(1.0, 0.18 / radius);
    }

    // Celestial disks are composited independently of the volume shader.
    return col;
}

// ---------------------------------------------------------------- sun
// The disk and glare are composited after tone mapping so the disk stays a crisp white circle
// and the halo a soft gradient, instead of everything clipping under the tone curve.
// Without an atmosphere the sun is white; the halo is lens bloom, slightly cool.

// Apparent angular radius, radians (real sun: 0.0047; enlarged for readability).
// Keep in sync with SUN_ANGULAR_RADIUS in renderer.rs.
const SUN_RADIUS: f32 = 0.010;

// Disk with faint limb darkening; returns rgb and coverage.
fn sun_disk(rd: vec3f, pixel_angle: f32) -> vec4f {
    let ang = acos(clamp(dot(rd, frame.sun_dir.xyz), -1.0, 1.0));
    if (ang > SUN_RADIUS + pixel_angle * 2.0) {
        return vec4f(0.0);
    }
    let r = min(ang / SUN_RADIUS, 1.0);
    let mu = sqrt(max(1.0 - r * r, 0.0));
    let rgb = mix(vec3f(0.93, 0.93, 0.92), vec3f(1.0), pow(mu, 0.4));
    let coverage = 1.0 - smoothstep(SUN_RADIUS - pixel_angle, SUN_RADIUS + pixel_angle, ang);
    return vec4f(rgb, coverage);
}

// Soft bloom around the sun: bright rim glow, wide halo and a faint veil.
// `visibility` (0..1) is how much of the disk the camera sees, computed on the CPU.
fn sun_glare(rd: vec3f, visibility: f32) -> vec3f {
    if (visibility <= 0.0) {
        return vec3f(0.0);
    }
    let ang = acos(clamp(dot(rd, frame.sun_dir.xyz), -1.0, 1.0));
    let outside = max(ang - SUN_RADIUS, 0.0);
    let glare = vec3f(1.0) * exp(-outside / 0.006) * 0.75
        + vec3f(0.80, 0.84, 0.92) * exp(-outside / 0.035) * 0.28
        + vec3f(0.60, 0.65, 0.75) * exp(-ang / 0.16) * 0.10;
    return glare * visibility;
}

// ---------------------------------------------------------------- shading helpers

fn aces(x: vec3f) -> vec3f {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn vertex_ao(side1: f32, side2: f32, corner: f32) -> f32 {
    if (side1 > 0.5 && side2 > 0.5) { return 0.0; }
    return (3.0 - side1 - side2 - corner) / 3.0;
}

// Per-component flags selecting `axis`. Replaces `v[axis] = x`: FXC (the DX12 compiler)
// rejects writes to a vector component through a dynamic index.
fn axis_mask(axis: u32) -> vec3<bool> {
    return vec3<bool>(axis == 0u, axis == 1u, axis == 2u);
}

fn axis_vec(axis: i32) -> vec3i {
    if (axis == 0) { return vec3i(1, 0, 0); }
    if (axis == 1) { return vec3i(0, 1, 0); }
    return vec3i(0, 0, 1);
}

fn chunk_flagged(cell: vec3i) -> bool {
    let n = i32(frame.dims.x);
    let c = cell >> vec3u(5u);
    let i = u32(c.x + c.y * n + c.z * n * n);
    var lo = 1u;
    var hi = chunk_flags[0] + 1u;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) >> 1u;
        if (chunk_flags[mid] < i) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo <= chunk_flags[0] && chunk_flags[lo] == i;
}

// Ray/box slab test; returns (t_near, t_far).
fn box_hit(ro: vec3f, inv: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
    let ta = (bmin - ro) * inv;
    let tb = (bmax - ro) * inv;
    let lo = min(ta, tb);
    let hi = max(ta, tb);
    return vec2f(max(max(lo.x, lo.y), lo.z), min(min(hi.x, hi.y), hi.z));
}

// Sunlight plus hemispheric ambient at a point with shading normal `n`. Day-side ambient
// stands in for light bounced off surrounding regolith; the night side keeps faint earthshine.
fn lighting(p: vec3f, n: vec3f, shadow: f32, ao: f32) -> vec3f {
    let sun = frame.sun_dir.xyz;
    let up = normalize(p - frame.world.xyz);
    // Wrapped diffuse: faces edge-on to the sun fade out instead of dropping to bare ambient.
    let ndl = clamp((dot(n, sun) + TERMINATOR_WRAP) / (1.0 + TERMINATOR_WRAP), 0.0, 1.0);
    let day = smoothstep(-0.15, 0.25, dot(up, sun));
    let hemi = 0.55 + 0.45 * dot(n, up);
    let ambient = vec3f(0.24, 0.25, 0.27) * hemi * day + vec3f(0.02, 0.03, 0.05);
    let sun_col = vec3f(1.0, 0.98, 0.95) * frame.sun_dir.w;
    return sun_col * ndl * shadow + ambient * ao;
}

// Bayer-ordered screen samples, shared by primary rays and rasterized scene geometry.
fn sample_digit(i: u32) -> vec2u {
    return vec2u(u32(i == 1u || i == 2u), u32(i == 1u || i == 3u));
}
fn sample_offset(phase: u32) -> vec2u {
    return sample_digit(phase & 3u) * 4u
        + sample_digit((phase >> 2u) & 3u) * 2u + sample_digit((phase >> 4u) & 3u);
}

fn sample_rank(offset: vec2u) -> u32 {
    // Interleave the inverse Bayer digits from the most significant coordinate bit.
    let a = (((offset.x >> 2u) ^ (offset.y >> 2u)) & 1u) * 2u + ((offset.y >> 2u) & 1u);
    let b = (((offset.x >> 1u) ^ (offset.y >> 1u)) & 1u) * 2u + ((offset.y >> 1u) & 1u);
    let c = ((offset.x ^ offset.y) & 1u) * 2u + (offset.y & 1u);
    return a + b * 4u + c * 16u;
}


struct SceneSampleOut {
    @location(0) color: vec4f,
    @location(1) aux: vec2f,
};

fn sample_pixel(atlas_pixel: vec2f) -> vec2f {
    let tile_size = vec2u(frame.samples.z, frame.samples.w / frame.samples.z);
    let p = vec2u(atlas_pixel);
    let atlas = p / tile_size;
    let phase = frame.samples.x / frame.samples.w + atlas.y * 8u + atlas.x;
    return vec2f((p % tile_size) * 8u + sample_offset(phase)) + 0.5;
}

// The small viewport samples the exact same subpixel locations as the primary ray batch.
fn sample_project(clip: vec4f, batch_phase: u32) -> vec4f {
    let size = round(2.0 / frame.resolution.xy);
    let padded = vec2f(vec2u(frame.samples.z, frame.samples.w / frame.samples.z)) * 8.0;
    let offset = vec2f(sample_offset(frame.samples.x / frame.samples.w + batch_phase));
    let shift = (size - padded + 7.0 - 2.0 * offset) / padded;
    return vec4f(clip.xy * size / padded + clip.w * shift * vec2f(1.0, -1.0), clip.zw);
}

struct SurfaceShade {
    color: vec4f,
    normal: vec3f,
    ao: f32,
    emission: vec3f,
};

struct GBufferOut {
    @location(0) base: vec4f,
    @location(1) normal: vec4f,
    @location(2) emission: vec4f,
    @builtin(frag_depth) depth: f32,
};

fn surface_buffer(shade: SurfaceShade, material: u32, kind: u32, axis: u32, smoothed: bool, depth: f32) -> GBufferOut {
    var out: GBufferOut;
    out.base = vec4f(shade.color.rgb - shade.emission, shade.ao);
    out.normal = vec4f(shade.normal, f32(material | (kind << 8u) | (min(axis, 2u) << 10u) | select(0u, 4096u, smoothed)));
    out.emission = vec4f(shade.emission, 0.0);
    out.depth = depth;
    return out;
}
