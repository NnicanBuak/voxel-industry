// Shared by every pass: frame uniforms, the voxel world, ray traversal, sky and sun.
// World layout (see voxel_buffers.rs): grid (per 32Р’С– chunk) -> tables (64 entries per dense
// chunk, one per 8Р’С– brick) -> bricks (512 u8 voxels packed into 128 u32).
// HashDAG mode keeps the same region/LOD directory; table word 0 holds a material DAG root
// and `bricks` contains eight-u32 nodes instead of packed dense voxels. Chunk summaries
// remain separate so a point lookup cannot replace volume occupancy used by AO.
// An entry with UNIFORM_FLAG stores a material for the whole cell, otherwise a slot index.
// All positions and ray distances use world voxels: one voxel is exactly one unit.
// Frame-wide conversions and camera/sky constants are prepared on the CPU.

struct CaveFog {
    min_region: vec4i, // xyz inclusive; w is 1 while any region is masked
    max_region: vec4i, // xyz exclusive
    opacity: array<vec4u, 256>, // 16³ regions addressed modulo 16, packed 16 bytes per element
};

struct Frame {
    view_proj: mat4x4f,  // camera-relative: clip = view_proj * (world - cam_pos)
    cam_pos: vec4f,      // xyz (voxels), w = angle covered by one pixel
    cam_right: vec4f,    // xyz = camera right * tan(fov_y / 2) * aspect, w = space haze
    cam_up: vec4f,       // xyz = camera up * tan(fov_y / 2), w = lunar tint
    cam_fwd: vec4f,
    sun_dir: vec4f,      // xyz, w = intensity
    earth_dir: vec4f,    // xyz, w = reciprocal sine of angular radius
    earth_x: vec4f,      // unit axes of the Earth disk, prepared on CPU
    earth_y: vec4f,
    world: vec4f,        // moon centre xyz, w = radius (voxels)
    resolution: vec4f,   // 2/width, 2/height, time (s), sun visibility 0..1
    highlight: vec4i,    // cell xyz; w = 1 for cell, or material id + 2
    preview_center: vec4f, // oriented ghost box centre, w = 0 hidden; otherwise 1 + 2 * kind + blocked
    preview_x: vec4f,      // unit box axis xyz, half extent w (voxels)
    preview_y: vec4f,
    preview_z: vec4f,
    preview_part: vec4f,   // xyz = half extents of one placement's collider (voxels)
    preview_parts: array<vec4f, 64>,
    params: vec4f,       // near plane (voxels), internal/output resolution x and y, shadow mode (-1 off, 0 hard, 1 smooth)
    lod_distances: vec4f, // x G-buffer GI, y exact voxels, z complete RT candidates, w shadow reach (world voxels)
    terrain: vec4f,      // min/max surface radius, height-map resolution, surface material
    generator: vec4u,    // core radius, cavity cell size and chance as float bits; generator seed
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
    helmet: vec4f, // x: camera-attached suit helmet visible, y: radius beyond which no region holds explicit voxels, z: reflections enabled, w: Lipschitz constant of the height above the terrain field
    light_origin: vec4i, // brick light window: lowest brick xyz, |w| = log2 of the edge, negative while updating
    light_params: vec4f, // x: cave ambient strength, y: gain of block (lamp) light, z: ore glow in field, w: ambient radius (voxels)
    light_far: vec4i, // far light cascade: lowest region xyz, same encoding as light_origin
    taa: vec4f, // xy: sub-pixel jitter of primary rays (internal pixels), z: composite reads the resolved TAA image
    post: vec4f, // x: exposure, y: bloom strength, z: vignette, w: saturation
    grade: vec4f, // x: contrast, y: split-toning strength, z: light shafts 0..1, w: dust motes 0..1
    cave_fog: CaveFog,
};

@group(0) @binding(0) var<uniform> frame: Frame;
// Two-level grid, or optional region octree: nine words per node (eight children, then LOD slot).
@group(0) @binding(1) var<storage, read> nodes: array<u32>;
@group(0) @binding(2) var<storage, read> tables: array<u32>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
// rgb albedo, w: -1 natural surface, 0 manufactured, 1 self-lit, 2 invisible (building hull).
@group(0) @binding(4) var<storage, read> materials: array<vec4f>;
@group(0) @binding(5) var<storage, read> chunk_flags: array<u32>;
@group(0) @binding(6) var<storage, read> brick_lod: array<vec4u>;
@group(0) @binding(7) var<storage, read_write> visible_chunks: array<atomic<u32>>;
@group(0) @binding(8) var height_map: texture_2d_array<f32>;
// Level-1 LOD pool (hybrid): per region an index block of 64 chunk entries, then 1 KiB slots of 64 four-word cells.
@group(0) @binding(14) var<storage, read> lod_pages: array<u32>;
@group(0) @binding(9) var clip_samples: texture_2d_array<f32>;
@group(0) @binding(10) var clip_sampler: sampler;
struct SceneShadowProjection { matrix: mat4x4f, origin: vec4f, params: vec4f };
@group(0) @binding(12) var scene_shadow_depth: texture_depth_2d;
@group(0) @binding(13) var<uniform> scene_shadow_projection: SceneShadowProjection;

// Object shadows are read on the voxel grid in every mode, so they match the traced world shadows:
// Hard reads the depth map once per voxel cell (the receiver snaps to the cell centre); Smooth blends
// the cells of a half-voxel grid trilinearly in world space. Neither depends on the screen.
const SUBVOXEL: f32 = 0.5;

// One depth compare at world point `p`: 1 lit, 0 covered.
fn model_shadow_tap(p: vec3f, margin: f32) -> f32 {
    let clip = scene_shadow_projection.matrix * vec4f(p - scene_shadow_projection.origin.xyz, 1.0);
    let uv = vec2f(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    // Reject invalid projections before converting to an integer address.
    // Positive comparisons also reject non-finite projections (NaN).
    if (!(all(uv >= vec2f(0.0)) && all(uv < vec2f(1.0)) && clip.z > 0.0 && clip.z < 1.0)) { return 1.0; }
    let size = textureDimensions(scene_shadow_depth);
    // Use the real texture dimensions and explicitly bound the last texel
    // (float rounding at the border must never produce an out-of-range load).
    let texel = clamp(vec2i(uv * vec2f(size)), vec2i(0), vec2i(size) - vec2i(1));
    let limit = clip.z - scene_shadow_projection.params.z - margin;
    return select(1.0, 0.0, limit > textureLoad(scene_shadow_depth, texel, 0));
}

// Share of the sun that passes the model triangles at `p`.
fn model_shadow_visibility(p: vec3f) -> f32 {
    return model_shadow_visibility_margin(p, 0.0);
}

// `margin` (depth-map units) ignores occluders closer than that in front of the receiver: models and
// buildings pass `scene_shadow_projection.origin.w`, so they never shadow themselves.
fn model_shadow_visibility_margin(p: vec3f, margin: f32) -> f32 {
    if (scene_shadow_projection.params.x < 0.5) { return 1.0; }
    if (frame.params.w < 0.5) { return model_shadow_tap(floor(p) + vec3f(0.5), margin); }
    // Smooth: the 8 corner cells of the half-voxel cube around `p`, blended trilinearly. No early-out
    // on agreeing corners: it would make the value jump.
    let q = p / SUBVOXEL - vec3f(0.5);
    let i = floor(q);
    let f = q - i;
    let c = (i + vec3f(0.5)) * SUBVOXEL;
    let near = model_shadow_tap(c, margin);
    let far = model_shadow_tap(c + vec3f(SUBVOXEL), margin);
    let s = SUBVOXEL;
    let x00 = mix(near, model_shadow_tap(c + vec3f(s, 0.0, 0.0), margin), f.x);
    let x10 = mix(model_shadow_tap(c + vec3f(0.0, s, 0.0), margin), model_shadow_tap(c + vec3f(s, s, 0.0), margin), f.x);
    let x01 = mix(model_shadow_tap(c + vec3f(0.0, 0.0, s), margin), model_shadow_tap(c + vec3f(s, 0.0, s), margin), f.x);
    let x11 = mix(model_shadow_tap(c + vec3f(0.0, s, s), margin), far, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

// Building hulls never stop sun rays: object shadows come from the model depth map.
fn hulls_hidden() -> bool {
    return true;
}
fn model_shadow_hit(p: vec3f) -> bool {
    return model_shadow_visibility(p) <= 0.0;
}

const UNIFORM_FLAG: u32 = 0x80000000u;
const PROCEDURAL_FLAG: u32 = 0x40000000u;
const COARSE_FLAG: u32 = 0x20000000u;
const PTR_FLAG: u32 = 0x10000000u;
const NODE_MASK: u32 = 0x0FFFFFFFu;
const NODE_WORDS: u32 = 9u;
// Table words of one region slot: 64 chunk words, a four-word header (word 0: level-1 index block or
// NO_LOD_PAGE), then 8³ + 4³ + 2³ + 1 four-word LODs. Level 1 lives in `lod_pages`: the index
// block (64 words, 4 per 256-word slot) maps each 4³-cell chunk to NO_LOD_CHUNK (empty),
// UNIFORM_FLAG | material (8 solid voxels per cell, no exposed face) or a slot of 64 cells.
const LOD_TABLE_WORDS: u32 = 2408u;
const LOD_HEADER: u32 = 64u;
const LOD_RECORDS: u32 = 68u;
const LOD_SLOT_WORDS: u32 = 256u;
const LOD_INDEX_WORDS: u32 = 64u;
const NO_LOD_CHUNK: u32 = 0xFFFFFFFFu;
const NO_LOD_PAGE: u32 = 0xFFFFFFFFu;
fn svo_enabled() -> bool { return (frame.dims.y & 1024u) != 0u; }
fn hashdag_enabled() -> bool { return (frame.dims.y & 4096u) != 0u; }
const MAX_STEPS: i32 = 2400;
const SHADOW_STEPS: i32 = 600;
const DEBUG_ACTIVE_CHUNKS: u32 = 1u;
// Shows the class and traversal cost of every primary ray instead of the shaded world.
const DEBUG_RAY_COST: u32 = 2u;
const DEBUG_WIREFRAME: u32 = 16u;
const DEBUG_NORMALS: u32 = 64u;
fn normals_debug() -> bool { return (frame.dims.y & DEBUG_NORMALS) != 0u; }
// Benchmark isolation: face normals, constant AO and plain material colours (see renderer.rs).
const DEBUG_FLAT_SHADING: u32 = 2048u;
fn flat_shading() -> bool { return (frame.dims.y & DEBUG_FLAT_SHADING) != 0u; }
// Minimal stone detail and volumetric ice; off on Low (`VoxelRenderer::material_detail`).
fn material_detail() -> bool { return (frame.dims.y & 0x20000000u) != 0u; }
// Normals view: the shading normal, the one lighting uses.
fn normal_color(n: vec3f) -> vec4f {
    return vec4f(normalize(n) * 0.5 + 0.5, 1.0);
}
// Structure views share the ray cost path (world only): 1 traversal tree, 2 residency.
fn structure_mode() -> u32 { return (frame.dims.y >> 24u) & 15u; }
// Frames are accumulated samples: shadow taps move to a new low-discrepancy position each frame
// (`frame.anim.z` is the sample index) and the history averages them.
const ACCUMULATE_SAMPLES: u32 = 4u;
override EVALUATE_SHADOWS: bool = true;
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
const AO_DIRECT: f32 = 0.70;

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

// Primary ray of the world pass: pixel_ray shifted by the TAA jitter (zero when TAA is off).
// Only samples that TAA resolves use it; display-space effects keep `pixel_ray`.
fn primary_ray(frag: vec2f) -> vec3f {
    return pixel_ray(frag + frame.taa.xy);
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

// ---------------------------------------------------------------- art palette
// Every light and fog colour of the "bright sci-fi" look lives here. Linear RGB radiance;
// `art_tests.rs` reads these constants and checks the warm/cool relations between them.

// Direct sun: warm gold. Multiplied by frame.sun_dir.w.
const SUN_COLOR: vec3f = vec3f(1.08, 0.94, 0.70);
// Day-side shadow fill (stand-in for bounced and sky light): violet-blue.
const SKY_FILL_COLOR: vec3f = vec3f(0.29, 0.32, 0.54);
// Night floor of the ambient term, the part that survives without Earth or sun.
const NIGHT_FILL_COLOR: vec3f = vec3f(0.035, 0.045, 0.085);
// Earthshine at full Earth on a face turned to the Earth: turquoise, the main light at night.
const EARTH_LIGHT_COLOR: vec3f = vec3f(0.08, 0.36, 0.42);
// Share of the earthshine left at new Earth (0..1).
const EARTH_LIGHT_MIN: f32 = 0.12;
// Lamps (block light): saturated orange.
const LAMP_COLOR: vec3f = vec3f(1.55, 0.88, 0.38);
const FLASHLIGHT_COLOR: vec3f = vec3f(2.5, 2.35, 2.0);
const PLAYER_GLOW_COLOR: vec3f = vec3f(0.55, 0.5, 0.4);
// Cave ambient lift; keep in step with `cave_ambient::lift` on the CPU.
const CAVE_LIFT_COLOR: vec3f = vec3f(1.0, 1.0, 1.1);
// Glowing ore: saturation boost of its colour, gain of the light it casts through the field,
// and radiance of the voxel itself as a multiple of the boosted colour (feeds bloom).
const EMISSIVE_SATURATION: f32 = 1.6;
// In a dense deposit the same face receives maximum field light and emits.
const ORE_FIELD_GAIN: f32 = 0.18;
const ORE_EMISSION: f32 = 0.16;
// Fog tint multiplies the user's fog colour: rose towards the sun, violet-teal away from it.
const FOG_SUNWARD_TINT: vec3f = vec3f(1.40, 0.86, 0.74);
const FOG_ANTISUN_TINT: vec3f = vec3f(0.66, 0.88, 1.26);
// Two-lobe phase: forward and back Henyey-Greenstein asymmetry, share of the back lobe.
const FOG_FORWARD_G: f32 = 0.45;
const FOG_BACK_G: f32 = -0.30;
const FOG_BACK_SHARE: f32 = 0.2;
// Fog radiance per unit sun intensity, its sunless floor, the day-side ambient and earthshine gain.
const FOG_SUN_GAIN: f32 = 0.30;
const FOG_NIGHT_AMBIENT: f32 = 0.08;
const FOG_DAY_AMBIENT: f32 = 0.16;
const FOG_EARTH_GAIN: f32 = 1.5;
// Extra fog density of the low layer hugging the lowest ground, and its scale height as a
// share of the main scale height (frame.fog.w).
const FOG_LOW_GAIN: f32 = 1.5;
const FOG_LOW_HEIGHT: f32 = 0.35;
// Lunar horizon glow: dust band above the limb. Radiance at the limb away from and towards
// the sun, and the band's height as the sine of the elevation.
const HORIZON_GLOW_COLOR: vec3f = vec3f(0.55, 0.50, 0.70);
const HORIZON_GLOW_BASE: f32 = 0.035;
const HORIZON_GLOW_SUN: f32 = 0.40;
const HORIZON_GLOW_HEIGHT: f32 = 0.045;
// Dust motes: radiance of one mote in direct sun.
const MOTE_GAIN: f32 = 0.9;

// Pushes a colour away from its own grey by `amount` (1 = unchanged); never negative.
fn saturate_color(c: vec3f, amount: f32) -> vec3f {
    let grey = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    return max(vec3f(grey) + (c - vec3f(grey)) * amount, vec3f(0.0));
}

// Share of daylight (0 night .. 1 day) on ground whose radial up is `up`.
fn day_factor(up: vec3f) -> f32 {
    return smoothstep(-0.15, 0.25, dot(up, frame.sun_dir.xyz));
}

// Earthshine radiance arriving where the radial up is `up`: brightest at full Earth (sun behind
// the observer), zero once the Earth is below the horizon.
fn earth_light(up: vec3f) -> vec3f {
    let phase = 0.5 - 0.5 * dot(frame.sun_dir.xyz, frame.earth_dir.xyz);
    let risen = smoothstep(-0.1, 0.2, dot(up, frame.earth_dir.xyz));
    return EARTH_LIGHT_COLOR * mix(EARTH_LIGHT_MIN, 1.0, phase) * risen;
}

fn henyey_greenstein(c: f32, g: f32) -> f32 {
    let d = max(1.0 + g * g - 2.0 * g * c, 1e-4);
    return (1.0 - g * g) / (d * sqrt(d));
}

// Fog phase for the cosine `c` between the view ray and the sun: strong forward lobe, faint back lobe.
fn fog_phase(c: f32) -> f32 {
    return mix(henyey_greenstein(c, FOG_FORWARD_G), henyey_greenstein(c, FOG_BACK_G), FOG_BACK_SHARE);
}

fn fog_tint(c: f32) -> vec3f {
    return mix(FOG_ANTISUN_TINT, FOG_SUNWARD_TINT, smoothstep(-0.3, 0.9, c));
}

// Radiance scattered towards the eye by fully lit fog of colour `base`. `c` = cos(view, sun),
// `sun` = sun intensity, `day` = day_factor, `earth` = earth_light at the observer.
fn fog_radiance(base: vec3f, c: f32, sun: f32, day: f32, earth: vec3f) -> vec3f {
    let lit = FOG_NIGHT_AMBIENT + day * (FOG_DAY_AMBIENT + sun * FOG_SUN_GAIN * fog_phase(c));
    return base * (fog_tint(c) * lit + earth * FOG_EARTH_GAIN);
}

// Horizon dust glow for a sky ray. `elevation` = sine of the angle above the limb (may be
// negative), `c` = cos(view, sun), `sun` = sun intensity gated by twilight.
fn horizon_glow(elevation: f32, c: f32, sun: f32) -> vec3f {
    let band = exp(-max(elevation, 0.0) / HORIZON_GLOW_HEIGHT);
    let sunward = max(c, 0.0);
    let s2 = sunward * sunward;
    return HORIZON_GLOW_COLOR * fog_tint(c) * (band * sun * (HORIZON_GLOW_BASE + HORIZON_GLOW_SUN * s2 * s2));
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

// Octree cell covering a voxel: a leaf (uniform, procedural) of any size from one region up, or
// a region pointer (size 32). `min` and `size` are in voxels; cells are aligned to their size.
struct SvoCell {
    word: u32,
    min: vec3i,
    size: i32,
};

// Last height-5 node visited (256 voxels): neighbouring lookups skip the upper levels.
const SVO_CACHE_HEIGHT: u32 = 5u;
var<private> svo_cache_node: u32 = 0u;
var<private> svo_cache_min: vec3i = vec3i(-1);

// Descends from the root. A node of height h spans 2^(h+3) voxels; its words cover 2^(h+2).
fn svo_cell(p: vec3i) -> SvoCell {
    if (!svo_enabled()) {
        let c = p >> vec3u(5u);
        let root = c >> vec3u(3u);
        let n = i32(frame.dims.w);
        let page = nodes[u32(root.x + root.y * n + root.z * n * n)];
        if (page == PROCEDURAL_FLAG) {
            return SvoCell(PROCEDURAL_FLAG, p & vec3i(-256), 256);
        }
        let local = c & vec3i(7);
        let word = nodes[page + u32(local.x + local.y * 8 + local.z * 64)];
        return SvoCell(word, p & vec3i(-32), 32);
    }
    let top = frame.dims.w;
    var node = 0u;
    var h = top;
    if (top > SVO_CACHE_HEIGHT && all((p & vec3i(-(1 << (SVO_CACHE_HEIGHT + 3u)))) == svo_cache_min)) {
        node = svo_cache_node;
        h = SVO_CACHE_HEIGHT;
    }
    loop {
        let shift = h + 2u;
        let b = (p >> vec3u(shift)) & vec3i(1);
        let w = nodes[node * NODE_WORDS + u32(b.x + b.y * 2 + b.z * 4)];
        if ((w & PTR_FLAG) == 0u || h == 3u) {
            var cell: SvoCell;
            cell.word = w;
            cell.size = 1 << shift;
            cell.min = p & vec3i(-cell.size);
            return cell;
        }
        node = w & NODE_MASK;
        h -= 1u;
        if (h == SVO_CACHE_HEIGHT) {
            svo_cache_node = node;
            svo_cache_min = p & vec3i(-(1 << (SVO_CACHE_HEIGHT + 3u)));
        }
    }
    return SvoCell(0u, vec3i(0), 0);
}

// Word of the region at region coordinate `c`: PROCEDURAL_FLAG, UNIFORM_FLAG | material, or a
// region pointer (PTR_FLAG, plus COARSE_FLAG for a coarse proxy).
fn chunk_entry(c: vec3i) -> u32 {
    return svo_cell(c << vec3u(5u)).word;
}

struct ChunkCell {
    word: u32,
    min: vec3i,
    size: i32,
};

// Chunk word at voxel `p` of a region pointer `e`: UNIFORM_FLAG | material or a dense brick slot.
// Equal uniform chunks merge into 16-voxel cells, which a ray crosses in one step.
fn region_chunk(e: u32, p: vec3i) -> ChunkCell {
    if (hashdag_enabled() && (e & COARSE_FLAG) == 0u) {
        // Roots identify occurrences; shared nodes carry no spatial or LOD state.
        var word = tables[(e & NODE_MASK) * LOD_TABLE_WORDS];
        var size = 32;
        for (var h = 5u; h > 0u; h--) {
            if ((word & UNIFORM_FLAG) != 0u) { break; }
            let q = (p >> vec3u(h - 1u)) & vec3i(1);
            word = bricks[word * 8u + u32(q.x + q.y * 2 + q.z * 4)];
            size >>= 1;
        }
        return ChunkCell(word, p & vec3i(-size), size);
    }
    if (!svo_enabled()) {
        let b = (p >> vec3u(3u)) & vec3i(3);
        return ChunkCell(tables[(e & NODE_MASK) * LOD_TABLE_WORDS + u32(b.x + b.y * 4 + b.z * 16)], p & vec3i(-8), 8);
    }
    let region = (e & NODE_MASK) * NODE_WORDS;
    let s = (p >> vec3u(4u)) & vec3i(1);
    let w = nodes[region + u32(s.x + s.y * 2 + s.z * 4)];
    var cell: ChunkCell;
    if ((w & PTR_FLAG) == 0u) {
        cell.word = w;
        cell.size = 16;
        cell.min = p & vec3i(-16);
        return cell;
    }
    let q = (p >> vec3u(3u)) & vec3i(1);
    cell.word = nodes[(w & NODE_MASK) * NODE_WORDS + u32(q.x + q.y * 2 + q.z * 4)];
    cell.size = 8;
    cell.min = p & vec3i(-8);
    return cell;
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

// Signed distance to the nearest procedural cave mouth at the surface, in world voxels.
fn surface_cave_distance(d: vec3f) -> f32 {
    let texel = cube_texel(d);
    let dimensions = vec2f(textureDimensions(height_map, 2));
    let p = (texel.p + 0.5) / frame.terrain.z * dimensions - 0.5;
    let limit = vec2i(dimensions) - 1;
    let q = clamp(p, vec2f(0.0), vec2f(limit));
    let lo = vec2i(floor(q));
    let hi = min(lo + vec2i(1), limit);
    let f = fract(q);
    let layer = texel.face + 30;
    return mix(
        mix(textureLoad(height_map, lo, layer, 2).x, textureLoad(height_map, vec2i(hi.x, lo.y), layer, 2).x, f.x),
        mix(textureLoad(height_map, vec2i(lo.x, hi.y), layer, 2).x, textureLoad(height_map, hi, layer, 2).x, f.x),
        f.y,
    );
}

fn procedural_surface_cave(radial: vec3f) -> bool {
    let radius = length(radial);
    let surface = surface_height(radial);
    let depth = surface - radius;
    let max_depth = min(frame.world.w * 0.32, 512.0);
    if (depth < 0.0 || depth > max_depth) { return false; }
    let surface_distance = surface_cave_distance(radial) * (radius / surface);
    let widening = frame.world.w * 0.035 * smoothstep(0.0, max_depth * (0.04 / 0.32), depth);
    let closing = frame.world.w * 0.125 * smoothstep(max_depth * (0.18 / 0.32), max_depth, depth);
    return surface_distance < widening - closing;
}

// Material of the top voxel of the generator's surface in direction `d`: regolith where its blanket
// holds, bedrock where it is thin or absent. Layers 6..12 of `height_map`, nearest texel.
fn surface_top_material(d: vec3f) -> u32 {
    let texel = cube_texel(d);
    let limit = i32(frame.terrain.z) - 1;
    let q = clamp(vec2i(round(texel.p)), vec2i(0), vec2i(limit));
    return u32(textureLoad(height_map, q, texel.face + 6, 0).x + 0.5);
}

// The generator's hash and random sequence, kept bit-for-bit equivalent to vi_core::noise.
fn cave_hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn cave_hash3(p: vec3i, seed: u32) -> u32 {
    let q = bitcast<vec3u>(p);
    return cave_hash_u32(q.x * 0x8da6b343u ^ q.y * 0xd8163841u ^ q.z * 0xcb1ab31fu ^ seed * 0x165667b1u);
}

fn cave_unit(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn cave_rand3(p: vec3i, seed: u32) -> vec3f {
    return vec3f(
        cave_unit(cave_hash3(p, seed)),
        cave_unit(cave_hash3(p, seed ^ 0x68e31da4u)),
        cave_unit(cave_hash3(p, seed ^ 0xb5297a4du)),
    );
}

fn procedural_core_cave(radial: vec3f) -> bool {
    let radial_distance = length(radial);
    if (radial_distance / frame.world.w >= bitcast<f32>(frame.generator.x) || radial_distance >= frame.terrain.x) { return false; }
    let hole_cell = bitcast<f32>(frame.generator.y);
    let q = radial / hole_cell;
    let cell = vec3i(floor(q));
    let seed = frame.generator.w;
    let h = cave_hash3(cell, seed ^ 0xc4ee5e00u);
    if (cave_unit(h) > bitcast<f32>(frame.generator.z)) { return false; }
    let r = cave_rand3(cell, seed ^ 0xc4ee5e01u);
    let hole_radius = 0.22 + 0.22 * r.x;
    let span = 1.0 - 2.0 * hole_radius;
    let rotated = (h << 13u) | (h >> 19u);
    let centre = vec3f(cell) + vec3f(hole_radius) + vec3f(r.y, r.z, cave_unit(rotated)) * span;
    return dot(q - centre, q - centre) < hole_radius * hole_radius;
}

fn procedural_material(p: vec3f) -> u32 {
    let d = p - frame.world.xyz;
    let r = length(d);
    if (r > frame.terrain.y) { return 0u; }
    if (procedural_surface_cave(d) || procedural_core_cave(d)) { return 0u; }
    if (r < frame.terrain.x) { return u32(frame.terrain.w); }
    return select(0u, u32(frame.terrain.w), r < surface_height(d));
}

// ---------------------------------------------------------------- 3D clipmaps
// Eight fixed 64Р’С– windows, spacing 4..512 voxels. World-aligned toroidal addresses keep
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

fn clip_contains(p: vec3f, level: u32) -> bool {
    let info = frame.clip_levels[level];
    let g = p / f32(info.w) - vec3f(info.xyz);
    return all(g >= vec3f(2.0)) && all(g < vec3f(61.0));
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

fn region_has_edited_history(e: u32) -> bool {
    // Table-backed coarse proxies carry the same provenance bit as exact
    // residents. A uniform fallback has no table and cannot prove provenance.
    if ((e & (PTR_FLAG | UNIFORM_FLAG)) != PTR_FLAG) { return false; }
    return tables[lod_slot(e) * LOD_TABLE_WORDS + LOD_HEADER + 1u] != 0u;
}
fn region_has_edits(e: u32) -> bool {
    // Detail-request policy is intentionally conservative about every proxy.
    if ((e & COARSE_FLAG) != 0u) { return true; }
    return region_has_edited_history(e);
}

fn request_detail(cell: vec3i, distance: f32) {
    // Exact-voxels mode shows resident data only, so nothing is ever streamed in for it.
    if (exact_voxels()) { return; }
    // LOD-scaled footprint: detail is requested only while the exact data differs from what the
    // coarse proxy shows at the configured voxel detail.
    let footprint = distance * pixel_angle() * lod_pixels();
    if (footprint > EXPLICIT_REQUEST_LIMIT) { return; }
    if (any(cell < vec3i(0)) || any(cell >= vec3i(world_size()))) { return; }
    let c = cell >> vec3u(5u);
    // Untouched ground is exact from the generator at any LOD. Edited regions are only a coarse
    // proxy (one material per 8Р’С– chunk) until loaded, which shows as steps while a chunk spans
    // more than a pixel, so they are requested (and kept resident) that much farther. A streamed
    // but untouched region is not edited: it keeps the ground limit (header word 1 of its table).
    let e = chunk_entry(c);
    let limit = select(DETAIL_REQUEST_LIMIT, EXPLICIT_REQUEST_LIMIT, region_has_edits(e));
    if (footprint > limit) { return; }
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
        // Plain read first: pixels of one wall all ask for the same region, and an atomic per
        // pixel on one address serialises the whole trace pass. A larger id keeps the slot, so
        // the atomic would not change it and only the carry to the next slot applies.
        let seen = atomicLoad(&visible_chunks[slot]);
        if (seen == candidate) { return; }
        if (seen < candidate) {
            let old = atomicMax(&visible_chunks[slot], candidate);
            if (old == 0u || old == candidate) { return; }
            candidate = min(old, candidate);
        }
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
    if (e == PROCEDURAL_FLAG) { return select(procedural_material(vec3f(p) + 0.5), 0u, exact_voxels()); }
    if ((e & UNIFORM_FLAG) != 0u) {
        return e & 0xFFu;
    }
    let be = region_chunk(e, p).word;
    if ((be & UNIFORM_FLAG) != 0u) {
        return be & 0xFFu;
    }
    return brick_voxel(be, p & vec3i(7));
}

// Voxels drawn as moving cubes are already air in the GPU copy (see `GpuWorld::set_hidden`).
fn solid_at(p: vec3i) -> f32 {
    return select(0.0, 1.0, voxel_at(p) != 0u);
}

// Fraction of non-air voxels in the 8Р’С– brick with brick coordinate `b`.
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
    if (hashdag_enabled() && (e & COARSE_FLAG) == 0u) {
        let q = (p >> vec3u(3u)) & vec3i(3);
        return f32(brick_lod[(e & NODE_MASK) * 64u + u32(q.x + q.y * 4 + q.z * 16)].w) / 512.0;
    }
    let be = region_chunk(e, p).word;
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
    if (hashdag_enabled() && (e & COARSE_FLAG) == 0u) {
        let q = (p >> vec3u(3u)) & vec3i(3);
        return (brick_lod[(e & NODE_MASK) * 64u + u32(q.x + q.y * 4 + q.z * 16)].z >> 8u) & 255u;
    }
    let be = region_chunk(e, p).word;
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

// ---------------------------------------------------------------- traversal

struct Hit {
    hit: bool,
    t: f32,
    mat: u32,
    cell: vec3i,
    axis: i32,
    // 1: exact voxel; 16 + level: procedural LOD; 32 + level: resident LOD.
    lod: i32,
    // Traversal iterations spent by the ray, for the ray cost view.
    steps: i32,
    // `t` lies on the smooth voxel surface rather than on a cube face.
};

// Decode the explicit LOD tags, rather than masking three bits: procedural
// level 8 is an actual 256-voxel super-cell, not a level-0 voxel.
fn hit_lod_level(tag: i32) -> i32 {
    if (tag >= 32) { return tag - 32; }
    if (tag >= 16) { return tag - 16; }
    return 0;
}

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

// Shading fades independently of the selected geometry level.
const DETAIL_SHADING_FADE: f32 = 0.5;
const DETAIL_REQUEST_LIMIT: f32 = 1.0;
// Edited regions: requested until an 8Р’С– chunk of their coarse proxy is under a pixel.
const EXPLICIT_REQUEST_LIMIT: f32 = 8.0;

// Benchmark mode: only resident voxels exist. Regions without GPU data are empty, and the far
// field, clipmaps, detail requests and smoothed shading are off, so another tracer sees the same geometry.
fn exact_voxels() -> bool {
    return frame.lod_distances.y > 0.5;
}

const LOD_MAX_LEVEL: i32 = 5;
// Largest procedural super cell: 2^8 = 256 voxels, the size of one top-level block.
const LOD_SUPER_MAX_LEVEL: i32 = 8;
const MAX_LOD_CELL_RADIUS: f32 = 28.0; // ceil(sqrt(3) * 16)

// Voxel detail setting: voxel LOD cells cover at most this many pixels (fog_color.w, 1..8).
// 1 keeps every visible voxel until it is under a pixel; larger values simplify distant
// ground sooner, with fewer traversal steps.
fn lod_pixels() -> f32 { return clamp(frame.fog_color.w, 0.25, 16.0); }

// Beyond this footprint (voxels per pixel, LOD-scaled) a surface is "far": about 100 m at the
// High voxel detail. Far surfaces get no cached indirect light updates and no shadow rays, only
// the sun term and the ambient stand-in, because the LOD cells there hide those details.
const FAR_FOOTPRINT: f32 = 1.4;
// Shadow rays fade out between this share of the far distance and the far distance itself.
const SHADOW_FADE_START: f32 = 0.7;
fn is_far(distance_voxels: f32) -> bool {
    return distance_voxels * pixel_angle() * lod_pixels() > FAR_FOOTPRINT;
}

// Select a whole cube using its nearest point to the camera. Every ray visiting
// the cube (including a sun ray) makes the same decision, even at its edges.
fn voxel_lod_level(vox: vec3i, minimum: i32) -> i32 {
    return voxel_lod_level_capped(vox, minimum, LOD_MAX_LEVEL);
}

// Same selection with a larger ceiling; only procedural blocks may exceed LOD_MAX_LEVEL
// (explicit regions keep their per-region pyramid, which ends at 32 voxels).
fn voxel_lod_level_capped(vox: vec3i, minimum: i32, cap: i32) -> i32 {
    let camera = frame.cam_pos.xyz;
    let scale = pixel_angle() * lod_pixels();
    let from_camera = (vec3f(vox) + 0.5 - camera) * scale;
    let upper_squared = max(dot(from_camera, from_camera), 1.0);
    // The base-two exponent gives floor(log2(upper_squared)) without a logarithm.
    let exponent = i32((bitcast<u32>(upper_squared) >> 23u) & 255u) - 127;
    var level = clamp(exponent / 2, minimum, cap);
    loop {
        if (level <= minimum) { break; }
        let size = 1 << u32(level);
        let lo = vec3f(vox & vec3i(-size));
        let nearest = (clamp(camera, lo, lo + f32(size)) - camera) * scale;
        if (dot(nearest, nearest) >= f32(size * size)) { return level; }
        level--;
    }
    return minimum;
}

fn region_is_exact(cc: vec3i) -> bool {
    let lo = vec3f(cc * 32) - frame.cam_pos.xyz;
    let farthest = max(abs(lo), abs(lo + 32.0)) * (pixel_angle() * lod_pixels());
    return dot(farthest, farthest) < 4.0;
}

// Table slot of a region pointer entry.
fn lod_slot(e: u32) -> u32 {
    var slot = e & NODE_MASK;
    if (svo_enabled()) { slot = nodes[slot * NODE_WORDS + 8u]; }
    return slot;
}

// A missing level-one aggregate is handled by traversing its exact children.
fn resident_cell_level(e: u32, vox: vec3i) -> i32 {
    // A coarse region keeps only chunk-sized silhouette samples as exact data, but its pyramid is
    // built from the exact source: level 1 (2-voxel cells, the intermediate tier) and above are real.
    // Without a level-1 page the check below falls back to level 0, the silhouette.
    let minimum = select(0, 1, (e & COARSE_FLAG) != 0u);
    let level = voxel_lod_level(vox, minimum);
    if (level != 1 || (e & UNIFORM_FLAG) != 0u || (e & PTR_FLAG) == 0u) { return level; }
    return select(1, 0, tables[lod_slot(e) * LOD_TABLE_WORDS + LOD_HEADER] == NO_LOD_PAGE);
}

// Material of a resident voxel LOD cell, or air. Small cells read the voxel at their centre; from
// 8 voxels up the fill of the brick under the centre decides, so thin structures do not flicker.
// Packed aggregate: occupied count/material, linear RGB8, signed normal10, surface area.
fn resident_lod(cmin: vec3i, level: i32) -> vec4u {
    let e = chunk_entry(cmin >> vec3u(5u));
    if (e == PROCEDURAL_FLAG || (e & UNIFORM_FLAG) != 0u) { return vec4u(0u); }
    let c = vec3u(cmin & vec3i(31)) >> vec3u(u32(level));
    let slot = lod_slot(e);
    if (level == 1) {
        let page = tables[slot * LOD_TABLE_WORDS + LOD_HEADER];
        if (page == NO_LOD_PAGE) { return vec4u(0u); }
        let chunk = c >> vec3u(2u);
        let entry = lod_pages[page * LOD_INDEX_WORDS + chunk.x + chunk.y * 4u + chunk.z * 16u];
        if (entry == NO_LOD_CHUNK) { return vec4u(0u); }
        if ((entry & UNIFORM_FLAG) != 0u) {
            // Mirrors lod_l1::uniform_cell: eight voxels of one material, registry colour, no normal.
            let m = entry & 255u;
            let rgb = vec3u(floor(clamp(materials[m].xyz, vec3f(0.0), vec3f(1.0)) * 255.0 + 0.5));
            return vec4u(8u | (m << 16u), rgb.x | (rgb.y << 8u) | (rgb.z << 16u), 0u, 0u);
        }
        let l = c & vec3u(3u);
        let i = entry * LOD_SLOT_WORDS + (l.x + l.y * 4u + l.z * 16u) * 4u;
        return vec4u(lod_pages[i], lod_pages[i+1u], lod_pages[i+2u], lod_pages[i+3u]);
    }
    var offset = 0u;
    var side = 8u;
    for (var l = 2; l < level; l++) { offset += side*side*side*4u; side >>= 1u; }
    let i = slot * LOD_TABLE_WORDS + LOD_RECORDS + offset + (c.x+c.y*side+c.z*side*side)*4u;
    return vec4u(tables[i],tables[i+1u],tables[i+2u],tables[i+3u]);
}
fn lod_resident_material(cmin: vec3i, level: i32) -> u32 {
    if (level == 0) { return voxel_at(cmin); }
    let e = chunk_entry(cmin >> vec3u(5u));
    if ((e & UNIFORM_FLAG) != 0u) { return e & 255u; }
    let a = resident_lod(cmin, level);
    let volume = 1u << u32(3*level);
    return select(0u, (a.x >> 16u) & 255u, (a.x & 65535u)*2u >= volume);
}
fn lod_color(hit: Hit, fallback: vec3f) -> vec3f {
    if (hit.lod >= 16 && hit.lod < 32) {
        let radial = vec3f(hit.cell) - frame.world.xyz;
        let texel = cube_texel(radial);
        let footprint = max(hit.t*pixel_angle(),1.0);
        let mip = clamp(log2(max(footprint / heightmap_texel(),1.0)),0.0,f32(textureNumLevels(height_map)-1u));
        let m = i32(floor(mip));
        let next = min(m+1,i32(textureNumLevels(height_map))-1);
        var color = vec3f(0.0);
        for (var channel=0; channel<3; channel++) {
            var values = vec2f(0.0);
            for (var j=0; j<2; j++) {
                let l = select(m,next,j==1);
                let size = vec2i(textureDimensions(height_map,l));
                let q = (texel.p+0.5)/frame.terrain.z*vec2f(size)-0.5;
                let base = vec2i(floor(q));
                let f = fract(q);
                var value = 0.0;
                for (var y=0; y<2; y++) { for (var x=0; x<2; x++) {
                    let w = select(1.0-f,f,vec2i(x,y)==vec2i(1));
                    value += textureLoad(height_map,clamp(base+vec2i(x,y),vec2i(0),size-1),texel.face+12+channel*6,l).x*w.x*w.y;
                } }
                values[j] = value;
            }
            color[channel] = mix(values.x,values.y,fract(mip));
        }
        return color;
    }
    if (hit.lod < 32) { return fallback; }
    let level = hit.lod - 32;
    let a = resident_lod(hit.cell,level);
    if ((a.x & 65535u) == 0u) { return fallback; }
    return vec3f(f32(a.y & 255u),f32((a.y>>8u)&255u),f32((a.y>>16u)&255u))/255.0;
}

fn pixel_angle() -> f32 {
    return frame.cam_pos.w;
}

// Local resident-region contract. It owns no world search and never restarts a ray.
// The continuation carries inside-solid state, entry face and the remaining step budget.
struct ResidentTrace {
    hit: Hit,
    t: f32,
    vox: vec3i,
    axis: i32,
    seeking_air: bool,
    steps: i32,
};

fn trace_resident(ro: vec3f, rd: vec3f, inv: vec3f, cell: SvoCell,
    t_end: f32, max_steps: i32, t_base: f32, skip_hidden: bool,
    resident_far: bool, start: ResidentTrace) -> ResidentTrace {
    var hit = start.hit;
    var t = start.t;
    var vox = start.vox;
    var axis = start.axis;
    var seeking_air = start.seeking_air;
    var steps = start.steps;
    let e = cell.word;
    let cc = vox >> vec3u(5u);
    if ((e & UNIFORM_FLAG) != 0u) {
        let m = e & 255u;
        if (!stops(m, skip_hidden)) { seeking_air = false; }
        else if (!seeking_air) {
            var level = 0;
            if (resident_far) { level = resident_cell_level(e, vox); }
            hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis; hit.steps = steps;
            hit.lod = select(32 + level, 1, level == 0);
            return ResidentTrace(hit, t, vox, axis, seeking_air, steps);
        }
        t = advance(ro, rd, inv, cell.min, cell.size, &vox, &axis);
        return ResidentTrace(hit, t, vox, axis, seeking_air, steps);
    }
    if (resident_far) {
        loop {
            if (t > t_end || steps > max_steps || any((vox >> vec3u(5u)) != cc)) { break; }
            steps++;
            let level = resident_cell_level(e, vox);
            let size = 1 << u32(level);
            let cmin = vox & vec3i(-size);
            let m = lod_resident_material(cmin, level);
            if (!stops(m, skip_hidden)) { seeking_air = false; }
            else if (!seeking_air) {
                hit.hit = true; hit.t = t; hit.mat = m; hit.cell = cmin + vec3i(size >> 1u);
                hit.axis = axis; hit.steps = steps;
                hit.lod = select(32 + level, 1, level == 0);
                return ResidentTrace(hit, t, vox, axis, seeking_air, steps);
            }
            t = advance(ro, rd, inv, cmin, size, &vox, &axis);
        }
    } else {
        loop {
            if (t > t_end || steps > max_steps) { break; }
            if (any((vox >> vec3u(5u)) != cc)) { break; }
            steps++;
            let bc = vox >> vec3u(3u);
            let chunk = region_chunk(e, vox);
            let be = chunk.word;
            if ((be & UNIFORM_FLAG) != 0u) {
                let m = be & 0xFFu;
                if (!stops(m, skip_hidden)) { seeking_air = false; }
                if (stops(m, skip_hidden) && !seeking_air) {
                    hit.hit = true; hit.t = t; hit.mat = m; hit.cell = vox; hit.axis = axis;
                    hit.lod = 1; hit.steps = steps;
                    return ResidentTrace(hit, t, vox, axis, seeking_air, steps);
                }
                t = advance(ro, rd, inv, chunk.min, chunk.size, &vox, &axis);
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
                    return ResidentTrace(hit, t, vox, axis, seeking_air, steps);
                }
                t = advance(ro, rd, inv, vox, 1, &vox, &axis);
            }
        }
    }
    return ResidentTrace(hit, t, vox, axis, seeking_air, steps);
}

override HARDWARE_TRAVERSAL: bool = false;

// A primary ray that starts inside solid terrain looks for air only this far (voxels). Past it the
// ray ends as a miss: nothing deeper inside rock is drawn, and the walk through solid chunks stays
// bounded instead of crossing the whole moon. Mirrors `SEEK_AIR_RANGE` in renderer.rs.
const SEEK_AIR_RANGE: f32 = 256.0;

// Normal modules use the software implementation. RT assembly injects the query body here.
fn trace_resident_hw(ro: vec3f, rd: vec3f, inv: vec3f, cell: SvoCell,
    t_end: f32, max_steps: i32, t_base: f32, skip_hidden: bool,
    resident_far: bool, start: ResidentTrace) -> ResidentTrace {
    // HW_RESIDENT_BODY
    return trace_resident(ro, rd, inv, cell, t_end, max_steps, t_base, skip_hidden, resident_far, start);
}

// Hierarchical DDA: region (32) -> chunk (8) -> exact voxel (1). `vox` is the current
// voxel; each level derives its cell from it, so leaving an inner loop resumes the outer one.
// LOD is camera-relative for all rays. Detail requests remain primary-only.
// `skip_hidden` passes through building hulls. Only `primary` rays (from the camera) leave a solid
// start volume unseen and request detail; secondary rays always stop at terrain, even when they
// start inside it, so shadows never leak through steps.
fn trace(ro: vec3f, rd_in: vec3f, tmax: f32, max_steps: i32, t_base: f32, skip_hidden: bool, primary: bool) -> Hit {
    var hit: Hit;
    hit.hit = false;
    hit.axis = -1;
    hit.lod = 1;
    let rd = safe_dir(rd_in);
    let inv = 1.0 / rd;
    let size_i = world_size();
    let size = f32(size_i);

    let ta = (vec3f(0.0) - ro) * inv;
    let tb = (vec3f(size) - ro) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let box_enter = max(max(tlo.x, tlo.y), tlo.z);
    var t_exit = min(min(thi.x, thi.y), thi.z);
    // This is a conservative traversal bound. A coarse cube may extend beyond the
    // outermost occupied sample, so pad the sphere instead of clipping the cube.
    let bound = max(frame.terrain.y, frame.helmet.y)
        + select(MAX_LOD_CELL_RADIUS * 2.0, 0.0, exact_voxels());
    let to_centre = ro - frame.world.xyz;
    let half_chord = dot(to_centre, rd);
    let sphere_disc = half_chord * half_chord - (dot(to_centre, to_centre) - bound * bound);
    if (sphere_disc < 0.0) {
        return hit;
    }
    let sphere_root = sqrt(sphere_disc);
    let t_enter = max(box_enter, -half_chord - sphere_root);
    t_exit = min(t_exit, -half_chord + sphere_root);
    if (t_exit < max(t_enter, 0.0)) {
        return hit;
    }
    var t = max(t_enter, 0.0);
    var axis = -1;
    var vox = clamp(vec3i(floor(ro + rd * t)), vec3i(0), vec3i(size_i - 1));
    if (t_enter > 0.0 && t_enter <= box_enter) {
        axis = select(select(2, 1, tlo.y >= tlo.z), 0, tlo.x >= tlo.y && tlo.x >= tlo.z);
        let entered = select(size_i - 1, 0, rd[axis] > 0.0);
        vox = select(vox, vec3i(entered), vec3i(0, 1, 2) == vec3i(axis));
    }
    // Primary rays inside solid terrain must leave the initial solid volume first.
    // Internal solid/solid boundaries are hidden faces; shadow rays still hit solid origins.
    var seeking_air = false;
    if (primary && all(ro >= vec3f(0.0)) && all(ro < vec3f(size))) {
        seeking_air = stops(voxel_at(vox), true);
    }
    let t_end = min(t_exit, tmax);
    // While `seeking_air` the ray may not travel past this; it clears as soon as air is reached.
    let t_seek_end = t + SEEK_AIR_RANGE;
    var steps = 0;
    // Last coarse proxy region that requested its detail, so each crossing asks only once.
    var requested_region = vec3i(-1);

    loop {
        if (t > t_end || steps > max_steps) { break; }
        if (seeking_air && t > t_seek_end) { break; }
        if (any(vox < vec3i(0)) || any(vox >= vec3i(size_i))) { break; }
        steps++;
        let cc = vox >> vec3u(5u);
        let cell = svo_cell(vox);
        let e = cell.word;
        let exact = exact_voxels();
        if (exact && e == PROCEDURAL_FLAG) {
            // No data means empty; the octree leaf leaves all of it in one step.
            seeking_air = false;
            t = advance(ro, rd, inv, cell.min, cell.size, &vox, &axis);
            continue;
        }
        // A coarse proxy keeps one sample per chunk, so grates, thin decks and small rocks can
        // be missing and the ray crosses the region without a hit. Visibility of the crossing
        // itself requests the exact data; otherwise lost detail could never be loaded again.
        // A coarse 32Р’С– fallback (UNIFORM | COARSE, no table slot) requests detail the same way.
        if (!exact && primary && (e & COARSE_FLAG) != 0u && any(cc != requested_region)) {
            requested_region = cc;
            request_detail(vox, t + t_base);
        }
        // Explicit data is drawn from that data alone at every distance: edited ground no longer
        // matches the generator, and guessing which chunks still do drew contour rings over the
        // spawn crater. A coarse proxy (one material per 8Р’С– chunk) shows chunk-sized steps until
        // its exact voxels stream in.
        let coarse = !exact && e != PROCEDURAL_FLAG && (e & COARSE_FLAG) != 0u;
        let resident_far = !exact && (coarse || !region_is_exact(cc));
        if (e != PROCEDURAL_FLAG) {
            let start = ResidentTrace(hit, t, vox, axis, seeking_air, steps);
            var result: ResidentTrace;
            if (HARDWARE_TRAVERSAL && !resident_far && !seeking_air && (e & UNIFORM_FLAG) == 0u) {
                result = trace_resident_hw(ro, rd, inv, cell, t_end, max_steps, t_base, skip_hidden, resident_far, start);
            } else {
                // Still inside rock: the walk stops at the seek range (the outer loop then ends it).
                result = trace_resident(ro, rd, inv, cell, select(t_end, min(t_end, t_seek_end), seeking_air),
                    max_steps, t_base, skip_hidden, resident_far, start);
            }
            if (result.hit.hit) { return result.hit; }
            t = result.t; vox = result.vox; axis = result.axis;
            seeking_air = result.seeking_air; steps = result.steps;
            continue;
        }
        if (e == PROCEDURAL_FLAG) {
            // Only the analytic field exists in a procedural region, so empty space can be leapt.
            let analytic_only = e == PROCEDURAL_FLAG;
            // Skip a whole procedural octree leaf if it cannot intersect the moon.
            let cell_lo = vec3f(cell.min);
            let nearest = clamp(frame.world.xyz, cell_lo, cell_lo + f32(cell.size));
            if (analytic_only && distance(nearest, frame.world.xyz) > frame.terrain.y) {
                seeking_air = false;
                t = advance(ro, rd, inv, cell.min, cell.size, &vox, &axis);
                continue;
            }
            // A coarse cell can be empty where the exact surface is slightly higher.
            // Request the crossed surface region as well as the final hit, otherwise
            // that hole never asks for its own data. Shadow rays do not enqueue work.
            let requesting = analytic_only && primary && (t + t_base) * pixel_angle() * lod_pixels() <= DETAIL_REQUEST_LIMIT;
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
            if (analytic_only) {
                let cell_radius = select(MAX_LOD_CELL_RADIUS, 0.87, cell.size <= 32 && region_is_exact(cc));
                let margin = max(cell_radius * frame.helmet.w, select(0.0, 96.0, requesting));
                // The height above ground changes by at most `lipschitz` per unit of distance, so a
                // ray that clears the margin here stays clear for that far; the leap ends at the
                // unedited cell (region or macro cell) the ray is in.
                let radial = ro + rd * t - frame.world.xyz;
                let free = (length(radial) - surface_height(radial) - margin) / frame.helmet.w;
                if (free > 16.0) {
                    var leap_vox = vox;
                    var leap_axis = axis;
                    let cap_t = advance(ro, rd, inv, cell.min, cell.size, &leap_vox, &leap_axis);
                    seeking_air = false;
                    if (t + free >= cap_t) {
                        t = cap_t; vox = leap_vox; axis = leap_axis;
                    } else {
                        t += free;
                        vox = clamp(vec3i(floor(ro + rd * t)), vec3i(0), vec3i(size_i - 1));
                    }
                    continue;
                }
                var size = cell.size;
                var skipped = false;
                loop {
                    var skip_vox = vox;
                    var skip_axis = axis;
                    let exit_t = advance(ro, rd, inv, vox & vec3i(-size), size, &skip_vox, &skip_axis);
                    let p0 = ro + rd * t;
                    let p1 = ro + rd * exit_t;
                    // Cheap rejections first: no longer than a normal interval, or below the lowest
                    // surface. Above the highest one no fetch is needed. The voxel LOD below reads
                    // the height map alone, so the bound holds for every cell it would visit.
                    let min_radius = segment_min_radius(p0, p1);
                    var clear = exit_t > t + 16.0;
                    var lowest = 0.0;
                    if (clear) {
                        lowest = min_radius - margin;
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
            // Super cells: far from the camera a whole procedural block (`cell.size` voxels, up to a
            // 256 top-level block) is coarser than a pixel budget allows to resolve, so it is read
            // as one 64..256-voxel cell instead of dozens of region-sized ones. Only blocks without
            // explicit data qualify, so edits are never swallowed. Sampled like the cells below.
            // Level 6 needs distance * scale >= 64, so nearer steps skip the selection entirely.
            let to_camera = (vec3f(vox) + 0.5 - frame.cam_pos.xyz) * (pixel_angle() * lod_pixels());
            var super_level = 0;
            if (cell.size > 32 && dot(to_camera, to_camera) >= 4096.0) {
                let block_level = i32(firstTrailingBit(u32(cell.size)));
                super_level = voxel_lod_level_capped(vox, 0, min(block_level, LOD_SUPER_MAX_LEVEL));
            }
            if (super_level > LOD_MAX_LEVEL) {
                let size = 1 << u32(super_level);
                let cmin = vox & vec3i(-size);
                let centre = vec3f(cmin) + 0.5 * f32(size) - frame.world.xyz;
                let radius = length(centre);
                var above = radius - frame.terrain.y;
                if (radius < frame.terrain.x) { above = -1.0; }
                else if (radius <= frame.terrain.y) { above = radius - surface_height(centre); }
                var m = 0u;
                if (above < 0.0 && !procedural_surface_cave(centre) && !procedural_core_cave(centre)) {
                    m = select(u32(frame.terrain.w), surface_top_material(centre), radius >= frame.terrain.x);
                }
                if (!stops(m, skip_hidden)) { seeking_air = false; }
                else if (!seeking_air) {
                    hit.hit = true; hit.t = t; hit.mat = m; hit.cell = cmin + vec3i(size >> 1u);
                    hit.axis = axis; hit.steps = steps;
                    hit.lod = 16 + super_level;
                    return hit;
                }
                t = advance(ro, rd, inv, cmin, size, &vox, &axis);
                continue;
            }
            // Voxel LOD: the world sampled at a power-of-two stride that keeps one cell at most a
            // pixel wide, so a distant ray crosses a bounded number of cells whatever its range.
            // Cells never span two regions (level <= 5) and the grids are aligned to the origin.
            // A region that has not streamed in yet shows the generator's silhouette at
            // the same levels that will be used when its voxel data arrives.
            let exact_region = region_is_exact(cc);
            let max_cell_radius = select(MAX_LOD_CELL_RADIUS, 0.87, exact_region);
            var region_vox = vox;
            var region_axis = axis;
            let region_exit = advance(ro, rd, inv, cc * 32, 32, &region_vox, &region_axis);
            loop {
                if (t > t_end || steps > max_steps || any((vox >> vec3u(5u)) != cc)) { break; }
                steps++;
                var level = 0;
                if (!exact_region) { level = voxel_lod_level(vox, 0); }
                let size = 1 << u32(level);
                let cmin = vox & vec3i(-size);
                var m = 0u;
                {
                    // Height of the cell centre above the generator's surface; a cell this far
                    // above it can be passed in one leap, like the region-scale leap above.
                    let centre = vec3f(cmin) + 0.5 * f32(size) - frame.world.xyz;
                    let radius = length(centre);
                    var above = radius - frame.terrain.y;
                    if (radius < frame.terrain.x) { above = -1.0; }
                    else if (radius <= frame.terrain.y) { above = radius - surface_height(centre); }
                    if (above < 0.0) {
                        if (!procedural_surface_cave(centre) && !procedural_core_cave(centre)) {
                            m = select(u32(frame.terrain.w), surface_top_material(centre), radius >= frame.terrain.x);
                        }
                    } else {
                        let free = above / frame.helmet.w - max_cell_radius - 0.87 * f32(size);
                        if (free > f32(size)) {
                            seeking_air = false;
                            if (t + free >= region_exit) {
                                t = region_exit; vox = region_vox; axis = region_axis;
                            } else {
                                t += free;
                                vox = clamp(vec3i(floor(ro + rd * t)), cc * 32, cc * 32 + vec3i(31));
                            }
                            continue;
                        }
                    }
                }
                if (!stops(m, skip_hidden)) { seeking_air = false; }
                else if (!seeking_air) {
                    hit.hit = true; hit.t = t; hit.mat = m; hit.cell = cmin + vec3i(size >> 1u);
                    hit.axis = axis; hit.steps = steps;
                    hit.lod = select(16 + level, 1, level == 0);
                    return hit;
                }
                t = advance(ro, rd, inv, cmin, size, &vox, &axis);
            }
            continue;
        }

    }
    hit.steps = steps;
    return hit;
}



// Both exact residents and table-backed coarse proxies retain the region's
// edited-history bit. A generated region is still pristine after streaming
// into a coarse silhouette. A uniform fallback or edited region is unproven.
fn pristine_resident_shell_leaf(word: u32) -> bool {
    return (word & (PTR_FLAG | UNIFORM_FLAG | PROCEDURAL_FLAG)) == PTR_FLAG
        && !region_has_edited_history(word);
}

// Sky sample for a coarse generated shell hit, procedural or streamed.
// Its cubic proxy can lie
// inside the real heightfield by several voxels, especially from orbit. The
// usual sub-voxel sky probe would wrongly identify its own rock as a roof
// while light windows move. Move only the sky receiver, never the primary
// hit, material, depth, normals or actual shadow ray.
//
// The skipped interval must be inside the conservative approximation
// envelope and entirely generated (or known empty); an edited/explicit roof or a cave
// near its mouth must keep the original geometry-based receiver.
fn procedural_shell_sky_receiver(hit: Hit, p: vec3f) -> vec4f {
    if (exact_voxels() || world_size() <= 0 || frame.terrain.z <= 0.0) { return vec4f(0.0); }
    if (any(hit.cell < vec3i(0)) || any(hit.cell >= vec3i(world_size()))) { return vec4f(0.0); }
    let word = svo_cell(hit.cell).word;
    let procedural = hit.lod > 16 && hit.lod <= 16 + LOD_SUPER_MAX_LEVEL;
    let coarse = (word & COARSE_FLAG) != 0u && pristine_resident_shell_leaf(word);
    // A missing level-one page falls back to "exact" tag 1, but a coarse
    // pointer still reads its 8-voxel silhouette, not an exact voxel.
    let resident = (hit.lod > 32 && hit.lod <= 32 + LOD_MAX_LEVEL) || (coarse && hit.lod == 1);
    if (!procedural && !resident) { return vec4f(0.0); }
    if (procedural && word != PROCEDURAL_FLAG) { return vec4f(0.0); }
    if (resident && !pristine_resident_shell_leaf(word)) { return vec4f(0.0); }
    let size = max(1 << u32(hit_lod_level(hit.lod)), select(1, 8, coarse));
    let radial = p - frame.world.xyz;
    let radius = length(radial);
    if (radius < 1.0) { return vec4f(0.0); }
    let height = surface_height(radial);
    let lip = max(frame.helmet.w, 1.0);
    let depth = height - radius;
    let clearance = 1.0 + 0.87 * lip;
    // The height error is bounded by the voxel proxy's diagonal and the
    // same generator Lipschitz bound as the primary traversal. Do not turn
    // a deeply buried hit into surface terrain.
    let bound = 1.733 * f32(size) * lip;
    if (depth < -clearance || depth > bound) { return vec4f(0.0); }
    if (depth > 0.0) {
        // The procedural cave widening may extend beyond the mouth radius.
        // Leave those columns to the ordinary cover probe.
        let max_depth = min(frame.world.w * 0.32, 512.0);
        if (max_depth > 0.0) {
            let widening = frame.world.w * 0.035 *
                smoothstep(0.0, max_depth * (0.04 / 0.32), depth);
            if (surface_cave_distance(radial) * radius / max(height, 1.0) <= widening) {
                return vec4f(0.0);
            }
        }
    }
    let up = radial / radius;
    let travel = max(depth, 0.0) + clearance;
    let projected = p + up * travel;
    let rd = safe_dir(up);
    let inv = 1.0 / rd;
    var vox = vec3i(floor(p + up * 0.01));
    var axis = 0;
    var t = 0.0;
    // Bounded leaf traversal, not a per-voxel trace. Only proven
    // generated or exactly empty leaves can be crossed. This is independent
    // of streaming residency; edited and unproven solid roofs stop it.
    for (var step = 0; step < 24; step++) {
        if (any(vox < vec3i(0)) || any(vox >= vec3i(world_size()))) { return vec4f(projected, 1.0); }
        let leaf = svo_cell(vox);
        if (leaf.word != PROCEDURAL_FLAG && leaf.word != UNIFORM_FLAG
            && !pristine_resident_shell_leaf(leaf.word)) { return vec4f(0.0); }
        t = advance(p, rd, inv, leaf.min, leaf.size, &vox, &axis);
        if (t > travel) { return vec4f(projected, 1.0); }
    }
    return vec4f(0.0);
}

// Shadow traversal shares the exact destructible voxel geometry with primary rays.
fn shadow_hit(p: vec3f, direction: vec3f, t_base: f32) -> bool {
    // Actual model triangles replace invisible collision hulls only while this map is enabled.
    return model_shadow_hit(p) || trace(p, direction, frame.lod_distances.w, SHADOW_STEPS, t_base, hulls_hidden(), false).hit;
}

// Whether the sun is blocked from `p` (world voxels); `t_base` is the camera distance of `p`.
fn in_shadow(p: vec3f, t_base: f32) -> bool {
    return shadow_hit(p, frame.sun_dir.xyz, t_base);
}

// Hard sun visibility: exactly one ray, or none when shadows are disabled.
fn sun_shadow_surface(surface: vec3f, voxel_start: vec3f, t_base: f32) -> f32 {
    return sun_shadow_surface_margin(surface, voxel_start, t_base, 0.0);
}

// Same for a model or building receiver: `scene_shadow_projection.origin.w` is its self-shadow margin.
fn sun_shadow_surface_object(surface: vec3f, voxel_start: vec3f, t_base: f32) -> f32 {
    return sun_shadow_surface_margin(surface, voxel_start, t_base, scene_shadow_projection.origin.w);
}

fn sun_shadow_surface_margin(surface: vec3f, voxel_start: vec3f, t_base: f32, margin: f32) -> f32 {
    return sun_shadow_surface_with_sky(surface, voxel_start, t_base, margin, surface);
}

// All render paths use the same near/far sky gate when shadows are off;
// no geometry-model shadow or exact shadow ray reads the projected sample.
fn untraced_sun_sky_access(sky_surface: vec3f, t_base: f32) -> f32 {
    let fade = far_shadow_fade(t_base);
    var near = 1.0;
    if (fade < 1.0) { near = sun_sky_access(sky_surface); }
    if (fade <= 0.0) { return near; }
    let far = far_sun_access(sky_surface);
    if (fade >= 1.0) { return far; }
    return mix(near, far, fade);
}

fn sun_shadow_surface_with_sky(surface: vec3f, voxel_start: vec3f, t_base: f32, margin: f32, sky_surface: vec3f) -> f32 {
    // Shadows Off drops traced occlusion but keeps the same sky gate.
    if (frame.params.w < 0.0) { return untraced_sun_sky_access(sky_surface, t_base); }
    // Natural terrain's DDA skip suppresses grain-scale noise; model silhouettes still start
    // at the real receiver, so a low panel or the rim of an aperture is never skipped.
    return sun_shadow_with_model(model_shadow_visibility_margin(surface, margin), voxel_start, t_base, sky_surface);
}

fn sun_shadow_with_model(model: f32, voxel_start: vec3f, t_base: f32, sky_surface: vec3f) -> f32 {
    if (model <= 0.0) { return 0.0; }
    // Far surfaces (LOD): no cast shadows. Sunlit or not comes from the face normal's Lambert term
    // (far_lod_normal) and the sky share above the ground (far_sun_access). The traced shadow fades
    // out over the last part of the detailed zone, so there is no hard edge and no half-drawn
    // shadow band where the sun ray would cross coarse cells.
    let fade = far_shadow_fade(t_base);
    // Fully faded: the sky gate still applies, so a far cave mouth stays dark exactly as it does
    // inside the fade band (returning `model` here made the gate vanish at the band's end).
    var traced = 1.0;
    if (fade < 1.0) {
        traced = select(1.0, 0.0, trace(voxel_start, frame.sun_dir.xyz, frame.lod_distances.w,
            SHADOW_STEPS, t_base, hulls_hidden(), false).hit);
    }
    return resolve_sun_shadow(model, traced, fade, sky_surface);
}

fn resolve_sun_shadow(model: f32, traced: f32, fade: f32, sky_surface: vec3f) -> f32 {
    if (fade <= 0.0) { return model * traced; }
    let far = far_sun_access(sky_surface);
    if (fade >= 1.0) { return model * far; }
    return model * mix(traced, far, fade);
}

// 0 inside the detailed zone, 1 from the far distance on; smooth in between (camera distance, voxels).
fn far_shadow_fade(distance_voxels: f32) -> f32 {
    let far_distance = FAR_FOOTPRINT / max(pixel_angle() * lod_pixels(), 1e-9);
    return smoothstep(SHADOW_FADE_START * far_distance, far_distance, distance_voxels);
}

// Coarse sky level of a surface, shared by the far sun gate and the far sky ambient (one SkyVisibility
// estimate). Sampled FAR_SKY_LIFT voxels above the ground: the coarse cells under a rough surface hold
// solid voxels (sky 0) and would paint dark patches on open terrain. Caves stay dark because their air
// cells have no sky light, and while light is unsettled `surface_sky_level` falls back to the geometry
// probe. Cost: one `light_levels` (<= 2 windows x 8 loads) per pixel, memoised per lifted voxel so the
// sun gate and the ambient of one pixel pay it once.
const FAR_SKY_LIFT: f32 = 28.0;
var<private> lifted_sky_key: vec3i = vec3i(-2147483647);
var<private> lifted_sky_raw: f32 = 0.0;
var<private> cover_probe_cell: vec3i = vec3i(-2147483647);
var<private> cover_probe_result: u32 = 2u;
fn coarse_sky_level(surface: vec3f) -> f32 {
    let up = normalize(surface - frame.world.xyz);
    let q = surface + up * FAR_SKY_LIFT;
    let key = vec3i(floor(q));
    if (any(key != lifted_sky_key)) {
        lifted_sky_key = key;
        lifted_sky_raw = light_levels(q).x;
    }
    var level = surface_sky_level(surface, lifted_sky_raw);
    // The settled cascade can smear daylight through a thin roof. Conversely
    // its coarse interpolation may still report a dark sample over newly
    // streamed exterior ground. Only a proven generated/empty exterior
    // receiver may override that darkness, never a coarse or edited cavity.
    if (frame.light_origin.w >= 0 && frame.light_far.w >= 0) {
        let cell = vec3i(floor(surface));
        var exterior = false;
        if (level < 0.999 && !exact_voxels() && frame.terrain.z > 0.0
            && all(cell >= vec3i(0)) && all(cell < vec3i(world_size()))) {
            let radial = surface - frame.world.xyz;
            if (length(radial) >= 1.0 && length(radial) > surface_height(radial) + 0.87 * max(frame.helmet.w, 1.0)) {
                let word = svo_cell(cell).word;
                exterior = word == PROCEDURAL_FLAG || word == UNIFORM_FLAG || pristine_resident_shell_leaf(word);
            }
        }
        if (lifted_sky_raw > 0.05 || exterior) {
            if (any(cell != cover_probe_cell)) {
                cover_probe_cell = cell;
                cover_probe_result = sky_probe_steps(cell, 64);
            }
            if (exterior && cover_probe_result == 1u) { level = 1.0; }
            if (cover_probe_result == 0u && lifted_sky_raw > 0.05) { level = light_levels(surface).x; }
        }
    }
    return level;
}
// Sun share of a far surface from sky light alone.
fn far_sun_access(surface: vec3f) -> f32 {
    return smoothstep(0.35, 0.9, coarse_sky_level(surface));
}
fn sun_shadow(p: vec3f, t_base: f32) -> f32 {
    return sun_shadow_surface(p, p, t_base);
}

// Shadow ray start of a natural surface or grain. The first part of the ray is skipped so that
// only occluders taller than SHADOW_MIN_HEIGHT above the ground cast shadows. The skip uses
// the radial up vector, not the voxel face, so it is identical for neighbouring voxels.
// Large rocks and buildings closer than the skip still shadow: the ray then starts inside them.
// Callers pass the result to their single sun_shadow call.
fn natural_shadow_start(p: vec3f) -> vec3f {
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
    if (exact_voxels()) { return 1.0; }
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
    // Earth rotates independently while the celestial clock runs.
    let cs = frame.earth_x.w;
    let sn = frame.earth_y.w;
    let q = vec3f(n.x * cs + n.z * sn, n.y, n.z * cs - n.x * sn);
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
    var col = vec3f(0.0);

    // Stars: one candidate per cell of a cube lattice intersected by the unit sphere.
    // The spot radius follows the render pixel
    // (>= ~1.5 px), so a downscaled frame gets a soft blob instead of a sub-pixel point that
    // flickers under camera motion; wider spots are dimmed to keep the total energy similar.
    const STAR_SCALE: f32 = 120.0;
    let q = rd * STAR_SCALE;
    let cell = vec3i(floor(q));
    let h = hash3f(cell);
    if (h.x > 0.92) {
        // Radius in cell units; jitter (+-0.1) + radius (<= 0.4) stays inside the cell.
        let radius = clamp(pixel_angle() * STAR_SCALE * 1.7, 0.16, 0.4);
        let star = vec3f(cell) + vec3f(0.5) + (hash3f(cell + vec3i(7, 3, 1)) - 0.5) * 0.2;
        let d = length(q - star);
        let tint = mix(vec3f(0.8, 0.85, 1.0), vec3f(1.0, 0.9, 0.75), h.y);
        let falloff = 1.0 - smoothstep(0.0, radius, d);
        col += tint * falloff * (0.32 + 4.0 * pow(h.z, 8.0)) * min(1.0, 0.22 / radius);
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

// AgX-like display transform (Sobotka's log encoding with Wrensch's polynomial contrast curve) and
// a "punchy" look: steeper mid-tones and stronger colour. Linear Rec.709 in, linear 0..1 out; 0 maps
// to 0 and the curve is monotonic on grey. `x` is already multiplied by the exposure.
fn tonemap_agx(x: vec3f) -> vec3f {
    let to_rec2020 = mat3x3f(
        vec3f(0.6274040, 0.0690970, 0.0163916),
        vec3f(0.3292820, 0.9195400, 0.0880132),
        vec3f(0.0433136, 0.0113612, 0.8955950));
    let from_rec2020 = mat3x3f(
        vec3f(1.6605, -0.1246, -0.0182),
        vec3f(-0.5876, 1.1329, -0.1006),
        vec3f(-0.0728, -0.0083, 1.1187));
    let inset = mat3x3f(
        vec3f(0.856627153315983, 0.137318972929847, 0.11189821299995),
        vec3f(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
        vec3f(0.0482516061458583, 0.101439036467562, 0.811302368396859));
    let outset = mat3x3f(
        vec3f(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
        vec3f(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
        vec3f(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
    const MIN_EV: f32 = -12.47393;
    const MAX_EV: f32 = 4.026069;
    var v = inset * (to_rec2020 * max(x, vec3f(0.0)));
    v = clamp((log2(max(v, vec3f(1e-10))) - MIN_EV) / (MAX_EV - MIN_EV), vec3f(0.0), vec3f(1.0));
    let v2 = v * v;
    let v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    v = max(v, vec3f(0.0));
    // Punchy look.
    v = pow(v, vec3f(1.3));
    let luma = dot(v, vec3f(0.2126, 0.7152, 0.0722));
    v = vec3f(luma) + 1.25 * (v - vec3f(luma));
    v = pow(max(outset * max(v, vec3f(0.0)), vec3f(0.0)), vec3f(2.2));
    return clamp(from_rec2020 * v, vec3f(0.0), vec3f(1.0));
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

// Radiance arriving at `ro` along `rd` for specular reflections: the voxel world is traced and lit
// by the sun (with its shadow) plus the same ambient as the primary view; a miss shows the sky.
// Cheaper than the primary shading on purpose: face normal blended towards the radial up on
// natural ground, no corner AO. `t_base` is the distance from the camera, used for detail.
// Reflection rays are short and cheap: far terrain in a mirror is a faint smear anyway (voxels, steps).
const REFLECTION_REACH: f32 = 160.0;
const REFLECTION_STEPS: i32 = 160;
fn reflection_radiance(ro: vec3f, rd: vec3f, t_base: f32) -> vec3f {
    // Building hulls are invisible: with a triangle model drawn over them they are skipped, as for shadows.
    let scale = select(0.5, select(1.0, 1.5, frame.helmet.z >= 3.0), frame.helmet.z >= 2.0);
    // The second pass asks only for occlusion. Share the traversal body with the
    // first pass without storing intermediate hits in a fullscreen texture.
    var origin = ro;
    var direction = rd;
    var reach = min(frame.lod_distances.w, REFLECTION_REACH * scale);
    var steps = i32(f32(REFLECTION_STEPS) * scale);
    var distance = t_base;
    var reflected: Hit;
    var q: vec3f;
    var n: vec3f;
    var surface: vec3f;
    var shadow = 0.0;
    var model = 1.0;
    var fade = 0.0;
    var traced = 1.0;
    loop {
        let hit = trace(origin, direction, reach, steps, distance, hulls_hidden(), false);
        if (reflected.hit) {
            traced = select(1.0, 0.0, hit.hit);
            break;
        }
        if (!hit.hit) { return sky(rd) * sky_miss_scale(ro); }
        reflected = hit;
        q = ro + rd * hit.t;
        n = secondary_normal(rd, hit.axis, q, hit.t);
        surface = q + n * 0.35;
        distance = t_base + hit.t;
        if (frame.params.w < 0.0) {
            shadow = untraced_sun_sky_access(surface, distance);
            break;
        }
        model = model_shadow_visibility_margin(surface, 0.0);
        if (model <= 0.0) { break; }
        fade = far_shadow_fade(distance);
        if (fade >= 1.0) { break; }
        origin = select(surface, natural_shadow_start(surface), materials[hit.mat].w < -0.5);
        direction = frame.sun_dir.xyz;
        reach = frame.lod_distances.w;
        steps = SHADOW_STEPS;
    }
    if (frame.params.w >= 0.0 && model > 0.0) {
        shadow = resolve_sun_shadow(model, traced, fade, surface);
    }
    return secondary_lit(reflected.mat, reflected.cell, q, n, shadow, distance);
}

// Shading of a hit found by a secondary ray (reflection, indirect light): cheaper than the primary
// view on purpose. The face normal blends towards the radial up on natural ground and beyond a few
// voxels, where each face is below a pixel; `axis` < 0 (coarse or procedural hit) uses the up vector.
fn secondary_normal(rd: vec3f, axis: i32, q: vec3f, t: f32) -> vec3f {
    let up = normalize(q - frame.world.xyz);
    if (axis < 0) { return up; }
    var n = vec3f(axis_vec(axis)) * select(1.0, -1.0, rd[axis] > 0.0);
    n = normalize(mix(n, up, smoothstep(4.0, 40.0, t)));
    return n;
}

// Radiance leaving a secondary hit: albedo times sun (with the caller's `shadow`) and the full
// ambient, plus the glow of indicator voxels. `dist` is the distance from the camera, for detail.
fn secondary_lit_with_normal(mat_id: u32, cell: vec3i, q: vec3f, n: vec3f, shadow: f32, dist: f32) -> vec3f {
    let mat = materials[mat_id];
    var albedo = mat.rgb;
    if (mat.w < -0.5) {
        albedo *= natural_blotch(cell, dist * pixel_angle());
    }
    var col = albedo * lighting_with(q, n, shadow, 0.8, 1.0);
    if (mat.w > 0.5 && mat.w < 1.5) { col += mat.rgb * 0.8; }
    return col;
}

// Share (0..1) of the indirect light that the G-buffer GI pass supplies for the surface being
// shaded; the lighting pass sets it per pixel, every other pass leaves it at zero.
var<private> gi_share: f32 = 0.0;

// Sunlight plus hemispheric ambient at a point with shading normal `n`. Day-side ambient
// stands in for light bounced off surrounding regolith; the night side keeps faint earthshine.
fn lighting(p: vec3f, n: vec3f, shadow: f32, ao: f32) -> vec3f {
    return cave_ambient_lift(lighting_raw(p, n, shadow, ao), length(p - frame.cam_pos.xyz));
}

// `lighting` without the cave ambient layer: the shadow-ratio pass must not see the lift.
fn lighting_raw(p: vec3f, n: vec3f, shadow: f32, ao: f32) -> vec3f {
    // The G-buffer GI pass supplies the bounced light: the day-side hemispheric stand-in shrinks.
    return lighting_with(p, n, shadow, ao, 1.0 - 0.5 * gi_share);
}

// Cave ambient layer (mirror of `cave_ambient::lift` on the CPU). Reads no light field: it only
// raises the darkest radiance near the camera, so lamps and sky light keep their full contrast.
// light_params.x = strength (linear), light_params.w = radius in voxels. Radiance `l` is linear.
const CAVE_AMBIENT_KNEE: f32 = 0.12;
fn cave_ambient_lift(l: vec3f, dist_vox: f32) -> vec3f {
    let radius = frame.light_params.w;
    if (radius <= 0.0 || frame.light_params.x <= 0.0) { return l; }
    let t = clamp(1.0 - dist_vox / radius, 0.0, 1.0);
    let w = t * t * (3.0 - 2.0 * t);
    return l + CAVE_LIFT_COLOR * (frame.light_params.x * w) * exp(-l / CAVE_AMBIENT_KNEE);
}

// Brick light field (see vi_world/src/light.rs): a toroidal window of 8-voxel bricks around the
// camera, one f32 per brick (sky level | block level << 4) stored behind the 256 material
// entries of the `materials` buffer, so no extra binding is needed in any layout.
const LIGHT_BASE: u32 = 256u;
// The far cascade follows the brick window: 64^3 f32 = 65536 vec4 entries.
const LIGHT_FAR_BASE: u32 = 256u + 65536u;
const LIGHT_EDGE_FADE: f32 = 6.0;

fn light_byte(c: vec3i, log2n: u32, base: u32) -> u32 {
    let n = 1u << log2n;
    let m = i32(n) - 1;
    let i = u32(c.x & m) + u32(c.y & m) * n + u32(c.z & m) * n * n;
    return u32(materials[base + (i >> 2u)][i & 3u]);
}

// Sample flag of a brick whose light is not computed yet (`UNKNOWN_SAMPLE` in vi_world/src/light.rs).
const LIGHT_UNKNOWN: u32 = 4096u;

// Interpolated (sky, block, glow) light of one window whose cells are `cell` voxels wide, plus
// the weight (0..1, w) that the window has at `p`: it fades out over the last cells of its border
// and by the share of its eight cells whose light is not known yet. `unknown_dark` reads unknown
// cells as unlit (the last cascade); otherwise they are left out so a coarser window fills in.
struct LightWindow { levels: vec4f, weight: f32 }
fn light_window(p: vec3f, cell: f32, origin: vec4i, base: u32, unknown_dark: bool) -> LightWindow {
    if (origin.w == 0) { return LightWindow(vec4f(1.0, 0.0, 0.0, 0.0), 0.0); }
    let log2n = u32(abs(origin.w));
    let n = i32(1u << log2n);
    let bp = p / cell - vec3f(0.5);
    let b0 = vec3i(floor(bp));
    let f = bp - vec3f(b0);
    let rel = bp - vec3f(origin.xyz);
    let inside = min(min(rel.x, rel.y), rel.z);
    let outside = max(max(rel.x, rel.y), rel.z) - f32(n - 1);
    let fade = clamp(min(inside, -outside) / LIGHT_EDGE_FADE, 0.0, 1.0);
    if (fade <= 0.0) { return LightWindow(vec4f(1.0, 0.0, 0.0, 0.0), 0.0); }
    // light_params.z: the field holds glowing ore; otherwise the glow channel is not read.
    let glow_on = frame.light_params.z > 0.5;
    var acc = vec4f(0.0);
    var known = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let o = vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
        let w3 = mix(vec3f(1.0) - f, f, vec3f(o));
        let v = light_byte(b0 + o, log2n, base);
        let w = w3.x * w3.y * w3.z;
        if ((v & LIGHT_UNKNOWN) != 0u) {
            if (unknown_dark) { known += w; }
            continue;
        }
        known += w;
        acc += vec4f(f32(v & 15u), f32((v >> 4u) & 15u), select(0.0, f32((v >> 8u) & 15u), glow_on), f32((v >> 13u) & 15u)) * w;
    }
    if (known <= 0.0) { return LightWindow(vec4f(1.0, 0.0, 0.0, 0.0), 0.0); }
    let share = select(known, 1.0, unknown_dark);
    return LightWindow(acc / (15.0 * known), fade * share);
}

// Interpolated (sky, block) light of a world position, each 0..1. The brick window (0.8 m cells)
// wins near the camera; the region cascade (3.2 m cells) covers the rest of ~200 m, so caves far
// from the player are as dark as near ones. Only beyond both, and where no light data exists,
// the legacy "open sky, no lamp" value (1, 0) applies, fading in over the last cells. Cells whose
// light is still being computed never count as light: the fine window lets the cascade answer
// there, and the cascade reads them as dark.
fn light_levels4(p: vec3f) -> vec4f {
    let fine = light_window(p, 8.0, frame.light_origin, LIGHT_BASE, false);
    if (fine.weight >= 1.0) { return fine.levels; }
    let far = light_window(p, 32.0, frame.light_far, LIGHT_FAR_BASE, true);
    let fallback = vec4f(1.0, 0.0, 0.0, 0.0);
    let outer = mix(fallback, far.levels, far.weight);
    return mix(outer, select(fallback, fine.levels, fine.weight > 0.0), fine.weight);
}
fn light_levels3(p: vec3f) -> vec3f { return light_levels4(p).xyz; }

// (sky, block) part of `light_levels3`.
fn light_levels(p: vec3f) -> vec2f {
    return light_levels3(p).xy;
}

// A short proof of sky access while the volumetric flood catches up. Walk the uploaded
// geometry radially outwards, skipping whole air cells. A roof, an ambiguous coarse
// proxy, or running out of steps leaves the cached value in charge.
const SKY_PROBE_STEPS: i32 = 12;
// 1 open sky, 0 covered (explicit voxels or pristine rock), 2 unknown (a coarse proxy above the start
// cell, probe budget). Unknown is not cover: it must never paint a far surface black.
fn surface_sky_probe(start: vec3i) -> u32 {
    return sky_probe_steps(start, SKY_PROBE_STEPS);
}
fn sky_probe_steps(start: vec3i, budget: i32) -> u32 {
    let p = vec3f(start) + 0.5;
    let radial = p - frame.world.xyz;
    let radius = length(radial);
    if (radius <= 0.0 || world_size() == 0) { return 2u; }
    let up = radial / radius;
    let rd = safe_dir(up);
    let inv = 1.0 / rd;
    let clearance = max(frame.terrain.y + 1.0, frame.helmet.y) - radius;
    // A procedural leaf may contain terrain. Only skip it once the radial ray clears
    // the generator surface, including the offset to any traversed voxel's centre.
    var procedural_ceiling = -1.0;
    var t = 0.0;
    var vox = start;
    var axis = 0;
    var cell = SvoCell(0u, vec3i(-1), 0);
    for (var step = 0; step < budget; step++) {
        if (t >= clearance || any(vox < vec3i(0)) || any(vox >= vec3i(world_size()))) { return 1u; }
        if (any(vec3u(vox - cell.min) >= vec3u(u32(cell.size)))) { cell = svo_cell(vox); }
        var size = cell.size;
        if (cell.word == PROCEDURAL_FLAG) {
            if (!exact_voxels()) {
                if (procedural_ceiling < 0.0) {
                    procedural_ceiling = surface_height(up) + 0.87 * frame.helmet.w;
                }
                if (radius + t < procedural_ceiling) {
                    // Below the pristine surface we defer to the flood, including entrances
                    // cut into the procedural terrain. No cave or material evaluation needed.
                    let q = vec3f(vox) + 0.5 - frame.world.xyz;
                    if (length(q) <= surface_height(q)) { return 0u; }
                    size = 1;
                }
            }
        } else if ((cell.word & COARSE_FLAG) != 0u) {
            // An unedited table-backed silhouette above the conservative
            // analytic shell cannot contain a real roof; only its proxy can
            // overhang the surface. Keep unknown/edited proxies conservative.
            var clear_shell = false;
            if (!exact_voxels() && frame.terrain.z > 0.0 && pristine_resident_shell_leaf(cell.word)) {
                if (procedural_ceiling < 0.0) {
                    procedural_ceiling = surface_height(up) + 0.87 * max(frame.helmet.w, 1.0);
                }
                // Only an already exterior receiver has this proof. A ray
                // that started inside an edited cave must not acquire it by
                // merely stepping across that cave's coarse proxy.
                clear_shell = radius >= procedural_ceiling;
            }
            // The initial proxy may contain the receiver itself. A subsequent
            // unproven proxy may be a roof and must not be skipped.
            if (!clear_shell && step > 0) { return 2u; }
        } else if ((cell.word & UNIFORM_FLAG) != 0u) {
            if ((cell.word & 255u) != 0u) { return 0u; }
        } else {
            let chunk = region_chunk(cell.word, vox);
            if ((chunk.word & UNIFORM_FLAG) != 0u) {
                if ((chunk.word & 255u) != 0u) { return 0u; }
                size = chunk.size;
            } else {
                if (brick_voxel(chunk.word, vox & vec3i(7)) != 0u) { return 0u; }
                size = 1;
            }
        }
        t = advance(p, rd, inv, vox & vec3i(-size), size, &vox, &axis);
    }
    if (t >= clearance) { return 1u; }
    return 2u;
}
fn surface_reaches_sky(start: vec3i) -> bool { return surface_sky_probe(start) == 1u; }


// A shade can ask for both direct and ambient sky at the same air voxel.
var<private> sky_probe_cell: vec3i = vec3i(-1);
var<private> sky_probe_open: bool = false;
var<private> sky_probe_covered: bool = false;
var<private> sky_probe_side: i32 = -1;
// A single adjacent air column reaching sky is sufficient evidence of lateral
// exposure. Check both tangent axes, including on the sides of the planet.
fn adjacent_sky(cell: vec3i, radial: vec3f) -> bool {
    let a = abs(radial);
    let major = select(select(2, 1, a.y >= a.z), 0, a.x >= max(a.y, a.z));
    for (var i = 0; i < 4; i++) {
        var q = cell;
        q[(major + 1 + i / 2) % 3] += select(-1, 1, i % 2 == 0);
        if (any(q < vec3i(0)) || any(q >= vec3i(world_size()))) { continue; }
        if ((svo_cell(q).word & COARSE_FLAG) == 0u && surface_reaches_sky(q)) { return true; }
    }
    return false;
}
fn surface_sky_level(p: vec3f, sky: f32) -> f32 {
    if (frame.light_origin.w > 0 && frame.light_far.w > 0) { return sky; }
    // A surface hit lies on a voxel face: floor(p) alone flips between the solid voxel and the air
    // above it from pixel to pixel. Lift by 3/4 voxel along the radial up so the probe starts in air
    // above a top face and still inside rock under a ceiling.
    let radial = p - frame.world.xyz;
    let lifted = p + radial * (0.75 * inverseSqrt(max(dot(radial, radial), 1.0)));
    let cell = vec3i(floor(lifted));
    if (any(cell != sky_probe_cell)) {
        sky_probe_cell = cell;
        // Edited quarry walls can force unit steps through several regions of air.
        // Give the pending receiver a longer walk without increasing the GI probe budget.
        let proof = sky_probe_steps(cell, 64);
        // Keep the open-ground fallback around the procedural silhouette. Deep underground an
        // inconclusive probe gives no evidence of daylight, and a coarse cell may straddle a roof.
        sky_probe_open = proof == 1u;
        sky_probe_covered = false;
        sky_probe_side = -1;
        if (proof != 1u && world_size() > 0) {
            let depth = surface_height(radial) - length(radial);
            sky_probe_open = proof == 2u && depth <= 1.0;
            sky_probe_covered = proof == 0u || depth > 1.0;
        }
    }
    if (sky_probe_covered) {
        let fine = light_window(p, 8.0, frame.light_origin, LIGHT_BASE, false);
        // A blocked vertical ray does not rule out lateral skylight under machinery.
        // Match settled cover sampling at the receiver, never above the roof.
        // Unknown far taps and space beyond the cascade contribute no light.
        if (fine.weight < 1.0 && world_size() > 0) {
            let far = light_window(p, 32.0, frame.light_far, LIGHT_FAR_BASE, true);
            if (far.weight * far.levels.x > 0.0) {
                if (sky_probe_side < 0) { sky_probe_side = select(0, 1, adjacent_sky(cell, radial)); }
                if (sky_probe_side == 1) { return mix(far.levels.x * far.weight, fine.levels.x, fine.weight); }
            }
        }
        return fine.levels.x * fine.weight;
    }
    return select(sky, 1.0, sky_probe_open);
}

// Share (0..1) of the sun that can reach `p` judging by sky light alone: 1 under open sky, 0 in
// sealed space. Used where no shadow ray is traced (shadows off, far surfaces) so sunlight never
// enters caves; it is not a shadow, only a conservative "is the sky reachable at all".
fn sun_sky_access(p: vec3f) -> f32 {
    return smoothstep(0.35, 0.9, surface_sky_level(p, light_levels(p).x));
}

// Share (0..1) of open sky at `p` for fog in-scattering. Like `light_levels3`, but cells whose
// light is not computed yet (and anything outside both windows) read as open sky in both windows,
// so the fog never turns black while light streams in. Known sealed rock and caves stay 0.
fn fog_sky_access(p: vec3f) -> f32 {
    let fine = light_window(p, 8.0, frame.light_origin, LIGHT_BASE, false);
    if (fine.weight >= 1.0) { return light_curve(fine.levels.x); }
    let far = light_window(p, 32.0, frame.light_far, LIGHT_FAR_BASE, false);
    let outer = mix(1.0, far.levels.x, far.weight);
    return light_curve(mix(outer, select(1.0, fine.levels.x, fine.weight > 0.0), fine.weight));
}

// Brightness of a light level: roughly Minecraft's 0.75^(15 - level), 1 at full level.
// Level 0 is pitch black: the curve fades to exactly zero over the first level.
fn light_curve(level: f32) -> f32 {
    let l = clamp(level, 0.0, 1.0);
    return exp2(-6.2 * (1.0 - l)) * smoothstep(0.0, 1.0 / 15.0, l);
}

// Brightness of an ore glow level: gentler than `light_curve` so ore lights the rock around it
// from several metres away, yet still reaches exactly zero at level 0.
fn glow_curve(level: f32) -> f32 {
    let l = clamp(level, 0.0, 1.0);
    return exp2(-3.2 * (1.0 - l)) * smoothstep(0.0, 1.0 / 15.0, l);
}

// Scale (0..1) for sky radiance that reaches `p` from a ray that ended without a hit (range
// limit): sealed space gets none, so a large cave never shows "sky" through a short trace.
fn sky_miss_scale(p: vec3f) -> f32 {
    return light_curve(light_levels(p).x);
}

// Indirect rays stop at a range or step limit as well as at the edge of the world. The
// coarse light window can mix open sky through a cave roof, so only use its sky when
// geometry confirms access. The fine field still transmits light from nearby openings.
fn gi_sky_visibility(p: vec3f) -> f32 {
    let fine = light_window(p, 8.0, frame.light_origin, LIGHT_BASE, false);
    if (fine.weight >= 1.0) { return light_curve(fine.levels.x); }
    if (surface_reaches_sky(vec3i(floor(p)))) { return 1.0; }
    return light_curve(fine.levels.x * fine.weight);
}

// Block light (0..1) of `p` corrected for the exact flashlight position (High). The grid flood puts
// the emitter at the centre of the player's 8-voxel cell, so its reach hops a whole cell when the
// player crosses a cell border. Level falls by one per cell of Manhattan distance, hence shifting
// the level by the Manhattan-distance difference between the cell centre and the true position
// makes the reach glide. Keep in sync with `smoothed_flash_level` in dynamic_light.rs.
fn smooth_flash_level(p: vec3f, level: f32) -> f32 {
    let e = frame.cam_pos.xyz;
    let c = (floor(e / 8.0) + vec3f(0.5)) * 8.0;
    let d = abs(p - c) - abs(p - e);
    let shift = (d.x + d.y + d.z) / (8.0 * 15.0);
    return clamp(level + shift * smoothstep(0.0, 2.0 / 15.0, level), 0.0, 1.0);
}

// Low flashlight direction snapped to a grid of 1/104 per component (= FLASHLIGHT_LEVEL * 8 voxels
// of reach), so one angular step is about 1 voxel / 104 voxels = 0.55 deg, the same precision as the
// voxel snap of the position at full reach. Keep in sync with `quantize_cone_dir` in dynamic_light.rs.
fn quantize_cone_dir(d: vec3f) -> vec3f {
    return normalize(round(d * 104.0) + vec3f(1e-4));
}

// Explicit lighting channels of one surface point (see docs/LIGHTING_INVARIANTS.md). Only
// `cast_shadow` depends on the Shadows setting; `sky_visibility` and `sky_ambient` never read the
// camera except through the near -> coarse blend of `ambient_sky_level`.
// Share of the night ambient tint that reaches fully sealed space.
const AMBIENT_FLOOR: f32 = 0.4;
struct LightChannels {
    sun_diffuse: f32,     // wrapped Lambert * day factor, 0..1 (before cast shadow)
    sky_visibility: f32,  // light_curve of the stable sky level, 0..1
    sky_ambient: vec3f,   // linear sky + hemispheric radiance, before AO
    artificial: vec3f,    // lamps, ore glow, flashlight, player glow (linear radiance)
    local_fill: vec3f,    // lamps, ore glow and player glow, without the directional torch
    flashlight_radiance: vec3f, // cone and distance falloff, before the surface cosine
    flashlight_direction: vec3f, // direction from receiver to torch
}

// Sky level behind the ambient term. Near the camera the exact light field answers; towards the far
// distance it blends into the coarse lifted estimate that the far sun gate uses, so open ground reads
// the same in both and caves stay dark in both. Never a constant 1.0 or 0.0.
fn ambient_sky_level(p: vec3f, base: vec3f, exact_level: f32, projected: bool) -> f32 {
    // The primary LOD proxy is not the physical surface: its raw field sample can
    // be inside rock. Once projection has proven a generated shell receiver,
    // both sun and ambient use the same geometry-gated sky estimate, even in
    // the near-to-far transition. Never blend that proxy's false underground
    // sample back in. Other hits (including exact/edited/cave) retain the field.
    if (projected) { return coarse_sky_level(base); }
    let fade = far_shadow_fade(length(frame.cam_pos.xyz - p));
    var level = exact_level;
    if (fade > 0.0) { level = mix(exact_level, coarse_sky_level(base), fade); }
    return surface_sky_level(base, level);
}

fn light_channels(p: vec3f, n: vec3f, ambient_scale: f32) -> LightChannels {
    return light_channels_with_sky(p, n, n, ambient_scale, vec4f(p + n * 0.05, 0.0));
}

fn light_channels_with_sky(p: vec3f, n: vec3f, ambient_n: vec3f, ambient_scale: f32, sky_surface: vec4f) -> LightChannels {
    let sun = frame.sun_dir.xyz;
    let flags = u32(frame.cam_fwd.w + 0.5);
    let up = normalize(p - frame.world.xyz);
    var c: LightChannels;
    // Wrapped diffuse: faces edge-on to the sun fade out instead of dropping to bare ambient.
    // Shadows Off shades a voxel as a whole: the radial up replaces the face normal, so faces of one
    // voxel never differ by Lambert (no stripes on the dark side).
    let sun_n = select(n, up, frame.params.w < 0.0);
    c.sun_diffuse = clamp((dot(sun_n, sun) + TERMINATOR_WRAP) / (1.0 + TERMINATOR_WRAP), 0.0, 1.0);
    let day = day_factor(up);
    let hemi = 0.55 + 0.45 * dot(ambient_n, up);
    // Sky ambient follows the sky light of the brick: caves without an opening get none.
    // Lamps add warm block light. The faint cave floor is a separate layer: `cave_ambient_lift`.
    let levels4 = light_levels4(p);
    let levels3 = levels4.xyz;
    var block_level = levels3.y;
    // Flashlight on in High (bit 0): its grid reach follows the exact position, not the cell.
    if ((flags & 1u) != 0u) { block_level = smooth_flash_level(p, block_level); }
    let sky = ambient_sky_level(p, sky_surface.xyz, levels3.x, sky_surface.w > 0.0);
    c.sky_visibility = light_curve(sky);
    // Shadow-side fill: raised so unlit ground keeps readable relief.
    // The night tint never drops to zero: caves and unlit ground keep AMBIENT_FLOOR of it, the same
    // value near and far, settled or pending. The day term still follows sky visibility fully.
    // Earthshine is directional but untraced: sky visibility keeps it out of caves.
    c.sky_ambient = SKY_FILL_COLOR * hemi * day * ambient_scale * c.sky_visibility
        + NIGHT_FILL_COLOR * mix(AMBIENT_FLOOR, 1.0, c.sky_visibility)
        + earth_light(up) * max(dot(ambient_n, frame.earth_dir.xyz), 0.0) * c.sky_visibility;
    let green_level = levels4.w;
    let lamps = vec3f(0.12, 1.0, 0.20) * frame.light_params.y * light_curve(green_level) * select(0.0, 1.0, green_level > 0.0) + LAMP_COLOR * frame.light_params.y * light_curve(block_level) * select(0.0, 1.0, block_level > 0.0)
        + saturate_color(ORE_LIGHT_COLOR, EMISSIVE_SATURATION) * (1.0 / 0.48) * ORE_FIELD_GAIN * frame.light_params.y * select(0.0, glow_curve(levels3.z), frame.light_params.z > 0.5);
    let delta = frame.cam_pos.xyz - p;
    let distance_m = length(delta) * 0.1;
    // Dynamic light flags in cam_fwd.w: bit 0 = flashlight cone, bit 1 = smooth player glow, both at
    // the exact camera position (High). Low and Off leave the bits clear and use the brick grid only.
    let to_cam = normalize(delta);
    let cone = smoothstep(0.88, 0.97, dot(-to_cam, frame.cam_fwd.xyz));
    // Low (bit 2): voxel cone. Eye at its voxel centre, direction snapped to 1/4 steps, the lit
    // point is the centre of the voxel under the surface, so the mask is constant per voxel.
    // Keep in sync with `voxel_cone_mask` in dynamic_light.rs.
    let vq = floor(p - n * 0.5) + vec3f(0.5);
    let eq = floor(frame.cam_pos.xyz) + vec3f(0.5);
    let fq = quantize_cone_dir(frame.cam_fwd.xyz);
    let dq = eq - vq;
    let vcone = smoothstep(0.88, 0.97, dot(-normalize(dq + vec3f(1e-4)), fq));
    let vdist_m = length(dq) * 0.1;
    let voxel_to_cam = normalize(dq + vec3f(1e-4));
    let low_torch = f32((flags >> 2u) & 1u) * vcone / (1.0 + vdist_m * vdist_m * 0.04);
    let high_torch = f32(flags & 1u) * cone / (1.0 + distance_m * distance_m * 0.04);
    let torch = high_torch * max(dot(n, to_cam), 0.0) + low_torch * max(dot(n, voxel_to_cam), 0.0);
    c.flashlight_radiance = FLASHLIGHT_COLOR * (high_torch + low_torch);
    c.flashlight_direction = select(to_cam, voxel_to_cam, (flags & 4u) != 0u);
    // Keep PLAYER_LIGHT_RADIUS_M in sync with dynamic_light.rs.
    let glow_fade = clamp(1.0 - distance_m / 5.0, 0.0, 1.0);
    let glow = f32((flags >> 1u) & 1u) * glow_fade * glow_fade * (0.25 + 0.75 * max(dot(n, to_cam), 0.0));
    c.local_fill = lamps + PLAYER_GLOW_COLOR * glow;
    c.artificial = lamps + FLASHLIGHT_COLOR * torch + PLAYER_GLOW_COLOR * glow;
    return c;
}

fn lighting_with(p: vec3f, n: vec3f, shadow: f32, ao: f32, ambient_scale: f32) -> vec3f {
    return apply_light_channels(light_channels(p, n, ambient_scale), shadow, ao);
}

fn apply_light_channels(c: LightChannels, shadow: f32, ao: f32) -> vec3f {
    let sun_col = SUN_COLOR * frame.sun_dir.w;
    return sun_col * c.sun_diffuse * shadow + c.sky_ambient * ao + c.artificial;
}

fn terrain_lighting(p: vec3f, n: vec3f, ambient_n: vec3f, shadow: f32, ao: f32, sky_surface: vec4f) -> vec3f {
    let c = light_channels_with_sky(p, n, ambient_n, 1.0 - 0.5 * gi_share, sky_surface);
    return cave_ambient_lift(apply_light_channels(c, shadow, ao), length(p - frame.cam_pos.xyz));
}

// Light-channel debug view (0 = off): 1 sun diffuse, 2 sky visibility, 3 cast shadow, 4 AO,
// 5 sky ambient radiance (the indirect stand-in; the traced HVIC irradiance has its own view).
fn light_channel() -> u32 { return (frame.dims.y >> 13u) & 7u; }
fn light_channel_color_with_sky(p: vec3f, n: vec3f, ambient_n: vec3f, shadow: f32, ao: f32, sky_surface: vec4f) -> vec3f {
    let c = light_channels_with_sky(p, n, ambient_n, 1.0, sky_surface);
    switch (light_channel()) {
        case 1u: { return vec3f(c.sun_diffuse); }
        case 2u: { return vec3f(c.sky_visibility); }
        case 3u: { return vec3f(shadow); }
        case 4u: { return vec3f(ao); }
        case 5u: { return c.sky_ambient; }
        default: { return c.artificial; }
    }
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

// Triangle edges in screen pixels. Alpha blending leaves the faces transparent.
fn triangle_wire_color(bary: vec3f) -> vec4f {
    let width = max(fwidth(bary), vec3f(0.000001));
    let distance_px = bary / width;
    let edge = 1.0 - smoothstep(0.5, 1.3, min(distance_px.x, min(distance_px.y, distance_px.z)));
    return vec4f(1.0, 1.0, 1.0, edge);
}

fn triangle_bary(vertex: u32) -> vec3f {
    return vec3f(select(0.0, 1.0, vertex % 3u == 0u),
        select(0.0, 1.0, vertex % 3u == 1u), select(0.0, 1.0, vertex % 3u == 2u));
}

// The cheap reflection path retains its radial approximation. GI passes a prepared local normal.
fn secondary_lit(mat_id: u32, cell: vec3i, q: vec3f, n: vec3f, shadow: f32, dist: f32) -> vec3f {
    var normal = n;
    if (materials[mat_id].w < -0.5) { normal=normalize(mix(n,normalize(q-frame.world.xyz),0.7)); }
    return secondary_lit_with_normal(mat_id,cell,q,normal,shadow,dist);
}
