// Shared procedural surface patterns of materials (stone, ice, glowing ore).
//
// A pattern belongs to a material, never to a voxel: everything is a pure function of the world
// position of the hit, so it is identical on both sides of chunk and region borders, for every
// LOD, and costs no per-voxel storage. Each term fades to its mean value as the pixel footprint
// (voxels) grows past its size, so distant surfaces average out instead of shimmering.
//
// The pattern id rides in the fraction of the material flag: w = -1 - id / 16 (see
// `material_render_flag` in renderer.rs); w = -1 is plain natural ground.

const LOOK_STONE: u32 = 1u;
const LOOK_ICE: u32 = 2u;
const LOOK_GLOW_ORE: u32 = 3u;

fn material_look(w: f32) -> u32 {
    if (w > -0.5 || w <= -1.5) { return 0u; }
    return u32(round((-w - 1.0) * 16.0));
}

// ---------------------------------------------------------------- stone

// Ridged line field: 1 on thin sheets where the noise crosses 0.5, 0 away from them.
fn md_ridge(p: vec3f, width: f32) -> f32 {
    return 1.0 - smoothstep(0.0, width, abs(value_noise(p) - 0.5));
}

// Height of the rock micro-relief: one grain octave, the source of the bump normal.
fn stone_height(p: vec3f) -> f32 {
    return value_noise(p * 3.9);
}

// Albedo factor of detailed rock (mean close to 1): grain, micro colour drift, bright mineral
// veins and dark cracks. `base` is the albedo after the shared ground mottling. Every term is
// skipped once its fade reaches zero, which keeps distant rock almost free.
fn stone_albedo(base: vec3f, p: vec3f, footprint: f32) -> vec3f {
    if (footprint > 24.0) { return base; }
    var tone = 1.0;
    var tint = vec3f(1.0);
    // Grain: speckles of 1-3 cm.
    let grain_fade = 1.0 - smoothstep(0.12, 0.6, footprint);
    if (grain_fade > 0.0) {
        tone *= 1.0 + grain_fade * 0.5 * (value_noise(p * 5.3) - 0.5);
    }
    // Broad micro colour drift: warm and cool patches of a few decimetres.
    let drift_fade = 1.0 - smoothstep(6.0, 24.0, footprint);
    tint += drift_fade * (value_noise(p * 0.21 + vec3f(8.0, 2.0, 5.0)) - 0.5) * vec3f(0.30, 0.08, -0.22);
    // Mineral veins: thin light sheets, a few per metre.
    let vein_fade = 1.0 - smoothstep(3.0, 14.0, footprint);
    if (vein_fade > 0.0) {
        let vein = md_ridge(p * 0.13 + vec3f(1.0, 6.0, 2.0), 0.02) * vein_fade;
        tone *= 1.0 + vein * 0.7;
        tint = mix(tint, vec3f(1.12, 1.06, 0.96), vein * 0.5);
    }
    // Cracks: dark, thin and rarer than veins, only inside cracked zones.
    let crack_fade = 1.0 - smoothstep(1.0, 4.0, footprint);
    if (crack_fade > 0.0) {
        let zone = smoothstep(0.45, 0.62, value_noise(p * 0.07 + vec3f(2.0, 9.0, 4.0)));
        if (zone > 0.0) {
            tone *= 1.0 - 0.62 * md_ridge(p * 0.62 + vec3f(5.0, 1.0, 9.0), 0.035) * crack_fade * zone;
        }
    }
    return base * tint * clamp(tone, 0.2, 2.0);
}

// Bumps the shading normal with the micro-relief gradient; strength fades with the footprint.
fn stone_normal(n: vec3f, p: vec3f, footprint: f32) -> vec3f {
    let fade = 1.0 - smoothstep(0.06, 0.35, footprint);
    if (fade <= 0.0) { return n; }
    let e = 0.07;
    let h0 = stone_height(p);
    let g = vec3f(stone_height(p + vec3f(e, 0.0, 0.0)) - h0, stone_height(p + vec3f(0.0, e, 0.0)) - h0,
        stone_height(p + vec3f(0.0, 0.0, e)) - h0) / e;
    return normalize(n - (g - n * dot(g, n)) * 0.16 * fade);
}

// ---------------------------------------------------------------- ice

// Volume inclusions of ice at world position `q` (voxels): rgb scattered colour, a opacity.
// All three kinds are 3D fields, so they sit at a depth and shift with the view (parallax).
fn ice_inclusion(q: vec3f) -> vec4f {
    var rgb = vec3f(0.0);
    var a = 0.0;

    // Tiny bubbles: sparse spheres in a 0.6-voxel grid.
    let bg = q * 1.7;
    let bc = vec3i(floor(bg));
    let bh = hash3f(bc);
    if (bh.x > 0.78) {
        let centre = vec3f(bc) + 0.25 + 0.5 * hash3f(bc + vec3i(7, 3, 5));
        let r = 0.10 + 0.17 * bh.y;
        let d = length(bg - centre);
        let bubble = 1.0 - smoothstep(r * 0.55, r, d);
        rgb += vec3f(0.95, 0.98, 1.0) * bubble;
        a = max(a, bubble * 0.8);
    }
    // Air pockets: rare, 3-6 voxel lenses with a bright rim and a hollow core.
    let pg = q * 0.2;
    let pc = vec3i(floor(pg));
    let ph = hash3f(pc + vec3i(11, 2, 4));
    if (ph.x > 0.9) {
        let centre = vec3f(pc) + 0.3 + 0.4 * hash3f(pc + vec3i(5, 9, 1));
        let sq = vec3f(1.0, 1.0, 1.0 + 1.6 * ph.y);
        let d = length((pg - centre) * sq);
        let r = 0.13 + 0.07 * ph.z;
        let rim = smoothstep(r * 0.55, r * 0.9, d) * (1.0 - smoothstep(r * 0.9, r, d));
        let core = 1.0 - smoothstep(r * 0.5, r * 0.9, d);
        rgb += vec3f(0.85, 0.93, 1.0) * rim * 1.4 + vec3f(0.05, 0.10, 0.16) * core;
        a = max(a, max(rim * 0.9, core * 0.7));
    }
    // Cracks: thin bright sheets inside cracked regions.
    let crack_zone = smoothstep(0.5, 0.7, fbm3(q * 0.05 + vec3f(3.0, 8.0, 1.0), 2));
    let crack = md_ridge(q * 0.33 + vec3f(1.0, 4.0, 9.0), 0.022) * crack_zone;
    rgb += vec3f(0.8, 0.92, 1.0) * crack;
    a = max(a, crack * 0.7);
    // Cloudy milky veins, stretched along one axis.
    let cloud = smoothstep(0.58, 0.8, fbm3(q * vec3f(0.42, 0.42, 0.1) + vec3f(6.0, 1.0, 3.0), 2));
    rgb += vec3f(0.72, 0.84, 0.92) * cloud * 0.35;
    a = max(a, cloud * 0.25);
    return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.5)), clamp(a, 0.0, 1.0));
}

const ICE_STEPS: i32 = 10;
const ICE_STEP: f32 = 0.6;
// Absorption per voxel: red goes first, so thick ice turns cyan and then deep blue.
const ICE_ABSORB: vec3f = vec3f(0.085, 0.04, 0.018);

// Light seen through the surface of ice: a bounded march along the refracted ray, accumulating
// inclusions with absorption by thickness, then whatever lies behind (rock below the ice, or
// the cave beyond a thin shell, traced as for reflections). `lit` is the light reaching the
// surface (sun and ambient), `dark` the ambient only.
fn ice_interior(p: vec3f, rd: vec3f, ns: vec3f, mat_id: u32, lit: vec3f, dark: vec3f, t_cam: f32) -> vec3f {
    let dir = normalize(refract(rd, ns, 0.76) + rd * 0.001);
    var transmit = vec3f(1.0);
    var scatter = vec3f(0.0);
    var behind = vec3f(0.0);
    var done = false;
    var pos = p;
    for (var i = 0; i < ICE_STEPS; i++) {
        pos = p + dir * (0.05 + (f32(i) + 0.5) * ICE_STEP);
        let m = voxel_at(vec3i(floor(pos)));
        if (m != mat_id) {
            // Left the ice. Rock below it shows through, tinted by what it travelled through.
            if (m != 0u) {
                behind = materials[m].rgb * mix(dark, lit, 0.3);
                if (material_look(materials[m].w) == LOOK_GLOW_ORE) { behind += ore_emission(pos, 0.0); }
            } else {
                behind = reflection_radiance(pos, rd, t_cam + f32(i) * ICE_STEP);
            }
            done = true;
            break;
        }
        let inc = ice_inclusion(pos);
        // Inclusions are lit by the light that survived the way in.
        scatter += transmit * inc.rgb * inc.a * lit * 0.55;
        transmit *= exp(-ICE_ABSORB * ICE_STEP) * (1.0 - inc.a * 0.55);
    }
    if (!done) {
        // Thick ice: the far end is deep, dim blue.
        behind = vec3f(0.012, 0.05, 0.095) * (dark + lit * 0.15);
    }
    return scatter + transmit * behind;
}

// Final colour of an ice surface point: Fresnel mix of the reflection and the interior, a sun
// glint, and a faint milky scatter of the surface itself. `lit` / `dark` as in `ice_interior`.
fn ice_surface(albedo: vec3f, p: vec3f, rd: vec3f, ns: vec3f, mat_id: u32, shadow: f32, lit: vec3f, dark: vec3f, t_cam: f32) -> vec3f {
    let cosv = clamp(dot(-rd, ns), 0.0, 1.0);
    let fresnel = 0.03 + 0.97 * pow(1.0 - cosv, 5.0);
    let r = reflect(rd, ns);
    // Sharp mirror images only where the Fresnel term is large enough to be seen.
    var mirror = sky(r) * 0.35 * dark.x;
    if (fresnel > 0.07) {
        mirror = reflection_radiance(p + ns * 0.35, r, t_cam);
    }
    let h = normalize(frame.sun_dir.xyz - rd);
    let glint = pow(max(dot(ns, h), 0.0), 220.0) * shadow * 7.0 * frame.sun_dir.w * vec3f(1.0, 0.98, 0.95);
    let inside = ice_interior(p, rd, ns, mat_id, lit, dark, t_cam);
    return mirror * fresnel + glint + inside * (1.0 - fresnel) + albedo * lit * 0.12;
}

// ---------------------------------------------------------------- glowing ore

// Share (0..1) of the surface that glows: thin veins plus crystal specks, by world position.
// Mean coverage is about 0.13, which the caller blends in as the detail fades with distance.
const ORE_MEAN_COVERAGE: f32 = 0.13;

fn ore_glow_mask(p: vec3f, footprint: f32) -> f32 {
    let vein_fade = 1.0 - smoothstep(2.0, 10.0, footprint);
    let crystal_fade = 1.0 - smoothstep(0.4, 1.6, footprint);
    // Veins: bright core fading to a halo.
    let warp = (vec3f(value_noise(p * 0.9), value_noise(p * 0.9 + 5.0), value_noise(p * 0.9 + 9.0)) - 0.5) * 0.5;
    let v = abs(value_noise(p * 0.11 + warp + vec3f(4.0, 3.0, 8.0)) - 0.5);
    let vein = (1.0 - smoothstep(0.0, 0.014, v)) + 0.3 * (1.0 - smoothstep(0.0, 0.04, v));
    // Crystals: tiny faceted specks on a 0.5-voxel grid, restricted to vein neighbourhoods.
    let cg = p * 2.0;
    let cc = vec3i(floor(cg));
    let ch = hash3f(cc);
    let near_vein = 1.0 - smoothstep(0.03, 0.12, v);
    let centre = vec3f(cc) + 0.2 + 0.6 * hash3f(cc + vec3i(3, 8, 2));
    let crystal = select(0.0, 1.0 - smoothstep(0.1, 0.28, length(cg - centre)), ch.x > 0.55) * near_vein;
    let detailed = clamp(vein, 0.0, 1.0) * 0.8 + crystal * crystal_fade;
    return mix(ORE_MEAN_COVERAGE, clamp(detailed, 0.0, 1.0), vein_fade);
}

// Emitted radiance (linear) of glowing ore at `p`; slow pulse so the veins feel alive.
fn ore_emission(p: vec3f, footprint: f32) -> vec3f {
    let mask = ore_glow_mask(p, footprint);
    let pulse = 0.9 + 0.1 * sin(frame.resolution.z * 6.2831853 + dot(p, vec3f(0.07, 0.05, 0.09)) * 6.0);
    return vec3f(1.0, 0.32, 0.85) * mask * 2.4 * pulse;
}
