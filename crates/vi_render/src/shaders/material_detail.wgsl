// Shared surface treatment of materials (stone, ice, glowing ore).
//
// A pattern belongs to a material, never to a voxel: everything is a pure function of the world
// position of the hit, so it is identical on both sides of chunk and region borders, for every
// LOD, and costs no per-voxel storage. Stone and ice detail is minimal and exists only while the
// "material detail" frame flag is set (off on Low); each term fades out with the pixel footprint.
//
// The pattern id rides in the fraction of the material flag: w = -1 - id / 16 (see
// `material_render_flag` in renderer.rs); w = -1 is plain natural ground.

const LOOK_STONE: u32 = 1u;
const LOOK_ICE: u32 = 2u;
const LOOK_GLOW_ORE: u32 = 3u;
const STONE_GRAIN_FREQ: f32 = 5.3;

fn material_look(w: f32) -> u32 {
    if (w > -0.5 || w <= -1.5) { return 0u; }
    return u32(round((-w - 1.0) * 16.0));
}

// ---------------------------------------------------------------- stone

// Faint voxel-scale tone variation on top of the shared ground mottling (mean 1, +-8%). One noise
// sample, nearby pixels only; the look of the ground stays that of the plain noise.
fn stone_albedo(base: vec3f, p: vec3f, footprint: f32) -> vec3f {
    let fade = 1.0 - smoothstep(0.1, 0.5, footprint);
    if (fade <= 0.0) { return base; }
    return base * (1.0 + fade * 0.16 * (value_noise(p * 2.3) - 0.5));
}

// Ridged line field: 1 on thin sheets where the noise crosses 0.5, 0 away from them.
fn md_ridge(p: vec3f, width: f32) -> f32 {
    return 1.0 - smoothstep(0.0, width, abs(value_noise(p) - 0.5));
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

// Result of the ice volume march. A ray beyond the ice is needed only if it exits into air.
struct IceInterior {
    scatter: vec3f,
    transmit: vec3f,
    behind: vec3f,
    trace_exit: bool,
    exit_origin: vec3f,
    exit_distance: f32,
};

// Light seen through the surface of ice: a bounded march along the refracted ray, accumulating
// inclusions with absorption by thickness, then whatever lies behind (rock below the ice, or
// the cave beyond a thin shell, traced as for reflections). `lit` is the light reaching the
// surface (sun and ambient), `dark` the ambient only.
fn ice_interior(p: vec3f, rd: vec3f, ns: vec3f, mat_id: u32, lit: vec3f, dark: vec3f, t_cam: f32) -> IceInterior {
    let dir = normalize(refract(rd, ns, 0.76) + rd * 0.001);
    var interior: IceInterior;
    interior.transmit = vec3f(1.0);
    var pos = p;
    for (var i = 0; i < ICE_STEPS; i++) {
        pos = p + dir * (0.05 + (f32(i) + 0.5) * ICE_STEP);
        let m = voxel_at(vec3i(floor(pos)));
        if (m != mat_id) {
            // Left the ice. Rock below it shows through, tinted by what it travelled through.
            if (m != 0u) {
                interior.behind = materials[m].rgb * mix(dark, lit, 0.3);
                if (material_look(materials[m].w) == LOOK_GLOW_ORE) { interior.behind += ore_emission(materials[m].rgb); }
            } else {
                interior.trace_exit = true;
                interior.exit_origin = pos;
                interior.exit_distance = t_cam + f32(i) * ICE_STEP;
            }
            return interior;
        }
        let inc = ice_inclusion(pos);
        // Inclusions are lit by the light that survived the way in.
        interior.scatter += interior.transmit * inc.rgb * inc.a * lit * 0.55;
        interior.transmit *= exp(-ICE_ABSORB * ICE_STEP) * (1.0 - inc.a * 0.55);
    }
    // Thick ice: the far end is deep, dim blue.
    interior.behind = vec3f(0.012, 0.05, 0.095) * (dark + lit * 0.15);
    return interior;
}

// Final colour of an ice surface point: Fresnel mix of the reflection and the interior, a sun
// glint, and a faint milky scatter of the surface itself. `lit` / `dark` as in `ice_interior`.
fn ice_finish(albedo: vec3f, p: vec3f, rd: vec3f, ns: vec3f, shadow: f32, lit: vec3f, dark: vec3f, t_cam: f32, interior: IceInterior) -> vec3f {
    let cosv = clamp(dot(-rd, ns), 0.0, 1.0);
    let fresnel = 0.03 + 0.97 * pow(1.0 - cosv, 5.0);
    let r = reflect(rd, ns);
    // Sharp mirror images only where the Fresnel term is large enough to be seen.
    var mirror = sky(r) * 0.35 * dark.x;
    var behind = interior.behind;
    let trace_mirror = fresnel > 0.07;
    let ray_count = u32(interior.trace_exit) + u32(trace_mirror);
    // Air beyond the ice and the surface mirror use the same voxel traversal. Keeping
    // them at one call site avoids asking the driver to inline that traversal twice.
    for (var i = 0u; i < ray_count; i++) {
        let exit_ray = interior.trace_exit && i == 0u;
        let origin = select(p + ns * 0.35, interior.exit_origin, exit_ray);
        let direction = select(r, rd, exit_ray);
        let distance = select(t_cam, interior.exit_distance, exit_ray);
        let radiance = reflection_radiance(origin, direction, distance);
        if (exit_ray) { behind = radiance; } else { mirror = radiance; }
    }
    let inside = interior.scatter + interior.transmit * behind;
    let h = normalize(frame.sun_dir.xyz - rd);
    let glint = pow(max(dot(ns, h), 0.0), 220.0) * shadow * 7.0 * frame.sun_dir.w * SUN_COLOR;
    return mirror * fresnel + glint + inside * (1.0 - fresnel) + albedo * lit * 0.12;
}

fn ice_surface(albedo: vec3f, p: vec3f, rd: vec3f, ns: vec3f, mat_id: u32, shadow: f32, lit: vec3f, dark: vec3f, t_cam: f32) -> vec3f {
    return ice_finish(albedo, p, rd, ns, shadow, lit, dark, t_cam, ice_interior(p, rd, ns, mat_id, lit, dark, t_cam));
}

// ---------------------------------------------------------------- glowing ore

// Whole voxels of glowing ore are self-lit with the material colour (`mat.rgb`), like emissive
// voxels in MagicaVoxel/gvox; the light it casts is the `glow` channel of the brick light field,
// tinted by ORE_LIGHT_COLOR. NOTE: ORE_LIGHT_COLOR must equal the colour of kreep_ore in
// materials.ron (checked by a renderer test).
const ORE_LIGHT_COLOR: vec3f = vec3f(0.41, 0.29, 0.48);

fn ore_emission(albedo: vec3f) -> vec3f {
    return saturate_color(albedo, EMISSIVE_SATURATION) * ORE_EMISSION;
}
