// Building materialisation shared by the PBR and sun-shadow passes. Arithmetic only, no textures.
// build = (progress 0..1, height (voxels), unused, flag: -1 = invalid preview, 0 = finished, 1 = construction)
// build_plane = (unit up xyz, dot(up, base point)); heights are world voxels above the base.
struct ModelTransform { model: mat4x4f, normal: mat4x4f, build: vec4f, build_plane: vec4f };

const BUILD_SCAN_END: f32 = 0.9;   // the plane reaches the top here; the rest is the finish flash
const BUILD_CYAN: vec3f = vec3f(0.05, 0.95, 1.0);
const BUILD_MAGENTA: vec3f = vec3f(1.0, 0.1, 0.85);
const BUILD_DITHER_SEED: f32 = 23.0;

fn build_dither(pixel: vec2f, seed: f32) -> f32 {
    let p = vec2u(pixel); var h = p.x * 1664525u + p.y * 1013904223u + u32(seed) * 747796405u;
    h = (h ^ (h >> 16u)) * 2246822519u; return f32(h & 65535u) / 65536.0;
}

fn build_height(world: vec3f, plane: vec4f) -> f32 { return dot(world, plane.xyz) - plane.w; }

// Scan level in whole voxels, so the cut climbs in voxel steps. Everything is solid once the scan ends.
fn build_level(build: vec4f) -> f32 {
    if (build.w < 0.5 || build.x >= BUILD_SCAN_END) { return 1e9; }
    return floor(clamp(build.x / BUILD_SCAN_END, 0.0, 1.0) * build.y);
}

// True above the scan plane: hologram in the colour pass, no shadow in the sun pass.
fn build_above(height: f32, level: f32) -> bool { return floor(height) >= level; }

// rgb = HDR colour, a = share of pixels kept by the dither (1 = solid surface).
fn build_shade(lit: vec3f, world: vec3f, n: vec3f, view: vec3f, build: vec4f, plane: vec4f, time: f32) -> vec4f {
    let h = build_height(world, plane);
    let level = build_level(build);
    let rel = clamp(h / max(build.y, 1.0), 0.0, 1.0);
    if (build_above(h, level)) {
        // Voxel grid lines, rows running up, rim light: the planned shape drawn in light.
        let cell = abs(fract(world) - 0.5);
        let grid = step(0.42, max(max(min(cell.x, cell.y), min(cell.y, cell.z)), min(cell.x, cell.z)));
        let rows = step(0.8, fract(h * 0.5 - time * 1.5));
        let fresnel = pow(1.0 - abs(dot(n, view)), 3.0);
        let tint = mix(BUILD_CYAN, BUILD_MAGENTA, rel);
        let keep = clamp(0.16 + 0.45 * grid + 0.3 * rows + 0.5 * fresnel, 0.0, 0.92);
        return vec4f(tint * (0.5 + 2.0 * grid + 1.5 * rows + 2.5 * fresnel), keep);
    }
    var rgb = lit;
    // Top solid voxel layer glows: the stepped edge of the scan plane.
    if (floor(h) >= level - 1.0) { rgb += BUILD_CYAN * 6.0; }
    if (build.x >= BUILD_SCAN_END) {
        // Finish flash: a band runs from the base to above the roof and fades out by progress 1.
        let f = clamp((build.x - BUILD_SCAN_END) / (1.0 - BUILD_SCAN_END), 0.0, 1.0);
        let d = (rel - f * 1.4 + 0.2) / 0.18;
        let fade = 1.0 - f;
        rgb += mix(BUILD_CYAN, vec3f(1.0), 0.35) * (5.0 * exp(-d * d) + 0.6 * fade) * fade;
    }
    return vec4f(rgb, 1.0);
}

fn build_discard(pixel: vec2f, keep: f32) -> bool {
    return keep < 1.0 && build_dither(pixel, BUILD_DITHER_SEED) >= keep;
}
