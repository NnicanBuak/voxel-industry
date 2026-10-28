// Final pass: tone maps the HDR scene and adds everything drawn in display space — the build
// limit grid, the placement ghost, the sun disk, its glare and the first-person helmet.

@group(1) @binding(0) var hdr_tex: texture_2d<f32>;
@group(1) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(2) var depth_sampler: sampler;

// Bilinear HDR fetch in scene-target pixels. Manual, because the composite group only has a
// non-filtering sampler (required for the depth texture).
fn hdr_bilinear(ip: vec2f) -> vec3f {
    let size = vec2i(textureDimensions(hdr_tex));
    let g = ip - 0.5;
    let c = vec2i(floor(g));
    let f = fract(g);
    let hi = size - 1;
    let a = textureLoad(hdr_tex, clamp(c, vec2i(0), hi), 0).rgb;
    let b = textureLoad(hdr_tex, clamp(c + vec2i(1, 0), vec2i(0), hi), 0).rgb;
    let d = textureLoad(hdr_tex, clamp(c + vec2i(0, 1), vec2i(0), hi), 0).rgb;
    let e = textureLoad(hdr_tex, clamp(c + vec2i(1, 1), vec2i(0), hi), 0).rgb;
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

// Integrate a shallow, world-space fog volume around the moon, ending at scene depth.
// Deterministic samples keep the volume steady while Samples refines its lighting.
fn volumetric_fog(col: vec3f, ro: vec3f, rd: vec3f, scene_t: f32) -> vec3f {
    if (frame.fog.y <= 0.0 || (frame.dims.y & DEBUG_RAY_COST) != 0u) { return col; }
    let relative = ro - frame.world.xyz;
    let along = dot(relative, rd);
    let closest = relative - rd * along;
    let discriminant = frame.fog.z * frame.fog.z - dot(closest, closest);
    if (discriminant <= 0.0) { return col; }
    let reach = sqrt(discriminant);
    let start = max(max(-along - reach, 0.0), frame.fog.x);
    let end = min(-along + reach, scene_t);
    if (end <= start) { return col; }
    let step = (end - start) / 8.0;
    var optical_depth = 0.0;
    for (var i = 0; i < 8; i++) {
        let t = start + (f32(i) + 0.5) * step;
        let height = max(length(relative + rd * t) - frame.terrain.y, 0.0);
        let ramp = smoothstep(0.0, max(8.0, frame.fog.x * 0.15), t - frame.fog.x);
        optical_depth += exp(-height / max(frame.fog.w, 1.0)) * ramp * step * frame.fog.y;
    }
    let transmission = exp(-min(optical_depth, 32.0));
    let toward_sun = pow(max(dot(rd, frame.sun_dir.xyz), 0.0), 8.0);
    let light = max(frame.sun_dir.w, 0.0);
    let scattering = frame.fog_color.rgb * (0.08 + light * (0.35 + 0.65 * toward_sun));
    return col * transmission + scattering * (1.0 - transmission);
}

// An inside view of a broad spherical visor. Display-space coordinates keep the small
// exposed shell steady during pitch, walking, FOV changes and temporal reconstruction.
fn suit_helmet(scene: vec3f, ip: vec2f) -> vec3f {
    if (frame.helmet.x < 0.5) { return scene; }
    let p = ip * frame.resolution.xy - 1.0;
    let q = (p - vec2f(0.0, -0.01)) / vec2f(2.6, 0.94);
    let radius = length(q);
    let aa = max(frame.resolution.y / 0.94, 0.0001);
    let shell = smoothstep(1.0 - aa, 1.0 + aa, radius);
    let seal = smoothstep(0.982 - aa, 0.982 + aa, radius);
    let bevel = smoothstep(1.0, 1.055, radius);
    let white = mix(vec3f(0.58, 0.63, 0.66), vec3f(0.90, 0.92, 0.91), bevel);

    // High transmission, a faint cool tint and two soft reflections on curved glass.
    let edge = pow(clamp(radius, 0.0, 1.0), 5.0);
    let reflection = exp(-pow((p.x - 0.72 + p.y * 0.16) / 0.028, 2.0))
        * exp(-pow((p.y + 0.37) / 0.25, 2.0));
    let glint = exp(-pow((radius - 0.957) / 0.009, 2.0))
        * exp(-pow((p.x + 0.48) / 0.38, 2.0));
    var glass = scene * vec3f(0.985, 0.993, 0.997);
    glass = mix(glass, vec3f(0.55, 0.72, 0.80), 0.012 * edge);
    glass += vec3f(0.035, 0.045, 0.05) * reflection + vec3f(0.045) * glint;
    let gasket = mix(glass, vec3f(0.065, 0.085, 0.095), seal);
    return mix(gasket, white, shell);
}

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4f {
    // Scene targets may be smaller than the output (render scale); all scene-space lookups
    // and rays use their pixel coordinates, `frame.resolution` describes them too.
    let ip = in.pos.xy * frame.params.yz;
    var col = textureLoad(hdr_tex, vec2i(ip), 0).rgb;
    if (frame.params.y < 1.0) { col = hdr_bilinear(ip); }
    if ((frame.dims.y & DEBUG_WIREFRAME) != 0u) { return vec4f(col, 1.0); }
    // Nearest sampling at pixel centres also works on the GLSL backend, whose translator
    // does not implement textureLoad for depth images.
    let depth = textureSampleLevel(depth_tex, depth_sampler, ip * frame.resolution.xy * 0.5, 0);
    let ro = frame.cam_pos.xyz;
    let rd = pixel_ray(ip);
    let is_sky = depth <= 0.0;
    let scene_t = distance_of(depth, rd);

    // Composite Earth in HDR, separately from volume traversal and density filtering.
    if (is_sky) {
        let earth = earth_color(rd, frame.sun_dir.xyz);
        col = mix(col, earth.rgb, earth.a) + select(earth.rgb, vec3f(0.0), earth.a > 0.5);
    }
    col = volumetric_fog(col, ro, rd, scene_t);

    // Build limit: faint grid on the world box faces, fading in as the camera approaches.
    if (is_sky) {
        let size = f32(world_size());
        let b = box_hit(ro, 1.0 / safe_dir(rd), vec3f(0.0), vec3f(size));
        if (b.x <= 0.0 && b.y > 0.0) {
            let fade = 1.0 - smoothstep(24.0, 192.0, b.y);
            if (fade > 0.0) {
                let pe = ro + rd * b.y;
                let edge = min(pe, vec3f(size) - pe);
                var face = 0;
                if (edge.y < edge.x && edge.y <= edge.z) { face = 1; }
                if (edge.z < edge.x && edge.z < edge.y) { face = 2; }
                let cell = abs(fract(pe / 8.0) - 0.5) * 8.0;
                var lines = 0.0;
                let width = max(0.08, b.y * 0.003);
                for (var a = 0; a < 3; a++) {
                    if (a != face) {
                        lines = max(lines, smoothstep(4.0 - width, 4.0, cell[a]));
                    }
                }
                col = col + vec3f(0.02, 0.05, 0.08) * fade + vec3f(0.25, 0.7, 1.0) * lines * fade * 0.6;
            }
        }
    }

    // Translucent oriented placement ghost: the ray is moved into the box's local frame.
    if (frame.preview_center.w > 0.5) {
        let ax = frame.preview_x.xyz;
        let ay = frame.preview_y.xyz;
        let az = frame.preview_z.xyz;
        let h = vec3f(frame.preview_x.w, frame.preview_y.w, frame.preview_z.w);
        let o = ro - frame.preview_center.xyz;
        let lo = vec3f(dot(o, ax), dot(o, ay), dot(o, az));
        let ld = vec3f(dot(rd, ax), dot(rd, ay), dot(rd, az));
        let b = box_hit(lo, 1.0 / safe_dir(ld), -h, h);
        if (b.x < b.y && b.y > 0.0 && b.x < scene_t) {
            let tint = select(vec3f(1.0, 0.2, 0.15), vec3f(0.2, 1.0, 0.45), frame.preview_center.w < 1.5);
            // Block grid in the building's own axes, plus the box edges.
            let pe = lo + ld * max(b.x, 0.0) + h;
            let g = abs(fract(pe * BUILDING_GRID_INV) - 0.5);
            let grid_line = 1.0 - smoothstep(0.42, 0.48, max(max(min(g.x, g.y), min(g.y, g.z)), min(g.x, g.z)));
            let e = min(pe, 2.0 * h - pe);
            let edge = 1.0 - smoothstep(0.05, 0.1333333, max(max(min(e.x, e.y), min(e.y, e.z)), min(e.x, e.z)) * BUILDING_GRID_INV);
            col = mix(col, tint, clamp(0.2 + 0.2 * grid_line + 0.5 * edge, 0.0, 0.85));
        }
    }

    var ldr = aces(col * 1.1);
    var disk = vec4f(0.0);
    if (is_sky) {
        disk = sun_disk(rd, pixel_angle());
        ldr = mix(ldr, disk.rgb, disk.a);
    }
    // Screen blend keeps the glare from clipping into flat white; the disk keeps its own color.
    let glare = clamp(sun_glare(rd, frame.resolution.w), vec3f(0.0), vec3f(1.0)) * (1.0 - disk.a * 0.6);
    ldr = 1.0 - (1.0 - ldr) * (1.0 - glare);
    return vec4f(suit_helmet(ldr, ip), 1.0);
}
