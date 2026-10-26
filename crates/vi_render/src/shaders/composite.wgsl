// Final pass: tone maps the HDR scene and adds everything drawn in display space — the build
// limit grid, the placement ghost, the sun disk and its glare.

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

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4f {
    // Scene targets may be smaller than the output (render scale); all scene-space lookups
    // and rays use their pixel coordinates, `frame.resolution` describes them too.
    let ip = in.pos.xy * frame.params.yz;
    var col = textureLoad(hdr_tex, vec2i(ip), 0).rgb;
    if (frame.params.y < 1.0) { col = hdr_bilinear(ip); }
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
    return vec4f(ldr, 1.0);
}
