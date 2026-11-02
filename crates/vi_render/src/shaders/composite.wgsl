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

// Blend each part independently so features on the far side remain visible through the ghost.
fn ghost_part(col: vec3f, ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f, scene_t: f32, tint: vec3f, opacity: f32) -> vec3f {
    let hit = box_hit(ro, 1.0 / safe_dir(rd), lo, hi);
    if (hit.x >= hit.y || hit.y <= 0.0 || hit.x >= scene_t) { return col; }
    let point = ro + rd * max(hit.x, 0.0);
    let edge_dist = min(point - lo, hi - point);
    let second_edge = max(max(min(edge_dist.x, edge_dist.y), min(edge_dist.y, edge_dist.z)), min(edge_dist.x, edge_dist.z));
    let edge = 1.0 - smoothstep(0.05, 0.5, second_edge);
    return mix(col, tint, min(opacity + edge * 0.4, 0.72));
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

    // A spherical cap, attached to the helmet. Its normal changes across the glass;
    // lighting stays in world space so the highlight travels when the head turns.
    // Keep horizontal curvature stronger than the half-angle of the view ray.
    // Matching those slopes turns a centred sun into a broad horizontal smear.
    let cap = vec2f(p.x * 0.90, -p.y * 0.82);
    let normal_local = normalize(vec3f(cap, sqrt(max(1.0 - dot(cap, cap), 0.04))));
    let normal = normalize(normalize(frame.cam_right.xyz) * normal_local.x
        + normalize(frame.cam_up.xyz) * normal_local.y + frame.cam_fwd.xyz * normal_local.z);
    let ray = pixel_ray(ip);
    let incidence = clamp(dot(normal, ray), 0.0, 1.0);
    let fresnel = 0.04 + 0.96 * pow(1.0 - incidence, 5.0);
    let edge = pow(clamp(radius, 0.0, 1.0), 5.0);
    // Thin curved glass produces a soft transmitted halo and an internal reflection.
    // A safe denominator also handles sunlight directly behind the camera.
    let half_vector = ray + frame.sun_dir.xyz;
    let halfway = half_vector / max(length(half_vector), 0.0001);
    let alignment = max(dot(normal, halfway), 0.0);
    let light = max(frame.sun_dir.w, 0.0) * clamp(frame.resolution.w, 0.0, 1.0);
    let halo = pow(alignment, 240.0) * 0.025;
    let reflection = pow(alignment, 1800.0) * 0.52;
    // A weaker second surface makes the thickness visible near a bright glint.
    let inner_normal = normalize(normal + normalize(frame.cam_up.xyz) * 0.045);
    let secondary = pow(max(dot(inner_normal, halfway), 0.0), 1400.0) * 0.075;
    // The coating follows the very same ellipse as the shell and seal, slightly
    // inset into the glass. Light changes its brightness, never the lens outline.
    let arc_width = max(0.0025, aa * 1.25);
    let arc = exp(-pow((radius - 0.958) / arc_width, 2.0))
        * pow(max(dot(normal, frame.sun_dir.xyz), 0.0), 6.0)
        * smoothstep(0.15, 0.72, abs(p.x)) * 0.055;
    var glass = scene * vec3f(0.985, 0.993, 0.997);
    glass = mix(glass, vec3f(0.55, 0.72, 0.80), 0.035 * edge + fresnel * 0.025);
    let coating = mix(vec3f(0.24, 0.65, 1.0), vec3f(1.0, 0.43, 0.20),
        smoothstep(-0.6, 0.6, p.x));
    let glint = (vec3f(1.0, 0.92, 0.76) * (halo + reflection)
        + vec3f(0.30, 0.72, 1.0) * secondary + coating * arc) * light;
    glass = 1.0 - (1.0 - glass) * (1.0 - clamp(glint, vec3f(0.0), vec3f(0.85)));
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

    // Placement parts are defined in the building's local voxel frame.
    if (frame.preview_center.w > 0.5) {
        let encoded = u32(frame.preview_center.w - 1.0);
        let kind = encoded / 3u;
        let state = encoded % 3u;
        var tint = vec3f(1.0, 0.48, 0.04);
        if (state == 1u) { tint = vec3f(1.0, 0.2, 0.15); }
        if (state == 2u) { tint = vec3f(1.0, 0.9, 0.12); }
        let ax = frame.preview_x.xyz;
        let ay = frame.preview_y.xyz;
        let az = frame.preview_z.xyz;
        let overall_h = vec3f(frame.preview_x.w, frame.preview_y.w, frame.preview_z.w);
        let o = ro - frame.preview_center.xyz;
        let origin = vec3f(dot(o, ax), dot(o, ay), dot(o, az));
        let ld = vec3f(dot(rd, ax), dot(rd, ay), dot(rd, az));
        // The ghost parts below are drawn for the 0.5 m belt cell (5 voxels), not the 1 m building block.
        let b = 5.0;
        if (kind == 0u) {
            let hit = box_hit(origin, 1.0 / safe_dir(ld), -overall_h, overall_h);
            if (hit.x < hit.y && hit.y > 0.0 && hit.x < scene_t) {
                let point = origin + ld * max(hit.x, 0.0) + overall_h;
                let g = abs(fract(point * BUILDING_GRID_INV) - 0.5);
                let grid = 1.0 - smoothstep(0.42, 0.48, max(max(min(g.x, g.y), min(g.y, g.z)), min(g.x, g.z)));
                col = ghost_part(col, origin, ld, -overall_h, overall_h, scene_t, tint, 0.2 + 0.2 * grid);
            }
        } else if (kind == 3u) {
            // A continuous deck and individually sized corner legs for each module.
            col = ghost_part(col, origin, ld, -overall_h, overall_h, scene_t, tint, 0.18);
            for (var i = 0u; i < 64u; i += 2u) {
                let item = frame.preview_parts[i];
                if (item.w <= 0.0) { break; }
                let depths = frame.preview_parts[i + 1u];
                let lo = origin - item.xyz;
                let bottom = -item.w;
                for (var corner = 0u; corner < 4u; corner++) {
                    let sx = select(-1.0, 1.0, corner >= 2u);
                    let sz = select(-1.0, 1.0, corner % 2u == 1u);
                    let cx = sx * b * 3.4;
                    let cz = sz * b * 3.4;
                    let half = b * 0.2;
                    let depth = max(depths[corner], b * 0.16);
                    col = ghost_part(col, lo, ld, vec3f(cx-half, bottom-depth, cz-half), vec3f(cx+half, bottom, cz+half), scene_t, tint, 0.4);
                }
            }
        } else {
          for (var i = 0u; i < 64u; i++) {
            let item = frame.preview_parts[i];
            if (item.w <= 0.0) { break; }
            let lo = origin - item.xyz;
            let h = select(vec3f(b * 0.5, item.w, b * 0.5), vec3f(b * 1.8, item.w, b * 2.7), kind == 2u);
            let broad = box_hit(lo, 1.0 / safe_dir(ld), -h - vec3f(b), h + vec3f(b));
            if (broad.x >= broad.y || broad.y <= 0.0 || broad.x >= scene_t) { continue; }
        let x = min(h.x, b * 0.5);
        let z = min(h.z, b * 0.5);
        let bottom = -h.y;
        if (kind == 1u) {
            // Thin bed, one-voxel side walls and a raised forward arrow.
            let t = b * 0.2;
            col = ghost_part(col, lo, ld, vec3f(-h.x, bottom, -h.z), vec3f(h.x, bottom+t, h.z), scene_t, tint, 0.23);
            col = ghost_part(col, lo, ld, vec3f(-h.x, bottom+t, -h.z), vec3f(-h.x+t, h.y, h.z), scene_t, tint, 0.16);
            col = ghost_part(col, lo, ld, vec3f(h.x-t, bottom+t, -h.z), vec3f(h.x, h.y, h.z), scene_t, tint, 0.16);
            col = ghost_part(col, lo, ld, vec3f(-x*0.12, bottom+t, -z*0.65), vec3f(x*0.12, bottom+t*1.12, z*0.05), scene_t, tint, 0.5);
            col = ghost_part(col, lo, ld, vec3f(-x*0.55, bottom+t, z*0.05), vec3f(x*0.55, bottom+t*1.12, z*0.25), scene_t, tint, 0.5);
            col = ghost_part(col, lo, ld, vec3f(-x*0.36, bottom+t, z*0.25), vec3f(x*0.36, bottom+t*1.12, z*0.45), scene_t, tint, 0.5);
            col = ghost_part(col, lo, ld, vec3f(-x*0.17, bottom+t, z*0.45), vec3f(x*0.17, bottom+t*1.12, z*0.65), scene_t, tint, 0.5);
        } else if (kind == 2u) {
            // Housing, downward shaft and forward outlet.
            col = ghost_part(col, lo, ld, -h, h, scene_t, tint, 0.14);
            col = ghost_part(col, lo, ld, vec3f(-x*0.25, bottom-b*0.75, -z*0.25), vec3f(x*0.25, bottom, z*0.25), scene_t, tint, 0.42);
            col = ghost_part(col, lo, ld, vec3f(-x*0.55, bottom+b*0.08, h.z), vec3f(x*0.55, bottom+b*0.38, h.z+b*0.32), scene_t, tint, 0.48);
        } else if (kind == 4u) {
            // The vertical chain and head outlet distinguish the elevator from a solid column.
            let t = b * 0.1;
            col = ghost_part(col, lo, ld, vec3f(-h.x, bottom, -h.z), vec3f(h.x, bottom+t, h.z), scene_t, tint, 0.2);
            col = ghost_part(col, lo, ld, vec3f(-h.x, h.y-b, -h.z), h, scene_t, tint, 0.18);
            col = ghost_part(col, lo, ld, vec3f(-t, bottom, -t), vec3f(t, h.y, t), scene_t, tint, 0.45);
            col = ghost_part(col, lo, ld, vec3f(-x*0.55, h.y-b*0.9, h.z), vec3f(x*0.55, h.y-b*0.55, h.z+b*0.3), scene_t, tint, 0.5);
            for (var ix = -1; ix <= 1; ix += 2) {
                for (var iz = -1; iz <= 1; iz += 2) {
                    let c = vec2f(f32(ix)*(h.x-t), f32(iz)*(h.z-t));
                    col = ghost_part(col, lo, ld, vec3f(c.x-t, bottom, c.y-t), vec3f(c.x+t, h.y, c.y+t), scene_t, tint, 0.25);
                }
            }
        }
          }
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
