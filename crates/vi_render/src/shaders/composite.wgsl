// Final pass: tone maps the HDR scene and adds everything drawn in display space — the build
// limit grid, the placement ghost, the sun disk, its glare and the first-person helmet.

@group(1) @binding(0) var hdr_tex: texture_2d<f32>;
@group(1) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(2) var depth_sampler: sampler;
@group(1) @binding(3) var viewmodel_depth_tex: texture_depth_2d;
// Bloom glow (half resolution, already blurred) and its filtering sampler.
@group(1) @binding(4) var bloom_tex: texture_2d<f32>;
@group(1) @binding(5) var bloom_sampler: sampler;

// Purple-blue shadows and warm highlights, then saturation, contrast and vignette.
// `ldr` is tone-mapped linear colour, `uv` the 0..1 position in the image.
fn grade_display(ldr: vec3f, uv: vec2f) -> vec3f {
    var c = max(ldr, vec3f(0.0));
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let shadow_tint = vec3f(0.80, 0.84, 1.18);
    let light_tint = vec3f(1.10, 1.02, 0.88);
    let tint = mix(shadow_tint, light_tint, smoothstep(0.04, 0.6, luma));
    c *= mix(vec3f(1.0), tint, clamp(frame.grade.y, 0.0, 1.0));
    let grey = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    c = max(vec3f(grey) + (c - vec3f(grey)) * frame.post.w, vec3f(0.0));
    // Contrast pivots at linear 0.3, so black stays black.
    c = 0.3 * pow(c / 0.3, vec3f(max(frame.grade.x, 0.01)));
    let aspect = frame.resolution.y / frame.resolution.x;
    let p = (uv - 0.5) * vec2f(aspect, 1.0);
    let corner = length(p) / length(vec2f(aspect, 1.0) * 0.5);
    c *= 1.0 - clamp(frame.post.z, 0.0, 1.0) * smoothstep(0.45, 1.05, corner);
    return clamp(c, vec3f(0.0), vec3f(1.0));
}

// Interleaved gradient noise in -0.5..0.5, scaled to one 8-bit step by the caller.
fn dither_noise(pos: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pos, vec2f(0.06711056, 0.00583715)))) - 0.5;
}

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
    let shafts = clamp(frame.grade.z, 0.0, 1.0);
    let main_height = max(frame.fog.w, 1.0);
    let low_height = main_height * FOG_LOW_HEIGHT;
    var optical_depth = 0.0;
    var lit = 0.0;
    var weight = 0.0;
    var access = 1.0;
    for (var i = 0; i < 8; i++) {
        let t = start + (f32(i) + 0.5) * step;
        let radius = length(relative + rd * t);
        let height = max(radius - frame.terrain.y, 0.0);
        // Low layer: a band around the lowest ground, so crater floors and valleys fill first.
        let low = abs(radius - frame.terrain.x);
        let ramp = smoothstep(0.0, max(8.0, frame.fog.x * 0.15), t - frame.fog.x);
        let density = (exp(-height / main_height) + FOG_LOW_GAIN * exp(-low / low_height)) * ramp * step * frame.fog.y;
        if (shafts > 0.0) {
            // Light shafts: one sky-access probe per pair of steps gates their in-scatter;
            // 1 / (1 + depth) stands in for the transmission in front of the step.
            if ((i & 1) == 0) { access = fog_sky_access(ro + rd * (t + 0.5 * step)); }
            let w = density / (1.0 + optical_depth);
            lit += w * access;
            weight += w;
        }
        optical_depth += density;
    }
    let transmission = exp(-min(optical_depth, 32.0));
    // In-scattered light needs sky access: fog inside sealed rock stays black. Without shafts the
    // ray end answers for the whole ray. Unloaded light counts as open sky, so streaming never
    // flickers the fog.
    var sky_access = 1.0;
    if (shafts < 1.0) { sky_access = fog_sky_access(ro + rd * end); }
    if (weight > 0.0) { sky_access = mix(sky_access, lit / weight, shafts); }
    let up = normalize(relative);
    let scattering = fog_radiance(frame.fog_color.rgb, dot(rd, frame.sun_dir.xyz), max(frame.sun_dir.w, 0.0),
        day_factor(up), earth_light(up)) * sky_access;
    return col * transmission + scattering * (1.0 - transmission);
}

// Direction-only sky detail. Keep the two noise octaves inside the galactic band,
// out of terrain shading, GI and reflection rays.
fn space_background(rd: vec3f) -> vec3f {
    let strength = frame.cam_right.w;
    if (strength <= 0.0) { return vec3f(0.0); }
    let base = vec3f(0.006, 0.008, 0.031);
    let latitude = dot(rd, normalize(vec3f(0.79, -0.57, 0.19)));
    let band = 1.0 - smoothstep(0.0, 0.27, abs(latitude));
    if (band <= 0.0) { return base * strength; }
    let cloud = value_noise(rd * 19.0);
    let filaments = value_noise(rd * 83.0);
    let ridge = 1.0 - smoothstep(0.0, 0.085, abs(latitude + 0.1 * (cloud - 0.5)));
    let glow = band * (0.22 + ridge) * (0.2 + cloud * cloud) * (0.3 + filaments);
    return strength * (base + vec3f(0.045, 0.044, 0.13) * glow);
}

// Lunar horizon glow for a sky pixel: a soft dust band hugging the limb, brightest near the sun
// and lingering a little after sunset. No texture reads.
fn sky_horizon_glow(ro: vec3f, rd: vec3f) -> vec3f {
    let relative = ro - frame.world.xyz;
    let r = max(length(relative), 1.0);
    let up = relative / r;
    let ratio = min(frame.world.w / r, 1.0);
    // Sine of the dip of the limb below the local horizontal.
    let dip = sqrt(max(1.0 - ratio * ratio, 0.0));
    let twilight = smoothstep(-0.3, 0.0, dot(up, frame.sun_dir.xyz));
    let elevation = dot(rd, up) + dip;
    let haze = exp(-abs(elevation) * 6.0) * ratio * ratio * clamp(frame.fog.y / 0.0016, 0.0, 1.0);
    return horizon_glow(elevation, dot(rd, frame.sun_dir.xyz), max(frame.sun_dir.w, 0.0) * twilight)
        + frame.fog_color.rgb * vec3f(0.078, 0.058, 0.15) * haze;
}

// Sunlit dust motes on three camera-centred shells of a world-fixed lattice (reach about 6 m).
// One cell per shell is tested: three hashes per pixel, no texture reads. Only about 7 % of cells hold a mote, so the air stays calm. Returns coverage 0..1.
fn dust_motes(ro: vec3f, rd: vec3f, scene_t: f32) -> f32 {
    const MOTE_RADIUS: f32 = 0.05; // voxels: a mote is about 1 cm wide
    var sum = 0.0;
    var t = 10.0;
    for (var k = 0; k < 3; k++) {
        let cell = t * 0.3;
        let id = vec3i(floor((ro + rd * t) / cell));
        let h = hash3f(id + vec3i(k * 57));
        // Slow drift; the centre stays in the middle of its cell so neighbours never clip it.
        let phase = frame.resolution.z * (0.15 + 0.2 * h.x) + h.y * 6.2831853;
        let drift = vec3f(sin(phase), cos(phase * 0.7), sin(phase * 1.3)) * 0.12;
        let centre = (vec3f(id) + vec3f(0.5) + (h - vec3f(0.5)) * 0.4 + drift) * cell;
        let to = centre - ro;
        let along = dot(to, rd);
        let miss = length(to - rd * along);
        // Never thinner than a pixel; the brightness drops instead.
        let size = max(MOTE_RADIUS, along * pixel_angle() * 0.75);
        let shell = 1.0 - clamp(abs(along - t) / (0.5 * cell), 0.0, 1.0);
        let seen = select(0.0, 1.0, h.z > 0.93 && along > 0.0 && along < scene_t);
        sum += (1.0 - smoothstep(0.5 * size, size, miss)) * shell * seen * (MOTE_RADIUS / size);
        t = t * 1.9 + 5.0;
    }
    return min(sum, 1.0);
}

// Walk only the region bounds that have pending uploads or are still fading in.
// The fog reaches full opacity at an unloaded face and feathers one chunk toward the camera.
fn cave_stream_opacity(ro: vec3f, rd: vec3f, scene_t: f32) -> f32 {
    if (frame.cave_fog.min_region.w == 0 || (frame.dims.y & DEBUG_RAY_COST) != 0u) { return 0.0; }
    const REGION: i32 = 32;
    const FEATHER: f32 = 8.0;
    // Stay inside the 16-region camera window even as it advances by one region.
    const REACH: f32 = 7.0 * f32(REGION);
    let lo = frame.cave_fog.min_region.xyz * REGION;
    let hi = frame.cave_fog.max_region.xyz * REGION;
    let dir = safe_dir(rd);
    let inv = 1.0 / dir;
    let bounds = box_hit(ro, inv, vec3f(lo), vec3f(hi));
    let end = min(min(bounds.y, scene_t + FEATHER), REACH);
    var t = max(bounds.x, 0.0);
    if (t >= end) { return 0.0; }

    var voxel = clamp(vec3i(floor(ro + dir * t)), lo, hi - 1);
    var axis = 0;
    var opacity = 0.0;
    loop {
        if (t >= end || any(voxel < lo) || any(voxel >= hi)) { break; }
        let region = voxel >> vec3u(5u);
        let next = advance(ro, dir, inv, region * REGION, REGION, &voxel, &axis);
        if (next > t) {
            let cell = vec3u(region & vec3i(15));
            let i = cell.x + 16u * (cell.y + 16u * cell.z);
            let packed = frame.cave_fog.opacity[i / 16u][(i / 4u) % 4u];
            let strength = f32((packed >> ((i % 4u) * 8u)) & 255u) / 255.0;
            let feather = smoothstep(t - FEATHER, t, scene_t);
            let range = 1.0 - smoothstep(REACH - f32(REGION), REACH, t);
            opacity = max(opacity, strength * feather * range);
            if (opacity >= 1.0) { break; }
        }
        t = next;
    }
    return opacity;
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
    if (frame.taa.z > 0.5) {
        // TAA already resolved the scene at the output resolution.
        col = textureLoad(hdr_tex, vec2i(in.pos.xy), 0).rgb;
    } else if (frame.params.y < 1.0) { col = hdr_bilinear(ip); }
    if (normals_debug() || (frame.dims.y & DEBUG_WIREFRAME) != 0u) { return vec4f(col, 1.0); }
    // Nearest sampling at pixel centres also works on the GLSL backend, whose translator
    // does not implement textureLoad for depth images.
    let uv = ip * frame.resolution.xy * 0.5;
    let foreground_depth = textureSampleLevel(viewmodel_depth_tex, depth_sampler, uv, 0);
    let depth = select(textureSampleLevel(depth_tex, depth_sampler, uv, 0), foreground_depth, foreground_depth > 0.0);
    let ro = frame.cam_pos.xyz;
    let rd = pixel_ray(ip);
    let is_sky = depth <= 0.0;
    let scene_t = distance_of(depth, rd);

    // Composite Earth in HDR, separately from volume traversal and density filtering.
    if (is_sky) {
        if ((frame.dims.y & DEBUG_RAY_COST) == 0u) { col += space_background(rd); }
        let earth = earth_color(rd, frame.sun_dir.xyz);
        col = mix(col, earth.rgb, earth.a) + select(earth.rgb, vec3f(0.0), earth.a > 0.5);
        if ((frame.dims.y & DEBUG_RAY_COST) == 0u) { col += sky_horizon_glow(ro, rd); }
    }
    col = volumetric_fog(col, ro, rd, scene_t);
    var stream_opacity = 0.0;
    if (foreground_depth <= 0.0) {
        stream_opacity = cave_stream_opacity(ro, rd, scene_t);
        col = mix(col, frame.fog_color.rgb * 0.04, stream_opacity);
    }
    // Dust motes glint only in direct sun: frame.resolution.w is the sun's visibility from the
    // camera, and every mote is within a few metres of it.
    let mote_light = frame.grade.w * clamp(frame.resolution.w, 0.0, 1.0) * max(frame.sun_dir.w, 0.0);
    if (mote_light > 0.0 && (frame.dims.y & DEBUG_RAY_COST) == 0u) {
        let sunward = max(dot(rd, frame.sun_dir.xyz), 0.0);
        col += SUN_COLOR * (mote_light * MOTE_GAIN * (0.35 + 0.65 * sunward * sunward)
            * dust_motes(ro, rd, scene_t) * (1.0 - stream_opacity));
    }

    // Build limit: faint grid on the world box faces, fading in as the camera approaches.
    if (is_sky) {
        let size = f32(world_size());
        let b = box_hit(ro, 1.0 / safe_dir(rd), vec3f(0.0), vec3f(size));
        if (b.x <= 0.0 && b.y > 0.0) {
            let fade = (1.0 - smoothstep(24.0, 192.0, b.y)) * (1.0 - stream_opacity);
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
        // Ghost geometry uses a half-metre cell (5 voxels).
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
            // Housing: the building's real collider, as the placement check and the hull use it.
            let h = vec3f(frame.preview_part.x, item.w, frame.preview_part.z);
            let broad = box_hit(lo, 1.0 / safe_dir(ld), -h - vec3f(b), h + vec3f(b));
            if (broad.x >= broad.y || broad.y <= 0.0 || broad.x >= scene_t) { continue; }
            let bottom = -h.y;
            if (kind == 2u) {
                // Housing, the square bore below it (half a block wide) and the outlet layer
                // through the front face, one voxel above the floor.
                let bore = b * 0.5;
                col = ghost_part(col, lo, ld, -h, h, scene_t, tint, 0.14);
                col = ghost_part(col, lo, ld, vec3f(-bore, bottom - b * 1.5, -bore), vec3f(bore, bottom, bore), scene_t, tint, 0.42);
                col = ghost_part(col, lo, ld, vec3f(-(bore - 1.0), bottom + 1.0, h.z), vec3f(bore - 1.0, bottom + 2.5, h.z + b), scene_t, tint, 0.48);
            }
          }
        }
    }

    // Glow joins the HDR image before tone mapping, so it rolls off together with the scene.
    // Exposure 0 (uniform never set) counts as neutral.
    if (frame.post.y > 0.0) {
        col += textureSampleLevel(bloom_tex, bloom_sampler, uv, 0.0).rgb * frame.post.y;
    }
    let exposure = select(1.0, frame.post.x, frame.post.x > 0.0);
    var ldr = grade_display(tonemap_agx(col * exposure * 1.1), uv);
    if (!is_sky && foreground_depth <= 0.0 && (frame.dims.y & DEBUG_RAY_COST) == 0u) {
        // Cool neutral regolith, retaining saturated ore, lamps and deep blacks.
        let peak = max(ldr.r, max(ldr.g, ldr.b));
        let chroma = (peak - min(ldr.r, min(ldr.g, ldr.b))) / max(peak, 0.001);
        let neutral = 1.0 - smoothstep(0.35, 0.85, chroma);
        let grey = dot(ldr, vec3f(0.2126, 0.7152, 0.0722));
        let moon = grey * mix(vec3f(1.03, 0.91, 2.0), vec3f(1.07, 0.90, 1.39), grey);
        ldr = mix(ldr, moon, frame.cam_up.w * neutral);
    }
    var disk = vec4f(0.0);
    if (is_sky) {
        disk = sun_disk(rd, pixel_angle());
        ldr = mix(ldr, disk.rgb, disk.a * (1.0 - stream_opacity));
    }
    // Screen blend keeps the glare from clipping into flat white; the disk keeps its own color.
    // Glare is a sky effect: its visibility is computed on the CPU against terrain only, so on
    // pixels covered by geometry (glTF models, tools) it would shine through them.
    let glare_mask = select(0.0, 1.0, is_sky);
    let glare = clamp(sun_glare(rd, frame.resolution.w), vec3f(0.0), vec3f(1.0)) * (1.0 - disk.a * 0.6) * glare_mask
        * (1.0 - stream_opacity);
    ldr = 1.0 - (1.0 - ldr) * (1.0 - glare);
    // Dither last: one 8-bit step of noise hides banding in the dark gradients.
    let shown = suit_helmet(ldr, ip) + vec3f(dither_noise(in.pos.xy) / 255.0);
    return vec4f(shown, 1.0);
}
