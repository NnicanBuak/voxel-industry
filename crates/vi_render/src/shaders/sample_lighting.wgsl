// Full-resolution geometry is refreshed independently of the budgeted lighting probes.
struct WorldOut { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 };
@group(1) @binding(0) var geometry_base: texture_2d<f32>;
@group(1) @binding(1) var geometry_normal: texture_2d<f32>;
@group(1) @binding(2) var geometry_depth: texture_depth_2d;

@group(2) @binding(0) var previous_normal: texture_2d<f32>;
@group(2) @binding(1) var previous_depth: texture_depth_2d;
@group(2) @binding(2) var previous_light: texture_2d<f32>;
@group(2) @binding(3) var raw_light: texture_2d<f32>;

@group(3) @binding(0) var geometry_emission: texture_2d<f32>;
@group(3) @binding(1) var resolved_light: texture_2d<f32>;

const POISSON: array<vec2f, 12> = array<vec2f, 12>(
    vec2f(-0.326, -0.406), vec2f(-0.840, -0.074), vec2f(-0.696, 0.457),
    vec2f(-0.203, 0.621), vec2f(0.962, -0.195), vec2f(0.473, -0.480),
    vec2f(0.519, 0.767), vec2f(0.185, -0.893), vec2f(0.507, 0.064),
    vec2f(0.896, 0.412), vec2f(-0.322, -0.933), vec2f(-0.792, -0.598)
);

fn light_position(px: vec2i, depth: f32) -> vec3f {
    let ray = pixel_ray(vec2f(px) + 0.5);
    let distance = frame.params.x / max(depth * dot(ray, frame.cam_fwd.xyz), 1e-12);
    return frame.cam_pos.xyz + ray * distance;
}

fn surface_weight(center: vec3f, normal: vec3f, q: vec2i, radius: f32) -> f32 {
    let size = vec2i(textureDimensions(geometry_depth));
    if (any(q < vec2i(0)) || any(q >= size)) { return 0.0; }
    let depth = textureLoad(geometry_depth, q, 0);
    if (depth <= 0.0) { return 0.0; }
    let n = textureLoad(geometry_normal, q, 0).xyz;
    let agreement = max(dot(normal, n), 0.0);
    if (agreement < 0.85) { return 0.0; }
    let delta = abs(dot(light_position(q, depth) - center, normal));
    let scale = max(0.25, length(center - frame.cam_pos.xyz) * pixel_angle() * radius);
    return pow(agreement, 32.0) * exp(-delta * delta / (scale * scale));
}

fn one_shadow(p: vec3f, distance: f32, pixel: vec2f) -> f32 {
    if (frame.params.w < 0.0) { return 1.0; }
    var direction = frame.sun_dir.xyz;
    if (frame.params.w > 0.0) {
        let axis = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(direction.y) > 0.9);
        let x = normalize(cross(direction, axis));
        let y = cross(direction, x);
        let pixel_seed = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
        let angle = 6.2831853 * fract(pixel_seed + frame.anim.z * 0.61803399);
        let radius = sqrt(fract(0.5 + frame.anim.z * 0.75487767));
        direction = normalize(direction + (x * cos(angle) + y * sin(angle)) * (radius * SHADOW_CONE));
    }
    return select(1.0, 0.0, shadow_hit(p, direction, distance));
}

fn irradiance_ratio(px: vec2i) -> vec3f {
    let depth = textureLoad(geometry_depth, px, 0);
    if (depth <= 0.0 || (frame.dims.y & DEBUG_RAY_COST) != 0u) { return vec3f(1.0); }
    let data = textureLoad(geometry_normal, px, 0);
    let code = u32(data.w + 0.5);
    let material = code & 255u;
    let kind = (code >> 8u) & 3u;
    let axis = min((code >> 10u) & 3u, 2u);
    let smoothed = (code & 4096u) != 0u;
    let n = data.xyz;
    let p = light_position(px, depth);
    let ray = normalize(p - frame.cam_pos.xyz);
    let distance = length(p - frame.cam_pos.xyz);
    let footprint = distance * pixel_angle();
    let natural = materials[material].w < -0.5;
    let ao = textureLoad(geometry_base, px, 0).a;
    let face = vec3f(axis_vec(i32(axis))) * select(1.0, -1.0, ray[axis] > 0.0);
    var shadow = 0.0;
    if (kind == 1u) {
        if (dot(n, frame.sun_dir.xyz) > 0.0) {
            shadow = one_shadow(p + n * 1.5, distance, vec2f(px) + 0.5);
        }
    } else if (dot(n, frame.sun_dir.xyz) > -TERMINATOR_WRAP) {
        var start = p;
        if (kind == 2u) {
            let up = normalize(p - frame.world.xyz);
            // Matches shade_particle: rounded grains start off the sphere, cubes above the cell.
            start += select(face * 0.05 + up * 0.5, n * 0.05, smoothed);
        } else {
            start += select(face * 0.05, n * 0.3, smoothed);
            if (natural) {
                start += n * max(select(1.25, 0.15, smoothed), footprint * 1.5);
            } else {
                start += n * max(footprint * 1.5, select(0.0, 0.5, smoothed));
            }
        }
        if (natural && !smoothed) {
            let up = normalize(start - frame.world.xyz);
            start += frame.sun_dir.xyz * min(SHADOW_MIN_HEIGHT / max(dot(up, frame.sun_dir.xyz), 0.05), SHADOW_MAX_SKIP);
        }
        shadow = one_shadow(start, distance, vec2f(px) + 0.5);
    }
    let direct_ao = select(mix(1.0, ao, AO_DIRECT), 1.0, kind == 1u);
    let unoccluded = lighting(p, n, direct_ao, ao);
    return lighting(p, n, shadow * direct_ao, ao) / max(unoccluded, vec3f(1e-5));
}

@fragment
fn fs_light_trace(in: FullscreenOut) -> @location(0) vec4f {
    let tile_size = vec2u(frame.samples.z, frame.samples.w / frame.samples.z);
    let atlas = vec2u(in.pos.xy) / tile_size;
    let local = vec2u(in.pos.xy) % tile_size;
    let index = (atlas.y * 8u + atlas.x) * frame.samples.w + local.y * frame.samples.z + local.x;
    if (index >= frame.samples.y) { discard; }
    let rank = frame.samples.x + index;
    let tile = rank % frame.samples.w;
    let px = vec2u(tile % frame.samples.z, tile / frame.samples.z) * 8u + sample_offset(rank / frame.samples.w);
    if (any(px >= textureDimensions(geometry_depth))) { discard; }
    return vec4f(irradiance_ratio(vec2i(px)), 1.0);
}

fn fresh_light(px: vec2i) -> vec4f {
    let size = vec2i(textureDimensions(geometry_depth));
    if (any(px < vec2i(0)) || any(px >= size)) { return vec4f(0.0); }
    let p = vec2u(px);
    let tile = (p.y / 8u) * frame.samples.z + p.x / 8u;
    let rank = sample_rank(p % vec2u(8u)) * frame.samples.w + tile;
    if (rank < frame.samples.x || rank >= frame.samples.x + frame.samples.y) { return vec4f(0.0); }
    let phase = (rank - frame.samples.x) / frame.samples.w;
    let tile_size = vec2u(frame.samples.z, frame.samples.w / frame.samples.z);
    let source = vec2i(vec2u(tile % frame.samples.z, tile / frame.samples.z)
        + vec2u(phase % 8u, phase / 8u) * tile_size);
    return textureLoad(raw_light, source, 0);
}

struct LightNeighbours {
    mean: vec3f,
    low: vec3f,
    high: vec3f,
    weight: f32,
};

fn spatial_fresh(px: vec2i, position: vec3f, normal: vec3f) -> LightNeighbours {
    var result: LightNeighbours;
    result.low = vec3f(1.0);
    let own = fresh_light(px);
    if (own.a > 0.0) {
        result.mean = own.rgb;
        result.weight = 1.0;
        result.low = own.rgb;
        result.high = own.rgb;
    }
    let phases = max(frame.samples.y / frame.samples.w, 1u);
    let first = frame.samples.x / frame.samples.w;
    for (var i = 0u; i < 12u; i++) {
        let tile = vec2i(floor((vec2f(px) + POISSON[i] * 18.0) / 8.0));
        let q = tile * 8 + vec2i(sample_offset(first + i % phases));
        let w = surface_weight(position, normal, q, 2.0);
        if (w <= 0.0) { continue; }
        let fresh = fresh_light(q);
        if (fresh.a <= 0.0) { continue; }
        result.mean += fresh.rgb * w;
        result.weight += w;
        result.low = min(result.low, fresh.rgb);
        result.high = max(result.high, fresh.rgb);
    }
    if (result.weight > 0.0) { result.mean /= result.weight; }
    else { result.mean = vec3f(1.0); result.high = vec3f(1.0); }
    return result;
}

fn reproject_light(position: vec3f, normal: vec3f, code: u32) -> vec4f {
    if (frame.previous_cam_pos.w <= 0.0) { return vec4f(0.0); }
    let clip = frame.previous_view_proj * vec4f(position - frame.previous_cam_pos.xyz, 1.0);
    if (clip.w <= 0.0) { return vec4f(0.0); }
    let ndc = clip.xyz / clip.w;
    let size = vec2i(textureDimensions(previous_depth));
    let pixel = vec2i((ndc.xy * vec2f(0.5, -0.5) + 0.5) * vec2f(size));
    if (any(pixel < vec2i(0)) || any(pixel >= size)) { return vec4f(0.0); }
    let old_depth = textureLoad(previous_depth, pixel, 0);
    if (old_depth <= 0.0 || ndc.z <= 0.0) { return vec4f(0.0); }
    let old_normal = textureLoad(previous_normal, pixel, 0);
    if (dot(normal, old_normal.xyz) < 0.9 || (u32(old_normal.w + 0.5) & 1023u) != (code & 1023u)) {
        return vec4f(0.0);
    }
    let delta = abs(frame.params.x / old_depth - frame.params.x / ndc.z);
    let tolerance = max(0.25, length(position - frame.cam_pos.xyz) * pixel_angle() * 1.5);
    if (delta > tolerance) { return vec4f(0.0); }
    return textureLoad(previous_light, pixel, 0);
}

@fragment
fn fs_light_history(in: FullscreenOut) -> @location(0) vec4f {
    let px = vec2i(in.pos.xy);
    let depth = textureLoad(geometry_depth, px, 0);
    if (depth <= 0.0) { return vec4f(0.0); }
    let data = textureLoad(geometry_normal, px, 0);
    let position = light_position(px, depth);
    let spatial = spatial_fresh(px, position, data.xyz);
    let old = reproject_light(position, data.xyz, u32(data.w + 0.5));
    let fresh = fresh_light(px);
    if (frame.history_state.x != 0u) {
        var value = spatial.mean;
        if (any(old.rgb > vec3f(0.0))) {
            var history = old.rgb;
            if (spatial.weight > 0.0) { history = clamp(history, spatial.low, spatial.high); }
            value = select(history, mix(history, spatial.mean, 0.5), spatial.weight > 0.0);
        }
        // Negative count denotes bounded temporal history, never raw independent samples.
        return vec4f(value, -1.0);
    }
    var count = max(old.a, 0.0);
    if (frame.history_state.y != 0u) { count = 0.0; }
    var mean = select(spatial.mean, old.rgb, any(old.rgb > vec3f(0.0)));
    if (fresh.a > 0.0) {
        count += 1.0;
        // Rgba32Float keeps the arithmetic mean and its actual count; no 128-sample EMA.
        mean += (fresh.rgb - mean) / count;
    }
    return vec4f(mean, count);
}

@fragment
fn fs_light_compose(in: FullscreenOut) -> WorldOut {
    let px = vec2i(in.pos.xy);
    let depth = textureLoad(geometry_depth, px, 0);
    var out: WorldOut;
    out.depth = depth;
    if (depth <= 0.0) { out.color = vec4f(sky(pixel_ray(in.pos.xy)), 1.0); return out; }
    let base = textureLoad(geometry_base, px, 0);
    let data = textureLoad(geometry_normal, px, 0);
    let own = textureLoad(resolved_light, px, 0);
    var light = own.rgb;
    if (frame.params.w > 0.0 || own.a <= 0.0) {
        let position = light_position(px, depth);
        var sum = own.rgb;
        var weights = 1.0;
        for (var i = 0u; i < 12u; i++) {
            let q = px + vec2i(POISSON[i] * 10.0);
            let w = surface_weight(position, data.xyz, q, 1.5);
            if (w <= 0.0) { continue; }
            let h = textureLoad(resolved_light, q, 0);
            sum += h.rgb * w;
            weights += w;
        }
        let confidence = select(0.0, max(own.a, 0.0) / (max(own.a, 0.0) + 8.0), own.a > 0.0);
        light = mix(sum / weights, own.rgb, confidence);
    }
    out.color = vec4f(base.rgb * light + textureLoad(geometry_emission, px, 0).rgb, 1.0);
    return out;
}
