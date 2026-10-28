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

fn light_position(px: vec2i, depth: f32) -> vec3f {
    let ray = pixel_ray(vec2f(px) + 0.5);
    let distance = frame.params.x / max(depth * dot(ray, frame.cam_fwd.xyz), 1e-12);
    return frame.cam_pos.xyz + ray * distance;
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
            shadow = sun_shadow(p + n * 1.5, distance);
        }
    } else if (dot(n, frame.sun_dir.xyz) > -TERMINATOR_WRAP) {
        var start = p;
        if (kind == 2u) {
            let up = normalize(p - frame.world.xyz);
            // Flights always have voxel faces, independently of terrain smoothing.
            start += face * 0.05 + up * 0.5;
        } else {
            start += select(face * 0.05, n * 0.3, smoothed);
            if (natural) {
                start += n * max(select(1.25, 0.15, smoothed), footprint * 1.5);
            } else {
                start += n * max(footprint * 1.5, select(0.0, 0.5, smoothed));
            }
        }
        if (natural && (frame.dims.y & SMOOTH_VOXELS) == 0u) {
            let up = normalize(start - frame.world.xyz);
            start += frame.sun_dir.xyz * min(SHADOW_MIN_HEIGHT / max(dot(up, frame.sun_dir.xyz), 0.05), SHADOW_MAX_SKIP);
        }
        shadow = sun_shadow(start, distance);
    }
    let direct_ao = select(mix(1.0, ao, AO_DIRECT), 1.0, kind == 1u);
    let unoccluded = lighting(p, n, direct_ao, ao);
    return lighting(p, n, shadow * direct_ao, ao) / max(unoccluded, vec3f(1e-5));
}

@fragment
fn fs_light_trace(in: FullscreenOut) -> @location(0) vec4f {
    let px = vec2i(in.pos.xy);
    if (any(px >= vec2i(textureDimensions(geometry_depth)))) { discard; }
    return vec4f(irradiance_ratio(px), 1.0);
}

// Hard/Off lighting needs neither denoising nor temporal accumulation.
@fragment
fn fs_light_history(in: FullscreenOut) -> @location(0) vec4f {
    let px = vec2i(in.pos.xy);
    if (textureLoad(geometry_depth, px, 0) <= 0.0) { return vec4f(0.0); }
    return vec4f(textureLoad(raw_light, px, 0).rgb, 1.0);
}

@fragment
fn fs_light_compose(in: FullscreenOut) -> WorldOut {
    let px = vec2i(in.pos.xy);
    let depth = textureLoad(geometry_depth, px, 0);
    var out: WorldOut;
    out.depth = depth;
    if (depth <= 0.0) { out.color = vec4f(sky(pixel_ray(in.pos.xy)), 1.0); return out; }
    let base = textureLoad(geometry_base, px, 0);
    let light = textureLoad(resolved_light, px, 0).rgb;
    out.color = vec4f(base.rgb * light + textureLoad(geometry_emission, px, 0).rgb, 1.0);
    return out;
}
