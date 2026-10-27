struct Preview {
    camera: vec4f,
    forward: vec4f,
    right: vec4f,
    up: vec4f,
    sun: vec4f,
    world: vec4f,
    screen: vec4f,
    earth: vec4f,
}

@group(0) @binding(0) var<uniform> preview: Preview;

struct VertexOut {
    @builtin(position) position: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let positions = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f(3.0, -1.0),
        vec2f(-1.0, 3.0),
    );
    var out: VertexOut;
    out.position = vec4f(positions[index], 0.0, 1.0);
    return out;
}

fn hash3(p: vec3f) -> f32 {
    return fract(sin(dot(p, vec3f(127.1, 311.7, 74.7))) * 43758.5453);
}

fn sky_color(rd: vec3f) -> vec3f {
    let cell = floor(rd * 420.0);
    let star = step(0.9978, hash3(cell));
    var color = vec3f(0.0025, 0.004, 0.009) + vec3f(star * 0.7);

    let earth_cos = cos(clamp(preview.earth.w, 0.002, 0.3));
    let earth = smoothstep(earth_cos, min(earth_cos + 0.00015, 1.0), dot(rd, normalize(preview.earth.xyz)));
    color = mix(color, vec3f(0.12, 0.24, 0.38), earth);

    let sun = smoothstep(cos(0.012), cos(0.006), dot(rd, normalize(preview.sun.xyz)));
    color += vec3f(1.0, 0.86, 0.64) * sun * preview.sun.w;
    return color;
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let aspect = preview.screen.z;
    let screen = vec2f(
        position.x / preview.screen.x * 2.0 - 1.0,
        1.0 - position.y / preview.screen.y * 2.0,
    );
    let rd = normalize(
        preview.forward.xyz
            + preview.right.xyz * (screen.x * aspect * preview.screen.w)
            + preview.up.xyz * (screen.y * preview.screen.w),
    );

    let origin = preview.camera.xyz - preview.world.xyz;
    let radius = preview.world.w;
    let b = dot(origin, rd);
    let discriminant = b * b - (dot(origin, origin) - radius * radius);
    if (discriminant < 0.0) {
        return vec4f(sky_color(rd), 1.0);
    }

    let root = sqrt(discriminant);
    let near_t = -b - root;
    let far_t = -b + root;
    let t = select(far_t, near_t, near_t > 0.0);
    if (t <= 0.0) {
        return vec4f(sky_color(rd), 1.0);
    }

    let point = origin + rd * t;
    let normal = normalize(point);
    let detail = normal * (18.0 + radius * 0.012);
    let mottling = sin(dot(detail, vec3f(1.17, 1.73, 1.31)))
        * sin(dot(detail, vec3f(1.91, 1.13, 1.57)) + 1.4);
    let fine = sin(dot(detail, vec3f(7.1, 5.3, 8.7)) + mottling * 2.0);
    let albedo = 0.26 + mottling * 0.08 + fine * 0.025;
    let diffuse = max(dot(normal, normalize(preview.sun.xyz)), 0.0) * preview.sun.w;
    let limb = pow(1.0 - max(dot(normal, -rd), 0.0), 3.0);
    let moon = vec3f(albedo) * (0.055 + diffuse * 0.95) + vec3f(0.018, 0.025, 0.04) * limb;
    return vec4f(moon, 1.0);
}
