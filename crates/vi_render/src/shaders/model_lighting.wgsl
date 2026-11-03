struct ModelMaterial {
    base: vec4f,
    emission: vec4f,
    factors: vec4f,
    uv: vec4u,
    flags: vec4f,
    controls: vec4f,
    lighting: vec4f,
    switches: vec4u,
};
fn shade_model_surface(base: vec4f, alpha: f32, n: vec3f, geometric_normal: vec3f,
    metallic: f32, roughness: f32, occlusion: f32, emission: vec3f, world: vec3f, settings: ModelMaterial) -> vec4f {
    switch settings.switches.y {
        case 1u: { return vec4f(base.rgb,alpha); }
        case 2u: { return vec4f(n*0.5+0.5,alpha); }
        case 3u: { return vec4f(vec3f(metallic),alpha); }
        case 4u: { return vec4f(vec3f(roughness),alpha); }
        case 5u: { return vec4f(emission*settings.lighting.y,alpha); }
        default: {}
    }
    if (settings.emission.w > 0.5) { return vec4f(base.rgb*settings.lighting.y, alpha); }
    let view = normalize(frame.cam_pos.xyz - world);
    let light = normalize(frame.sun_dir.xyz);
    let half_dir = normalize(view + light);
    let nv = max(dot(n,view), 0.0001);
    let nl = max(dot(n,light), 0.0);
    let nh = max(dot(n,half_dir), 0.0);
    let vh = max(dot(view,half_dir), 0.0);
    let f0 = mix(vec3f(0.04), base.rgb, metallic);
    let fresnel = f0 + (vec3f(1.0)-f0) * pow(1.0-vh,5.0);
    let a = roughness * roughness;
    let a2 = a*a;
    let denom = nh*nh*(a2-1.0)+1.0;
    let distribution = a2 / max(3.14159265*denom*denom, 1e-7);
    // Height-correlated Smith GGX visibility.
    let gv = nl * sqrt(nv*nv*(1.0-a2)+a2);
    let gl = nv * sqrt(nl*nl*(1.0-a2)+a2);
    let visibility = 0.5 / max(gv+gl,1e-5);
    let specular = distribution * visibility * fresnel;
    let diffuse = (vec3f(1.0)-fresnel) * (1.0-metallic) * base.rgb / 3.14159265;
    var shadow = 1.0;
    if (nl > 0.0 && frame.params.w >= 0.0) {
        // Box models share the legacy object's voxel hull: a triangle-sized bias can
        // remain inside its stair steps. Normal maps must not steer this offset.
        // Geometry shadows skip hulls and retain their small receiver bias.
        let voxel_bias = select(1.5, 0.05, scene_shadow_projection.params.x > 0.5);
        shadow = sun_shadow_surface(world + geometric_normal * 0.05,
            world + geometric_normal * voxel_bias, length(world-frame.cam_pos.xyz));
    }
    let direct = (diffuse+specular) * nl * frame.sun_dir.w * shadow * mix(1.0, occlusion, AO_DIRECT);
    // Low diffuse ambient; environment-map specular IBL is not implemented here.
    let ambient = base.rgb * (1.0-metallic) * settings.lighting.x * mix(1.0,occlusion,settings.factors.w);
    return vec4f((direct + ambient + emission)*settings.lighting.y, alpha);
}
