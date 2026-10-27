// Seeds every history pixel from a full-resolution geometry frame. Sparse lighting updates
// replace only their own pixels; missing probes never stretch into neighbouring pixels.
@group(1) @binding(0) var seed_color: texture_2d<f32>;
@group(1) @binding(1) var seed_depth: texture_depth_2d;

struct SeedOut {
    @location(0) color: vec4f,
    @location(1) aux: vec2f,
};

@fragment
fn fs_history_seed(in: FullscreenOut) -> SeedOut {
    let px = vec2i(in.pos.xy);
    var out: SeedOut;
    out.color = textureLoad(seed_color, px, 0);
    out.aux = vec2f(textureLoad(seed_depth, px, 0), frame.anim.w);
    return out;
}
