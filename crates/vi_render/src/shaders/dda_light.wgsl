// No primary, shadow, or ice-secondary ray traversal in this material pass.
@group(1) @binding(0) var<storage, read> dda_hits: array<DdaHit>;
@group(1) @binding(1) var<uniform> dda_size: vec4u;
@group(1) @binding(2) var<storage, read> dda_reflections: array<vec4f>;

var<private> dda_cached_behind: vec3f;
var<private> dda_cached_mirror: vec3f;

@fragment
fn fs_world_dda(in: FullscreenOut) -> WorldOut {
    let px = vec2u(in.pos.xy);
    let i = px.y * dda_size.x + px.x;
    let g = dda_hits[i];
    let hit = dda_unpack(g);
    if (!hit.hit) { discard; }
    shadow_in = g.shadow;
    if (material_detail() && !flat_shading() && hit.lod == 1
        && material_look(materials[hit.mat].w) == LOOK_ICE
        && 1.0 - smoothstep(0.25, 0.7, hit.t * pixel_angle()) > 0.0) {
        dda_cached_behind = dda_reflections[i * 2u].xyz;
        dda_cached_mirror = dda_reflections[i * 2u + 1u].xyz;
    }
    let shade = shade_hit_with_normal(in.pos.xy, hit, vec4f(dda_normal(g), 1.0));
    return WorldOut(shade.color, shade.depth);
}
