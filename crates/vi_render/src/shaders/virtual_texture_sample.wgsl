// Physical atlases of the SVT cache: one per PBR layer, same slot in each.
@group(3) @binding(2) var vt_atlas_base: texture_2d<f32>;
@group(3) @binding(3) var vt_atlas_mr: texture_2d<f32>;
@group(3) @binding(4) var vt_atlas_normal: texture_2d<f32>;
@group(3) @binding(5) var vt_atlas_ao: texture_2d<f32>;
@group(3) @binding(6) var vt_atlas_emission: texture_2d<f32>;
@group(3) @binding(7) var vt_sampler: sampler;
// Frame each slot was last written, for the streaming debug view.
@group(3) @binding(8) var<storage, read> vt_slot_frames: array<u32>;

// Explicit levels: pages of different mips sit side by side, so hardware derivatives are meaningless.
fn vt_fetch(atlas: texture_2d<f32>, l: VtLookup) -> vec4f {
    return mix(textureSampleLevel(atlas, vt_sampler, l.a.uv, l.a.lod),
        textureSampleLevel(atlas, vt_sampler, l.b.uv, l.b.lod), l.blend);
}

fn vt_hash_color(v: u32) -> vec3f {
    var h = v * 0x9E3779B9u;
    h ^= h >> 15u; h *= 0x85EBCA6Bu; h ^= h >> 13u;
    return vec3f(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u)) / 255.0;
}

// Debug coloring of SvtDebugView; `shaded` is the regular result.
fn vt_debug(l: VtLookup, shaded: vec3f) -> vec3f {
    let mapped = (l.a.value >> 24u) & 31u;
    let resident = l.ok && mapped == l.a.level;
    switch vt_params.debug {
        case 1u: { return select(vec3f(0.2), vt_hash_color(l.a.entry), l.ok); }
        case 2u: { return select(vec3f(0.2), vt_hash_color(l.a.value & 0xffffffu), l.ok); }
        case 3u: {
            if (!l.ok) { return vec3f(1.0, 0.0, 0.0); }
            return select(vec3f(1.0, 0.8, 0.0), vec3f(0.0, 0.9, 0.2), resident);
        }
        case 4u: {
            let x = clamp(l.lod / 8.0, 0.0, 1.0);
            return clamp(vec3f(1.5 - abs(x * 4.0 - 3.0), 1.5 - abs(x * 4.0 - 2.0), 1.5 - abs(x * 4.0 - 1.0)), vec3f(0.0), vec3f(1.0));
        }
        case 5u: {
            if (!l.ok) { return shaded * 0.35; }
            let age = f32(vt_params.frame - vt_slot_frames[l.a.value & 0xffffffu]);
            return mix(shaded * 0.35, vec3f(0.2, 0.6, 1.0), clamp(1.0 - age / 60.0, 0.0, 1.0));
        }
        case 6u: { return select(mix(shaded, vec3f(1.0, 0.0, 0.0), 0.6), shaded, resident); }
        default: { return shaded; }
    }
}
