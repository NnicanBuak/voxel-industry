// Shared 12-byte face ABI. Positive normal coordinates store plane-1, even at coarse LOD.
struct PackedFace { word0: u32, word1: u32, region: u32, };
struct RegionMeta { origin: vec4i, range: vec4u, };
fn face_base(f: PackedFace) -> vec3f {
    var p = vec3f(f32(f.word0 & 31u), f32((f.word0 >> 5u) & 31u), f32((f.word0 >> 10u) & 31u));
    let d = (f.word0 >> 25u) & 7u;
    if ((d & 1u) == 0u) { p[d / 2u] += 1.0; }
    return p;
}
fn face_normal(direction: u32) -> vec3f {
    var n = vec3f(0.0);
    n[direction / 2u] = select(-1.0, 1.0, (direction & 1u) == 0u);
    return n;
}
