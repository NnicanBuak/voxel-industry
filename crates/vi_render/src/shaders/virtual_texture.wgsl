// Streaming virtual texture addressing, shared by the glTF, shadow and feedback passes.
// Table layout and entry encoding are described in vt/page_table.rs.
struct VtParams {
    slots: u32, debug: u32, frame: u32, pad0: u32,
    inv_atlas: f32, lod_bias: f32, feedback_bias: f32, pad1: f32,
};
@group(3) @binding(0) var<storage, read> vt_table: array<u32>;
@group(3) @binding(1) var<uniform> vt_params: VtParams;

const VT_PAGE: f32 = 128.0;
const VT_BORDER: f32 = 4.0;
const VT_SLOT: f32 = 136.0;
// Atlas hardware mips, used only below the mip tail.
const VT_HW_LODS: u32 = 2u;
const VT_VALID: u32 = 0x80000000u;

struct VtTile { desc: u32, local: vec2f, size: vec2f, levels: u32 };

// UDIM tile of `uv` and the 0..1 coordinates inside it. glTF V points down, so row = floor(1 - v).
// UVs outside the grid clamp to the border tiles; single repeating tiles wrap.
fn vt_tile(stack: u32, uv_in: vec2f) -> VtTile {
    var t: VtTile;
    let header = vt_table[stack];
    let cols = max(header & 0xffu, 1u);
    let rows = max((header >> 8u) & 0xffu, 1u);
    var uv = uv_in;
    if ((header & 0x10000u) != 0u) { uv = fract(uv); }
    let col = u32(clamp(floor(uv.x), 0.0, f32(cols - 1u)));
    let row = u32(clamp(floor(1.0 - uv.y), 0.0, f32(rows - 1u)));
    t.local = clamp(vec2f(uv.x - f32(col), uv.y + f32(row)), vec2f(0.0), vec2f(1.0));
    t.desc = vt_table[stack + 1u + col + row * cols];
    if (t.desc != 0u) {
        t.size = vec2f(f32(vt_table[t.desc]), f32(vt_table[t.desc + 1u]));
        t.levels = vt_table[t.desc + 2u];
    }
    return t;
}

// Mip from UV derivatives in mip-0 texels of the tile (isotropic, like the larger axis of GPUs).
fn vt_lod(t: VtTile, ddx: vec2f, ddy: vec2f) -> f32 {
    let dx = ddx * t.size;
    let dy = ddy * t.size;
    return 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-12));
}

fn vt_mip_size(t: VtTile, level: u32) -> vec2f { return max(floor(t.size / f32(1u << level)), vec2f(1.0)); }
fn vt_grid(t: VtTile, level: u32) -> vec2u { return vec2u(ceil(vt_mip_size(t, level) / VT_PAGE)); }
fn vt_page(t: VtTile, level: u32) -> vec2u {
    return min(vec2u(t.local * vt_mip_size(t, level) / VT_PAGE), vt_grid(t, level) - 1u);
}
// Absolute table index of the page under `t.local` at `level`; also the feedback bit.
fn vt_entry(t: VtTile, level: u32) -> u32 {
    let g = vt_grid(t, level);
    let p = vt_page(t, level);
    return vt_table[t.desc + 4u + level] + p.y * g.x + p.x;
}

// `lod < 0`: nothing resident. `level` is the wanted stored level (clamped to the tail).
struct VtAddress { uv: vec2f, lod: f32, entry: u32, value: u32, level: u32 };

fn vt_address(t: VtTile, level: u32) -> VtAddress {
    var a: VtAddress;
    let m = min(level, t.levels - 1u);
    a.level = m;
    a.entry = vt_entry(t, m);
    a.value = vt_table[a.entry];
    a.lod = -1.0;
    if ((a.value & VT_VALID) == 0u) { return a; }
    // The entry names the nearest resident ancestor; recompute the page at that level with the
    // same clamped shift the CPU uses (vt/page_table.rs, TileLayout::ancestor).
    let mapped = (a.value >> 24u) & 31u;
    let slot = a.value & 0xffffffu;
    let size = vt_mip_size(t, mapped);
    let page = min(vt_page(t, m) >> vec2u(mapped - m), vt_grid(t, mapped) - 1u);
    let texel = clamp(t.local * size - vec2f(page) * VT_PAGE, vec2f(0.5 - VT_BORDER), vec2f(VT_PAGE + VT_BORDER - 0.5));
    let origin = vec2f(f32(slot % vt_params.slots), f32(slot / vt_params.slots)) * VT_SLOT + VT_BORDER;
    a.uv = (origin + texel) * vt_params.inv_atlas;
    // Below the tail the atlas mips continue the chain; a fallback page is read at its own detail.
    a.lod = select(0.0, f32(level - m), mapped == m);
    return a;
}

// Trilinear pair of a stack lookup; one table walk serves every layer of the stack.
struct VtLookup { a: VtAddress, b: VtAddress, blend: f32, ok: bool, lod: f32 };

fn vt_lookup(stack: u32, uv: vec2f, ddx: vec2f, ddy: vec2f) -> VtLookup {
    var l: VtLookup;
    let t = vt_tile(stack, uv);
    if (t.desc == 0u || t.levels == 0u) { return l; }
    let top = f32(t.levels - 1u + VT_HW_LODS);
    l.lod = clamp(vt_lod(t, ddx, ddy) + vt_params.lod_bias, 0.0, top);
    let l0 = u32(l.lod);
    l.a = vt_address(t, l0);
    l.b = vt_address(t, min(l0 + 1u, u32(top)));
    l.blend = fract(l.lod);
    if (l.a.lod < 0.0) { l.a = l.b; }
    if (l.b.lod < 0.0) { l.b = l.a; }
    l.ok = l.a.lod >= 0.0;
    return l;
}
