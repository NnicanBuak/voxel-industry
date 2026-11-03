// SVT feedback: one bit per wanted page table entry. Runs at reduced resolution, so
// `feedback_bias` subtracts log2 of the divisor from the derivative-based mip.
@group(3) @binding(10) var<storage, read_write> vt_requests: array<atomic<u32>>;

// Requests the finer page of the trilinear pair; the CPU adds missing ancestors and neighbours.
@fragment fn fs_vt_feedback(v: ModelOut) {
    let uv = model_uv(v, (material.switches.w >> 5u) & 1u);
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    let stack = material.switches.z;
    if (stack == 0u) { return; }
    let t = vt_tile(stack, uv);
    if (t.desc == 0u || t.levels == 0u) { return; }
    let lod = clamp(vt_lod(t, dx, dy) + vt_params.feedback_bias, 0.0, f32(t.levels - 1u));
    let index = vt_entry(t, u32(lod));
    atomicOr(&vt_requests[index >> 5u], 1u << (index & 31u));
}
