//! Portable BC7 encoder (ported from the codex SVT branch), run on streamer workers. BC7 uses the single-subset RGBA mode 6.
//! Layout/interpolation: https://learn.microsoft.com/windows/win32/direct3d11/bc7-format
const WEIGHTS: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
fn endpoints(block: &[[u8; 4]; 16]) -> ([u8; 4], [u8; 4]) {
    if block.iter().all(|p| p == &block[0]) {
        return (block[0], block[0]);
    }
    // Farthest pair preserves correlated channels better than a component-wise bounding box.
    let mut distance = 0;
    let mut pair = (block[0], block[0]);
    for a in block {
        for b in block {
            let d = (0..4)
                .map(|c| (a[c] as i32 - b[c] as i32).pow(2))
                .sum::<i32>();
            if d > distance {
                distance = d;
                pair = (*a, *b);
            }
        }
    }
    pair
}
fn quantize(endpoint: [u8; 4]) -> ([u8; 4], u8) {
    let mut best = ([0; 4], 0);
    let mut error = i32::MAX;
    for p in 0..2 {
        let q = endpoint.map(|v| ((v as i32 - p).clamp(0, 254) + 1) / 2);
        let decoded = q.map(|v| (v * 2 + p) as u8);
        let e = (0..4)
            .map(|c| (decoded[c] as i32 - endpoint[c] as i32).pow(2))
            .sum();
        if e < error {
            error = e;
            best = (decoded, p as u8);
        }
    }
    best
}
fn bc7(block: &[[u8; 4]; 16]) -> [u8; 16] {
    let (a, b) = endpoints(block);
    let (mut a, mut pa) = quantize(a);
    let (mut b, mut pb) = quantize(b);
    let mut indices = [0u32; 16];
    for (i, pixel) in block.iter().enumerate().filter(|_| a != b) {
        indices[i] = (0..16)
            .min_by_key(|&k| {
                (0..4)
                    .map(|c| {
                        let v =
                            ((64 - WEIGHTS[k]) * a[c] as i32 + WEIGHTS[k] * b[c] as i32 + 32) >> 6;
                        (v - pixel[c] as i32).pow(2)
                    })
                    .sum::<i32>()
            })
            .unwrap() as u32;
    }
    // The anchor index omits its high bit; swapping endpoints reverses the palette.
    if indices[0] >= 8 {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut pa, &mut pb);
        for i in &mut indices {
            *i = 15 - *i;
        }
    }
    let mut bits = 0u128;
    let mut position = 0;
    let mut put = |value: u32, count: u32| {
        bits |= (value as u128) << position;
        position += count;
    };
    put(64, 7);
    for c in 0..4 {
        put((a[c] >> 1) as u32, 7);
        put((b[c] >> 1) as u32, 7);
    }
    put(pa as u32, 1);
    put(pb as u32, 1);
    for (i, &index) in indices.iter().enumerate() {
        put(index, if i == 0 { 3 } else { 4 });
    }
    debug_assert_eq!(position, 128);
    bits.to_le_bytes()
}
/// Encodes tightly packed RGBA8 texels (sides multiples of 4) into BC7 blocks.
pub(super) fn encode(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
    debug_assert!(width % 4 == 0 && height % 4 == 0 && rgba.len() == width * height * 4);
    let mut output = Vec::with_capacity(width * height);
    for y in (0..height).step_by(4) {
        for x in (0..width).step_by(4) {
            let mut block = [[0; 4]; 16];
            for by in 0..4 {
                for bx in 0..4 {
                    let offset = ((y + by) * width + x + bx) * 4;
                    block[by * 4 + bx].copy_from_slice(&rgba[offset..offset + 4]);
                }
            }
            output.extend_from_slice(&bc7(&block));
        }
    }
    output
}

/// BC7 versions of the first COMPRESSED_MIPS hardware mips of a page; a 34² third mip is not
/// block aligned, so compressed atlases stop at the second.
pub(super) fn compress_mips(mips: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let side = super::SLOT_TEXELS as usize;
    mips.iter().take(super::COMPRESSED_MIPS as usize).enumerate().map(|(m, data)| encode(data, side >> m, side >> m)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mode6_solid_color_roundtrip() {
        for color in [
            [0, 0, 0, 0],
            [255, 255, 255, 255],
            [27, 81, 203, 255],
            [8, 128, 64, 33],
        ] {
            let encoded = bc7(&[color; 16]);
            let bits = u128::from_le_bytes(encoded);
            assert_eq!(bits & 127, 64);
            let mut endpoints = [[0u8; 4]; 2];
            let mut pos = 7;
            for c in 0..4 {
                for e in &mut endpoints {
                    e[c] = (((bits >> pos) & 127) as u8) * 2;
                    pos += 7;
                }
            }
            for e in &mut endpoints {
                let p = ((bits >> pos) & 1) as u8;
                pos += 1;
                for c in e {
                    *c |= p;
                }
            }
            let index = ((bits >> pos) & 7) as usize;
            for c in 0..4 {
                let decoded = ((64 - WEIGHTS[index]) * endpoints[0][c] as i32
                    + WEIGHTS[index] * endpoints[1][c] as i32
                    + 32)
                    >> 6;
                assert!((decoded - color[c] as i32).abs() <= 1);
            }
        }
    }
}
