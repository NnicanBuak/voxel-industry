//! CPU mip generation for glTF images. The base image is never modified.
use std::sync::OnceLock;

pub(crate) fn level_count(width: u32, height: u32, mipmapped: bool) -> u32 {
    if mipmapped { u32::BITS - width.max(height).leading_zeros() } else { 1 }
}

fn srgb_table() -> &'static [f64; 256] {
    static TABLE: OnceLock<[f64; 256]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| {
        let c = i as f64 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }))
}

fn encode_srgb(c: f64) -> u8 {
    let c = if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (c * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Area filter, including fractional edge texels for odd/non-square dimensions.
/// Color channels of sRGB images are averaged in linear light; alpha and all
/// data-map channels (normal, roughness, metallic, AO) remain linear.
pub(crate) fn next_level(pixels: &[u8], width: u32, height: u32, srgb: bool) -> (u32, u32, Vec<u8>) {
    assert!(width > 0 && height > 0);
    assert_eq!(pixels.len(), width as usize * height as usize * 4);
    let next_width = (width / 2).max(1);
    let next_height = (height / 2).max(1);
    let (sw, sh, dw, dh) = (width as u64, height as u64, next_width as u64, next_height as u64);
    let table = srgb.then(srgb_table);
    let mut out = Vec::with_capacity(next_width as usize * next_height as usize * 4);
    // Area weights are exact integers in destination-scaled source coordinates.
    // That keeps every source texel represented even on odd-size textures.
    for y in 0..dh {
        let y0 = y * sh;
        let y1 = (y + 1) * sh;
        for x in 0..dw {
            let x0 = x * sw;
            let x1 = (x + 1) * sw;
            let mut sum = [0.0; 4];
            for sy in y0 / dh..y1.div_ceil(dh) {
                let wy = y1.min((sy + 1) * dh) - y0.max(sy * dh);
                for sx in x0 / dw..x1.div_ceil(dw) {
                    let wx = x1.min((sx + 1) * dw) - x0.max(sx * dw);
                    let weight = (wx * wy) as f64;
                    let index = ((sy * sw + sx) * 4) as usize;
                    for c in 0..4 {
                        let value = pixels[index + c];
                        sum[c] += if c < 3 {
                            table.map_or(value as f64, |table| table[value as usize])
                        } else { value as f64 } * weight;
                    }
                }
            }
            let area = (sw * sh) as f64;
            for (c, value) in sum.into_iter().enumerate() {
                let avg = value / area;
                out.push(if srgb && c < 3 { encode_srgb(avg) } else { avg.round().clamp(0.0, 255.0) as u8 });
            }
        }
    }
    (next_width, next_height, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_chain_until_one_by_one_for_npot_texture() {
        assert_eq!(level_count(128, 128, true), 8);
        assert_eq!(level_count(5, 3, true), 3);
        assert_eq!(level_count(5, 3, false), 1);
        assert_eq!(level_count(1, 1, true), 1);
        let (w, h, p) = next_level(&[37; 5 * 3 * 4], 5, 3, false);
        assert_eq!((w, h), (2, 1));
        assert_eq!(p, vec![37; 8]);
        let (w, h, p) = next_level(&p, w, h, false);
        assert_eq!((w, h, p), (1, 1, vec![37; 4]));
    }

    #[test]
    fn odd_dimensions_include_all_source_texels() {
        let p: Vec<u8> = [0, 0, 255, 255, 255].into_iter().flat_map(|x| [x; 4]).collect();
        let (w, h, p) = next_level(&p, 5, 1, false);
        assert_eq!((w, h), (2, 1));
        assert_eq!(p, vec![51, 51, 51, 51, 255, 255, 255, 255]);
        assert_eq!(next_level(&p, w, h, false).2, vec![153; 4]);
    }

    #[test]
    fn color_averages_in_linear_light_alpha_and_data_stay_linear() {
        let pixels = [0, 0, 0, 0, 255, 255, 255, 255];
        assert_eq!(next_level(&pixels, 2, 1, true).2, vec![188, 188, 188, 128]);
        assert_eq!(next_level(&pixels, 2, 1, false).2, vec![128; 4]);
        let normal = [128, 128, 255, 255, 128, 128, 255, 255];
        assert_eq!(next_level(&normal, 2, 1, false).2, vec![128, 128, 255, 255]);
    }

    #[test]
    fn edge_receives_fractional_weight_in_both_dimensions() {
        let mut pixels = vec![0; 3 * 3 * 4];
        pixels[32..36].fill(255);
        assert_eq!(next_level(&pixels, 3, 3, false).2, vec![28; 4]);
    }
}
