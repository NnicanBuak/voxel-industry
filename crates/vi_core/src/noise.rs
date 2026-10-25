//! Deterministic, allocation-free hashing and gradient noise.
//! Kept self-contained so the CPU generator and simulation stay reproducible across platforms.

use glam::{IVec3, Vec3};

/// Integer avalanche hash (lowbias32).
#[inline]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Hash of a lattice point and seed.
#[inline]
pub fn hash3(p: IVec3, seed: u32) -> u32 {
    hash_u32(
        (p.x as u32).wrapping_mul(0x8da6_b343)
            ^ (p.y as u32).wrapping_mul(0xd816_3841)
            ^ (p.z as u32).wrapping_mul(0xcb1a_b31f)
            ^ seed.wrapping_mul(0x1656_67b1),
    )
}

/// Maps a hash to `[0, 1)`.
#[inline]
pub fn unit_f32(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Three independent `[0, 1)` values from one lattice point.
#[inline]
pub fn rand3(p: IVec3, seed: u32) -> Vec3 {
    Vec3::new(
        unit_f32(hash3(p, seed)),
        unit_f32(hash3(p, seed ^ 0x68e3_1da4)),
        unit_f32(hash3(p, seed ^ 0xb529_7a4d)),
    )
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn grad(h: u32, x: f32, y: f32, z: f32) -> f32 {
    // Classic Perlin 12-edge gradient set.
    match h & 15 {
        0 | 12 => x + y,
        1 | 13 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x + z,
        5 => -x + z,
        6 => x - z,
        7 => -x - z,
        8 => y + z,
        9 | 14 => -y + z,
        10 => y - z,
        _ => -y - z,
    }
}

/// 3D gradient noise, roughly in `[-1, 1]`.
pub fn perlin3(p: Vec3, seed: u32) -> f32 {
    let cell = p.floor();
    let i = cell.as_ivec3();
    let f = p - cell;
    let u = Vec3::new(fade(f.x), fade(f.y), fade(f.z));

    let corner = |dx: i32, dy: i32, dz: i32| {
        let h = hash3(i + IVec3::new(dx, dy, dz), seed);
        grad(h, f.x - dx as f32, f.y - dy as f32, f.z - dz as f32)
    };

    let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u.x);
    let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u.x);
    let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u.x);
    let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u.x);
    let y0 = lerp(x00, x10, u.y);
    let y1 = lerp(x01, x11, u.y);
    lerp(y0, y1, u.z)
}

/// Fractal sum of [`perlin3`], normalized to roughly `[-1, 1]`.
pub fn fbm(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        sum += perlin3(p * freq, seed.wrapping_add(o * 1013)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

/// Ridged fractal noise in `[0, 1]`; sharp crests where the base noise crosses zero.
pub fn ridged(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let n = 1.0 - perlin3(p * freq, seed.wrapping_add(o * 7919)).abs();
        sum += n * n * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perlin_is_deterministic_and_bounded() {
        for i in 0..1000 {
            let p = Vec3::new(i as f32 * 0.37, i as f32 * 0.11, -(i as f32) * 0.23);
            let a = perlin3(p, 7);
            assert_eq!(a, perlin3(p, 7));
            assert!((-1.5..=1.5).contains(&a));
        }
    }

    #[test]
    fn ridged_in_unit_range() {
        for i in 0..1000 {
            let v = ridged(Vec3::splat(i as f32 * 0.173), 4, 3);
            assert!((0.0..=1.0).contains(&v));
        }
    }
}
