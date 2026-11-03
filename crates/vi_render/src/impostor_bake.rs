//! Host-only baker. Enabled only by the game's build dependency and baker tests.
use crate::{
    impostor::*,
    model::{ModelAsset, Vertex},
};
use anyhow::{ensure, Context, Result};
use glam::{Vec2, Vec3, Vec4};
use sha2::{Digest, Sha256};
use std::path::Path;
mod gpu;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    color: [f32; 4],
    tangent: [f32; 4],
    material: u32,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeMaterial {
    base: [f32; 4],
    emission: [f32; 4],
    factors: [f32; 4],
    flags: [f32; 4],
    textures: [[u32; 4]; 5],
    wraps: [[u32; 4]; 5],
}
struct Scene {
    vertices: Vec<BakeVertex>,
    materials: Vec<BakeMaterial>,
    pixels: Vec<[f32; 4]>,
}

fn linear(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn prepare(asset: &ModelAsset) -> Result<Scene> {
    ensure!(
        asset.animations.is_empty() && asset.skins.is_empty(),
        "static impostor requires an unanimated, unskinned GLB"
    );
    let mut scene = Scene {
        vertices: Vec::new(),
        materials: Vec::new(),
        pixels: vec![[1.0; 4]],
    };
    let mut materials: Vec<_> = asset.document.materials().collect();
    if let Some(default) = asset
        .document
        .meshes()
        .flat_map(|m| m.primitives())
        .find(|p| p.material().index().is_none())
        .map(|p| p.material())
    {
        materials.push(default);
    }
    for m in materials {
        ensure!(
            m.alpha_mode() != gltf::material::AlphaMode::Blend,
            "BLEND material cannot be baked into an opaque impostor"
        );
        let p = m.pbr_metallic_roughness();
        let mut out = BakeMaterial {
            base: p.base_color_factor(),
            emission: Vec3::from(m.emissive_factor())
                .extend(m.unlit() as u8 as f32)
                .to_array(),
            factors: [
                p.roughness_factor(),
                p.metallic_factor(),
                m.occlusion_texture().map_or(1.0, |t| t.strength()),
                m.normal_texture().map_or(1.0, |t| t.scale()),
            ],
            flags: [
                m.alpha_cutoff().unwrap_or(0.5),
                (m.alpha_mode() == gltf::material::AlphaMode::Mask) as u8 as f32,
                m.double_sided() as u8 as f32,
                m.emissive_strength().unwrap_or(1.0),
            ],
            textures: [[0, 1, 1, 0]; 5],
            wraps: [[0; 4]; 5],
        };
        let textures = [
            p.base_color_texture().map(|t| (t.texture(), t.tex_coord())),
            p.metallic_roughness_texture()
                .map(|t| (t.texture(), t.tex_coord())),
            m.normal_texture().map(|t| (t.texture(), t.tex_coord())),
            m.occlusion_texture().map(|t| (t.texture(), t.tex_coord())),
            m.emissive_texture().map(|t| (t.texture(), t.tex_coord())),
        ];
        for (i, t) in textures.into_iter().enumerate() {
            if let Some((t, uv)) = t {
                ensure!(uv <= 1, "only TEXCOORD_0/1 are supported");
                let image = &asset.images[t.source().index()];
                let (w, h, rgba) = crate::model_gpu::rgba8(image)?;
                let offset = scene.pixels.len() as u32;
                for c in rgba.chunks_exact(4) {
                    let mut pixel = [
                        c[0] as f32 / 255.0,
                        c[1] as f32 / 255.0,
                        c[2] as f32 / 255.0,
                        c[3] as f32 / 255.0,
                    ];
                    if i == 0 || i == 4 {
                        for k in 0..3 {
                            pixel[k] = linear(pixel[k]);
                        }
                    }
                    scene.pixels.push(pixel);
                }
                out.textures[i] = [offset, w, h, uv];
                let wrap = |w| match w {
                    gltf::texture::WrappingMode::Repeat => 0,
                    gltf::texture::WrappingMode::ClampToEdge => 1,
                    _ => 2,
                };
                out.wraps[i] = [
                    wrap(t.sampler().wrap_s()),
                    wrap(t.sampler().wrap_t()),
                    (t.sampler().mag_filter() == Some(gltf::texture::MagFilter::Nearest)) as u32,
                    1,
                ];
            }
        }
        scene.materials.push(out);
    }
    let pose = asset.pose(None, 0.0, false);
    fn visit(i: usize, asset: &ModelAsset, pose: &[glam::Mat4], scene: &mut Scene) {
        if let Some(mesh) = asset.nodes[i].mesh {
            let mat = pose[i];
            let normal = mat.inverse().transpose();
            if mat.determinant().abs() > 1e-12 {
                for p in &asset.meshes[mesh] {
                    for tri in p.indices.chunks_exact(3) {
                        let ids = if mat.determinant() < 0.0 {
                            [tri[0], tri[2], tri[1]]
                        } else {
                            [tri[0], tri[1], tri[2]]
                        };
                        for id in ids {
                            let v: &Vertex = &p.vertices[id as usize];
                            let t = Vec4::from(v.tangent);
                            scene.vertices.push(BakeVertex {
                                position: mat.transform_point3(v.position.into()).to_array(),
                                normal: normal
                                    .transform_vector3(v.normal.into())
                                    .normalize_or(Vec3::Y)
                                    .to_array(),
                                uv0: v.uv0,
                                uv1: v.uv1,
                                color: v.color,
                                tangent: mat
                                    .transform_vector3(t.truncate())
                                    .normalize_or_zero()
                                    .extend(t.w * mat.determinant().signum())
                                    .to_array(),
                                material: p.material as u32,
                            });
                        }
                    }
                }
            }
        }
        for &child in &asset.nodes[i].children {
            visit(child, asset, pose, scene);
        }
    }
    for &root in &asset.roots {
        visit(root, asset, &pose, &mut scene);
    }
    ensure!(!scene.vertices.is_empty(), "empty bake scene");
    Ok(scene)
}
fn views(min: Vec3, max: Vec3, size: u32) -> [ImpostorView; 6] {
    let half = (max - min) * 0.5;
    let dirs = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
    std::array::from_fn(|i| {
        let d = dirs[i];
        let up = if d.y.abs() > 0.9 { Vec3::Z } else { Vec3::Y };
        let right = up.cross(d).normalize();
        let up = d.cross(right);
        let extent = Vec2::new(half.dot(right.abs()), half.dot(up.abs())).max(Vec2::splat(1e-5));
        let cell = Vec2::new((size / 3) as f32, (size / 2) as f32);
        let available = cell - Vec2::splat(8.0);
        let scale = (available / extent / 2.0).min_element();
        let pixels = (extent * 2.0 * scale).floor().max(Vec2::ONE);
        ImpostorView {
            direction: d,
            right,
            up,
            half_extent: extent.to_array(),
            rect: [
                i as u32 % 3 * (size / 3) + (cell.x as u32 - pixels.x as u32) / 2,
                i as u32 / 3 * (size / 2) + (cell.y as u32 - pixels.y as u32) / 2,
                pixels.x as u32,
                pixels.y as u32,
            ],
        }
    })
}
fn wrap(i: i32, n: i32, mode: u32) -> usize {
    (match mode {
        1 => i.clamp(0, n - 1),
        2 => {
            let p = i.rem_euclid(n * 2);
            if p < n {
                p
            } else {
                2 * n - 1 - p
            }
        }
        _ => i.rem_euclid(n),
    }) as usize
}
fn sample(scene: &Scene, m: &BakeMaterial, map: usize, uv: [Vec2; 2]) -> Vec4 {
    let [offset, w, h, set] = m.textures[map];
    let uv = uv[set as usize] * Vec2::new(w as f32, h as f32) - Vec2::splat(0.5);
    let load = |x, y| {
        Vec4::from(
            scene.pixels[offset as usize
                + wrap(y, h as i32, m.wraps[map][1]) * w as usize
                + wrap(x, w as i32, m.wraps[map][0])],
        )
    };
    if m.wraps[map][2] != 0 {
        return load((uv.x + 0.5).floor() as i32, (uv.y + 0.5).floor() as i32);
    }
    let f = uv - uv.floor();
    let x = uv.x.floor() as i32;
    let y = uv.y.floor() as i32;
    load(x, y)
        .lerp(load(x + 1, y), f.x)
        .lerp(load(x, y + 1).lerp(load(x + 1, y + 1), f.x), f.y)
}
fn raster_cpu(
    scene: &Scene,
    center: Vec3,
    views: &[ImpostorView],
    size: u32,
) -> Vec<ImpostorTexel> {
    let mut pixels = vec![ImpostorTexel::default(); (size * size) as usize];
    for view in views {
        let [rx, ry, rw, rh] = view.rect;
        let extent = Vec2::from(view.half_extent);
        for tri in scene.vertices.chunks_exact(3) {
            let p: [Vec3; 3] = std::array::from_fn(|i| Vec3::from(tri[i].position));
            let gn = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            let front = gn.dot(view.direction) > 0.0;
            let m = &scene.materials[tri[0].material as usize];
            if !front && m.flags[2] < 0.5 {
                continue;
            }
            let q: [Vec2; 3] = std::array::from_fn(|i| {
                let d = p[i] - center;
                (Vec2::new(d.dot(view.right), -d.dot(view.up)) / extent * 0.5 + Vec2::splat(0.5))
                    * Vec2::new(rw as f32, rh as f32)
            });
            let area = (q[1] - q[0]).perp_dot(q[2] - q[0]);
            if area.abs() < 1e-8 {
                continue;
            }
            let lo = q[0].min(q[1]).min(q[2]).floor().max(Vec2::ZERO);
            let hi = q[0]
                .max(q[1])
                .max(q[2])
                .ceil()
                .min(Vec2::new(rw as f32, rh as f32));
            for y in lo.y as u32..hi.y as u32 {
                for x in lo.x as u32..hi.x as u32 {
                    let at = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let b = (q[1] - at).perp_dot(q[2] - at) / area;
                    let c = (q[2] - at).perp_dot(q[0] - at) / area;
                    let d = 1.0 - b - c;
                    if b < -1e-6 || c < -1e-6 || d < -1e-6 {
                        continue;
                    }
                    let blend = |f: fn(&BakeVertex) -> Vec4| {
                        f(&tri[0]) * b + f(&tri[1]) * c + f(&tri[2]) * d
                    };
                    let uv = [
                        blend(|v| Vec2::from(v.uv0).extend(0.0).extend(0.0))
                            .truncate()
                            .truncate(),
                        blend(|v| Vec2::from(v.uv1).extend(0.0).extend(0.0))
                            .truncate()
                            .truncate(),
                    ];
                    let mut base =
                        sample(scene, m, 0, uv) * Vec4::from(m.base) * blend(|v| v.color.into());
                    if m.flags[1] > 0.5 && base.w < m.flags[0] {
                        continue;
                    }
                    let depth = (p[0] * b + p[1] * c + p[2] * d - center).dot(view.direction);
                    let out = &mut pixels[((ry + y) * size + rx + x) as usize];
                    if out.base[3] > 0.0 && out.normal_depth[3] >= depth {
                        continue;
                    }
                    let sign = if front { 1.0 } else { -1.0 };
                    let mut normal = blend(|v| Vec3::from(v.normal).extend(0.0))
                        .truncate()
                        .normalize_or(gn)
                        * sign;
                    if m.wraps[2][3] != 0 {
                        let mut nm = sample(scene, m, 2, uv).truncate() * 2.0 - Vec3::ONE;
                        nm.x *= m.factors[3];
                        nm.y *= m.factors[3];
                        let tangent = blend(|v| v.tangent.into());
                        let raw = tangent.truncate();
                        let uvset = m.textures[2][3] as usize;
                        let tex = |i: usize| {
                            if uvset == 0 {
                                Vec2::from(tri[i].uv0)
                            } else {
                                Vec2::from(tri[i].uv1)
                            }
                        };
                        let du = tex(1) - tex(0);
                        let dv = tex(2) - tex(0);
                        let det = du.perp_dot(dv);
                        let raw = if tangent.w.abs() > 0.5 {
                            raw
                        } else if det.abs() > 1e-10 {
                            ((p[1] - p[0]) * dv.y - (p[2] - p[0]) * du.y) / det
                        } else {
                            Vec3::ZERO
                        };
                        let t = (raw - normal * normal.dot(raw)).normalize_or_zero();
                        let hand = if tangent.w.abs() > 0.5 {
                            tangent.w.signum()
                        } else if det.abs() > 1e-10 {
                            let raw_b = (-(p[1] - p[0]) * dv.x + (p[2] - p[0]) * du.x) / det;
                            normal.cross(t).dot(raw_b).signum()
                        } else {
                            1.0
                        };
                        if t.length_squared() > 0.5 {
                            normal = (t * nm.x + normal.cross(t) * hand * nm.y + normal * nm.z)
                                .normalize_or(normal);
                        }
                    }
                    let mr = sample(scene, m, 1, uv);
                    let ao = sample(scene, m, 3, uv).x;
                    let emission = sample(scene, m, 4, uv).truncate()
                        * Vec3::from_array([m.emission[0], m.emission[1], m.emission[2]])
                        * m.flags[3];
                    base.w = 1.0;
                    *out = ImpostorTexel {
                        base: base.to_array(),
                        normal_depth: normal.extend(depth).to_array(),
                        material: [
                            (mr.y * m.factors[0]).clamp(0.045, 1.0),
                            (mr.z * m.factors[1]).clamp(0.0, 1.0),
                            1.0 + (ao - 1.0) * m.factors[2],
                            m.emission[3],
                        ],
                        emission: emission.extend(0.0).to_array(),
                    };
                }
            }
        }
    }
    pixels
}
/// Independent view layers allow a complete mip chain without cross-view bleeding.
fn finish(
    asset: &ModelAsset,
    size: u32,
    views: [ImpostorView; 6],
    pixels: Vec<ImpostorTexel>,
) -> Result<ImpostorAsset> {
    let (min, max) = asset.bounds().context("empty scene")?;
    let scene = prepare(asset)?;
    let metrics = measure_lod(&scene, min, max, &views, size, &pixels);
    let layer_size = size / 2;
    let mut layers = vec![ImpostorTexel::default(); (layer_size * layer_size * 6) as usize];
    for (i, v) in views.iter().enumerate() {
        let [rx, ry, rw, rh] = v.rect;
        for y in 0..layer_size {
            for x in 0..layer_size {
                let sx = rx + ((x as f32 + 0.5) * rw as f32 / layer_size as f32) as u32;
                let sy = ry + ((y as f32 + 0.5) * rh as f32 / layer_size as f32) as u32;
                layers[i * (layer_size * layer_size) as usize + (y * layer_size + x) as usize] =
                    pixels[(sy.min(ry + rh - 1) * size + sx.min(rx + rw - 1)) as usize];
            }
        }
    }
    let coverage: [f32; 6] = std::array::from_fn(|i| {
        let n = (layer_size * layer_size) as usize;
        layers[i * n..(i + 1) * n]
            .iter()
            .filter(|p| p.base[3] >= 0.25)
            .count() as f32
            / n as f32
    });
    let mut result = ImpostorAsset {
        version: FORMAT_VERSION,
        source_hash: asset.content_hash(),
        bounds_min: min,
        bounds_max: max,
        views: views.map(|mut v| {
            v.rect = [0, 0, layer_size, layer_size];
            v
        }),
        metrics,
        policy: None,
        mips: vec![ImpostorMip {
            size: layer_size,
            texels: layers,
        }],
    };
    let mut n = layer_size;
    while n > 1 {
        let next = n / 2;
        let old = &result.mips.last().unwrap().texels;
        let mut texels = Vec::with_capacity((next * next * 6) as usize);
        for view in 0..6 {
            let start = texels.len();
            for y in 0..next {
                for x in 0..next {
                    let block: [ImpostorTexel; 4] = std::array::from_fn(|k| {
                        old[(view * n * n + (y * 2 + k as u32 / 2) * n + x * 2 + k as u32 % 2)
                            as usize]
                    });
                    let mut out = ImpostorTexel::default();
                    let mut total = 0.0;
                    let mut front = f32::NEG_INFINITY;
                    for p in block {
                        let alpha = p.base[3];
                        if alpha <= 0.0 {
                            continue;
                        }
                        for k in 0..3 {
                            out.base[k] += p.base[k] * alpha;
                        }
                        for k in 0..4 {
                            out.material[k] += p.material[k] * alpha;
                            out.emission[k] += p.emission[k] * alpha;
                        }
                        // Foreground depth and its normal travel together; never average separate surfaces.
                        if p.normal_depth[3] > front {
                            front = p.normal_depth[3];
                            out.normal_depth = p.normal_depth;
                        }
                        total += alpha;
                    }
                    if total > 0.0 {
                        for k in 0..3 {
                            out.base[k] /= total;
                        }
                        for k in 0..4 {
                            out.material[k] /= total;
                            out.emission[k] /= total;
                        }
                        out.base[3] = total * 0.25;
                    }
                    texels.push(out);
                }
            }
            preserve_coverage(&mut texels[start..], coverage[view as usize]);
        }
        result.mips.push(ImpostorMip { size: next, texels });
        n = next;
    }
    Ok(result)
}
fn preserve_coverage(pixels: &mut [ImpostorTexel], target: f32) {
    if target == 0.0 {
        return;
    }
    let desired = (target * pixels.len() as f32).round().max(1.0) as usize;
    let mut alphas: Vec<_> = pixels
        .iter()
        .filter_map(|p| (p.base[3] > 0.0).then_some(p.base[3]))
        .collect();
    alphas.sort_unstable_by(|a, b| b.total_cmp(a));
    if alphas.is_empty() {
        return;
    }
    let cutoff = alphas[desired.min(alphas.len()) - 1];
    let scale = 0.2501 / cutoff.max(1e-20);
    for p in pixels {
        p.base[3] = (p.base[3] * scale).min(1.0);
    }
}

fn measure_lod(
    scene: &Scene,
    min: Vec3,
    max: Vec3,
    views: &[ImpostorView; 6],
    size: u32,
    pixels: &[ImpostorTexel],
) -> ImpostorLodMetrics {
    let (density, fraction) = texture_density(scene);
    ImpostorLodMetrics {
        texels_per_unit: density,
        textured_area_fraction: fraction,
        reconstruction_error: std::array::from_fn(|q| {
            validation_error(scene, min, max, views, size, pixels, q)
        }),
        view_resolution: views
            .iter()
            .map(|v| v.rect[2].min(v.rect[3]) as f32)
            .fold(f32::INFINITY, f32::min),
    }
}
fn texture_density(scene: &Scene) -> (f32, f32) {
    let (mut area, mut textured, mut density) = (0.0, 0.0, 0.0);
    for tri in scene.vertices.chunks_exact(3) {
        let p: [Vec3; 3] = std::array::from_fn(|i| tri[i].position.into());
        let a = (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5;
        if a <= 1e-12 {
            continue;
        }
        area += a;
        let m = &scene.materials[tri[0].material as usize];
        let mut d = 0.0f32;
        for (map, texture) in m.textures.iter().enumerate() {
            if m.wraps[map][3] == 0 {
                continue;
            }
            let uv: [Vec2; 3] = std::array::from_fn(|i| {
                if texture[3] == 0 {
                    tri[i].uv0.into()
                } else {
                    tri[i].uv1.into()
                }
            });
            let uv_area = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]).abs() * 0.5;
            d = d.max((uv_area * texture[1] as f32 * texture[2] as f32 / a).sqrt());
        }
        if d > 0.0 {
            textured += a;
            density += d * a;
        }
    }
    (
        density / area.max(1e-12),
        (textured / area.max(1e-12)).clamp(0.0, 1.0),
    )
}
/// CPU counterpart of the surface reconstruction at each quality, used only at bake time.
fn proxy_depth(
    ro: Vec3,
    rd: Vec3,
    min: Vec3,
    max: Vec3,
    views: &[ImpostorView; 6],
    size: u32,
    pixels: &[ImpostorTexel],
    quality: usize,
) -> Option<f32> {
    let safe = Vec3::new(
        if rd.x.abs() < 1e-9 { 1e-9 } else { rd.x },
        if rd.y.abs() < 1e-9 { 1e-9 } else { rd.y },
        if rd.z.abs() < 1e-9 { 1e-9 } else { rd.z },
    );
    let a = (min - ro) / safe;
    let b = (max - ro) / safe;
    let lo = a.min(b).max_element().max(0.0);
    let hi = a.max(b).min_element();
    if hi < lo {
        return None;
    }
    let mut axes = [0usize, 1, 2];
    axes.sort_by(|a, b| rd[*b].abs().total_cmp(&rd[*a].abs()));
    let mut best: Option<f32> = None;
    let tolerance = (max - min).length() / size as f32 * 3.0;
    let steps = [2, 6, 12][quality];
    for axis in axes.into_iter().take(quality + 1) {
        let v = &views[axis * 2 + usize::from(rd[axis] > 0.0)];
        let denom = rd.dot(v.direction);
        if denom.abs() < 1e-5 {
            continue;
        }
        let mut t = lo;
        for _ in 0..steps {
            let p = ro + rd * t;
            let d = p - (min + max) * 0.5;
            let uv = Vec2::new(
                d.dot(v.right) / v.half_extent[0],
                -d.dot(v.up) / v.half_extent[1],
            ) * 0.5
                + Vec2::splat(0.5);
            if uv.min_element() < 0.0 || uv.max_element() > 1.0 {
                break;
            }
            let [x, y, w, h] = v.rect;
            let sx = x + (uv.x * w as f32).floor().min((w - 1) as f32) as u32;
            let sy = y + (uv.y * h as f32).floor().min((h - 1) as f32) as u32;
            let s = pixels[(sy * size + sx) as usize];
            if s.base[3] < 0.25 {
                t += ((hi - lo) / steps as f32).max(tolerance);
                if t > hi {
                    break;
                }
                continue;
            }
            let delta = (s.normal_depth[3] - d.dot(v.direction)) / denom;
            if delta.abs() * denom.abs() <= tolerance {
                best = Some(best.map_or(t, |b| b.min(t)));
                break;
            }
            t = (t + delta).clamp(lo, hi);
        }
    }
    best
}
fn validation_error(
    scene: &Scene,
    min: Vec3,
    max: Vec3,
    views: &[ImpostorView; 6],
    size: u32,
    pixels: &[ImpostorTexel],
    quality: usize,
) -> f32 {
    const N: u32 = 48;
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    let diameter = (max - min).length();
    let mut error = 0.0f32;
    for i in 0..8 {
        let direction = Vec3::new(
            if i & 1 == 0 { 1.0 } else { -1.0 },
            if i & 2 == 0 { 0.7 } else { -0.7 },
            if i & 4 == 0 { 1.0 } else { -1.0 },
        )
        .normalize();
        let right = Vec3::Y.cross(direction).normalize();
        let up = direction.cross(right);
        let extent = Vec2::new(half.dot(right.abs()), half.dot(up.abs())).max(Vec2::splat(1e-5));
        let view = ImpostorView {
            direction,
            right,
            up,
            half_extent: extent.to_array(),
            rect: [0, 0, N, N],
        };
        let truth = raster_cpu(scene, center, &[view], N);
        let mut reference = Vec::new();
        let mut proxy = Vec::new();
        for y in 0..N {
            for x in 0..N {
                let q = (Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / N as f32 * 2.0 - Vec2::ONE)
                    * extent;
                let ro = center + right * q.x - up * q.y + direction * diameter;
                let hit = proxy_depth(ro, -direction, min, max, views, size, pixels, quality);
                let t = &truth[(y * N + x) as usize];
                reference.push(t.base[3] >= 0.25);
                proxy.push(hit.is_some());
                if let Some(distance) = hit.filter(|_| t.base[3] >= 0.25) {
                    error = error.max((diameter - distance - t.normal_depth[3]).abs());
                }
            }
        }
        // Manhattan distance to the other silhouette conservatively bounds the sampled gap.
        for (a, b) in [(&reference, &proxy), (&proxy, &reference)] {
            let mut dist: Vec<u32> = b.iter().map(|v| if *v { 0 } else { N * 2 }).collect();
            for y in 0..N {
                for x in 0..N {
                    let j = (y * N + x) as usize;
                    if x > 0 {
                        dist[j] = dist[j].min(dist[j - 1] + 1);
                    }
                    if y > 0 {
                        dist[j] = dist[j].min(dist[j - N as usize] + 1);
                    }
                }
            }
            for y in (0..N).rev() {
                for x in (0..N).rev() {
                    let j = (y * N + x) as usize;
                    if x + 1 < N {
                        dist[j] = dist[j].min(dist[j + 1] + 1);
                    }
                    if y + 1 < N {
                        dist[j] = dist[j].min(dist[j + N as usize] + 1);
                    }
                }
            }
            for (j, covered) in a.iter().enumerate() {
                if *covered {
                    error = error.max(dist[j] as f32 * extent.max_element() * 2.0 / N as f32);
                }
            }
        }
        error = error.max(extent.max_element() * 2.0 / N as f32);
    }
    error + diameter * 2.0 / N as f32
}

pub fn bake(asset: &ModelAsset, size: u32, backend: &str) -> Result<(ImpostorAsset, String)> {
    bake_using(asset, size, backend, gpu::raster)
}
fn bake_using(
    asset: &ModelAsset,
    size: u32,
    backend: &str,
    gpu_raster: impl FnOnce(&Scene, Vec3, &[ImpostorView; 6], u32) -> Result<Vec<ImpostorTexel>>,
) -> Result<(ImpostorAsset, String)> {
    ensure!(
        (256..=4096).contains(&size) && size.is_power_of_two(),
        "atlas size must be a power of two in 256..=4096"
    );
    ensure!(
        ["auto", "cpu", "gpu"].contains(&backend),
        "VI_IMPOSTOR_BAKER must be auto, cpu or gpu"
    );
    let scene = prepare(asset)?;
    let (min, max) = asset.bounds().context("empty GLB")?;
    let center = (min + max) * 0.5;
    let views = views(min, max, size);
    let (pixels, used) = if backend == "cpu" {
        (raster_cpu(&scene, center, &views, size), "cpu".into())
    } else {
        match gpu_raster(&scene, center, &views, size) {
            Ok(p) => (p, "gpu".into()),
            Err(e) if backend == "auto" => {
                eprintln!("impostor GPU unavailable: {e:#}; using CPU");
                (raster_cpu(&scene, center, &views, size), "cpu".into())
            }
            Err(e) => return Err(e),
        }
    };
    Ok((finish(asset, size, views, pixels)?, used))
}

/// Manifest is a simple RON list of GLB entries; outputs are embedded by the generated registry.
#[derive(serde::Deserialize)]
pub struct BakeEntry {
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub roots: Vec<String>,
    pub resolution: u32,
    #[serde(default)]
    pub policy: Option<ImpostorLodPolicy>,
}
pub fn bake_manifest(
    entries: &[BakeEntry],
    root: &Path,
    out: &Path,
    backend: &str,
) -> Result<String> {
    let mut registry =
        String::from("pub fn baked_impostor(name: &str) -> Option<&'static [u8]> { match name {\n");
    for e in entries {
        ensure!(
            e.name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "invalid bake entry name"
        );
        let path = root.join(&e.path);
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut model = ModelAsset::from_slice(&bytes)
            .with_context(|| format!("decoding {}", path.display()))?;
        if !e.roots.is_empty() {
            model.select_roots(&e.roots.iter().map(String::as_str).collect::<Vec<_>>())?;
        }
        let mut h = Sha256::new();
        h.update(model.content_hash());
        h.update(e.resolution.to_le_bytes());
        h.update(bincode::serialize(&e.policy)?);
        h.update(backend.as_bytes());
        h.update(include_bytes!("impostor_bake.rs"));
        h.update(include_bytes!("impostor_bake/gpu.rs"));
        h.update(include_bytes!("shaders/impostor_bake.wgsl"));
        h.update(FORMAT_VERSION.to_le_bytes());
        let hash = format!("{:x}", h.finalize());
        let target = out.join(format!("{}-{hash}.impostor", e.name));
        if !target.exists() {
            let (mut baked, used) = bake(&model, e.resolution, backend)
                .with_context(|| format!("baking {}", path.display()))?;
            baked.policy = e.policy.map(ImpostorLodPolicy::validated);
            let temporary = target.with_extension("tmp");
            std::fs::write(&temporary, baked.to_bytes()?)?;
            std::fs::rename(&temporary, &target)?;
            println!("cargo:warning=impostor {} baked with {used}", e.name);
        }
        registry.push_str(&format!(
            "{:?} => Some(include_bytes!({:?})),\n",
            e.name,
            target.to_string_lossy()
        ));
    }
    registry.push_str("_ => None, } }\n");
    Ok(registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn six_views_roundtrip_and_source_identity() {
        let model = ModelAsset::from_slice(include_bytes!("../../../assets/models/compressor.glb"))
            .unwrap();
        let (a, backend) = bake(&model, 256, "cpu").unwrap();
        assert_eq!(backend, "cpu");
        for (i, v) in a.views.iter().enumerate() {
            let [x, y, w, h] = v.rect;
            assert!((y..y + h).any(|py| (x..x + w)
                .any(
                    |px| a.mips[0].texels[i * 128 * 128 + (py * 128 + px) as usize].base[3] > 0.0
                )));
        }
        let data = a.to_bytes().unwrap();
        let mut model = model;
        model.attach_impostor(&data).unwrap();
        assert_eq!(model.impostor().unwrap().source_hash, model.content_hash());
    }
    #[test]
    fn invalid_inputs_and_animated_assets_are_rejected() {
        let animated =
            ModelAsset::from_slice(include_bytes!("../../../assets/models/animated_cube.glb"))
                .unwrap();
        assert!(bake(&animated, 256, "cpu").is_err());
        assert!(bake(&animated, 128, "cpu").is_err());
        assert!(bake(&animated, 256, "unknown").is_err());
    }
    #[test]
    fn mipmaps_do_not_mix_adjacent_view_materials() {
        let model = ModelAsset::colored_triangles(
            &[[-1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [0.0, 1.0, 0.0]],
            &[[1.0; 4]; 3],
            false,
        )
        .unwrap();
        let (min, max) = model.bounds().unwrap();
        let views = views(min, max, 1024);
        let mut pixels = vec![ImpostorTexel::default(); 1024 * 1024];
        for (i, view) in views.iter().enumerate() {
            let [x, y, w, h] = view.rect;
            for py in y..y + h {
                for px in x..x + w {
                    pixels[(py * 1024 + px) as usize] = ImpostorTexel {
                        base: [i as f32 / 8.0, 0.0, 0.0, 1.0],
                        normal_depth: [0.0, 0.0, 1.0, 0.0],
                        ..Default::default()
                    };
                }
            }
        }
        let atlas = finish(&model, 1024, views, pixels).unwrap();
        for mip in &atlas.mips {
            let n = (mip.size * mip.size) as usize;
            for i in 0..6 {
                for p in &mip.texels[i * n..(i + 1) * n] {
                    if p.base[3] > 0.0 {
                        assert!(
                            (p.base[0] - i as f32 / 8.0).abs() < 1e-6,
                            "mip {} mixed view {i}",
                            mip.size
                        );
                    }
                }
            }
        }
        assert_eq!(atlas.mips.last().unwrap().size, 1);
    }

    #[test]
    fn alpha_mask_keeps_holes_in_every_mip() {
        let asset = ModelAsset::colored_triangles(
            &[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            &[[1.0; 4]; 3],
            false,
        )
        .unwrap();
        let mut scene = prepare(&asset).unwrap();
        scene.materials[0].base[3] = 0.2;
        scene.materials[0].flags[1] = 1.0;
        let (min, max) = asset.bounds().unwrap();
        let views = views(min, max, 256);
        let pixels = raster_cpu(&scene, (min + max) * 0.5, &views, 256);
        assert!(pixels.iter().all(|p| p.base[3] == 0.0));
        let atlas = finish(&asset, 256, views, pixels).unwrap();
        assert!(atlas
            .mips
            .iter()
            .all(|m| m.texels.iter().all(|p| p.base[3] == 0.0)));
        scene.materials[0].flags[1] = 0.0;
        assert!(raster_cpu(&scene, (min + max) * 0.5, &views, 256)
            .iter()
            .any(|p| p.base[3] > 0.0));
    }
    #[test]
    fn texel_density_weights_geometry_and_small_high_resolution_decals() {
        let model = ModelAsset::colored_triangles(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[[1.0; 4]; 3],
            false,
        )
        .unwrap();
        let mut scene = prepare(&model).unwrap();
        for (v, uv) in scene
            .vertices
            .iter_mut()
            .zip([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        {
            v.uv0 = uv;
        }
        scene.materials[0].textures[0] = [0, 64, 64, 0];
        scene.materials[0].wraps[0][3] = 1;
        assert!((texture_density(&scene).0 - 64.0).abs() < 1e-4);
        let mut decal = scene.materials[0];
        decal.textures[0] = [0, 4096, 4096, 0];
        scene.materials.push(decal);
        let tiny: Vec<_> = scene
            .vertices
            .iter()
            .map(|v| {
                let mut v = *v;
                v.position = Vec3::from(v.position)
                    .mul_add(Vec3::splat(0.001), Vec3::ZERO)
                    .to_array();
                v.material = 1;
                v
            })
            .collect();
        scene.vertices.extend(tiny);
        let (d, f) = texture_density(&scene);
        assert!(
            d > 64.0 && d < 70.0,
            "tiny decal dominated model density: {d}"
        );
        assert_eq!(f, 1.0);
    }
    #[test]
    fn thin_coverage_and_foreground_depth_survive_to_one_pixel() {
        let asset = ModelAsset::colored_triangles(
            &[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            &[[1.0; 4]; 3],
            false,
        )
        .unwrap();
        let (min, max) = asset.bounds().unwrap();
        let views = views(min, max, 256);
        let mut pixels = vec![ImpostorTexel::default(); 256 * 256];
        for view in views {
            let [x, y, w, h] = view.rect;
            for py in y..y + h {
                let px = x + w / 2;
                pixels[(py * 256 + px) as usize] = ImpostorTexel {
                    base: [0.8, 0.2, 0.1, 1.0],
                    normal_depth: [0.0, 0.0, 1.0, 7.0],
                    ..Default::default()
                };
            }
        }
        let asset = finish(&asset, 256, views, pixels).unwrap();
        for mip in &asset.mips {
            let n = (mip.size * mip.size) as usize;
            for view in 0..6 {
                assert!(
                    mip.texels[view * n..(view + 1) * n]
                        .iter()
                        .any(|p| p.base[3] >= 0.25),
                    "thin view {view} vanished in mip {}",
                    mip.size
                );
                for p in &mip.texels[view * n..(view + 1) * n] {
                    if p.base[3] > 0.0 {
                        assert_eq!(p.normal_depth[3], 7.0);
                    }
                }
            }
        }
    }
    #[test]
    fn sampler_wrap_and_linear_color_are_consistent() {
        assert_eq!(wrap(-1, 4, 0), 3);
        assert_eq!(wrap(-1, 4, 1), 0);
        assert_eq!(wrap(-1, 4, 2), 0);
        assert_eq!(wrap(4, 4, 2), 3);
        assert!((linear(0.5) - 0.21404114).abs() < 1e-6);
    }
    #[test]
    fn automatic_backend_falls_back_without_a_gpu() {
        let model = ModelAsset::from_slice(include_bytes!("../../../assets/models/compressor.glb"))
            .unwrap();
        let (asset, backend) = bake_using(&model, 256, "auto", |_, _, _, _| {
            anyhow::bail!("no adapter")
        })
        .unwrap();
        assert_eq!(backend, "cpu");
        assert_eq!(asset.mips[0].size, 128);
        assert!(bake_using(&model, 256, "gpu", |_, _, _, _| anyhow::bail!("no adapter")).is_err());
        let (_, backend) = bake_using(&model, 256, "cpu", |_, _, _, _| {
            panic!("CPU mode requested a GPU")
        })
        .unwrap();
        assert_eq!(backend, "cpu");
    }
    #[test]
    fn cache_reuses_outputs_and_invalidates_changed_glb() {
        let root = std::env::temp_dir().join("voxel-industry").join(format!(
            "impostor-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let out = root.join("out");
        std::fs::create_dir(&out).unwrap();
        let source = root.join("model.glb");
        std::fs::write(
            &source,
            include_bytes!("../../../assets/models/compressor.glb"),
        )
        .unwrap();
        let mut entries = [BakeEntry {
            name: "model".into(),
            path: "model.glb".into(),
            roots: Vec::new(),
            resolution: 256,
            policy: None,
        }];
        let first = bake_manifest(&entries, &root, &out, "cpu").unwrap();
        assert_eq!(first, bake_manifest(&entries, &root, &out, "cpu").unwrap());
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1);
        std::fs::write(&source, include_bytes!("../../../assets/models/rocket.glb")).unwrap();
        let changed = bake_manifest(&entries, &root, &out, "cpu").unwrap();
        assert_ne!(first, changed);
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 2);
        let override_policy = ImpostorLodPolicy {
            bias: 2.0,
            ..Default::default()
        };
        entries[0].policy = Some(override_policy);
        let overridden = bake_manifest(&entries, &root, &out, "cpu").unwrap();
        assert_ne!(changed, overridden);
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 3);
        assert!(std::fs::read_dir(&out).unwrap().any(|entry| {
            let data = std::fs::read(entry.unwrap().path()).unwrap();
            ImpostorAsset::from_bytes(&data).unwrap().policy == Some(override_policy)
        }));
        assert!(root
            .canonicalize()
            .unwrap()
            .starts_with(std::env::temp_dir().canonicalize().unwrap()));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires a native GPU; compares build-time CPU/GPU surface maps"]
    fn gpu_cpu_bake_agree() {
        for (name, bytes) in [
            (
                "compressor",
                include_bytes!("../../../assets/models/compressor.glb").as_slice(),
            ),
            (
                "textured fixture",
                include_bytes!("../../../assets/models/animated_cube.glb").as_slice(),
            ),
        ] {
            let mut model = ModelAsset::from_slice(bytes).unwrap();
            model.animations.clear();
            let (cpu, _) = bake(&model, 256, "cpu").unwrap();
            let (gpu, used) = bake(&model, 256, "gpu").unwrap();
            assert_eq!(used, "gpu");
            let (mut shared, mut coverage, mut color, mut normal, mut depth, mut material) =
                (0usize, 0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (a, b) in cpu.mips[0].texels.iter().zip(&gpu.mips[0].texels) {
                if (a.base[3] > 0.5) != (b.base[3] > 0.5) {
                    coverage += 1;
                }
                if a.base[3] > 0.5 && b.base[3] > 0.5 {
                    shared += 1;
                    for k in 0..3 {
                        color += (a.base[k] - b.base[k]).abs() as f64;
                        normal += (a.normal_depth[k] - b.normal_depth[k]).abs() as f64;
                        material += (a.material[k] - b.material[k]).abs() as f64;
                    }
                    depth += (a.normal_depth[3] - b.normal_depth[3]).abs() as f64;
                }
            }
            let samples = (shared * 3) as f64;
            println!("{name} CPU/GPU: shared={shared} coverage_diff={coverage} mean_color={} mean_normal={} mean_material={} mean_depth={}",color/samples,normal/samples,material/samples,depth/shared as f64);
            assert!(shared > 1000);
            assert!(coverage < shared / 20 + 8);
            assert!(color / samples < 0.02);
            assert!(normal / samples < 0.02);
            assert!(material / samples < 0.02);
            assert!(
                depth / (shared as f64) < (cpu.bounds_max - cpu.bounds_min).length() as f64 * 0.002
            );
        }
    }
}

#[cfg(test)]
mod tests_gpu;
