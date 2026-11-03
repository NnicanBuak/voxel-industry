//! Offline texture baker: material textures → full mip pyramid → bordered `PAGE_TEXELS²` pages →
//! `.vtpack` + `.vtmeta`. Runs while preparing assets (`vt-bake`), never at game start.
//!
//! Each layer is processed on its own (one mip level in memory at a time), so an 8K texture needs
//! a few hundred MiB rather than the whole stack's pyramid.
use super::asset::{mip_size, udim_cell, PageFormat, PageRecord, VtLevelMeta, VtMeta, VtStackMeta, VtTileMeta, META_VERSION, PACK_HEADER_BYTES, PACK_MAGIC};
use super::{LAYERS, PAGE_BORDER, PAGE_TEXELS, SLOT_TEXELS};
use crate::model::ModelAsset;
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    io::{Seek, SeekFrom, Write},
    path::Path,
    sync::OnceLock,
};

/// How a layer is filtered when building mips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerKind {
    /// sRGB color with linear alpha; averaged in linear light.
    Color,
    /// Data maps (metallic/roughness, occlusion).
    Linear,
    /// Tangent-space normals; averaged as vectors and renormalized.
    Normal,
}

/// Base color, metallic/roughness, normal, occlusion, emission.
pub(crate) const LAYER_KINDS: [LayerKind; LAYERS] = [LayerKind::Color, LayerKind::Linear, LayerKind::Normal, LayerKind::Linear, LayerKind::Color];

/// Straight RGBA8 image.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Source maps of one UDIM tile. Layers of one tile may differ in size: smaller ones are
/// upscaled to the largest so that all layers share one page grid.
pub struct TileSource {
    pub udim: u32,
    pub layers: [Option<LayerImage>; LAYERS],
}

/// Source of one texture stack (one material and its UDIM tiles).
pub struct StackSource {
    pub material: u32,
    pub uv_set: u8,
    pub repeat: bool,
    pub tiles: Vec<TileSource>,
}

#[derive(Clone, Copy, Debug)]
pub struct BakeOptions {
    pub zstd_level: i32,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self { zstd_level: 3 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BakeReport {
    pub stacks: usize,
    pub tiles: usize,
    /// Stored page layers.
    pub pages: usize,
    /// Uncompressed page bytes, borders included.
    pub raw_bytes: u64,
    pub pack_bytes: u64,
}

/// Bakes `asset` into `meta_path` (`.vtmeta`) and the `.vtpack` beside it.
pub fn bake_model(asset: &ModelAsset, meta_path: &Path, options: BakeOptions) -> Result<BakeReport> {
    let sources = stack_sources(asset)?;
    ensure!(!sources.is_empty(), "model has no textured opaque or masked materials to virtualize");
    if let Some(dir) = meta_path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let pack_path = meta_path.with_extension("vtpack");
    let file = std::fs::File::create(&pack_path).with_context(|| format!("creating {}", pack_path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    let (meta, report) = bake_stacks(&sources, asset.content_hash(), &mut writer, options)?;
    writer.flush()?;
    std::fs::write(meta_path, bincode::serialize(&meta)?).with_context(|| format!("writing {}", meta_path.display()))?;
    Ok(report)
}

/// Material stacks worth virtualizing. `BLEND` materials keep regular textures for now.
pub fn stack_sources(asset: &ModelAsset) -> Result<Vec<StackSource>> {
    ensure!(asset.vt.is_none(), "bake from a model loaded without virtual textures");
    let materials: Vec<_> = asset.document.materials().collect();
    // Base material → UDIM tile → material holding that tile's maps.
    let mut stacks: BTreeMap<usize, BTreeMap<u32, usize>> = BTreeMap::new();
    for p in asset.meshes.iter().flatten() {
        match p.udim_source {
            Some(source) => {
                let source = &asset.udim_sources[source];
                stacks.entry(source.primitive.material).or_default().extend(source.tiles.iter().copied());
            }
            None => {
                stacks.entry(p.material).or_default().insert(1001, p.material);
            }
        }
    }
    let mut out = Vec::new();
    for (base, tiles) in stacks {
        let Some(material) = materials.get(base) else { continue };
        if material.alpha_mode() == gltf::material::AlphaMode::Blend {
            log::info!("material {base} uses BLEND; keeping regular textures");
            continue;
        }
        let maps = layer_textures(material);
        let Some(first) = maps.iter().flatten().next() else { continue };
        let uv_set = first.1;
        if maps.iter().flatten().any(|m| m.1 != uv_set) || uv_set > 1 {
            log::warn!("material {base} samples maps with different UV sets; keeping regular textures");
            continue;
        }
        let sampler = first.0.sampler();
        let repeat = tiles.len() == 1
            && sampler.wrap_s() == gltf::texture::WrappingMode::Repeat
            && sampler.wrap_t() == gltf::texture::WrappingMode::Repeat;
        let mut tile_sources = Vec::new();
        for (udim, tile_material) in tiles {
            let mut layers: [Option<LayerImage>; LAYERS] = Default::default();
            let tile_maps = materials.get(tile_material).map(layer_textures).unwrap_or_default();
            for (layer, map) in tile_maps.iter().enumerate() {
                if let Some((texture, _)) = map {
                    let (width, height, rgba) = crate::model_gpu::rgba8(&asset.images[texture.source().index()])?;
                    layers[layer] = Some(LayerImage { width, height, rgba });
                }
            }
            if layers.iter().any(Option::is_some) {
                tile_sources.push(TileSource { udim, layers });
            }
        }
        if !tile_sources.is_empty() {
            out.push(StackSource { material: base as u32, uv_set: uv_set as u8, repeat, tiles: tile_sources });
        }
    }
    Ok(out)
}

fn layer_textures<'a>(m: &gltf::Material<'a>) -> [Option<(gltf::Texture<'a>, u32)>; LAYERS] {
    let pbr = m.pbr_metallic_roughness();
    [
        pbr.base_color_texture().map(|t| (t.texture(), t.tex_coord())),
        pbr.metallic_roughness_texture().map(|t| (t.texture(), t.tex_coord())),
        m.normal_texture().map(|t| (t.texture(), t.tex_coord())),
        m.occlusion_texture().map(|t| (t.texture(), t.tex_coord())),
        m.emissive_texture().map(|t| (t.texture(), t.tex_coord())),
    ]
}

/// Writes the pack to `out` and returns its index. Records are written in level order, so the
/// pinned tail of every tile sits at the end of its layer.
pub fn bake_stacks<W: Write + Seek>(sources: &[StackSource], source_hash: [u8; 32], out: &mut W, options: BakeOptions) -> Result<(VtMeta, BakeReport)> {
    use sha2::{Digest, Sha256};
    out.write_all(PACK_MAGIC)?;
    out.write_all(&0u64.to_le_bytes())?;
    let mut offset = PACK_HEADER_BYTES;
    let mut hash = Sha256::new();
    let mut report = BakeReport { stacks: sources.len(), ..Default::default() };
    let mut stacks = Vec::with_capacity(sources.len());
    for source in sources {
        ensure!(!source.tiles.is_empty(), "stack without tiles");
        let mut layers = 0u8;
        let (mut cols, mut rows) = (1u32, 1u32);
        let mut tiles = Vec::with_capacity(source.tiles.len());
        for tile in &source.tiles {
            let (col, row) = udim_cell(tile.udim).with_context(|| format!("invalid UDIM tile {}", tile.udim))?;
            ensure!(source.tiles.iter().filter(|t| t.udim == tile.udim).count() == 1, "duplicate UDIM tile {}", tile.udim);
            (cols, rows) = (cols.max(col + 1), rows.max(row + 1));
            let present: Vec<_> = tile.layers.iter().flatten().collect();
            ensure!(!present.is_empty(), "UDIM tile {} has no maps", tile.udim);
            for image in &present {
                ensure!(image.width > 0 && image.height > 0 && image.rgba.len() == image.width as usize * image.height as usize * 4,
                    "invalid layer image");
            }
            let width = present.iter().map(|i| i.width).max().unwrap();
            let height = present.iter().map(|i| i.height).max().unwrap();
            let level_count = level_count(width, height);
            let mut levels: Vec<VtLevelMeta> = (0..level_count)
                .map(|level| {
                    let (px, py) = (mip_size(width, level).div_ceil(PAGE_TEXELS), mip_size(height, level).div_ceil(PAGE_TEXELS));
                    VtLevelMeta { pages_x: px, pages_y: py, records: vec![PageRecord::default(); (px * py) as usize * LAYERS] }
                })
                .collect();
            let repeat = source.repeat && source.tiles.len() == 1;
            for (layer, image) in tile.layers.iter().enumerate() {
                let Some(image) = image else { continue };
                layers |= 1 << layer;
                let mut current = if (image.width, image.height) == (width, height) { image.clone() } else { resize(image, width, height) };
                for level in 0..level_count {
                    let meta = &mut levels[level as usize];
                    let pages: Vec<(u32, u32)> = (0..meta.pages_y).flat_map(|y| (0..meta.pages_x).map(move |x| (x, y))).collect();
                    let packed: Vec<Vec<u8>> = pages
                        .par_iter()
                        .map(|&(x, y)| zstd::encode_all(extract_page(&current, x, y, repeat).as_slice(), options.zstd_level))
                        .collect::<std::io::Result<_>>()?;
                    for ((x, y), bytes) in pages.into_iter().zip(packed) {
                        out.write_all(&bytes)?;
                        hash.update(&bytes);
                        meta.records[((y * meta.pages_x + x) as usize) * LAYERS + layer] = PageRecord { offset, len: bytes.len() as u32 };
                        offset += bytes.len() as u64;
                        report.pages += 1;
                        report.raw_bytes += super::SLOT_BYTES as u64;
                    }
                    if level + 1 < level_count {
                        current = downsample(LAYER_KINDS[layer], &current);
                    }
                }
            }
            tiles.push(VtTileMeta { udim: tile.udim, width, height, levels });
            report.tiles += 1;
        }
        stacks.push(VtStackMeta {
            material: source.material,
            uv_set: source.uv_set,
            layers,
            repeat: source.repeat && source.tiles.len() == 1,
            cols: cols as u8,
            rows: rows as u8,
            tiles,
        });
    }
    let pack_id = u64::from_le_bytes(hash.finalize()[..8].try_into().unwrap());
    out.seek(SeekFrom::Start(PACK_MAGIC.len() as u64))?;
    out.write_all(&pack_id.to_le_bytes())?;
    out.seek(SeekFrom::Start(offset))?;
    report.pack_bytes = offset;
    let meta = VtMeta {
        version: META_VERSION,
        source_hash,
        pack_id,
        pack_len: offset,
        page_texels: PAGE_TEXELS,
        border: PAGE_BORDER,
        format: PageFormat::Rgba8Zstd,
        stacks,
    };
    meta.validate()?;
    Ok((meta, report))
}

/// Levels down to and including the first one that fits a single page (the mip tail).
pub(crate) fn level_count(width: u32, height: u32) -> u32 {
    let mut level = 0;
    while mip_size(width, level) > PAGE_TEXELS || mip_size(height, level) > PAGE_TEXELS {
        level += 1;
    }
    level + 1
}

/// Page `(x, y)` with its border, addressed like the sampler would: wrapped for repeating
/// textures, clamped otherwise (also at UDIM tile edges).
pub(crate) fn extract_page(image: &LayerImage, x: u32, y: u32, repeat: bool) -> Vec<u8> {
    let address = |v: i64, size: u32| -> usize {
        if repeat { v.rem_euclid(size as i64) as usize } else { v.clamp(0, size as i64 - 1) as usize }
    };
    let mut page = vec![0u8; super::SLOT_BYTES];
    let origin = |p: u32| p as i64 * PAGE_TEXELS as i64 - PAGE_BORDER as i64;
    for j in 0..SLOT_TEXELS as usize {
        let sy = address(origin(y) + j as i64, image.height);
        let row = &image.rgba[sy * image.width as usize * 4..][..image.width as usize * 4];
        for i in 0..SLOT_TEXELS as usize {
            let sx = address(origin(x) + i as i64, image.width);
            page[(j * SLOT_TEXELS as usize + i) * 4..][..4].copy_from_slice(&row[sx * 4..sx * 4 + 4]);
        }
    }
    page
}

fn srgb_to_linear() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        })
    })
}

fn linear_to_srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let c = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (c * 255.0).round() as u8
}

/// Next mip level with a 2×2 box filter; odd edges reuse the last texel.
pub(crate) fn downsample(kind: LayerKind, src: &LayerImage) -> LayerImage {
    let (w, h) = ((src.width / 2).max(1), (src.height / 2).max(1));
    let lut = srgb_to_linear();
    let mut rgba = vec![0u8; w as usize * h as usize * 4];
    rgba.par_chunks_mut(w as usize * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w as usize {
            let mut acc = [0f32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let sx = (x * 2 + dx).min(src.width as usize - 1);
                let sy = (y * 2 + dy).min(src.height as usize - 1);
                let p = &src.rgba[(sy * src.width as usize + sx) * 4..][..4];
                for c in 0..4 {
                    let v = p[c] as f32 / 255.0;
                    acc[c] += match (kind, c) {
                        (LayerKind::Color, 0..=2) => lut[p[c] as usize],
                        (LayerKind::Normal, 0..=2) => v * 2.0 - 1.0,
                        _ => v,
                    };
                }
            }
            let acc = acc.map(|v| v * 0.25);
            let out = &mut row[x * 4..x * 4 + 4];
            match kind {
                LayerKind::Color => {
                    for c in 0..3 {
                        out[c] = linear_to_srgb(acc[c]);
                    }
                }
                LayerKind::Linear => {
                    for c in 0..3 {
                        out[c] = (acc[c] * 255.0).round() as u8;
                    }
                }
                LayerKind::Normal => {
                    let n = glam::Vec3::new(acc[0], acc[1], acc[2]).normalize_or(glam::Vec3::Z);
                    for c in 0..3 {
                        out[c] = ((n[c] * 0.5 + 0.5) * 255.0).round() as u8;
                    }
                }
            }
            out[3] = (acc[3] * 255.0).round() as u8;
        }
    });
    LayerImage { width: w, height: h, rgba }
}

/// Bilinear resize of a smaller layer to the tile's page grid.
fn resize(src: &LayerImage, width: u32, height: u32) -> LayerImage {
    let mut rgba = vec![0u8; width as usize * height as usize * 4];
    let texel = |x: usize, y: usize, c: usize| src.rgba[(y * src.width as usize + x) * 4 + c] as f32;
    rgba.par_chunks_mut(width as usize * 4).enumerate().for_each(|(y, row)| {
        let fy = ((y as f32 + 0.5) * src.height as f32 / height as f32 - 0.5).clamp(0.0, src.height as f32 - 1.0);
        let (y0, ty) = (fy.floor() as usize, fy.fract());
        let y1 = (y0 + 1).min(src.height as usize - 1);
        for x in 0..width as usize {
            let fx = ((x as f32 + 0.5) * src.width as f32 / width as f32 - 0.5).clamp(0.0, src.width as f32 - 1.0);
            let (x0, tx) = (fx.floor() as usize, fx.fract());
            let x1 = (x0 + 1).min(src.width as usize - 1);
            for c in 0..4 {
                let top = texel(x0, y0, c) * (1.0 - tx) + texel(x1, y0, c) * tx;
                let bottom = texel(x0, y1, c) * (1.0 - tx) + texel(x1, y1, c) * tx;
                row[x * 4 + c] = (top * (1.0 - ty) + bottom * ty).round() as u8;
            }
        }
    });
    LayerImage { width, height, rgba }
}

/// Hardware mips of one decoded page for the physical atlas (`SLOT_TEXELS`, /2, /4).
pub(crate) fn page_mips(kind: LayerKind, page: Vec<u8>) -> [Vec<u8>; super::ATLAS_MIPS as usize] {
    let level0 = LayerImage { width: SLOT_TEXELS, height: SLOT_TEXELS, rgba: page };
    let level1 = downsample(kind, &level0);
    let level2 = downsample(kind, &level1);
    [level0.rgba, level1.rgba, level2.rgba]
}

// Atlas mips address slots at SLOT_TEXELS >> mip; the border must survive two halvings.
const _: () = assert!(SLOT_TEXELS % 4 == 0 && PAGE_BORDER >= 4);
