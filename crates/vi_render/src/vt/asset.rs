//! On-disk virtual texture packs: a small `.vtmeta` index (bincode) beside a `.vtpack` holding
//! independently compressed pages, so the streamer can read any single page with one seek.
use super::{LAYERS, PAGE_BORDER, PAGE_TEXELS, SLOT_BYTES};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
};

/// Bumped whenever the meta or pack layout changes; older packs must be re-baked.
pub const META_VERSION: u32 = 1;
/// First bytes of every `.vtpack`, followed by the little-endian `pack_id`.
pub(crate) const PACK_MAGIC: &[u8; 8] = b"VIVTPK01";
pub(crate) const PACK_HEADER_BYTES: u64 = 16;

/// Byte range of one compressed layer of one page inside the pack. `len == 0`: layer absent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageRecord {
    pub offset: u64,
    pub len: u32,
}

/// Payload encoding of a page. GPU block compression (BC7/BC5) is not implemented yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageFormat {
    /// `SLOT_TEXELS²` RGBA8 texels including the border, zstd-compressed per layer.
    Rgba8Zstd,
}

/// One mip level of a UDIM tile, split into `pages_x × pages_y` pages of `PAGE_TEXELS²`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VtLevelMeta {
    pub pages_x: u32,
    pub pages_y: u32,
    /// Page-major: `(y * pages_x + x) * LAYERS + layer`.
    pub records: Vec<PageRecord>,
}

/// One UDIM tile; tiles of a stack may have different resolutions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VtTileMeta {
    /// Standard UDIM number: 1001 + column + 10 × row.
    pub udim: u32,
    /// Mip 0 size in texels.
    pub width: u32,
    pub height: u32,
    /// Finest first; the last level fits one page and is the pinned mip tail.
    pub levels: Vec<VtLevelMeta>,
}

/// Texture stack: the PBR maps of one material (and its UDIM tile materials) sharing one UV
/// layout, page table and feedback request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VtStackMeta {
    /// glTF material index of the base (tile 1001) material.
    pub material: u32,
    pub uv_set: u8,
    /// Bit per layer: base color, metallic/roughness, normal, occlusion, emission.
    pub layers: u8,
    /// Single-tile stacks may repeat; UDIM grids always clamp at tile edges.
    pub repeat: bool,
    pub cols: u8,
    pub rows: u8,
    pub tiles: Vec<VtTileMeta>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VtMeta {
    pub version: u32,
    /// `ModelAsset::content_hash` of the source model; a stale pack is rejected.
    pub source_hash: [u8; 32],
    /// Also stored in the pack header, binding the two files together.
    pub pack_id: u64,
    pub pack_len: u64,
    pub page_texels: u32,
    pub border: u32,
    pub format: PageFormat,
    pub stacks: Vec<VtStackMeta>,
}

impl VtMeta {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.version == META_VERSION, "virtual texture meta version {} (expected {META_VERSION}); re-bake", self.version);
        ensure!(self.page_texels == PAGE_TEXELS && self.border == PAGE_BORDER, "unsupported virtual texture page geometry");
        for stack in &self.stacks {
            ensure!(!stack.tiles.is_empty() && stack.layers != 0 && stack.uv_set <= 1, "invalid virtual texture stack");
            ensure!((1..=10).contains(&stack.cols) && stack.rows >= 1, "invalid UDIM grid");
            for tile in &stack.tiles {
                let (col, row) = udim_cell(tile.udim).context("invalid UDIM number")?;
                ensure!(col < stack.cols as u32 && row < stack.rows as u32, "UDIM tile outside grid");
                ensure!(tile.width > 0 && tile.height > 0 && !tile.levels.is_empty() && tile.levels.len() <= 24, "invalid tile size");
                for (level, meta) in tile.levels.iter().enumerate() {
                    let (w, h) = (mip_size(tile.width, level as u32), mip_size(tile.height, level as u32));
                    ensure!(meta.pages_x == w.div_ceil(PAGE_TEXELS) && meta.pages_y == h.div_ceil(PAGE_TEXELS), "page grid mismatch");
                    ensure!(meta.records.len() == (meta.pages_x * meta.pages_y) as usize * LAYERS, "page record count mismatch");
                    ensure!(meta.records.iter().all(|r| r.offset.saturating_add(r.len as u64) <= self.pack_len), "page record outside pack");
                }
                ensure!(tile.levels.last().is_some_and(|l| l.pages_x == 1 && l.pages_y == 1), "mip tail must be one page");
            }
        }
        Ok(())
    }
}

/// Mip `level` extent of a texture `size` texels wide, as in GPU mip chains.
pub fn mip_size(size: u32, level: u32) -> u32 {
    (size >> level.min(31)).max(1)
}

/// `(column, row)` of a UDIM number, or `None` outside 1001..=1999 / ten columns.
pub fn udim_cell(udim: u32) -> Option<(u32, u32)> {
    let offset = udim.checked_sub(1001)?;
    (offset < 1000).then_some((offset % 10, offset / 10))
}

/// Pack file shared by every registration of the same asset.
#[derive(Debug)]
pub(crate) struct PackFile {
    pub path: PathBuf,
    pub id: u64,
}

/// Virtual textures of one model: the index, its pack, and the pinned mip tails.
pub struct VirtualTextureSet {
    pub(crate) meta: VtMeta,
    pub(crate) pack: Arc<PackFile>,
    /// Decompressed tail pages `[stack][tile][layer]`; empty for absent layers. Loaded once with
    /// the asset so registering never waits for the disk inside a frame.
    pub(crate) tails: Vec<Vec<[Vec<u8>; LAYERS]>>,
}

impl VirtualTextureSet {
    /// Opens `<name>.vtmeta` and the `<name>.vtpack` beside it.
    pub fn open(meta_path: impl AsRef<Path>) -> Result<Self> {
        let meta_path = meta_path.as_ref();
        let bytes = std::fs::read(meta_path).with_context(|| format!("reading {}", meta_path.display()))?;
        let meta: VtMeta = bincode::deserialize(&bytes).with_context(|| format!("decoding {}", meta_path.display()))?;
        Self::from_meta(meta, meta_path.with_extension("vtpack"))
    }

    pub(crate) fn from_meta(meta: VtMeta, pack_path: PathBuf) -> Result<Self> {
        meta.validate()?;
        let mut file = File::open(&pack_path).with_context(|| format!("opening {}", pack_path.display()))?;
        let mut header = [0u8; PACK_HEADER_BYTES as usize];
        file.read_exact(&mut header).context("reading virtual texture pack header")?;
        ensure!(&header[..8] == PACK_MAGIC, "{} is not a virtual texture pack", pack_path.display());
        let id = u64::from_le_bytes(header[8..].try_into().unwrap());
        ensure!(id == meta.pack_id, "virtual texture pack {} does not match its meta; re-bake", pack_path.display());
        ensure!(file.metadata()?.len() == meta.pack_len, "virtual texture pack {} is truncated", pack_path.display());
        let mut tails = Vec::with_capacity(meta.stacks.len());
        for stack in &meta.stacks {
            let mut tiles = Vec::with_capacity(stack.tiles.len());
            for tile in &stack.tiles {
                let tail = tile.levels.last().unwrap();
                let mut layers: [Vec<u8>; LAYERS] = Default::default();
                for (layer, record) in tail.records.iter().enumerate() {
                    if record.len > 0 {
                        layers[layer] = read_record(&mut file, *record)?;
                    }
                }
                tiles.push(layers);
            }
            tails.push(tiles);
        }
        Ok(Self { meta, pack: Arc::new(PackFile { path: pack_path, id }), tails })
    }

    pub fn meta(&self) -> &VtMeta {
        &self.meta
    }

    /// Stack virtualizing glTF material `material`, if any.
    pub fn stack_for_material(&self, material: usize) -> Option<usize> {
        self.meta.stacks.iter().position(|s| s.material as usize == material)
    }
}

/// Reads and decompresses one page layer: `SLOT_TEXELS²` RGBA8 texels.
pub(crate) fn read_record(file: &mut File, record: PageRecord) -> Result<Vec<u8>> {
    let mut packed = vec![0; record.len as usize];
    file.seek(SeekFrom::Start(record.offset))?;
    file.read_exact(&mut packed).context("reading virtual texture page")?;
    let page = zstd::decode_all(packed.as_slice()).context("decompressing virtual texture page")?;
    ensure!(page.len() == SLOT_BYTES, "virtual texture page has {} bytes", page.len());
    Ok(page)
}
