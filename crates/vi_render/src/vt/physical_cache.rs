//! Physical page cache: fixed slots in one atlas per layer, with LRU eviction.
//!
//! Every layer of a stack lives at the same slot of its own atlas, so one page table entry serves
//! all PBR maps. Atlases carry `ATLAS_MIPS` hardware mips used only below the mip tail.
use super::{PhysicalPageId, ATLAS_MIPS, COMPRESSED_MIPS, LAYERS, LAYER_SRGB, SLOT_TEXELS};
use std::collections::BTreeSet;

/// Who occupies a slot: a registration and the absolute page table entry of its page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotOwner {
    pub registration: u64,
    pub entry: u32,
}

/// Slot bookkeeping, independent of the GPU so it can be tested directly.
pub(crate) struct PhysicalCache {
    owners: Vec<Option<SlotOwner>>,
    pinned: Vec<bool>,
    stamps: Vec<u64>,
    /// Unpinned occupied slots ordered by last use.
    lru: BTreeSet<(u64, u32)>,
    free: Vec<u32>,
}

impl PhysicalCache {
    pub fn new(capacity: u32) -> Self {
        Self {
            owners: vec![None; capacity as usize],
            pinned: vec![false; capacity as usize],
            stamps: vec![0; capacity as usize],
            lru: BTreeSet::new(),
            free: (0..capacity).rev().collect(),
        }
    }

    pub fn capacity(&self) -> u32 {
        self.owners.len() as u32
    }

    pub fn occupied(&self) -> u32 {
        self.capacity() - self.free.len() as u32
    }

    pub fn pinned(&self) -> u32 {
        self.pinned.iter().filter(|&&p| p).count() as u32
    }

    /// Slots `allocate` could hand out now: free ones plus unpinned pages unused since `protect_from`.
    pub fn available(&self, protect_from: u64) -> u32 {
        self.free.len() as u32 + self.lru.range(..(protect_from, 0)).count() as u32
    }

    #[cfg(test)]
    pub fn owner(&self, slot: PhysicalPageId) -> Option<SlotOwner> {
        self.owners[slot.0 as usize]
    }

    /// A free slot, else the least recently used unpinned one not used since `protect_from`.
    /// Protection keeps pages of the frames still in flight; wgpu orders queue writes after
    /// submitted work, so this only avoids thrashing, not data races. Returns the evicted owner.
    pub fn allocate(&mut self, owner: SlotOwner, pinned: bool, frame: u64, protect_from: u64) -> Option<(PhysicalPageId, Option<SlotOwner>)> {
        let (slot, evicted) = if let Some(slot) = self.free.pop() {
            (slot, None)
        } else {
            let &(stamp, slot) = self.lru.first()?;
            if stamp >= protect_from {
                return None;
            }
            self.lru.remove(&(stamp, slot));
            (slot, self.owners[slot as usize])
        };
        self.owners[slot as usize] = Some(owner);
        self.pinned[slot as usize] = pinned;
        self.stamps[slot as usize] = frame;
        if !pinned {
            self.lru.insert((frame, slot));
        }
        Some((PhysicalPageId(slot), evicted))
    }

    pub fn touch(&mut self, slot: PhysicalPageId, frame: u64) {
        let i = slot.0 as usize;
        if self.owners[i].is_none() || self.pinned[i] || self.stamps[i] >= frame {
            return;
        }
        self.lru.remove(&(self.stamps[i], slot.0));
        self.stamps[i] = frame;
        self.lru.insert((frame, slot.0));
    }

    pub fn release(&mut self, slot: PhysicalPageId) {
        let i = slot.0 as usize;
        if self.owners[i].take().is_some() {
            if !self.pinned[i] {
                self.lru.remove(&(self.stamps[i], slot.0));
            }
            self.pinned[i] = false;
            self.free.push(slot.0);
        }
    }
}

/// Atlas side in slots for a VRAM budget, clamped to the device texture size.
pub(crate) fn side_for_budget(budget_bytes: u64, max_texture: u32, compressed: bool) -> u32 {
    let side = ((budget_bytes / atlas_bytes(1, compressed)) as f64).sqrt() as u32;
    side.clamp(2, (max_texture / SLOT_TEXELS).max(2))
}

pub(crate) fn mip_count(compressed: bool) -> u32 {
    if compressed { COMPRESSED_MIPS } else { ATLAS_MIPS }
}

/// Bytes of all layer atlases with mips for a `side × side` slot grid.
pub(crate) fn atlas_bytes(side: u32, compressed: bool) -> u64 {
    let texels = (side * SLOT_TEXELS) as u64;
    // BC7 stores one byte per texel.
    (0..mip_count(compressed)).map(|m| (texels >> m).pow(2) * if compressed { 1 } else { 4 }).sum::<u64>() * LAYERS as u64
}

/// GPU atlases, one per PBR layer; base color and emission are sRGB so filtering is linear-light.
pub(crate) struct PhysicalAtlas {
    pub side: u32,
    compressed: bool,
    textures: Vec<wgpu::Texture>,
    pub views: Vec<wgpu::TextureView>,
}

impl PhysicalAtlas {
    pub fn new(device: &wgpu::Device, side: u32, compressed: bool) -> Self {
        let textures: Vec<_> = (0..LAYERS)
            .map(|layer| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("SVT physical atlas"),
                    size: wgpu::Extent3d { width: side * SLOT_TEXELS, height: side * SLOT_TEXELS, depth_or_array_layers: 1 },
                    mip_level_count: mip_count(compressed),
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: match (compressed, LAYER_SRGB[layer]) {
                        (true, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
                        (true, false) => wgpu::TextureFormat::Bc7RgbaUnorm,
                        (false, true) => wgpu::TextureFormat::Rgba8UnormSrgb,
                        (false, false) => wgpu::TextureFormat::Rgba8Unorm,
                    },
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                })
            })
            .collect();
        let views = textures.iter().map(|t| t.create_view(&Default::default())).collect();
        Self { side, compressed, textures, views }
    }

    /// Writes one layer of a page with its hardware mips into `slot`.
    pub fn upload(&self, queue: &wgpu::Queue, slot: PhysicalPageId, layer: usize, mips: &[Vec<u8>]) {
        let (sx, sy) = (slot.0 % self.side * SLOT_TEXELS, slot.0 / self.side * SLOT_TEXELS);
        for (mip, data) in mips.iter().enumerate() {
            let size = SLOT_TEXELS >> mip;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.textures[layer],
                    mip_level: mip as u32,
                    origin: wgpu::Origin3d { x: sx >> mip, y: sy >> mip, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(if self.compressed { size / 4 * 16 } else { size * 4 }),
                    rows_per_image: Some(if self.compressed { size / 4 } else { size }),
                },
                wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            );
            crate::renderer::note_upload(data.len());
        }
    }
}
