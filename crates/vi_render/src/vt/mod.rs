//! Streaming virtual texturing (SVT) for polygonal glTF models.
//!
//! Textures of a material are baked offline into bordered pages (`baker`), the GPU keeps a fixed
//! budget of them in per-layer atlases (`physical_cache`), and a page table maps virtual pages to
//! slots (`page_table`). A reduced-resolution feedback pass reports wanted pages (`feedback`);
//! worker threads load them (`streamer`). Missing pages fall back to the nearest resident mip.
//!
//! The voxel world, its LOD and ray tracing never touch this module.
pub mod asset;
pub mod baker;
mod compression;
mod feedback;
mod page_table;
mod physical_cache;
mod residency;
mod streamer;
#[cfg(test)]
mod tests;

pub use asset::{PageFormat, PageRecord, VirtualTextureSet, VtLevelMeta, VtMeta, VtStackMeta, VtTileMeta, META_VERSION};
pub use baker::{bake_model, bake_stacks, stack_sources, BakeOptions, BakeReport, LayerImage, StackSource, TileSource};
pub use residency::VtRegistration;
pub(crate) use feedback::pipeline as feedback_pipeline;

use page_table::{decode_entry, layout_stack, map_page, unmap_page, write_stack, PageTable};
use physical_cache::{atlas_bytes, side_for_budget, PhysicalAtlas, PhysicalCache, SlotOwner};
use residency::{EntryOwners, RegistrationState, StackState, TileState};
use std::{
    collections::HashMap,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};
use streamer::{Job, PageKey, Streamer};

/// Texels of a page without its border.
pub const PAGE_TEXELS: u32 = 128;
/// Texels copied from neighbours on each side, enough for bilinear filtering at two atlas mips.
pub const PAGE_BORDER: u32 = 4;
pub const SLOT_TEXELS: u32 = PAGE_TEXELS + 2 * PAGE_BORDER;
pub(crate) const SLOT_BYTES: usize = (SLOT_TEXELS * SLOT_TEXELS * 4) as usize;
/// Hardware mips of the atlases, used only to filter below the mip tail.
pub const ATLAS_MIPS: u32 = 3;
/// Hardware mips kept in BC7 atlases (the third would be 34², not a multiple of the block size).
pub(crate) const COMPRESSED_MIPS: u32 = 2;
/// Base color, metallic/roughness, normal, occlusion, emission.
pub const LAYERS: usize = 5;
pub(crate) const LAYER_SRGB: [bool; LAYERS] = [true, false, false, false, true];
/// Pages used within this many frames are never evicted (feedback ring latency).
const PROTECT_FRAMES: u64 = 3;
/// Requests older than this are forgotten.
const REQUEST_MEMORY_FRAMES: u64 = 240;

/// Registered texture stack (index of its registration and stack).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VirtualTextureId {
    pub registration: u64,
    pub stack: u32,
}

/// Virtual page: absolute page table entry (stack, UDIM tile, mip and page coordinates are
/// derived from the table layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VirtualPageId(pub u32);

/// Slot of the physical cache; the same slot in every layer atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PhysicalPageId(pub u32);

/// Debug coloring of SVT materials; replaces shading of virtualized surfaces only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SvtDebugView {
    #[default]
    Off,
    VirtualPages,
    PhysicalPages,
    /// Green: wanted mip resident; yellow: coarser fallback; red: nothing resident.
    Residency,
    MipLevel,
    /// Pages uploaded during the last second glow.
    Streaming,
    /// Shading with fallback pages tinted red.
    PageFaults,
}

impl SvtDebugView {
    pub const ALL: [Self; 7] = [Self::Off, Self::VirtualPages, Self::PhysicalPages, Self::Residency, Self::MipLevel, Self::Streaming, Self::PageFaults];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::VirtualPages => "virtual pages",
            Self::PhysicalPages => "physical pages",
            Self::Residency => "resident / missing",
            Self::MipLevel => "mip level",
            Self::Streaming => "streaming activity",
            Self::PageFaults => "page faults",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvtSettings {
    /// VRAM for the physical atlases, MiB.
    pub budget_mib: u32,
    /// Feedback resolution divisor of the internal render size.
    pub feedback_divisor: u32,
    /// Pause requests while keeping resident pages (comparisons, captures).
    pub feedback: bool,
    pub max_uploads_per_frame: u32,
    pub max_in_flight: u32,
    /// Added to the computed mip; positive values save memory.
    pub lod_bias: f32,
    pub debug_view: SvtDebugView,
}

impl Default for SvtSettings {
    fn default() -> Self {
        Self { budget_mib: 256, feedback_divisor: 4, feedback: true, max_uploads_per_frame: 8, max_in_flight: 32, lod_bias: 0.0, debug_view: SvtDebugView::Off }
    }
}

impl SvtSettings {
    fn validated(mut self) -> Self {
        self.budget_mib = self.budget_mib.clamp(8, 4096);
        self.feedback_divisor = self.feedback_divisor.clamp(1, 16);
        self.max_uploads_per_frame = self.max_uploads_per_frame.clamp(1, 256);
        self.max_in_flight = self.max_in_flight.clamp(1, 1024);
        self.lod_bias = if self.lod_bias.is_finite() { self.lod_bias.clamp(-4.0, 8.0) } else { 0.0 };
        self
    }
}

/// Counters of the last update; per-frame values cover one `update`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SvtStats {
    pub registrations: u32,
    pub stacks: u32,
    /// VRAM of atlases, page table, slot ages and feedback buffers.
    pub vram_bytes: u64,
    pub budget_bytes: u64,
    pub capacity_pages: u32,
    pub resident_pages: u32,
    pub pinned_pages: u32,
    /// Pages named by the newest feedback.
    pub requested_pages: u32,
    /// Requested pages whose wanted mip was not resident.
    pub page_faults: u32,
    pub cache_hit_rate: f32,
    pub uploads_frame: u32,
    pub evictions_frame: u32,
    /// Loaded pages discarded because every slot was protected or the owner was gone.
    pub dropped_frame: u32,
    pub uploads_total: u64,
    pub evictions_total: u64,
    pub queued: u32,
    pub in_flight: u32,
    /// Worker time of pages received this frame, milliseconds.
    pub streaming_cpu_ms: f32,
    /// Render-thread time of `update`, milliseconds.
    pub update_cpu_ms: f32,
    pub feedback_supported: bool,
    /// The feedback pass ran this frame.
    pub feedback_ran: bool,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParamsUniform {
    slots: u32,
    debug: u32,
    frame: u32,
    _pad: u32,
    inv_atlas: f32,
    lod_bias: f32,
    feedback_bias: f32,
    _pad1: f32,
}

/// Owns every SVT GPU resource of the model renderer and drives residency each frame.
pub(crate) struct VirtualTextureManager {
    settings: SvtSettings,
    pub sample_layout: wgpu::BindGroupLayout,
    pub feedback_layout: Option<wgpu::BindGroupLayout>,
    table: PageTable,
    table_buffer: wgpu::Buffer,
    table_capacity: u32,
    params: wgpu::Buffer,
    slot_frames: Vec<u32>,
    slot_frames_buffer: wgpu::Buffer,
    slot_frames_dirty: bool,
    sampler: wgpu::Sampler,
    atlas: PhysicalAtlas,
    cache: PhysicalCache,
    sample_group: wgpu::BindGroup,
    feedback: Option<feedback::Feedback>,
    generation: u32,
    registrations: Vec<RegistrationState>,
    by_pack: HashMap<u64, Weak<VtRegistration>>,
    owners: EntryOwners,
    streamer: Streamer,
    /// Pending loads, ascending priority (popped from the end).
    queue: Vec<(u32, PageKey)>,
    requested: HashMap<u32, u64>,
    frame: u64,
    next_id: u64,
    max_texture: u32,
    /// Atlases hold BC7 instead of RGBA8 (device support, `VI_SVT_FORMAT` not `rgba8`).
    compressed: bool,
    stats: SvtStats,
}

impl VirtualTextureManager {
    pub fn new(device: &wgpu::Device) -> Self {
        let compressed = device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            && std::env::var("VI_SVT_FORMAT").map_or(true, |v| !v.eq_ignore_ascii_case("rgba8"));
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let mut entries = vec![
            storage(0),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ];
        for layer in 0..LAYERS as u32 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2 + layer,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        entries.push(storage(8));
        let sample_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("SVT sampling"), entries: &entries });
        // Feedback writes storage from fragments: fine on Vulkan and Metal, the only backends
        // `Gpu` creates. The option keeps a path for adapters that cannot.
        let feedback_layout = Some(feedback::layout(device));
        let table_capacity = 1024;
        let table_buffer = Self::table_buffer(device, table_capacity);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SVT parameters"),
            size: std::mem::size_of::<ParamsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("SVT atlas"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        // A tiny atlas until the first texture set registers.
        let atlas = PhysicalAtlas::new(device, 2, compressed);
        let slot_frames_buffer = Self::slot_frames_buffer(device, 4);
        let sample_group = Self::create_sample_group(device, &sample_layout, &table_buffer, &params, &atlas, &sampler, &slot_frames_buffer);
        let feedback = feedback_layout.as_ref().map(|layout| feedback::Feedback::new(device, layout, &table_buffer, &params, table_capacity, 0));
        let stats = SvtStats { feedback_supported: feedback_layout.is_some(), ..Default::default() };
        Self {
            settings: SvtSettings::default(),
            sample_layout,
            feedback_layout,
            table: PageTable::new(),
            table_buffer,
            table_capacity,
            params,
            slot_frames: vec![0; 4],
            slot_frames_buffer,
            slot_frames_dirty: true,
            sampler,
            cache: PhysicalCache::new(4),
            atlas,
            sample_group,
            feedback,
            generation: 0,
            registrations: Vec::new(),
            by_pack: HashMap::new(),
            owners: EntryOwners::default(),
            streamer: Streamer::new(2),
            queue: Vec::new(),
            requested: HashMap::new(),
            frame: 0,
            next_id: 1,
            max_texture: device.limits().max_texture_dimension_2d,
            compressed,
            stats,
        }
    }

    fn table_buffer(device: &wgpu::Device, words: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SVT page table"),
            size: words as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn slot_frames_buffer(device: &wgpu::Device, slots: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SVT slot upload frames"),
            size: slots as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_sample_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, table: &wgpu::Buffer, params: &wgpu::Buffer, atlas: &PhysicalAtlas,
        sampler: &wgpu::Sampler, slot_frames: &wgpu::Buffer) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: table.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
        ];
        for (layer, view) in atlas.views.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: 2 + layer as u32, resource: wgpu::BindingResource::TextureView(view) });
        }
        entries.push(wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(sampler) });
        entries.push(wgpu::BindGroupEntry { binding: 8, resource: slot_frames.as_entire_binding() });
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("SVT sampling"), layout, entries: &entries })
    }

    fn rebuild_groups(&mut self, device: &wgpu::Device) {
        self.sample_group = Self::create_sample_group(device, &self.sample_layout, &self.table_buffer, &self.params, &self.atlas, &self.sampler, &self.slot_frames_buffer);
        self.generation = self.generation.wrapping_add(1);
        self.feedback = self.feedback_layout.as_ref().map(|layout| {
            feedback::Feedback::new(device, layout, &self.table_buffer, &self.params, self.table_capacity, self.generation)
        });
    }

    pub fn sample_group(&self) -> &wgpu::BindGroup {
        &self.sample_group
    }

    pub fn stats(&self) -> SvtStats {
        self.stats
    }

    pub fn set_settings(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, settings: SvtSettings) {
        let settings = settings.validated();
        if settings == self.settings {
            return;
        }
        let resize = settings.budget_mib != self.settings.budget_mib;
        self.settings = settings;
        if resize && !self.registrations.is_empty() {
            self.reset_atlas(device, queue);
        }
    }

    /// Hardware mips of a decoded tail page in the atlas format.
    fn tail_mips(compressed: bool, layer: usize, data: &[u8]) -> Vec<Vec<u8>> {
        let mips = baker::page_mips(baker::LAYER_KINDS[layer], data.to_vec());
        if compressed { compression::compress_mips(&mips) } else { mips.into() }
    }

    fn budget_bytes(&self) -> u64 {
        self.settings.budget_mib as u64 * 1024 * 1024
    }

    /// Recreates the atlas for the current budget, dropping every page but the pinned tails.
    fn reset_atlas(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let side = side_for_budget(self.budget_bytes(), self.max_texture, self.compressed);
        self.atlas = PhysicalAtlas::new(device, side, self.compressed);
        self.cache = PhysicalCache::new(side * side);
        self.slot_frames = vec![0; (side * side) as usize];
        self.slot_frames_buffer = Self::slot_frames_buffer(device, side * side);
        self.slot_frames_dirty = true;
        self.queue.clear();
        for r in 0..self.registrations.len() {
            for s in 0..self.registrations[r].stacks.len() {
                for t in 0..self.registrations[r].stacks[s].tiles.len() {
                    let tile = &mut self.registrations[r].stacks[s].tiles[t];
                    tile.resident.fill(0);
                    for entry in tile.layout.entries() {
                        self.table.set(entry, 0);
                    }
                }
            }
            self.upload_tails(queue, r);
        }
        self.rebuild_groups(device);
        log::info!("SVT atlas: {side}×{side} pages, {} MiB", atlas_bytes(side, self.compressed) >> 20);
    }

    /// Registers every stack of `set` once per pack; later assets loaded from the same pack share
    /// the table range and the resident pages.
    pub fn register(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, set: &Arc<VirtualTextureSet>) -> Arc<VtRegistration> {
        if let Some(existing) = self.by_pack.get(&set.pack.id).and_then(Weak::upgrade) {
            return existing;
        }
        let id = self.next_id;
        self.next_id += 1;
        let mut headers = Vec::with_capacity(set.meta.stacks.len());
        let mut stacks = Vec::with_capacity(set.meta.stacks.len());
        for (s, meta) in set.meta.stacks.iter().enumerate() {
            let (len, _) = layout_stack(meta, 0);
            let header = self.table.alloc(len);
            let (_, layouts) = layout_stack(meta, header);
            write_stack(&mut self.table, meta, header, &layouts);
            let tiles = layouts
                .into_iter()
                .enumerate()
                .map(|(t, layout)| {
                    self.owners.insert(layout.entries(), id, s, t);
                    TileState { resident: vec![0; layout.page_count() as usize], layout }
                })
                .collect();
            stacks.push(StackState { range: header..header + len, tiles });
            headers.push(header);
        }
        let handle = Arc::new(VtRegistration { headers });
        self.registrations.push(RegistrationState { id, handle: Arc::downgrade(&handle), set: set.clone(), stacks });
        self.by_pack.insert(set.pack.id, Arc::downgrade(&handle));
        let wanted = side_for_budget(self.budget_bytes(), self.max_texture, self.compressed);
        if self.atlas.side != wanted {
            // First registration: allocate the real atlas, which also uploads every tail.
            self.reset_atlas(device, queue);
        } else {
            self.upload_tails(queue, self.registrations.len() - 1);
        }
        handle
    }

    /// Uploads and pins the mip tail of every tile of registration `r`.
    fn upload_tails(&mut self, queue: &wgpu::Queue, r: usize) {
        let compressed = self.compressed;
        let reg = &mut self.registrations[r];
        for (s, stack) in reg.stacks.iter_mut().enumerate() {
            for (t, tile) in stack.tiles.iter_mut().enumerate() {
                let tail = tile.layout.levels - 1;
                let entry = tile.layout.entry(tail, 0, 0);
                let Some((slot, _)) = self.cache.allocate(SlotOwner { registration: reg.id, entry }, true, self.frame, 0) else {
                    log::warn!("SVT cache too small for the mip tail of stack {s} tile {t}; it will sample defaults");
                    continue;
                };
                for (layer, data) in reg.set.tails[s][t].iter().enumerate() {
                    if !data.is_empty() {
                        self.atlas.upload(queue, slot, layer, &Self::tail_mips(compressed, layer, data));
                    }
                }
                tile.resident[tile.layout.local(entry)] = slot.0 + 1;
                map_page(&mut self.table, &tile.layout, tail, 0, 0, slot);
                self.slot_frames[slot.0 as usize] = self.frame as u32;
                self.slot_frames_dirty = true;
            }
        }
    }

    /// Per frame, before drawing: frees dropped sets, consumes feedback, streams pages within the
    /// upload budget and uploads changed table words. Never waits for the GPU or the disk.
    pub fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let start = Instant::now();
        self.frame += 1;
        self.stats.uploads_frame = 0;
        self.stats.evictions_frame = 0;
        self.stats.dropped_frame = 0;
        self.stats.streaming_cpu_ms = 0.0;
        self.stats.feedback_ran = false;
        self.collect_garbage();
        if let Some(bits) = self.feedback.as_mut().and_then(feedback::Feedback::poll) {
            if self.settings.feedback {
                self.process_feedback(&bits);
            }
        }
        self.dispatch();
        self.receive(queue);
        self.flush(device, queue);
        self.stats.registrations = self.registrations.len() as u32;
        self.stats.stacks = self.registrations.iter().map(|r| r.stacks.len() as u32).sum();
        self.stats.capacity_pages = self.cache.capacity();
        self.stats.resident_pages = self.cache.occupied();
        self.stats.pinned_pages = self.cache.pinned();
        self.stats.queued = self.queue.len() as u32;
        self.stats.in_flight = self.streamer.in_flight() as u32;
        self.stats.budget_bytes = self.budget_bytes();
        self.stats.vram_bytes = atlas_bytes(self.atlas.side, self.compressed)
            + self.table_capacity as u64 * 4
            + self.slot_frames.len() as u64 * 4
            + self.feedback.as_ref().map_or(0, |f| f.bytes());
        self.stats.update_cpu_ms = start.elapsed().as_secs_f32() * 1000.0;
    }

    fn collect_garbage(&mut self) {
        let mut i = 0;
        while i < self.registrations.len() {
            if self.registrations[i].handle.strong_count() > 0 {
                i += 1;
                continue;
            }
            let reg = self.registrations.swap_remove(i);
            for stack in &reg.stacks {
                for slot in stack.tiles.iter().flat_map(|t| t.resident.iter()).filter(|&&s| s != 0) {
                    self.cache.release(PhysicalPageId(slot - 1));
                }
                self.table.release(stack.range.clone());
            }
            self.owners.remove_registration(reg.id);
            self.by_pack.retain(|_, weak| weak.strong_count() > 0);
            self.queue.retain(|(_, key)| key.0 != reg.id);
        }
        if self.frame % 60 == 0 {
            let frame = self.frame;
            self.requested.retain(|_, &mut seen| frame - seen < REQUEST_MEMORY_FRAMES);
        }
    }

    fn registration(&self, id: u64) -> Option<usize> {
        self.registrations.iter().position(|r| r.id == id)
    }

    /// Turns feedback bits into hits, faults and a fresh load queue. Un-dispatched requests of
    /// older feedback are dropped here, which cancels pages the camera no longer needs.
    fn process_feedback(&mut self, entries: &[u32]) {
        let (mut hits, mut faults) = (0u32, 0u32);
        let mut wanted: HashMap<PageKey, u32> = HashMap::new();
        for &entry in entries {
            let Some((id, s, t)) = self.owners.find(entry) else { continue };
            let Some(r) = self.registration(id) else { continue };
            let tile = &self.registrations[r].stacks[s].tiles[t];
            let Some((level, x, y)) = tile.layout.locate(entry) else { continue };
            self.requested.insert(entry, self.frame);
            let current = decode_entry(self.table.get(entry));
            if let Some((slot, _)) = current {
                self.cache.touch(slot, self.frame);
            }
            if current.is_some_and(|(_, mapped)| mapped == level) {
                hits += 1;
                continue;
            }
            faults += 1;
            // The page and its missing ancestors, coarse first so fallbacks improve quickly.
            for to in level..tile.layout.levels {
                let (ax, ay) = tile.layout.ancestor(level, x, y, to);
                let ancestor = tile.layout.entry(to, ax, ay);
                if tile.resident[tile.layout.local(ancestor)] != 0 {
                    break;
                }
                let priority = 2 + to * 2 + (to == level) as u32;
                wanted.entry((id, ancestor)).and_modify(|p| *p = (*p).max(priority)).or_insert(priority);
            }
            // Same-level neighbours, lowest priority: they are likely next when the view moves.
            let (gx, gy) = tile.layout.grid(level);
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= gx as i32 || ny >= gy as i32 {
                    continue;
                }
                let neighbour = tile.layout.entry(level, nx as u32, ny as u32);
                if tile.resident[tile.layout.local(neighbour)] == 0 {
                    wanted.entry((id, neighbour)).or_insert(1);
                }
            }
        }
        let total = hits + faults;
        self.stats.requested_pages = total;
        self.stats.page_faults = faults;
        self.stats.cache_hit_rate = if total > 0 { hits as f32 / total as f32 } else { 1.0 };
        let mut queue: Vec<_> = wanted.into_iter().filter(|(key, _)| !self.streamer.is_loading(*key)).map(|(key, p)| (p, key)).collect();
        queue.sort_unstable();
        // Bound the queue: pages far down the list would be stale before they were dispatched.
        let keep = (self.settings.max_in_flight as usize * 8).max(64);
        if queue.len() > keep {
            queue.drain(..queue.len() - keep);
        }
        self.queue = queue;
    }

    fn dispatch(&mut self) {
        // Loading more pages than slots can take would only re-read pages that get dropped on
        // arrival while the cache is full of pages the current view still uses.
        let room = self.cache.available(self.frame.saturating_sub(PROTECT_FRAMES)) as usize;
        let limit = (self.settings.max_in_flight as usize).min(room);
        while self.streamer.in_flight() < limit {
            let Some((_, key)) = self.queue.pop() else { break };
            let Some((id, s, t)) = self.owners.find(key.1).filter(|o| o.0 == key.0) else { continue };
            let Some(r) = self.registration(id) else { continue };
            let reg = &self.registrations[r];
            let tile = &reg.stacks[s].tiles[t];
            let Some((level, x, y)) = tile.layout.locate(key.1) else { continue };
            if tile.resident[tile.layout.local(key.1)] != 0 || self.streamer.is_loading(key) {
                continue;
            }
            let meta = &reg.set.meta.stacks[s].tiles[t].levels[level as usize];
            let first = ((y * meta.pages_x + x) as usize) * LAYERS;
            let records: [PageRecord; LAYERS] = meta.records[first..first + LAYERS].try_into().unwrap();
            self.streamer.submit(Job { key, pack: reg.set.pack.clone(), records, compressed: self.compressed });
        }
    }

    fn receive(&mut self, queue: &wgpu::Queue) {
        let mut cpu = Duration::ZERO;
        while self.stats.uploads_frame < self.settings.max_uploads_per_frame {
            let Some(loaded) = self.streamer.try_recv() else { break };
            cpu += loaded.cpu;
            let layers = match loaded.layers {
                Ok(layers) => layers,
                Err(error) => {
                    log::warn!("SVT page load failed: {error:#}");
                    continue;
                }
            };
            let (id, entry) = loaded.key;
            let Some((_, s, t)) = self.owners.find(entry).filter(|o| o.0 == id) else {
                self.stats.dropped_frame += 1;
                continue;
            };
            let Some(r) = self.registration(id) else { continue };
            let local = self.registrations[r].stacks[s].tiles[t].layout.local(entry);
            if self.registrations[r].stacks[s].tiles[t].resident[local] != 0 {
                continue;
            }
            let owner = SlotOwner { registration: id, entry };
            let Some((slot, evicted)) = self.cache.allocate(owner, false, self.frame, self.frame.saturating_sub(PROTECT_FRAMES)) else {
                self.stats.dropped_frame += 1;
                continue;
            };
            if let Some(evicted) = evicted {
                self.evict(evicted);
            }
            for (layer, mips) in layers.iter().enumerate() {
                if let Some(mips) = mips {
                    self.atlas.upload(queue, slot, layer, mips);
                }
            }
            let tile = &mut self.registrations[r].stacks[s].tiles[t];
            let (level, x, y) = tile.layout.locate(entry).expect("owned entry");
            tile.resident[local] = slot.0 + 1;
            map_page(&mut self.table, &tile.layout, level, x, y, slot);
            self.slot_frames[slot.0 as usize] = self.frame as u32;
            self.slot_frames_dirty = true;
            self.stats.uploads_frame += 1;
            self.stats.uploads_total += 1;
        }
        self.stats.streaming_cpu_ms = cpu.as_secs_f32() * 1000.0;
    }

    fn evict(&mut self, owner: SlotOwner) {
        self.stats.evictions_frame += 1;
        self.stats.evictions_total += 1;
        let Some((_, s, t)) = self.owners.find(owner.entry).filter(|o| o.0 == owner.registration) else { return };
        let Some(r) = self.registration(owner.registration) else { return };
        let tile = &mut self.registrations[r].stacks[s].tiles[t];
        let Some((level, x, y)) = tile.layout.locate(owner.entry) else { return };
        let local = tile.layout.local(owner.entry);
        tile.resident[local] = 0;
        unmap_page(&mut self.table, &tile.layout, &tile.resident, level, x, y);
    }

    fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.table.len() > self.table_capacity {
            self.table_capacity = self.table.len().next_power_of_two();
            self.table_buffer = Self::table_buffer(device, self.table_capacity);
            self.table.mark_all();
            self.rebuild_groups(device);
        }
        if let Some(range) = self.table.take_dirty() {
            let words = &self.table.words()[range.start as usize..range.end as usize];
            queue.write_buffer(&self.table_buffer, range.start as u64 * 4, bytemuck::cast_slice(words));
            crate::renderer::note_upload(words.len() * 4);
        }
        if self.slot_frames_dirty {
            self.slot_frames_dirty = false;
            queue.write_buffer(&self.slot_frames_buffer, 0, bytemuck::cast_slice(&self.slot_frames));
        }
        let atlas_texels = (self.atlas.side * SLOT_TEXELS) as f32;
        let params = ParamsUniform {
            slots: self.atlas.side,
            debug: self.settings.debug_view as u32,
            frame: self.frame as u32,
            _pad: 0,
            inv_atlas: atlas_texels.recip(),
            lod_bias: self.settings.lod_bias,
            feedback_bias: self.settings.lod_bias - (self.settings.feedback_divisor as f32).log2(),
            _pad1: 0.0,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    /// Reserves this frame's feedback slot and target. `None`: unsupported, paused or ring busy.
    pub fn begin_feedback(&mut self, device: &wgpu::Device, internal: (u32, u32)) -> bool {
        if !self.settings.feedback || self.registrations.is_empty() {
            return false;
        }
        let divisor = self.settings.feedback_divisor;
        let size = (internal.0.div_ceil(divisor).max(1), internal.1.div_ceil(divisor).max(1));
        let ran = self.feedback.as_mut().is_some_and(|f| f.begin(device, size).is_some());
        self.stats.feedback_ran = ran;
        ran
    }

    /// Depth target and group 3 of the feedback pass reserved by `begin_feedback`.
    pub fn feedback_targets(&self) -> Option<(&wgpu::TextureView, &wgpu::BindGroup)> {
        let f = self.feedback.as_ref()?;
        Some((f.depth_view()?, &f.group))
    }

    pub fn clear_feedback(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(f) = &self.feedback {
            f.clear(encoder);
        }
    }

    pub fn finish_feedback(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(f) = &mut self.feedback {
            f.finish(encoder);
        }
    }
}
