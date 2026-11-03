use std::collections::HashMap;
use std::ops::Range;

use glam::{IVec3, Vec3};
use vi_core::{MaterialId, AIR};
use vi_world::chunk::brick_index;
use vi_world::{voxel_index, Brick, Chunk, World, BRICKS_PER_CHUNK, BRICK_VOLUME, CHUNK_SIZE};

use crate::svo::{self, Svo};
pub use crate::svo::{COARSE_FLAG, PROCEDURAL_FLAG, UNIFORM_FLAG};

/// Radial bucket width of the explicit-region histogram, voxels.
const SHELL_VOXELS: f32 = 32.0;
// 64 chunk words followed by 16³ + 8³ + 4³ + 2³ + 1 four-word LOD records per region.
const TABLE_WORDS: usize = BRICKS_PER_CHUNK + 4681 * 4;
const TABLE_STRIDE: u64 = (TABLE_WORDS * 4) as u64;
const BRICK_STRIDE: u64 = BRICK_VOLUME as u64;

/// Bytes of level-of-detail data per brick slot (see [`brick_lod`]).
const LOD_STRIDE: u64 = 16;
/// Bound temporary staging during the first upload of a large scene.
const UPLOAD_BATCH_BYTES: usize = 4 * 1024 * 1024;

/// Upload counters for the debug overlay.
#[derive(Clone, Copy, Debug, Default)]
pub struct UploadStats {
    pub chunks: u32,
    pub bricks: u32,
    pub bricks_in_use: u32,
    pub brick_capacity: u32,
    pub gpu_bytes: u64,
    pub writes: u32,
    pub upload_bytes: u64,
}

struct BrickUpload {
    slot: u32,
    data: [MaterialId; BRICK_VOLUME],
    lod: [u32; 4],
}

/// Merge ranges against the final CPU mirror, so overlapping writes and reused pages keep
/// their last value rather than depending on the order of many small queue writes.
fn merged_ranges(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|r| r.start);
    let mut result: Vec<Range<usize>> = Vec::new();
    for range in ranges {
        if let Some(last) = result.last_mut() {
            if range.start <= last.end {
                last.end = last.end.max(range.end);
                continue;
            }
        }
        result.push(range);
    }
    result
}

/// Fixed-size slot allocator with a free list.
struct SlotAlloc {
    next: u32,
    capacity: u32,
    free: Vec<u32>,
}

impl SlotAlloc {
    fn alloc(&mut self) -> Option<u32> {
        if let Some(slot) = self.free.pop() {
            return Some(slot);
        }
        if self.next < self.capacity {
            self.next += 1;
            return Some(self.next - 1);
        }
        None
    }

    fn release(&mut self, slot: u32) {
        self.free.push(slot);
    }

    fn in_use(&self) -> u32 {
        self.next - self.free.len() as u32
    }
}

/// Cells hidden from the GPU copy, grouped by region: (8³ chunk index, voxel index) pairs.
type HiddenCells = HashMap<usize, Vec<(u8, u16)>>;

/// Groups world cells by region for [`GpuWorld::set_hidden`]; cells outside the world are dropped.
fn group_hidden(dims: u32, cells: impl IntoIterator<Item = IVec3>) -> HiddenCells {
    let n = dims as i32;
    let mut grouped = HiddenCells::new();
    for c in cells {
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(IVec3::splat(n * CHUNK_SIZE)).any() {
            continue;
        }
        let r = c.div_euclid(IVec3::splat(CHUNK_SIZE));
        let l = c - r * CHUNK_SIZE;
        let index = (r.x + r.y * n + r.z * n * n) as usize;
        grouped.entry(index).or_default().push((brick_index(l.x, l.y, l.z) as u8, voxel_index(l.x, l.y, l.z) as u16));
    }
    for cells in grouped.values_mut() { cells.sort_unstable(); cells.dedup(); }
    grouped
}

fn hidden_changes(previous: &HiddenCells, next: &HiddenCells) -> Vec<(usize,u64)> {
    let indices: std::collections::HashSet<_> = previous.keys().chain(next.keys()).copied().collect();
    let mut changes=Vec::new();
    for index in indices {
        let old=previous.get(&index).map_or(&[][..],Vec::as_slice);
        let new=next.get(&index).map_or(&[][..],Vec::as_slice);
        let mut mask=0;
        for &(b,v) in old { if new.binary_search(&(b,v)).is_err() { mask |= 1u64<<b; } }
        for &(b,v) in new { if old.binary_search(&(b,v)).is_err() { mask |= 1u64<<b; } }
        if mask!=0 { changes.push((index,mask)); }
    }
    changes
}

/// GPU entry of one 8³ chunk with `hidden` voxel indices replaced by air. Without hidden cells
/// this is [`brick_entry`]; with them, a uniform chunk expands to dense data.
fn masked_brick_entry(brick: &Brick, hidden: &[u16]) -> Result<u32, Box<[MaterialId; BRICK_VOLUME]>> {
    if hidden.is_empty() {
        return brick_entry(brick).map_err(|data| Box::new(*data));
    }
    let mut data = match brick {
        Brick::Uniform(m) => Box::new([*m; BRICK_VOLUME]),
        Brick::Dense(d) => d.clone(),
    };
    for &v in hidden {
        data[v as usize] = AIR;
    }
    match data.iter().all(|&m| m == data[0]) {
        true => Ok(UNIFORM_FLAG | data[0] as u32),
        false => Err(data),
    }
}

/// Sparse GPU mirror: a two-level grid or optional region octree ([`Svo`]), then chunk words
/// and dense voxel data, plus LOD tables. Missing cells use the procedural silhouette.
pub struct GpuWorld {
    /// Regions whose GPU representation changed since the last clipmap update.
    pub changed_regions: Vec<usize>,
    /// (region, chunk mask) edited by the simulation or flights since the renderer last took
    /// them. Whole-region uploads are streaming and stay out, so loading keeps its progressive fill.
    pub edited_chunks: Vec<(usize, u64)>,
    dims: u32,
    svo: Svo,
    svo_enabled: bool,
    grid: Vec<u32>,
    grid_used: usize,
    free_pages: Vec<usize>,
    grid_writes: Vec<Range<usize>>,
    chunk_slot: std::collections::HashMap<usize, u32>,
    /// Per LOD table slot: the 64 chunk words of the region (uniform entry or dense brick slot).
    chunk_words: Vec<[u32; BRICKS_PER_CHUNK]>,
    tables: Vec<u32>,
    table_alloc: SlotAlloc,
    brick_alloc: SlotAlloc,
    max_buffer_bytes: u64,
    pending: std::collections::HashMap<usize, u64>,
    /// Destination cells of voxels drawn as moving cubes. The GPU copy holds air there, so rays
    /// never see a grain twice and the shaders need no per-step lookup.
    hidden: HiddenCells,
    /// Regions that may hold explicit solids (anything but procedural or uniform air), counted per
    /// shell of [`SHELL_VOXELS`] around the moon centre; see [`Self::explicit_radius`].
    explicit_shells: Vec<u32>,
    table_writes: Vec<Range<usize>>,
    brick_writes: Vec<BrickUpload>,
    first_upload: bool,
    /// Occupancy of every updated region for the ray tracing mirror, while tracking is enabled.
    rt_track: bool,
    /// Coarse proxies get primitives too; only the resident-only (`exact_voxels`) mode draws them with rays.
    rt_coarse: bool,
    lod_cache: HashMap<usize, Vec<LodCell>>,
    lod_pending: HashMap<usize, u64>,
    rt_changes: Vec<(usize, Vec<crate::rt::Prim>)>,
    /// Two-level grid pages, or octree nodes with node 0 as the root when SVO is enabled.
    pub node_buf: wgpu::Buffer,
    /// Per explicit region: 64 chunk words and the LOD aggregate pyramid.
    pub table_buf: wgpu::Buffer,
    pub brick_buf: wgpu::Buffer,
    /// Per brick slot: coarse occupancy and dominant material for distant rendering.
    pub brick_lod_buf: wgpu::Buffer,
    /// Bumped whenever a buffer is reallocated so bind groups get rebuilt.
    pub generation: u64,
    pub stats: UploadStats,
}

#[inline]
fn brick_entry(brick: &Brick) -> Result<u32, &[MaterialId; BRICK_VOLUME]> {
    match brick {
        Brick::Uniform(m) => Ok(UNIFORM_FLAG | *m as u32),
        Brick::Dense(data) => match brick.uniform_value() {
            Some(m) => Ok(UNIFORM_FLAG | m as u32),
            None => Err(data),
        },
    }
}

#[derive(Clone, Copy, Default)]
struct LodCell {
    count: u32,
    color: Vec3,
    normal: Vec3,
    area: u32,
    material: u32,
}

fn pack_lod(cell: LodCell) -> [u32; 4] {
    let rgb = (cell.color / cell.count.max(1) as f32).clamp(Vec3::ZERO,Vec3::ONE)*255.0;
    let n = cell.normal / cell.area.max(1) as f32;
    let enc = |v: f32| ((v.clamp(-1.0,1.0)*511.0).round() as i32 as u32)&1023;
    [cell.count | cell.material<<16,
     rgb.x.round() as u32 | (rgb.y.round() as u32)<<8 | (rgb.z.round() as u32)<<16,
     enc(n.x) | enc(n.y)<<10 | enc(n.z)<<20, cell.area]
}

// Exact, unpacked sums prevent quantization drift during incremental updates.
// Recompute touched 2³ cells and their ancestors, not the entire region.
fn update_lod(cache: &mut Vec<LodCell>, mask: u64, sample: impl Fn(IVec3)->MaterialId,
    registry: &vi_core::MaterialRegistry) -> Vec<usize> {
    let fresh = cache.is_empty();
    cache.resize(4681,LodCell::default());
    let mask = if fresh { u64::MAX } else { mask };
    let mut dirty = vec![false;4096];
    for b in 0..64 {
        if mask & (1u64<<b)==0 { continue; }
        let origin = IVec3::new(b%4,b/4%4,b/16)*4;
        for z in 0..4 { for y in 0..4 { for x in 0..4 {
            let q = origin+IVec3::new(x,y,z);
            dirty[(q.x+q.y*16+q.z*256) as usize]=true;
        } } }
    }
    let mut changed = Vec::new();
    for i in 0..4096 {
        if !dirty[i] { continue; }
        let origin = IVec3::new(i as i32%16,i as i32/16%16,i as i32/256)*2;
        let mut cell = LodCell::default();
        for z in 0..2 { for y in 0..2 { for x in 0..2 {
            let p = origin+IVec3::new(x,y,z);
            let m = sample(p);
            if m==AIR || registry.get(m).invisible { continue; }
            cell.count+=1; cell.material=m as u32;
            cell.color+=Vec3::from_array(registry.get(m).color);
            for d in [IVec3::X,IVec3::Y,IVec3::Z,IVec3::NEG_X,IVec3::NEG_Y,IVec3::NEG_Z] {
                let neighbor=sample(p+d);
                if neighbor==AIR || registry.get(neighbor).invisible {
                    cell.normal+=d.as_vec3(); cell.area+=1;
                }
            }
        } } }
        cache[i]=cell; changed.push(i);
    }
    let mut offset=0;
    let mut side=16;
    while side>1 {
        let n=side/2;
        let next_offset=offset+side*side*side;
        let mut next_dirty=vec![false;n*n*n];
        for z in 0..n { for y in 0..n { for x in 0..n {
            let i=x+y*n+z*n*n;
            let mut cell=LodCell::default();
            let mut largest=0;
            for dz in 0..2 { for dy in 0..2 { for dx in 0..2 {
                let j=(2*x+dx)+(2*y+dy)*side+(2*z+dz)*side*side;
                next_dirty[i] |= dirty[j];
                let child=cache[offset+j];
                cell.count+=child.count; cell.color+=child.color;
                cell.normal+=child.normal; cell.area+=child.area;
                if child.count>largest { largest=child.count; cell.material=child.material; }
            } } }
            if next_dirty[i] { cache[next_offset+i]=cell; changed.push(next_offset+i); }
        } } }
        offset=next_offset; side=n; dirty=next_dirty;
    }
    changed
}

#[cfg(test)]
fn region_lod(data: &[MaterialId], registry: &vi_core::MaterialRegistry) -> Vec<u32> {
    let mut cache=Vec::new();
    update_lod(&mut cache,u64::MAX,|p| data[((p.x+1)+(p.y+1)*34+(p.z+1)*34*34) as usize],registry);
    cache.into_iter().flat_map(pack_lod).collect()
}

/// Level-of-detail summary of a dense brick, read by the shader for distant rays:
/// `[0..1]` 64-bit mask of 2³-voxel cells, `[2]` bits 0–7 mask of 4³-voxel cells, bits 8–15
/// dominant non-air material, bit 16 whole brick solid, `[3]` non-air voxel count (0–512,
/// used for smooth distant normals). A coarse cell counts as solid when at
/// least half of its voxels are, which keeps the silhouette where the surface really is.
pub fn brick_lod(data: &[MaterialId; BRICK_VOLUME]) -> [u32; 4] {
    let mut count2 = [0u8; 64];
    let mut count4 = [0u16; 8];
    let mut total = 0u32;
    let mut tally: Vec<(MaterialId, u32)> = Vec::with_capacity(4);
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let m = data[x + y * 8 + z * 64];
                if m == AIR {
                    continue;
                }
                total += 1;
                count2[(x >> 1) + (y >> 1) * 4 + (z >> 1) * 16] += 1;
                count4[(x >> 2) + (y >> 2) * 2 + (z >> 2) * 4] += 1;
                match tally.iter_mut().find(|(t, _)| *t == m) {
                    Some((_, n)) => *n += 1,
                    None => tally.push((m, 1)),
                }
            }
        }
    }
    let mut mask2 = 0u64;
    for (i, &c) in count2.iter().enumerate() {
        if c >= 4 {
            mask2 |= 1 << i;
        }
    }
    let mut mask4 = 0u32;
    for (i, &c) in count4.iter().enumerate() {
        if c >= 32 {
            mask4 |= 1 << i;
        }
    }
    let dominant = tally.iter().max_by_key(|(_, n)| *n).map(|(m, _)| *m).unwrap_or(AIR);
    let solid8 = (total >= (BRICK_VOLUME / 2) as u32) as u32;
    [mask2 as u32, (mask2 >> 32) as u32, mask4 | (dominant as u32) << 8 | solid8 << 16, total]
}

impl GpuWorld {
    /// Defaults to the two-level grid; SVO requires explicit opt-in.
    /// Unresident cells use the shared procedural silhouette, never an air placeholder.
    pub fn new(device: &wgpu::Device, _queue: &wgpu::Queue, world: &World) -> Self {
        Self::new_with_svo(device, _queue, world, false)
    }

    fn new_with_svo(device: &wgpu::Device, _queue: &wgpu::Queue, world: &World, svo_enabled: bool) -> Self {
        let dims = world.dims() as u32;
        let limits = device.limits();
        let max_buffer_bytes = (limits.max_storage_buffer_binding_size as u64 & !0xff).min(limits.max_buffer_size);
        let svo = Svo::new(dims);
        let roots = (dims.div_ceil(8) as usize).pow(3);
        let grid = if svo_enabled { Vec::new() } else { vec![PROCEDURAL_FLAG; roots + 65_536] };
        let tables = vec![0; 1024 * TABLE_WORDS];
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mut result = Self {
            lod_cache: HashMap::new(), lod_pending: HashMap::new(),
            svo_enabled, grid_used: roots, free_pages: Vec::new(), grid_writes: Vec::new(),
            dims, chunk_words: vec![[UNIFORM_FLAG; BRICKS_PER_CHUNK]; 1024], chunk_slot: std::collections::HashMap::new(),
            pending: world.resident_chunks().map(|(i, _)| (i, u64::MAX)).collect(),
            table_writes: Vec::new(), brick_writes: Vec::new(), first_upload: true,
            rt_track: false, rt_coarse: false, rt_changes: Vec::new(),
            hidden: HiddenCells::new(),
            explicit_shells: Vec::new(),
            table_alloc: SlotAlloc { next: 0, capacity: 1024, free: Vec::new() },
            brick_alloc: SlotAlloc { next: 0, capacity: 16_384, free: Vec::new() },
            max_buffer_bytes,
            node_buf: create_init(device, "octree nodes", bytemuck::cast_slice(if svo_enabled { &svo.nodes } else { &grid }), usage),
            table_buf: create_init(device, "region tables", bytemuck::cast_slice(&tables), usage),
            brick_buf: create_init(device, "voxel chunks", &vec![0; 16_384 * BRICK_VOLUME], usage),
            brick_lod_buf: create_init(device, "chunk lod", &vec![0; 16_384 * LOD_STRIDE as usize], usage),
            svo, grid, tables, generation: 0, stats: UploadStats::default(), changed_regions: Vec::new(), edited_chunks: Vec::new(),
        };
        result.refresh_stats();
        result
    }

    pub fn dims(&self) -> u32 { self.dims }

    /// Octree root height, or root-grid width for the two-level lookup.
    pub fn root_height(&self) -> u32 {
        if self.svo_enabled { self.svo.height() } else { self.dims.div_ceil(8) }
    }

    pub fn set_svo_enabled(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &World, enabled: bool) {
        if enabled == self.svo_enabled { return; }
        let mut replacement = Self::new_with_svo(device, queue, world, enabled);
        replacement.hidden = std::mem::take(&mut self.hidden);
        replacement.generation = self.generation + 1;
        if self.rt_track { replacement.enable_rt_tracking(world, self.rt_coarse); }
        *self = replacement;
    }

    /// Starts collecting per-region occupancy for [`crate::rt::RtScene`]. Regions already resident
    /// are queued at once; later updates arrive with the regular [`Self::sync`].
    pub fn enable_rt_tracking(&mut self, world: &World, coarse: bool) {
        if std::mem::replace(&mut self.rt_track, true) { return; }
        self.rt_coarse = coarse;
        for (index, chunk) in world.resident_chunks() {
            let hidden = self.hidden.get(&index).map_or(&[][..], Vec::as_slice);
            self.rt_changes.push((index, crate::rt::region_prims_with(chunk, hidden, self.rt_coarse)));
        }
    }

    /// Occupancy changes since the last call, oldest first; a later entry for a region replaces an earlier one.
    pub fn take_rt_changes(&mut self) -> Vec<(usize, Vec<crate::rt::Prim>)> {
        std::mem::take(&mut self.rt_changes)
    }

    /// Distance from the moon centre, voxels, beyond which no region holds explicit voxels. Rays
    /// past it (plus the cache's reach) see only the procedural surface, so they may skip the
    /// density cache. Zero when every region is procedural or air.
    pub fn explicit_radius(&self) -> f32 {
        self.explicit_shells.iter().rposition(|&count| count > 0).map_or(0.0, |shell| (shell + 1) as f32 * SHELL_VOXELS)
    }

    /// Shell of the farthest corner of a region, for [`Self::explicit_radius`].
    fn shell_of(&self, index: usize, center: Vec3) -> usize {
        let n = self.dims as usize;
        let c = IVec3::new((index % n) as i32, (index / n % n) as i32, (index / (n * n)) as i32);
        let middle = c.as_vec3() * 32.0 + Vec3::splat(16.0);
        // A region's corner lies at most 16 * sqrt(3) voxels from its middle.
        ((middle.distance(center) + 28.0) / SHELL_VOXELS) as usize
    }

    /// Replaces the hidden cells. Chunks gaining or losing one are queued for the next
    /// [`Self::sync`], so a grain that landed reappears in the same upload as the new flights.
    pub fn set_hidden(&mut self, cells: impl IntoIterator<Item = IVec3>) {
        let next = group_hidden(self.dims, cells);
        for (index, mask) in hidden_changes(&self.hidden,&next) {
            *self.pending.entry(index).or_default() |= mask;
            self.edited_chunks.push((index, mask));
        }
        self.hidden = next;
    }

    fn refresh_stats(&mut self) {
        self.stats.bricks_in_use = self.brick_alloc.in_use();
        self.stats.brick_capacity = self.brick_alloc.capacity;
        self.stats.gpu_bytes = self.node_buf.size() + self.table_buf.size() + self.brick_buf.size() + self.brick_lod_buf.size();
    }

    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut World) {
        self.stats.chunks = 0;
        self.stats.bricks = 0;
        self.stats.writes = 0;
        self.stats.upload_bytes = 0;
        for (index, mask) in world.drain_dirty() {
            *self.pending.entry(index as usize).or_default() |= mask;
            // NOTE: streaming always replaces whole regions; edits mark only touched chunks.
            if mask != u64::MAX {
                self.edited_chunks.push((index as usize, mask));
            }
        }
        // Only dirty chunks and face-adjacent chunks can change the surface sums.
        let dirty: Vec<_> = self.pending.iter().map(|(&i,&m)|(i,m)).collect();
        let n=world.dims();
        for (index,mask) in dirty {
            let region=IVec3::new(index as i32%n,index as i32/n%n,index as i32/(n*n));
            for b in 0..64 {
                if mask & (1u64<<b)==0 { continue; }
                let q=region*4+IVec3::new(b%4,b/4%4,b/16);
                for d in [IVec3::ZERO,IVec3::X,IVec3::Y,IVec3::Z,IVec3::NEG_X,IVec3::NEG_Y,IVec3::NEG_Z] {
                    let p=q+d;
                    if p.cmplt(IVec3::ZERO).any() || p.cmpge(IVec3::splat(n*4)).any() { continue; }
                    let r=p/4;
                    let i=(r.x+r.y*n+r.z*n*n) as usize;
                    if i!=index && !self.chunk_slot.contains_key(&i) { continue; }
                    let l=p & IVec3::splat(3);
                    *self.lod_pending.entry(i).or_default() |= 1u64<<(l.x+l.y*4+l.z*16);
                    self.pending.entry(i).or_insert(0);
                }
            }
        }
        let mut pending: Vec<_> = self.pending.drain().collect();
        pending.sort_unstable_by_key(|&(index, _)| index);
        for (index, mask) in pending {
            self.update_chunk(device, queue, world, index, mask);
            if self.brick_writes.len() * (BRICK_VOLUME + LOD_STRIDE as usize) >= UPLOAD_BATCH_BYTES {
                self.flush_uploads(queue);
                if self.first_upload {
                    queue.submit([]);
                    device.poll(wgpu::PollType::wait_indefinitely()).expect("initial voxel upload failed");
                }
            }
        }
        self.flush_uploads(queue);
        self.first_upload = false;
        self.refresh_stats();
    }

    fn flush_uploads(&mut self, queue: &wgpu::Queue) {
        let uploaded_before = self.stats.upload_bytes;
        let ranges = if self.svo_enabled { self.svo.take_writes() } else { std::mem::take(&mut self.grid_writes) };
        for range in merged_ranges(ranges) {
            let words = if self.svo_enabled { &self.svo.nodes } else { &self.grid };
            let data = bytemuck::cast_slice(&words[range.clone()]);
            queue.write_buffer(&self.node_buf, range.start as u64 * 4, data);
            self.stats.writes += 1;
            self.stats.upload_bytes += data.len() as u64;
        }
        for range in merged_ranges(std::mem::take(&mut self.table_writes)) {
            let data = bytemuck::cast_slice(&self.tables[range.clone()]);
            queue.write_buffer(&self.table_buf, range.start as u64 * 4, data);
            self.stats.writes += 1;
            self.stats.upload_bytes += data.len() as u64;
        }
        let mut order: Vec<_> = (0..self.brick_writes.len()).collect();
        // Keep chronological order within a slot: the latest write wins after slot reuse.
        order.sort_unstable_by_key(|&i| (self.brick_writes[i].slot, i));
        let mut data = Vec::new();
        let mut lod = Vec::<[u32; 4]>::new();
        let mut start = 0u32;
        let mut end = 0u32;
        for i in order {
            let write = &self.brick_writes[i];
            if !data.is_empty() && write.slot > end {
                queue.write_buffer(&self.brick_buf, start as u64 * BRICK_STRIDE, &data);
                queue.write_buffer(&self.brick_lod_buf, start as u64 * LOD_STRIDE, bytemuck::cast_slice(&lod));
                self.stats.writes += 2;
                self.stats.upload_bytes += data.len() as u64 + (lod.len() as u64 * LOD_STRIDE);
                data.clear(); lod.clear();
            }
            if data.is_empty() { start = write.slot; end = write.slot; }
            if write.slot == end {
                data.extend_from_slice(&write.data); lod.push(write.lod); end += 1;
            } else {
                let offset = (write.slot - start) as usize;
                data[offset * BRICK_VOLUME..(offset + 1) * BRICK_VOLUME].copy_from_slice(&write.data);
                lod[offset] = write.lod;
            }
        }
        if !data.is_empty() {
            queue.write_buffer(&self.brick_buf, start as u64 * BRICK_STRIDE, &data);
            queue.write_buffer(&self.brick_lod_buf, start as u64 * LOD_STRIDE, bytemuck::cast_slice(&lod));
            self.stats.writes += 2;
            self.stats.upload_bytes += data.len() as u64 + (lod.len() as u64 * LOD_STRIDE);
        }
        self.brick_writes.clear();
        crate::renderer::note_upload((self.stats.upload_bytes - uploaded_before) as usize);
    }

    fn region_coords(&self, index: usize) -> IVec3 {
        let n = self.dims as usize;
        IVec3::new((index % n) as i32, (index / n % n) as i32, (index / (n * n)) as i32)
    }

    /// Keeps room for one region's nodes, growing the GPU copy before any write can reach past it.
    fn reserve_nodes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.svo_enabled { return; }
        // A region needs 9 nodes and a split path of at most one node per level.
        if !self.svo.reserve(32 + self.svo.height() as usize) { return; }
        let size = self.svo.nodes.len() as u64 * 4;
        assert!(size <= self.max_buffer_bytes, "octree exceeds GPU limit");
        self.flush_uploads(queue);
        self.node_buf = grow_buffer(device, queue, &self.node_buf, size, "octree nodes");
        self.generation += 1;
    }

    fn grid_address(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, index: usize) -> usize {
        let n = self.dims as usize;
        let c = [index % n, index / n % n, index / (n * n)];
        let r = self.dims.div_ceil(8) as usize;
        let root = c[0] / 8 + c[1] / 8 * r + c[2] / 8 * r * r;
        if self.grid[root] == PROCEDURAL_FLAG {
            let page = self.free_pages.pop().unwrap_or(self.grid_used);
            let needed = page + 512;
            if needed > self.grid.len() {
                let size = (self.grid.len() * 3 / 2).max(needed);
                assert!(size as u64 * 4 <= self.max_buffer_bytes, "sparse page pool exceeds GPU limit");
                self.grid.resize(size, PROCEDURAL_FLAG);
                self.flush_uploads(queue);
                self.node_buf = grow_buffer(device, queue, &self.node_buf, size as u64 * 4, "sparse grid");
                self.generation += 1;
            }
            self.grid[page..needed].fill(PROCEDURAL_FLAG);
            self.grid_writes.push(page..needed);
            self.grid[root] = page as u32;
            self.grid_writes.push(root..root + 1);
            self.grid_used = self.grid_used.max(needed);
        }
        self.grid[root] as usize + (c[0] & 7) + (c[1] & 7) * 8 + (c[2] & 7) * 64
    }

    /// Current GPU entry of a region, without allocating a page for it.
    fn grid_entry(&self, index: usize) -> u32 {
        let n = self.dims as usize;
        let c = [index % n, index / n % n, index / (n * n)];
        let r = self.dims.div_ceil(8) as usize;
        let page = self.grid[c[0] / 8 + c[1] / 8 * r + c[2] / 8 * r * r];
        if page == PROCEDURAL_FLAG { return PROCEDURAL_FLAG; }
        self.grid[page as usize + (c[0] & 7) + (c[1] & 7) * 8 + (c[2] & 7) * 64]
    }

    fn region_entry(&self, index: usize) -> u32 {
        if self.svo_enabled { self.svo.get(self.region_coords(index)) } else { self.grid_entry(index) }
    }

    fn build_region(&mut self, coords: IVec3, words: &[u32; BRICKS_PER_CHUNK], coarse: bool, slot: u32) -> u32 {
        if self.svo_enabled {
            return self.svo.build_region(self.svo.region_node(coords), words, coarse, slot);
        }
        let base = slot as usize * TABLE_WORDS;
        if self.tables[base..base + BRICKS_PER_CHUNK] != words[..] {
            self.tables[base..base + BRICKS_PER_CHUNK].copy_from_slice(words);
            self.table_writes.push(base..base + BRICKS_PER_CHUNK);
        }
        svo::PTR_FLAG | (if coarse { COARSE_FLAG } else { 0 }) | slot
    }

    fn table_slot(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, index: usize) -> Option<u32> {
        if let Some(&slot) = self.chunk_slot.get(&index) { return Some(slot); }
        if self.table_alloc.next == self.table_alloc.capacity && self.table_alloc.free.is_empty() { self.grow_tables(device, queue); }
        let slot = self.table_alloc.alloc()?;
        self.chunk_slot.insert(index, slot);
        Some(slot)
    }

    fn update_chunk(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &World, index: usize, mask: u64) {
        self.reserve_nodes(device, queue);
        let lod_mask=self.lod_pending.remove(&index).unwrap_or(mask);
        if mask != 0 { self.changed_regions.push(index); self.stats.chunks += 1; }
        let hidden = self.hidden.get(&index).cloned().unwrap_or_default();
        // A solid uniform region can only hide a cell as explicit chunks.
        let expanded;
        let chunk = match world.chunk(index) {
            Chunk::Uniform(m) if !hidden.is_empty() && *m != AIR => {
                expanded = Chunk::Bricked(Box::new(std::array::from_fn(|_| Brick::Uniform(*m))));
                &expanded
            }
            chunk => chunk,
        };
        if self.rt_track && mask != 0 { self.rt_changes.push((index, crate::rt::region_prims(chunk, &hidden))); }
        let coords = self.region_coords(index);
        let previous = self.region_entry(index);
        let entry = match chunk {
            Chunk::Uniform(m) => { self.release_chunk(index); UNIFORM_FLAG | *m as u32 }
            Chunk::Procedural => { self.release_chunk(index); PROCEDURAL_FLAG }
            Chunk::Coarse(_) if mask == 0 => previous,
            Chunk::Coarse(data) => {
                self.release_chunk(index);
                let Some(slot) = self.table_slot(device, queue, index) else { return };
                let words = std::array::from_fn(|b| UNIFORM_FLAG | data[b] as u32);
                self.chunk_words[slot as usize] = words;
                self.build_region(coords, &words, true, slot)
            }
            Chunk::Bricked(bricks) => {
                // NOTE: a coarse proxy's chunk words are silhouette samples, not bricks.
                // A partial dirty mask after it would keep those samples for every clean chunk
                // and show 8³ holes (air samples) or blocks, so the whole region is rebuilt.
                if previous & COARSE_FLAG != 0 { self.release_chunk(index); }
                let was_new = !self.chunk_slot.contains_key(&index);
                let Some(slot) = self.table_slot(device, queue, index) else { return };
                let mut words = self.chunk_words[slot as usize];
                if was_new { words = [UNIFORM_FLAG; BRICKS_PER_CHUNK]; }
                let mut cells = Vec::new();
                for (b, brick) in bricks.iter().enumerate() {
                    if !was_new && mask & (1u64 << b) == 0 { continue; }
                    cells.clear();
                    cells.extend(hidden.iter().filter(|&&(hb, _)| hb as usize == b).map(|&(_, v)| v));
                    let old = words[b];
                    words[b] = match masked_brick_entry(brick, &cells) {
                        Ok(uniform) => { if old & UNIFORM_FLAG == 0 { self.brick_alloc.release(old); } uniform }
                        Err(data) => {
                            let target = if old & UNIFORM_FLAG == 0 { Some(old) } else { self.alloc_brick(device, queue) };
                            let Some(t) = target else { panic!("resident detail exceeds GPU chunk budget"); };
                            self.brick_writes.push(BrickUpload { slot: t, data: *data, lod: brick_lod(&data) });
                            self.stats.bricks += 1;
                            t
                        }
                    };
                }
                self.chunk_words[slot as usize] = words;
                let word = self.build_region(coords, &words, false, slot);
                // Equal uniform chunks collapse the region into a leaf with no dense bricks left.
                if word & svo::PTR_FLAG == 0 { self.release_chunk(index); }
                word
            }
        };
        if entry & svo::PTR_FLAG != 0 {
            let slot = self.chunk_slot[&index];
            let n = world.dims();
            let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n*n)) * 32;
            let sample = |local: IVec3| {
                let p=origin+local;
                let mut m=if local.cmpge(IVec3::ZERO).all() && local.cmplt(IVec3::splat(32)).all() {
                    match chunk {
                        Chunk::Bricked(b) => match &b[brick_index(local.x,local.y,local.z)] {
                            Brick::Uniform(m) => *m,
                            Brick::Dense(d) => d[voxel_index(local.x,local.y,local.z)],
                        },
                        Chunk::Coarse(b) => b[brick_index(local.x,local.y,local.z)],
                        _ => world.get(p),
                    }
                } else { world.get(p) };
                // The same hidden-cell set is used on both sides of region borders.
                if let Some(r)=world.chunk_index(World::chunk_of(p)) {
                    if let Some(hidden)=self.hidden.get(&r) {
                        let l=p-World::chunk_of(p)*32;
                        if hidden.contains(&(brick_index(l.x,l.y,l.z) as u8,voxel_index(l.x,l.y,l.z) as u16)) { m=AIR; }
                    }
                }
                m
            };
            let cache=self.lod_cache.entry(index).or_default();
            let changed=update_lod(cache,lod_mask,sample,world.materials());
            let base=slot as usize*TABLE_WORDS;
            for i in changed {
                let words=pack_lod(cache[i]);
                let start=base+BRICKS_PER_CHUNK+i*4;
                if self.tables[start..start+4] != words {
                    self.tables[start..start+4].copy_from_slice(&words);
                    self.table_writes.push(start..start+4);
                }
            }
        }

        if previous != entry {
            let holds = |e: u32| e != PROCEDURAL_FLAG && (e & UNIFORM_FLAG == 0 || e & 0xFF != AIR as u32);
            let (was, is) = (holds(previous), holds(entry));
            if was || is {
                let shell = self.shell_of(index, world.center());
                if self.explicit_shells.len() <= shell { self.explicit_shells.resize(shell + 1, 0); }
                if was { self.explicit_shells[shell] -= 1; }
                if is { self.explicit_shells[shell] += 1; }
            }
            if self.svo_enabled {
                self.svo.set_region(coords, entry);
            } else {
                let address = self.grid_address(device, queue, index);
                self.grid[address] = entry;
                self.grid_writes.push(address..address + 1);
                if entry == PROCEDURAL_FLAG {
                    let roots = (self.dims.div_ceil(8) as usize).pow(3);
                    let page = roots + (address - roots) / 512 * 512;
                    if self.grid[page..page + 512].iter().all(|&v| v == PROCEDURAL_FLAG) {
                        let r = self.dims.div_ceil(8) as usize;
                        let c = coords.as_uvec3();
                        let root = (c.x / 8) as usize + (c.y / 8) as usize * r + (c.z / 8) as usize * r * r;
                        self.grid[root] = PROCEDURAL_FLAG;
                        self.grid_writes.push(root..root + 1);
                        self.free_pages.push(page);
                    }
                }
            }
        }
    }

    fn release_chunk(&mut self, index: usize) {
        self.lod_cache.remove(&index);
        let Some(slot) = self.chunk_slot.remove(&index) else { return };
        for &e in &self.chunk_words[slot as usize] {
            if e & UNIFORM_FLAG == 0 { self.brick_alloc.release(e); }
        }
        self.chunk_words[slot as usize] = [UNIFORM_FLAG; BRICKS_PER_CHUNK];
        self.table_alloc.release(slot);
    }

    fn alloc_brick(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<u32> {
        if let Some(b) = self.brick_alloc.alloc() { return Some(b); }
        let old = self.brick_alloc.capacity as u64;
        let new = ((old * 3 / 2 + 4096) * BRICK_STRIDE).min(self.max_buffer_bytes) / BRICK_STRIDE;
        if new <= old { return None; }
        self.flush_uploads(queue);
        self.brick_buf = grow_buffer(device, queue, &self.brick_buf, new * BRICK_STRIDE, "voxel chunks");
        self.brick_lod_buf = grow_buffer(device, queue, &self.brick_lod_buf, new * LOD_STRIDE, "chunk lod");
        self.brick_alloc.capacity = new as u32;
        self.generation += 1;
        self.brick_alloc.alloc()
    }

    fn grow_tables(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let old = self.table_alloc.capacity as u64;
        let new = ((old * 3 / 2 + 256) * TABLE_STRIDE).min(self.max_buffer_bytes) / TABLE_STRIDE;
        if new <= old { return; }
        self.flush_uploads(queue);
        self.table_buf = grow_buffer(device, queue, &self.table_buf, new * TABLE_STRIDE, "region tables");
        self.tables.resize(new as usize * TABLE_WORDS, 0);
        self.chunk_words.resize(new as usize, [UNIFORM_FLAG; BRICKS_PER_CHUNK]);
        self.table_alloc.capacity = new as u32;
        self.generation += 1;
    }
}
fn create_init(device: &wgpu::Device, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (data.len() as u64).max(16).next_multiple_of(4),
        usage,
        mapped_at_creation: true,
    });
    buffer.slice(..).get_mapped_range_mut().unwrap().slice(..data.len()).copy_from_slice(data);
    buffer.unmap();
    buffer
}

/// Reallocates a buffer and copies the old contents.
///
/// The copy is submitted immediately: `queue.write_buffer` calls made afterwards target the new
/// buffer and run at the start of the next submit, so they must not be overwritten by a copy
/// recorded later in the same frame.
fn grow_buffer(device: &wgpu::Device, queue: &wgpu::Queue, old: &wgpu::Buffer, size: u64, label: &str) -> wgpu::Buffer {
    let new = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: old.usage(), mapped_at_creation: false });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("grow") });
    encoder.copy_buffer_to_buffer(old, 0, &new, 0, old.size());
    queue.submit([encoder.finish()]);
    log::info!("grew {label} buffer to {} MiB", size / (1024 * 1024));
    new
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_updates_ignore_order_duplicates_and_unchanged_cells() {
        let a=IVec3::new(1,1,1);
        let b=IVec3::new(9,1,1);
        let previous=group_hidden(2,[a,b]);
        assert!(hidden_changes(&previous,&group_hidden(2,[b,a,a])).is_empty());
        let removed=hidden_changes(&previous,&group_hidden(2,[a]));
        assert_eq!(removed,vec![(0,2)],"only the changed chunk is dirty");
        assert_eq!(hidden_changes(&group_hidden(2,[a]),&previous),vec![(0,2)]);
        let moved=hidden_changes(&previous,&group_hidden(2,[a,b+IVec3::X]));
        assert_eq!(moved,vec![(0,2)],"moving inside a chunk still refreshes it");
    }

    #[test]
    fn incremental_lod_matches_rebuild_and_skips_unchanged_work() {
        let registry=vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let material=registry.require("regolith").unwrap();
        let mut data=vec![AIR;34*34*34];
        for z in -1i32..33 { for y in -1i32..16 { for x in -1i32..33 {
            data[((x+1)+(y+1)*34+(z+1)*34*34) as usize]=material;
        } } }
        let mut cache=Vec::new();
        let sample=|p:IVec3| data[((p.x+1)+(p.y+1)*34+(p.z+1)*34*34) as usize];
        update_lod(&mut cache,u64::MAX,sample,&registry);
        let count=std::cell::Cell::new(0usize);
        let changed=update_lod(&mut cache,0,|p| { count.set(count.get()+1); sample(p) },&registry);
        assert!(changed.is_empty()); assert_eq!(count.get(),0);
        // Repeated edits cross chunk boundaries. Include their one-chunk face halo.
        let mask=(1u64<<0)|(1u64<<1)|(1u64<<4)|(1u64<<16)|(1u64<<5)|(1u64<<17);
        let start=std::time::Instant::now();
        for step in 0..16 {
            let x=7+step%2;
            let i=(x+1)+(7+1)*34+(7+1)*34*34;
            data[i]=if step%3==0 { AIR } else { material };
            let changed=update_lod(&mut cache,mask,|p| {
                count.set(count.get()+1);
                data[((p.x+1)+(p.y+1)*34+(p.z+1)*34*34) as usize]
            },&registry);
            assert!(changed.len()<4681/8);
            let expected=region_lod(&data,&registry);
            let actual:Vec<_>=cache.iter().copied().flat_map(pack_lod).collect();
            for (i,(a,b)) in actual.iter().zip(&expected).enumerate() { assert_eq!(a,b,"edit {step}, word {i}"); }
        }
        assert!(count.get()<16*32768,"bounded work for four touched chunks");
        eprintln!("16 incremental edits + full-reference comparisons: {:?}; incremental sample calls: {}",start.elapsed(),count.get());
    }

    #[test]
    fn region_pyramid_averages_all_colors_and_excludes_internal_faces() {
        let registry = vi_core::MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap();
        let a = registry.require("regolith").unwrap();
        let b = registry.require("basalt").unwrap();
        let mut data = vec![AIR;34*34*34];
        for z in 0..32 { for y in 0..32 { for x in 0..32 {
            data[(x+1)+(y+1)*34+(z+1)*34*34] = if x<16 { a } else { b };
        } } }
        let lod = region_lod(&data,&registry);
        assert_eq!(lod.len(),4681*4);
        let root = &lod[lod.len()-4..];
        assert_eq!(root[0]&65535,32768);
        assert_eq!(root[3],6*32*32,"only outer faces count");
        assert_eq!(root[2],0,"closed cube has cancelling face normals");
        let expected = (Vec3::from_array(registry.get(a).color)+Vec3::from_array(registry.get(b).color))*0.5;
        for c in 0..3 {
            let actual = ((root[1]>>(c*8))&255) as f32/255.0;
            assert!((actual-expected[c]).abs()<=1.0/255.0);
        }
        // A half-space extending through the halo has only its upward-facing surface.
        for z in -1i32..33 { for y in -1i32..33 { for x in -1i32..33 {
            data[((x+1)+(y+1)*34+(z+1)*34*34) as usize] = if y<16 { a } else { AIR };
        } } }
        let lod = region_lod(&data,&registry);
        let root = &lod[lod.len()-4..];
        assert_eq!(root[0]&65535,16384);
        assert_eq!(root[3],1024);
        assert_eq!(root[2],511<<10);
    }

    #[test]
    fn upload_ranges_preserve_reused_page_updates_and_skip_gaps() {
        // A page clear overlaps its later cell writes; another table is independent.
        let ranges = vec![200..201, 100..612, 613..620, 612..613, 900..910, 110..111];
        assert_eq!(merged_ranges(ranges), vec![100..620, 900..910]);
    }

    #[test]
    #[ignore = "requires a native GPU; checks live lookup changes with edits and hidden voxels"]
    fn switching_svo_preserves_voxels_and_hidden_cells() {
        fn snapshot(mirror: &GpuWorld, world: &World) -> Vec<[u32; 64]> {
            world.resident_chunks().map(|(i, _)| {
                let e = mirror.region_entry(i);
                if e & svo::PTR_FLAG == 0 { return [e; 64]; }
                if mirror.svo_enabled {
                    std::array::from_fn(|b| mirror.svo.chunk_word(e & svo::NODE_MASK,
                        IVec3::new(b as i32 % 4, b as i32 / 4 % 4, b as i32 / 16)))
                } else {
                    let base = (e & svo::NODE_MASK) as usize * TABLE_WORDS;
                    mirror.tables[base..base + 64].try_into().unwrap()
                }
            }).collect()
        }
        let gpu = pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let p = world.center().as_ivec3() + IVec3::new(37, 5, -70);
        let material = world.materials().require("regolith").unwrap();
        world.set(p, material);
        let mut mirror = GpuWorld::new(&gpu.device, &gpu.queue, &world);
        assert!(!mirror.svo_enabled);
        mirror.set_hidden([p]);
        mirror.enable_rt_tracking(&world, false);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        let before = snapshot(&mirror, &world);
        let generation = mirror.generation;
        mirror.set_svo_enabled(&gpu.device, &gpu.queue, &world, true);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(mirror.generation > generation);
        assert!(mirror.rt_track && !mirror.rt_coarse);
        assert_eq!(mirror.hidden, group_hidden(mirror.dims, [p]));
        // Dense-slot numbers may change during a rebuild. This region is masked uniform air,
        // so validate its actual word rather than allocator identity across the whole world.
        let index = world.chunk_index(World::chunk_of(p)).unwrap();
        let coords = mirror.region_coords(index);
        let e = mirror.region_entry(index);
        let b = (p - coords * 32) / 8;
        let word = if e & svo::PTR_FLAG == 0 { e } else { mirror.svo.chunk_word(e & svo::NODE_MASK, b) };
        let flat_word = before[world.resident_chunks().position(|(i, _)| i == index).unwrap()][(b.x+b.y*4+b.z*16) as usize];
        assert_eq!(word, flat_word);
        world.set(p + IVec3::X, material);
        mirror.set_hidden([]);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        let before = snapshot(&mirror, &world);
        mirror.set_svo_enabled(&gpu.device, &gpu.queue, &world, false);
        mirror.sync(&gpu.device, &gpu.queue, &mut world);
        let after = snapshot(&mirror, &world);
        for (a, b) in before.iter().zip(&after) {
            for (&a, &b) in a.iter().zip(b) {
                if a & (UNIFORM_FLAG | PROCEDURAL_FLAG) != 0 { assert_eq!(a, b); }
            }
        }
        assert!(mirror.hidden.is_empty());
        assert!(!mirror.svo_enabled);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    #[ignore = "requires a native GPU; validates sparse LOD uploads and RT invalidation"]
    fn unchanged_lod_refresh_uploads_nothing_and_does_not_rebuild_rt() {
        let gpu=pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(),None)).unwrap();
        let mut world=vi_world::test_util::small_world(64);
        let mut p=world.center().as_ivec3()+IVec3::new(37,5,-70);
        p.x=(p.x & !31)+31;
        let material=world.materials().require("regolith").unwrap();
        world.set(p,AIR);
        world.set(p+IVec3::X,material);
        world.set(p,material);
        let mut mirror=GpuWorld::new(&gpu.device,&gpu.queue,&world);
        mirror.enable_rt_tracking(&world, true);
        mirror.sync(&gpu.device,&gpu.queue,&mut world);
        mirror.take_rt_changes();
        let index=world.chunk_index(World::chunk_of(p)).unwrap();
        mirror.stats.upload_bytes=0;
        mirror.update_chunk(&gpu.device,&gpu.queue,&world,index,0);
        mirror.flush_uploads(&gpu.queue);
        assert_eq!(mirror.stats.upload_bytes,0);
        assert!(mirror.take_rt_changes().is_empty());
        let neighbor=world.chunk_index(World::chunk_of(p+IVec3::X)).unwrap();
        let normal=mirror.lod_cache[&neighbor].last().unwrap().normal;
        world.set(p,AIR);
        mirror.sync(&gpu.device,&gpu.queue,&mut world);
        assert_ne!(normal,mirror.lod_cache[&neighbor].last().unwrap().normal,"adjacent region normal must refresh");
        let changes=mirror.take_rt_changes();
        assert!(changes.iter().all(|(i,_)| *i != neighbor),"normal-only change must not rebuild neighbor RT");
        assert!(mirror.stats.upload_bytes<20_000,"one edit uploaded {} bytes",mirror.stats.upload_bytes);
        eprintln!("one voxel edit: {} bytes uploaded",mirror.stats.upload_bytes);
    }

    #[test]
    #[ignore = "requires a native GPU device for the mirrored buffers"]
    fn partial_update_after_coarse_proxy_rebuilds_every_chunk_entry() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(96);
        let p = world.center().as_ivec3() + glam::IVec3::Y * 40;
        let i = world.chunk_index(World::chunk_of(p)).unwrap();
        let mut gpu_world = GpuWorld::new_with_svo(&gpu.device, &gpu.queue, &world, true);
        world.apply_simulation_updates(vec![(i as u32, u64::MAX, Chunk::Coarse(Box::new([AIR; BRICKS_PER_CHUNK])), true)]);
        gpu_world.sync(&gpu.device, &gpu.queue, &mut world);
        world.materialize(i);
        world.drain_dirty();
        // Only one chunk is marked dirty, as a simulation edit relative to its own copy would be.
        gpu_world.update_chunk(&gpu.device, &gpu.queue, &world, i, 1);
        let coords = gpu_world.region_coords(i);
        let entry = gpu_world.svo.get(coords);
        assert_eq!(entry & (COARSE_FLAG | UNIFORM_FLAG | PROCEDURAL_FLAG), 0);
        let node = entry & svo::NODE_MASK;
        let Chunk::Bricked(bricks) = world.chunk(i) else { panic!("expected bricked storage") };
        for (b, brick) in bricks.iter().enumerate() {
            let word = gpu_world.svo.chunk_word(node, IVec3::new(b as i32 % 4, b as i32 / 4 % 4, b as i32 / 16));
            match brick_entry(brick) {
                Ok(uniform) => assert_eq!(word, uniform, "chunk {b}"),
                Err(_) => assert_eq!(word & UNIFORM_FLAG, 0, "chunk {b}"),
            }
        }
    }

    #[test]
    fn hidden_cells_group_by_region_chunk_and_voxel() {
        let world = vi_world::test_util::small_world(64);
        let dims = world.dims() as u32;
        let p = world.center().as_ivec3() + IVec3::new(37, 5, -70);
        let grouped = group_hidden(dims, [p, IVec3::splat(-1), IVec3::splat(dims as i32 * CHUNK_SIZE)]);
        let index = world.chunk_index(World::chunk_of(p)).unwrap();
        let l = p - World::chunk_of(p) * CHUNK_SIZE;
        assert_eq!(grouped.len(), 1, "cells outside the world are dropped");
        assert_eq!(grouped[&index], vec![(brick_index(l.x, l.y, l.z) as u8, voxel_index(l.x, l.y, l.z) as u16)]);
    }

    #[test]
    fn masked_chunks_hide_only_listed_voxels() {
        assert_eq!(masked_brick_entry(&Brick::Uniform(7), &[]), Ok(UNIFORM_FLAG | 7));
        let Err(data) = masked_brick_entry(&Brick::Uniform(7), &[0, 511]) else { panic!("expected dense data") };
        assert_eq!((data[0], data[1], data[510], data[511]), (AIR, 7, 7, AIR));
        let mut dense = Box::new([AIR; BRICK_VOLUME]);
        dense[42] = 3;
        // Hiding the only solid voxel leaves a uniform air chunk.
        assert_eq!(masked_brick_entry(&Brick::Dense(dense), &[42]), Ok(UNIFORM_FLAG | AIR as u32));
    }

    #[test]
    fn lod_masks_follow_half_fill_rule() {
        let mut data = [AIR; BRICK_VOLUME];
        // Bottom half filled with material 3, one stray voxel of 5 on top.
        for z in 0..8 {
            for y in 0..4 {
                for x in 0..8 {
                    data[x + y * 8 + z * 64] = 3;
                }
            }
        }
        data[7 + 7 * 8 + 7 * 64] = 5;
        let lod = brick_lod(&data);
        let mask2 = lod[0] as u64 | (lod[1] as u64) << 32;
        // 2-cells with y-cell 0 or 1 are full, 2 and 3 empty (the stray voxel is 1 of 8).
        for i in 0..64u32 {
            let cy = (i / 4) % 4;
            assert_eq!(mask2 >> i & 1 == 1, cy < 2, "2-cell {i}");
        }
        assert_eq!(lod[2] & 0xff, 0b0011_0011, "lower 4-cells solid");
        assert_eq!((lod[2] >> 8) & 0xff, 3, "dominant material");
        assert_eq!((lod[2] >> 16) & 1, 1, "half-full brick counts as solid");
    }
}
