use std::collections::HashMap;
use std::ops::Range;

use glam::{IVec3, Vec3};
use vi_core::{MaterialId, AIR};
use vi_world::chunk::brick_index;
use vi_world::{voxel_index, Brick, Chunk, World, BRICKS_PER_CHUNK, BRICK_VOLUME, CHUNK_SIZE};

/// Entry flag: the low 8 bits hold a material for the whole cell instead of a slot index.
pub const UNIFORM_FLAG: u32 = 0x8000_0000;
pub const PROCEDURAL_FLAG: u32 = 0x4000_0000;
pub const COARSE_FLAG: u32 = 0x2000_0000;
/// Radial bucket width of the explicit-region histogram, voxels.
const SHELL_VOXELS: f32 = 32.0;
// 64 chunk entries followed by 16³ + 8³ + 4³ + 2³ + 1 LOD records.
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
    grouped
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

/// Sparse GPU mirror: macro grid -> resident chunk pages -> brick tables -> voxel bricks.
/// Missing entries use the procedural silhouette; cold edits retain coarse brick materials.
pub struct GpuWorld {
    /// Regions whose GPU representation changed since the last clipmap update.
    pub changed_regions: Vec<usize>,
    /// (region, chunk mask) edited by the simulation or flights since the renderer last took
    /// them. Whole-region uploads are streaming and stay out, so loading keeps its progressive fill.
    pub edited_chunks: Vec<(usize, u64)>,
    dims: u32,
    grid: Vec<u32>,
    chunk_slot: std::collections::HashMap<usize, u32>,
    tables: Vec<u32>,
    table_alloc: SlotAlloc,
    brick_alloc: SlotAlloc,
    max_buffer_bytes: u64,
    /// Used prefix of the macro grid and its allocated chunk pages.
    grid_used: usize,
    free_pages: Vec<usize>,
    pending: std::collections::HashMap<usize, u64>,
    /// Destination cells of voxels drawn as moving cubes. The GPU copy holds air there, so rays
    /// never see a grain twice and the shaders need no per-step lookup.
    hidden: HiddenCells,
    /// Regions that may hold explicit solids (anything but procedural or uniform air), counted per
    /// shell of [`SHELL_VOXELS`] around the moon centre; see [`Self::explicit_radius`].
    explicit_shells: Vec<u32>,
    grid_writes: Vec<Range<usize>>,
    table_writes: Vec<Range<usize>>,
    brick_writes: Vec<BrickUpload>,
    first_upload: bool,
    /// Occupancy of every updated region for the ray tracing mirror, while tracking is enabled.
    rt_track: bool,
    rt_changes: Vec<(usize, Vec<crate::rt::Prim>)>,
    pub grid_buf: wgpu::Buffer,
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

// All levels are built once per changed region, never by the pixel shader.
fn region_lod(data: &[MaterialId], registry: &vi_core::MaterialRegistry) -> Vec<u32> {
    let solid = |x: i32, y: i32, z: i32| -> bool {
        let m = data[((x + 1) + (y + 1) * 34 + (z + 1) * 34 * 34) as usize];
        m != AIR && !registry.get(m).invisible
    };
    let mut cells = Vec::with_capacity(32768);
    for z in 0..32 { for y in 0..32 { for x in 0..32 {
        let m = data[((x+1)+(y+1)*34+(z+1)*34*34) as usize];
        let mut cell = LodCell::default();
        if solid(x,y,z) {
            cell.count = 1;
            cell.color = Vec3::from_array(registry.get(m).color);
            cell.material = m as u32;
            for axis in [IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z] {
                if !solid(x+axis.x,y+axis.y,z+axis.z) {
                    cell.normal += axis.as_vec3(); cell.area += 1;
                }
            }
        }
        cells.push(cell);
    } } }
    let mut words = Vec::with_capacity(4681*4);
    let mut side = 32;
    while side > 1 {
        let n = side / 2;
        let mut next = Vec::with_capacity(n*n*n);
        for z in 0..n { for y in 0..n { for x in 0..n {
            let mut cell = LodCell::default();
            let mut largest = 0;
            for dz in 0..2 { for dy in 0..2 { for dx in 0..2 {
                let child = cells[(2*x+dx)+(2*y+dy)*side+(2*z+dz)*side*side];
                cell.count += child.count; cell.color += child.color;
                cell.normal += child.normal; cell.area += child.area;
                if child.count > largest { largest = child.count; cell.material = child.material; }
            } } }
            let color = cell.color / cell.count.max(1) as f32;
            let rgb = color.clamp(Vec3::ZERO,Vec3::ONE) * 255.0;
            let normal = cell.normal / cell.area.max(1) as f32;
            let enc = |v: f32| ((v.clamp(-1.0,1.0)*511.0).round() as i32 as u32) & 1023;
            words.extend_from_slice(&[
                cell.count | (cell.material << 16),
                (rgb.x.round() as u32) | ((rgb.y.round() as u32)<<8) | ((rgb.z.round() as u32)<<16),
                enc(normal.x) | (enc(normal.y)<<10) | (enc(normal.z)<<20),
                cell.area,
            ]);
            next.push(cell);
        } } }
        cells = next; side = n;
    }
    words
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
    /// Sparse 256³-voxel macro grid -> optional 8³ chunk pages -> brick tables.
    /// Unresident entries use the shared procedural silhouette, never an air placeholder.
    pub fn new(device: &wgpu::Device, _queue: &wgpu::Queue, world: &World) -> Self {
        let dims = world.dims() as u32;
        let roots = dims.div_ceil(8);
        let root_count = roots.pow(3) as usize;
        let limits = device.limits();
        let max_buffer_bytes = (limits.max_storage_buffer_binding_size as u64 & !0xff).min(limits.max_buffer_size);
        let grid = vec![PROCEDURAL_FLAG; root_count + 65_536];
        let tables = vec![UNIFORM_FLAG; 1024 * TABLE_WORDS];
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mut result = Self {
            dims, grid_used: root_count, free_pages: Vec::new(), chunk_slot: std::collections::HashMap::new(),
            pending: world.resident_chunks().map(|(i, _)| (i, u64::MAX)).collect(),
            grid_writes: Vec::new(), table_writes: Vec::new(), brick_writes: Vec::new(), first_upload: true,
            rt_track: false, rt_changes: Vec::new(),
            hidden: HiddenCells::new(),
            explicit_shells: Vec::new(),
            table_alloc: SlotAlloc { next: 0, capacity: 1024, free: Vec::new() },
            brick_alloc: SlotAlloc { next: 0, capacity: 16_384, free: Vec::new() },
            max_buffer_bytes,
            grid_buf: create_init(device, "sparse grid", bytemuck::cast_slice(&grid), usage),
            table_buf: create_init(device, "region tables", bytemuck::cast_slice(&tables), usage),
            brick_buf: create_init(device, "voxel chunks", &vec![0; 16_384 * BRICK_VOLUME], usage),
            brick_lod_buf: create_init(device, "chunk lod", &vec![0; 16_384 * LOD_STRIDE as usize], usage),
            grid, tables, generation: 0, stats: UploadStats::default(), changed_regions: Vec::new(), edited_chunks: Vec::new(),
        };
        result.refresh_stats();
        result
    }

    pub fn dims(&self) -> u32 { self.dims }

    /// Starts collecting per-region occupancy for [`crate::rt::RtScene`]. Regions already resident
    /// are queued at once; later updates arrive with the regular [`Self::sync`].
    pub fn enable_rt_tracking(&mut self, world: &World) {
        if std::mem::replace(&mut self.rt_track, true) { return; }
        for (index, chunk) in world.resident_chunks() {
            let hidden = self.hidden.get(&index).map_or(&[][..], Vec::as_slice);
            self.rt_changes.push((index, crate::rt::region_prims(chunk, hidden)));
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
        for (&index, cells) in self.hidden.iter().chain(next.iter()) {
            let mask = cells.iter().fold(0u64, |m, &(b, _)| m | 1 << b);
            *self.pending.entry(index).or_default() |= mask;
            self.edited_chunks.push((index, mask));
        }
        self.hidden = next;
    }

    fn refresh_stats(&mut self) {
        self.stats.bricks_in_use = self.brick_alloc.in_use();
        self.stats.brick_capacity = self.brick_alloc.capacity;
        self.stats.gpu_bytes = self.grid_buf.size() + self.table_buf.size() + self.brick_buf.size() + self.brick_lod_buf.size();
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
        // Surface normals depend on a one-voxel halo, including edits across region borders.
        let dirty: Vec<_> = self.pending.keys().copied().collect();
        let n = world.dims();
        for index in dirty {
            let c = IVec3::new(index as i32 % n,index as i32/n % n,index as i32/(n*n));
            for d in [IVec3::X,IVec3::Y,IVec3::Z,IVec3::NEG_X,IVec3::NEG_Y,IVec3::NEG_Z] {
                let q = c+d;
                if q.cmpge(IVec3::ZERO).all() && q.cmplt(IVec3::splat(n)).all() {
                    let neighbor = (q.x+q.y*n+q.z*n*n) as usize;
                    if self.chunk_slot.contains_key(&neighbor) { self.pending.entry(neighbor).or_insert(0); }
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
        for range in merged_ranges(std::mem::take(&mut self.grid_writes)) {
            let data = bytemuck::cast_slice(&self.grid[range.clone()]);
            queue.write_buffer(&self.grid_buf, range.start as u64 * 4, data);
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
                self.grid_buf = grow_buffer(device, queue, &self.grid_buf, size as u64 * 4, "sparse grid");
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

    fn table_slot(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, index: usize) -> Option<u32> {
        if let Some(&slot) = self.chunk_slot.get(&index) { return Some(slot); }
        if self.table_alloc.next == self.table_alloc.capacity && self.table_alloc.free.is_empty() { self.grow_tables(device, queue); }
        let slot = self.table_alloc.alloc()?;
        self.chunk_slot.insert(index, slot);
        Some(slot)
    }

    fn update_chunk(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &World, index: usize, mask: u64) {
        self.changed_regions.push(index);
        self.stats.chunks += 1;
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
        if self.rt_track { self.rt_changes.push((index, crate::rt::region_prims(chunk, &hidden))); }
        let entry = match chunk {
            Chunk::Uniform(m) => { self.release_chunk(index); UNIFORM_FLAG | *m as u32 }
            Chunk::Procedural => { self.release_chunk(index); PROCEDURAL_FLAG }
            Chunk::Coarse(data) => {
                self.release_chunk(index);
                let Some(slot) = self.table_slot(device, queue, index) else { return };
                let base = slot as usize * TABLE_WORDS;
                for (b, &m) in data.iter().enumerate() { self.tables[base + b] = UNIFORM_FLAG | m as u32; }
                self.table_writes.push(base..base + BRICKS_PER_CHUNK);
                COARSE_FLAG | slot
            }
            Chunk::Bricked(bricks) => {
                // NOTE: a coarse proxy's table holds per-chunk silhouette samples, not bricks.
                // A partial dirty mask after it would keep those samples for every clean chunk
                // and show 8³ holes (air samples) or blocks, so the whole table is rebuilt.
                if self.grid_entry(index) & COARSE_FLAG != 0 { self.release_chunk(index); }
                let was_new = !self.chunk_slot.contains_key(&index);
                let Some(slot) = self.table_slot(device, queue, index) else { return };
                let base = slot as usize * TABLE_WORDS;
                if was_new { self.tables[base..base + BRICKS_PER_CHUNK].fill(UNIFORM_FLAG); }
                let mut cells = Vec::new();
                for (b, brick) in bricks.iter().enumerate() {
                    if !was_new && mask & (1u64 << b) == 0 { continue; }
                    cells.clear();
                    cells.extend(hidden.iter().filter(|&&(hb, _)| hb as usize == b).map(|&(_, v)| v));
                    let old = self.tables[base + b];
                    self.tables[base + b] = match masked_brick_entry(brick, &cells) {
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
                self.table_writes.push(base..base + BRICKS_PER_CHUNK);
                slot
            }
        };
        if entry != PROCEDURAL_FLAG && entry & UNIFORM_FLAG == 0 {
            let n = world.dims();
            let origin = IVec3::new(index as i32 % n, index as i32 / n % n, index as i32 / (n*n)) * 32;
            let mut data = Vec::with_capacity(34*34*34);
            for z in -1..33 { for y in -1..33 { for x in -1..33 {
                let p = origin + IVec3::new(x,y,z);
                let mut m = if x>=0 && x<32 && y>=0 && y<32 && z>=0 && z<32 {
                    match chunk {
                        Chunk::Bricked(b) => match &b[brick_index(x,y,z)] {
                            Brick::Uniform(m) => *m,
                            Brick::Dense(d) => d[voxel_index(x,y,z)],
                        },
                        Chunk::Coarse(b) => b[brick_index(x,y,z)],
                        _ => world.get(p),
                    }
                } else { world.get(p) };
                if hidden.iter().any(|&(b,v)| {
                    x >= 0 && x < 32 && y >= 0 && y < 32 && z >= 0 && z < 32
                        && b as usize == brick_index(x,y,z) && v as usize == voxel_index(x,y,z)
                }) { m = AIR; }
                data.push(m);
            } } }
            let lod = region_lod(&data, world.materials());
            let base = (entry & !COARSE_FLAG) as usize * TABLE_WORDS + BRICKS_PER_CHUNK;
            self.tables[base..base+lod.len()].copy_from_slice(&lod);
            self.table_writes.push(base..base+lod.len());
        }
        let address = self.grid_address(device, queue, index);
        if self.grid[address] != entry {
            let holds = |e: u32| e != PROCEDURAL_FLAG && (e & UNIFORM_FLAG == 0 || e & 0xFF != AIR as u32);
            let (was, is) = (holds(self.grid[address]), holds(entry));
            if was || is {
                let shell = self.shell_of(index, world.center());
                if self.explicit_shells.len() <= shell { self.explicit_shells.resize(shell + 1, 0); }
                if was { self.explicit_shells[shell] -= 1; }
                if is { self.explicit_shells[shell] += 1; }
            }
            self.grid[address] = entry;
            self.grid_writes.push(address..address + 1);
        }
        if entry == PROCEDURAL_FLAG {
            let roots = self.dims.div_ceil(8) as usize;
            let root_count = roots.pow(3);
            let page = root_count + (address - root_count) / 512 * 512;
            if self.grid[page..page + 512].iter().all(|&v| v == PROCEDURAL_FLAG) {
                let n = self.dims as usize;
                let root = index % n / 8 + (index / n % n / 8) * roots + (index / (n * n) / 8) * roots * roots;
                self.grid[root] = PROCEDURAL_FLAG;
                self.grid_writes.push(root..root + 1);
                self.free_pages.push(page);
            }
        }
    }

    fn release_chunk(&mut self, index: usize) {
        let Some(slot) = self.chunk_slot.remove(&index) else { return };
        let base = slot as usize * TABLE_WORDS;
        for &e in &self.tables[base..base + BRICKS_PER_CHUNK] {
            if e & UNIFORM_FLAG == 0 { self.brick_alloc.release(e); }
        }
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
        self.tables.resize(new as usize * TABLE_WORDS, UNIFORM_FLAG);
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
    #[ignore = "requires a native GPU device for the mirrored buffers"]
    fn partial_update_after_coarse_proxy_rebuilds_every_chunk_entry() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(96);
        let p = world.center().as_ivec3() + glam::IVec3::Y * 40;
        let i = world.chunk_index(World::chunk_of(p)).unwrap();
        let mut gpu_world = GpuWorld::new(&gpu.device, &gpu.queue, &world);
        world.apply_simulation_updates(vec![(i as u32, u64::MAX, Chunk::Coarse(Box::new([AIR; BRICKS_PER_CHUNK])), true)]);
        gpu_world.sync(&gpu.device, &gpu.queue, &mut world);
        world.materialize(i);
        world.drain_dirty();
        // Only one chunk is marked dirty, as a simulation edit relative to its own copy would be.
        gpu_world.update_chunk(&gpu.device, &gpu.queue, &world, i, 1);
        let entry = gpu_world.grid_entry(i);
        assert_eq!(entry & (COARSE_FLAG | UNIFORM_FLAG | PROCEDURAL_FLAG), 0);
        let Chunk::Bricked(bricks) = world.chunk(i) else { panic!("expected bricked storage") };
        let base = entry as usize * TABLE_WORDS;
        for (b, brick) in bricks.iter().enumerate() {
            match brick_entry(brick) {
                Ok(uniform) => assert_eq!(gpu_world.tables[base + b], uniform, "chunk {b}"),
                Err(_) => assert_eq!(gpu_world.tables[base + b] & UNIFORM_FLAG, 0, "chunk {b}"),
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
