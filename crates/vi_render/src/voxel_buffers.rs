use vi_core::{MaterialId, AIR};
use vi_world::{Brick, Chunk, World, BRICKS_PER_CHUNK, BRICK_VOLUME};

/// Entry flag: the low 8 bits hold a material for the whole cell instead of a slot index.
pub const UNIFORM_FLAG: u32 = 0x8000_0000;
const NO_SLOT: u32 = u32::MAX;
const TABLE_STRIDE: u64 = (BRICKS_PER_CHUNK * 4) as u64;
const BRICK_STRIDE: u64 = BRICK_VOLUME as u64;
/// Bytes of level-of-detail data per brick slot (see [`brick_lod`]).
const LOD_STRIDE: u64 = 16;

/// Upload counters for the debug overlay.
#[derive(Clone, Copy, Debug, Default)]
pub struct UploadStats {
    pub chunks: u32,
    pub bricks: u32,
    pub bricks_in_use: u32,
    pub brick_capacity: u32,
    pub gpu_bytes: u64,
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

/// GPU mirror of the voxel world as a three-level sparse grid:
/// `grid` (one entry per chunk) → `tables` (64 brick entries per dense chunk) → `bricks` (8³ u8).
///
/// Buried procedural chunks are uploaded as a uniform proxy material: rays can't reach them
/// until something is dug, and digging materializes them on the CPU, which re-uploads them.
pub struct GpuWorld {
    dims: u32,
    grid: Vec<u32>,
    chunk_slot: Vec<u32>,
    tables: Vec<u32>,
    table_alloc: SlotAlloc,
    brick_alloc: SlotAlloc,
    max_buffer_bytes: u64,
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
    /// Builds all buffers from the current world in one pass, writing brick data straight into
    /// mapped memory to avoid a second multi-hundred-megabyte staging copy.
    pub fn new(device: &wgpu::Device, world: &World) -> Self {
        let dims = world.dims() as u32;
        let chunk_count = world.chunk_count();
        let generator = world.generator();

        let mut dense_chunks = 0u32;
        let mut dense_bricks = 0u32;
        for i in 0..chunk_count {
            if let Chunk::Bricked(bricks) = world.chunk(i) {
                dense_chunks += 1;
                dense_bricks += bricks.iter().filter(|b| brick_entry(b).is_err()).count() as u32;
            }
        }

        let limits = device.limits();
        let max_buffer_bytes = limits.max_storage_buffer_binding_size as u64 & !0xff;
        let max_buffer_bytes = max_buffer_bytes.min(limits.max_buffer_size);
        let brick_capacity = ((dense_bricks as u64 * 5 / 4 + 16_384) * BRICK_STRIDE).min(max_buffer_bytes) / BRICK_STRIDE;
        let table_capacity = ((dense_chunks as u64 * 5 / 4 + 1024) * TABLE_STRIDE).min(max_buffer_bytes) / TABLE_STRIDE;
        if (dense_bricks as u64) > brick_capacity {
            log::error!("brick pool exceeds GPU limits: {dense_bricks} bricks, capacity {brick_capacity}");
        }

        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let brick_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bricks"),
            size: brick_capacity * BRICK_STRIDE,
            usage,
            mapped_at_creation: true,
        });

        let mut lods = vec![[0u32; 4]; brick_capacity as usize];
        let mut grid = vec![UNIFORM_FLAG; chunk_count];
        let mut chunk_slot = vec![NO_SLOT; chunk_count];
        let mut tables = Vec::with_capacity(table_capacity as usize * BRICKS_PER_CHUNK);
        let mut table_alloc = SlotAlloc { next: 0, capacity: table_capacity as u32, free: Vec::new() };
        let mut brick_alloc = SlotAlloc { next: 0, capacity: brick_capacity as u32, free: Vec::new() };
        {
            let mut mapped = brick_buf.slice(..).get_mapped_range_mut();
            for i in 0..chunk_count {
                grid[i] = match world.chunk(i) {
                    Chunk::Uniform(m) => UNIFORM_FLAG | *m as u32,
                    Chunk::Procedural => UNIFORM_FLAG | generator.approx_material(world.chunk_coord(i)) as u32,
                    Chunk::Bricked(bricks) => {
                        // Grid already defaults to uniform air.
                        let Some(slot) = table_alloc.alloc() else { continue };
                        chunk_slot[i] = slot;
                        for brick in bricks.iter() {
                            let entry = match brick_entry(brick) {
                                Ok(entry) => entry,
                                Err(data) => match brick_alloc.alloc() {
                                    Some(b) => {
                                        let start = (b as u64 * BRICK_STRIDE) as usize;
                                        mapped[start..start + BRICK_VOLUME].copy_from_slice(&data[..]);
                                        lods[b as usize] = brick_lod(data);
                                        b
                                    }
                                    None => UNIFORM_FLAG | AIR as u32,
                                },
                            };
                            tables.push(entry);
                        }
                        slot
                    }
                };
            }
        }
        brick_buf.unmap();
        tables.resize(table_capacity as usize * BRICKS_PER_CHUNK, UNIFORM_FLAG);

        let grid_buf = create_init(device, "grid", bytemuck::cast_slice(&grid), usage);
        let table_buf = create_init(device, "tables", bytemuck::cast_slice(&tables), usage);
        let brick_lod_buf = create_init(device, "brick lod", bytemuck::cast_slice(&lods), usage);

        let mut world_gpu = Self {
            dims,
            grid,
            chunk_slot,
            tables,
            table_alloc,
            brick_alloc,
            max_buffer_bytes,
            grid_buf,
            table_buf,
            brick_buf,
            brick_lod_buf,
            generation: 0,
            stats: UploadStats::default(),
        };
        world_gpu.refresh_stats();
        world_gpu
    }

    pub fn dims(&self) -> u32 {
        self.dims
    }

    fn refresh_stats(&mut self) {
        self.stats.bricks_in_use = self.brick_alloc.in_use();
        self.stats.brick_capacity = self.brick_alloc.capacity;
        self.stats.gpu_bytes = self.grid_buf.size() + self.table_buf.size() + self.brick_buf.size() + self.brick_lod_buf.size();
    }

    /// Uploads every chunk the world marked dirty since the last call.
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut World) {
        self.stats.chunks = 0;
        self.stats.bricks = 0;
        for (index, mask) in world.drain_dirty() {
            self.update_chunk(device, queue, world, index as usize, mask);
        }
        self.refresh_stats();
    }

    fn update_chunk(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &World, index: usize, mask: u64) {
        self.stats.chunks += 1;
        let entry = match world.chunk(index) {
            Chunk::Uniform(m) => {
                self.release_chunk(index);
                UNIFORM_FLAG | *m as u32
            }
            Chunk::Procedural => {
                self.release_chunk(index);
                UNIFORM_FLAG | world.generator().approx_material(world.chunk_coord(index)) as u32
            }
            Chunk::Bricked(bricks) => {
                let mut mask = mask;
                let mut slot = self.chunk_slot[index];
                if slot == NO_SLOT {
                    slot = match self.table_alloc.alloc() {
                        Some(s) => s,
                        None => {
                            self.grow_tables(device, queue);
                            match self.table_alloc.alloc() {
                                Some(s) => s,
                                None => return,
                            }
                        }
                    };
                    self.chunk_slot[index] = slot;
                    let base = slot as usize * BRICKS_PER_CHUNK;
                    self.tables[base..base + BRICKS_PER_CHUNK].fill(UNIFORM_FLAG);
                    mask = u64::MAX;
                }
                let base = slot as usize * BRICKS_PER_CHUNK;
                for (b, brick) in bricks.iter().enumerate() {
                    if mask & (1u64 << b) == 0 {
                        continue;
                    }
                    let old = self.tables[base + b];
                    let new = match brick_entry(brick) {
                        Ok(uniform) => {
                            if old & UNIFORM_FLAG == 0 {
                                self.brick_alloc.release(old);
                            }
                            uniform
                        }
                        Err(data) => {
                            let target = if old & UNIFORM_FLAG == 0 { Some(old) } else { self.alloc_brick(device, queue) };
                            match target {
                                Some(t) => {
                                    queue.write_buffer(&self.brick_buf, t as u64 * BRICK_STRIDE, &data[..]);
                                    queue.write_buffer(&self.brick_lod_buf, t as u64 * LOD_STRIDE, bytemuck::cast_slice(&brick_lod(data)));
                                    self.stats.bricks += 1;
                                    t
                                }
                                None => UNIFORM_FLAG | AIR as u32,
                            }
                        }
                    };
                    self.tables[base + b] = new;
                }
                queue.write_buffer(
                    &self.table_buf,
                    slot as u64 * TABLE_STRIDE,
                    bytemuck::cast_slice(&self.tables[base..base + BRICKS_PER_CHUNK]),
                );
                slot
            }
        };
        if self.grid[index] != entry {
            self.grid[index] = entry;
            queue.write_buffer(&self.grid_buf, index as u64 * 4, bytemuck::bytes_of(&entry));
        }
    }

    fn release_chunk(&mut self, index: usize) {
        let slot = self.chunk_slot[index];
        if slot == NO_SLOT {
            return;
        }
        let base = slot as usize * BRICKS_PER_CHUNK;
        for b in 0..BRICKS_PER_CHUNK {
            let e = self.tables[base + b];
            if e & UNIFORM_FLAG == 0 {
                self.brick_alloc.release(e);
            }
        }
        self.table_alloc.release(slot);
        self.chunk_slot[index] = NO_SLOT;
    }

    fn alloc_brick(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<u32> {
        if let Some(b) = self.brick_alloc.alloc() {
            return Some(b);
        }
        self.grow_bricks(device, queue);
        self.brick_alloc.alloc()
    }

    fn grow_bricks(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let old = self.brick_alloc.capacity as u64;
        let new = ((old * 3 / 2 + 4096) * BRICK_STRIDE).min(self.max_buffer_bytes) / BRICK_STRIDE;
        if new <= old {
            log::error!("brick pool full at GPU limit ({old} bricks)");
            return;
        }
        self.brick_buf = grow_buffer(device, queue, &self.brick_buf, new * BRICK_STRIDE, "bricks");
        self.brick_lod_buf = grow_buffer(device, queue, &self.brick_lod_buf, new * LOD_STRIDE, "brick lod");
        self.brick_alloc.capacity = new as u32;
        self.generation += 1;
    }

    fn grow_tables(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let old = self.table_alloc.capacity as u64;
        let new = ((old * 3 / 2 + 256) * TABLE_STRIDE).min(self.max_buffer_bytes) / TABLE_STRIDE;
        if new <= old {
            log::error!("chunk table pool full at GPU limit ({old} chunks)");
            return;
        }
        self.table_buf = grow_buffer(device, queue, &self.table_buf, new * TABLE_STRIDE, "tables");
        self.tables.resize(new as usize * BRICKS_PER_CHUNK, UNIFORM_FLAG);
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
    buffer.slice(..).get_mapped_range_mut()[..data.len()].copy_from_slice(data);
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