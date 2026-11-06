//! Acceleration structures over the occupancy of [`super::occupancy`].
//!
//! Every non-empty block owns a contiguous range of primitives in two shared buffers (AABBs for
//! the BLAS build, occupancy masks for the shader) and one BLAS sized for that range. A block is
//! a whole region (32³ voxels) or, with a split, an equal part of one (16³ or 8³). A single
//! TLAS holds one instance per block; its custom data is the first primitive of the range, so a
//! shader finds the chunk of a hit at `custom_data + primitive_index`.
//!
//! Edits are queued and applied in [`RtScene::build`] with a per-call build budget, so a burst of
//! digging cannot stall a frame. The AABBs, masks and BLAS of a region change together, which keeps
//! a region consistent for the whole time it is visible.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use super::occupancy::Prim;

/// Bytes of one AABB record: min and max as `vec3<f32>` (what the BLAS build reads), then the
/// primitive's lod and a spare word for the shaders.
const AABB_STRIDE: u64 = 32;
/// Bytes of one occupancy mask: 512 bits.
const MASK_STRIDE: u64 = 64;
/// Region sizes in primitives. A region owns the smallest range that fits it.
const CLASSES: [u32; 7] = [1, 2, 4, 8, 16, 32, 64];
const INITIAL_POOL: u32 = 4096;
const INITIAL_INSTANCES: u32 = 256;
const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

fn class_of(count: u32) -> usize {
    CLASSES.iter().position(|&c| count <= c).expect("a region holds at most 64 chunks")
}

fn candidate_bounds(split: usize) -> Vec<Prim> {
    (0..split.pow(3)).map(|i| {
        let p=[i%split,i/split%split,i/(split*split)];
        let min=p.map(|c| (c*32/split) as u8);
        Prim { chunk:(p[0]*4/split+p[1]*16/split+p[2]*64/split) as u8,
            min,max:min.map(|v| v+(32/split) as u8),lod:32,mask:[0;16] }
    }).collect()
}

/// Counters for the debug overlay and benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct RtStats {
    /// Regions with a BLAS.
    pub regions: u32,
    /// Chunks (AABBs) in use.
    pub prims: u32,
    /// Chunk slots allocated in the shared buffers.
    pub pool_prims: u32,
    pub tlas_instances: u32,
    /// Bytes of AABB and mask buffers (the acceleration structures themselves are not exposed by wgpu).
    pub data_bytes: u64,
    /// Regions still waiting for [`RtScene::build`].
    pub queued: u32,
}

/// What one [`RtScene::build`] call did.
#[derive(Clone, Copy, Debug, Default)]
pub struct RtBuildStats {
    pub regions: u32,
    pub removed: u32,
    pub blas_created: u32,
    pub tlas_built: bool,
    /// CPU time of the call, ms: allocation, buffer writes and command recording.
    pub cpu_ms: f32,
    pub pack_ms: f32,
    pub queued_left: u32,
}

struct Region {
    base: u32,
    class: usize,
    count: u32,
    blas: wgpu::Blas,
    instance: u32,
}

struct Pool {
    next: u32,
    capacity: u32,
    free: [Vec<u32>; CLASSES.len()],
}

impl Pool {
    fn alloc(&mut self, class: usize) -> u32 {
        if let Some(base) = self.free[class].pop() {
            return base;
        }
        let base = self.next;
        self.next += CLASSES[class];
        base
    }

    fn release(&mut self, base: u32, class: usize) {
        self.free[class].push(base);
    }
}

enum PendingRegion {
    Exact(Vec<Prim>),
    Candidate(bool),
}

enum BlockData {
    Empty,
    Candidate([f32; 8]),
    Exact { aabbs: Vec<[f32; 8]>, masks: Vec<[u32; 16]> },
}

struct PreparedBlock {
    index: usize,
    data: BlockData,
}

fn pack_aabb(origin: [f32; 3], prim: &Prim) -> [f32; 8] {
    let [x, y, z] = std::array::from_fn(|axis| origin[axis] + prim.min[axis] as f32);
    let [ex, ey, ez] = std::array::from_fn(|axis| origin[axis] + prim.max[axis] as f32);
    [x, y, z, ex, ey, ez, prim.lod as f32, 0.0]
}

impl PreparedBlock {
    fn exact(index: usize, origin: [f32; 3], prims: Vec<Prim>) -> Self {
        let data = if prims.is_empty() {
            BlockData::Empty
        } else {
            let (aabbs, masks) = prims.into_iter().map(|prim| (pack_aabb(origin, &prim), prim.mask)).unzip();
            BlockData::Exact { aabbs, masks }
        };
        Self { index, data }
    }
}

pub struct RtScene {
    dims: u32,
    /// Rendering uses conservative region bounds; the independent occupancy probe stays exact.
    region_candidates: bool,
    /// Blocks per region axis: 1 (one BLAS per region), 2 (16³ blocks) or 4 (one BLAS per chunk).
    split: usize,
    aabbs: wgpu::Buffer,
    masks: wgpu::Buffer,
    pool: Pool,
    regions: HashMap<usize, Region>,
    pending: HashMap<usize, PendingRegion>,
    candidate_bounds: Vec<Prim>,
    queue: VecDeque<usize>,
    tlas: wgpu::Tlas,
    tlas_capacity: u32,
    next_instance: u32,
    free_instances: Vec<u32>,
    tlas_dirty: bool,
    /// Bumped when a buffer or the TLAS is reallocated so bind groups get rebuilt.
    pub generation: u64,
}

fn new_tlas(device: &wgpu::Device, capacity: u32) -> wgpu::Tlas {
    device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("rt tlas"),
        max_instances: capacity,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    })
}

fn new_blas(device: &wgpu::Device, class: usize) -> wgpu::Blas {
    device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some("rt region blas"),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::AABBs { descriptors: vec![size_descriptor(CLASSES[class])] },
    )
}

fn size_descriptor(primitive_count: u32) -> wgpu::BlasAABBGeometrySizeDescriptor {
    wgpu::BlasAABBGeometrySizeDescriptor { primitive_count, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE }
}

fn pool_buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

const AABB_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::BLAS_INPUT
    .union(wgpu::BufferUsages::STORAGE)
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);
const MASK_USAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);

impl RtScene {
    /// `dims` is the world size in regions per axis; `split` the blocks per region axis (1, 2 or 4).
    /// The device must have been created with `EXPERIMENTAL_RAY_QUERY` (see `Gpu::with_ray_tracing`).
    pub fn new(device: &wgpu::Device, dims: u32, split: u32) -> Self {
        assert!(matches!(split, 1 | 2 | 4), "BLAS split must be 1, 2 or 4");
        Self {
            dims,
            region_candidates: false,
            split: split as usize,
            aabbs: pool_buffer(device, "rt aabbs", INITIAL_POOL as u64 * AABB_STRIDE, AABB_USAGE),
            masks: pool_buffer(device, "rt masks", INITIAL_POOL as u64 * MASK_STRIDE, MASK_USAGE),
            pool: Pool { next: 0, capacity: INITIAL_POOL, free: Default::default() },
            regions: HashMap::new(),
            pending: HashMap::new(),
            candidate_bounds: Vec::new(),
            queue: VecDeque::new(),
            tlas: new_tlas(device, INITIAL_INSTANCES),
            tlas_capacity: INITIAL_INSTANCES,
            next_instance: 0,
            free_instances: Vec::new(),
            tlas_dirty: false,
            generation: 0,
        }
    }

    /// Spatial candidates enclose every resident LOD cell, including cells outside tight fine
    /// occupancy bounds. Material/LOD intersection reads the current geometry, never these masks.
    pub fn new_candidates(device: &wgpu::Device, dims: u32, split: u32) -> Self {
        let mut scene = Self::new(device, dims, split);
        scene.region_candidates = true;
        scene.candidate_bounds = candidate_bounds(scene.split);
        scene
    }

    /// AABB records of all chunks (32 bytes: min, max, lod, spare), in voxel coordinates.
    pub fn aabb_buffer(&self) -> &wgpu::Buffer {
        &self.aabbs
    }

    /// 16 words per primitive; bit `x + 8y + 64z` of the chunk.
    pub fn mask_buffer(&self) -> &wgpu::Buffer {
        &self.masks
    }

    /// The top-level structure. Valid for tracing after the first [`Self::build`] with a region in it.
    pub fn tlas(&self) -> &wgpu::Tlas {
        &self.tlas
    }

    /// Whether the TLAS holds built geometry, so tracing against it is valid.
    pub fn ready(&self) -> bool {
        !self.regions.is_empty() && !self.tlas_dirty
    }

    pub fn stats(&self) -> RtStats {
        RtStats {
            regions: self.regions.len() as u32,
            prims: self.regions.values().map(|r| r.count).sum(),
            pool_prims: self.pool.next,
            tlas_instances: self.regions.len() as u32,
            data_bytes: self.aabbs.size() + self.masks.size(),
            queued: self.queue.len() as u32,
        }
    }

    /// Queues region occupancy from `GpuWorld::take_rt_changes`. A newer entry replaces an older one.
    pub fn queue_changes(&mut self, changes: Vec<(usize, Vec<Prim>)>) {
        for (index, prims) in changes {
            let prims = if self.region_candidates {
                PendingRegion::Candidate(!prims.is_empty())
            } else {
                PendingRegion::Exact(prims)
            };
            if self.pending.insert(index, prims).is_none() {
                self.queue.push_back(index);
            }
        }
    }

    /// The conservative bounds only depend on whether a region has resident geometry.
    pub fn queue_candidates(&mut self, changes: Vec<(usize, bool)>) {
        debug_assert!(self.region_candidates);
        for (index, occupied) in changes {
            if matches!(self.pending.get(&index), Some(PendingRegion::Candidate(state)) if *state == occupied) {
                continue;
            }
            if !self.pending.contains_key(&index)
                && self.regions.contains_key(&(index * self.split.pow(3))) == occupied
            {
                continue;
            }
            if self.pending.insert(index, PendingRegion::Candidate(occupied)).is_none() { self.queue.push_back(index); }
        }
    }

    /// Reconcile an occupied snapshot after tracking was suspended or the mirror changed backend.
    pub fn replace_candidates(&mut self, mut occupied: Vec<(usize, bool)>) {
        let live: std::collections::HashSet<_> = occupied.iter().map(|&(index, _)| index).collect();
        let blocks = self.split.pow(3);
        let removed: std::collections::HashSet<_> = self.regions.keys().map(|key| key / blocks)
            .chain(self.pending.keys().copied()).filter(|index| !live.contains(index)).collect();
        occupied.extend(removed.into_iter().map(|index| (index, false)));
        self.queue_candidates(occupied);
    }

    /// Rebuilds changed regions within the budget. Candidate scenes budget by split BLAS count.
    pub fn build(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, max_regions: usize) -> RtBuildStats {
        let started = Instant::now();
        let mut stats = RtBuildStats::default();
        let mut built = Vec::new();
        let blocks = self.split.pow(3);
        let mut taken = 0;
        // A split region is applied atomically, so allow at least one when the budget is nonzero.
        let max_regions = if self.region_candidates && max_regions > 0 {
            (max_regions / blocks).max(1)
        } else { max_regions };
        let mut jobs = Vec::new();
        while taken < max_regions {
            let Some(index) = self.queue.pop_front() else { break };
            taken += 1;
            let pending = self.pending.remove(&index).expect("queued region has data");
            if let PendingRegion::Candidate(occupied) = &pending {
                if self.regions.contains_key(&(index * blocks)) == *occupied { continue; }
            }
            jobs.push((index, pending));
        }

        let dims = self.dims as usize;
        let split = self.split;
        let bounds = &self.candidate_bounds;
        let prepare = |(index, pending)| {
            let origin = [index % dims, index / dims % dims, index / (dims * dims)].map(|c| (c * 32) as f32);
            match pending {
                PendingRegion::Candidate(true) => bounds.iter().enumerate()
                    .map(|(block, prim)| PreparedBlock { index: index * blocks + block, data: BlockData::Candidate(pack_aabb(origin, prim)) })
                    .collect::<Vec<_>>(),
                PendingRegion::Candidate(false) => (0..blocks)
                    .map(|block| PreparedBlock { index: index * blocks + block, data: BlockData::Empty })
                    .collect(),
                PendingRegion::Exact(prims) => Self::split_prims(split, prims).into_iter().enumerate()
                    .map(|(block, prims)| PreparedBlock::exact(index * blocks + block, origin, prims))
                    .collect(),
            }
        };
        // Collect in queue order. Only the packed CPU data is parallel; allocation,
        // uploads and TLAS mutations still run in submission order.
        let packing = Instant::now();
        let prepared: Vec<_> = if jobs.len() >= 8 {
            use rayon::prelude::*;
            jobs.into_par_iter().map(prepare).collect()
        } else {
            jobs.into_iter().map(prepare).collect()
        };
        if !prepared.is_empty() { stats.pack_ms = packing.elapsed().as_secs_f32() * 1e3; }
        for PreparedBlock { index, data } in prepared.into_iter().flatten() {
            let (aabbs, masks) = match &data {
                BlockData::Empty => {
                    stats.removed += self.remove(index) as u32;
                    continue;
                }
                // The live tracer reads voxel data directly. Only the exact probe needs masks.
                BlockData::Candidate(aabb) => (std::slice::from_ref(aabb), &[][..]),
                BlockData::Exact { aabbs, masks } => (aabbs.as_slice(), masks.as_slice()),
            };
            stats.blas_created += self.place(device, queue, index, aabbs, masks) as u32;
            built.push(index);
        }
        stats.regions = built.len() as u32;
        if !built.is_empty() || self.tlas_dirty {
            let sizes: Vec<_> = built.iter().map(|i| size_descriptor(self.regions[i].count)).collect();
            let entries: Vec<_> = built
                .iter()
                .zip(&sizes)
                .map(|(i, size)| {
                    let region = &self.regions[i];
                    wgpu::BlasBuildEntry {
                        blas: &region.blas,
                        geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                            size,
                            stride: AABB_STRIDE,
                            aabb_buffer: &self.aabbs,
                            primitive_offset: (region.base as u64 * AABB_STRIDE) as u32,
                        }]),
                    }
                })
                .collect();
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt build") });
            let live = !self.regions.is_empty();
            encoder.build_acceleration_structures(entries.iter(), live.then_some(&self.tlas));
            queue.submit([encoder.finish()]);
            stats.tlas_built = live;
            self.tlas_dirty = false;
        }
        stats.queued_left = self.queue.len() as u32;
        stats.cpu_ms = started.elapsed().as_secs_f32() * 1e3;
        stats
    }

    /// Sorts the chunks of a region into its blocks.
    fn split_prims(split: usize, prims: Vec<Prim>) -> Vec<Vec<Prim>> {
        let mut blocks = vec![Vec::new(); split.pow(3)];
        let per = 4 / split;
        for p in prims {
            let c = p.chunk as usize;
            let (x, y, z) = (c % 4 / per, c / 4 % 4 / per, c / 16 / per);
            blocks[x + y * split + z * split * split].push(p);
        }
        blocks
    }

    fn remove(&mut self, index: usize) -> bool {
        let Some(region) = self.regions.remove(&index) else { return false };
        self.pool.release(region.base, region.class);
        self.tlas[region.instance as usize] = None;
        self.free_instances.push(region.instance);
        self.tlas_dirty = true;
        true
    }

    /// Writes AABBs and masks of a region, creating or resizing its BLAS. Returns whether a BLAS was created.
    fn place(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue,
        index: usize, aabbs: &[[f32; 8]], masks: &[[u32; 16]],
    ) -> bool {
        let count = aabbs.len() as u32;
        let class = class_of(count);
        let old = self.regions.get(&index).map(|r| (r.base, r.class));
        let resized = old.is_none_or(|(_, c)| c != class);
        let base = if resized {
            self.ensure_pool(device, queue, class);
            self.pool.alloc(class)
        } else {
            old.unwrap().0
        };
        queue.write_buffer(&self.aabbs, base as u64 * AABB_STRIDE, bytemuck::cast_slice(aabbs));
        if !masks.is_empty() {
            queue.write_buffer(&self.masks, base as u64 * MASK_STRIDE, bytemuck::cast_slice(masks));
        }

        let instance = match self.regions.get(&index) {
            Some(region) => region.instance,
            None => self.take_instance(device),
        };
        let region = self.regions.remove(&index);
        let blas = match region {
            Some(r) if !resized => r.blas,
            other => {
                if let Some(r) = other {
                    self.pool.release(r.base, r.class);
                }
                new_blas(device, class)
            }
        };
        self.tlas[instance as usize] = Some(wgpu::TlasInstance::new(&blas, IDENTITY, base, 0xFF));
        self.regions.insert(index, Region { base, class, count, blas, instance });
        self.tlas_dirty = true;
        resized
    }

    fn take_instance(&mut self, device: &wgpu::Device) -> u32 {
        if let Some(slot) = self.free_instances.pop() {
            return slot;
        }
        if self.next_instance == self.tlas_capacity {
            let capacity = self.tlas_capacity * 2;
            let mut tlas = new_tlas(device, capacity);
            for region in self.regions.values() {
                tlas[region.instance as usize] =
                    Some(wgpu::TlasInstance::new(&region.blas, IDENTITY, region.base, 0xFF));
            }
            self.tlas = tlas;
            self.tlas_capacity = capacity;
            self.generation += 1;
        }
        self.next_instance += 1;
        self.next_instance - 1
    }

    /// Grows the shared buffers so an allocation of `class` fits.
    fn ensure_pool(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, class: usize) {
        if self.pool.free[class].is_empty() && self.pool.next + CLASSES[class] > self.pool.capacity {
            let capacity = (self.pool.capacity * 3 / 2).max(self.pool.next + CLASSES[class]);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt grow") });
            let aabbs = pool_buffer(device, "rt aabbs", capacity as u64 * AABB_STRIDE, AABB_USAGE);
            let masks = pool_buffer(device, "rt masks", capacity as u64 * MASK_STRIDE, MASK_USAGE);
            encoder.copy_buffer_to_buffer(&self.aabbs, 0, &aabbs, 0, self.aabbs.size());
            encoder.copy_buffer_to_buffer(&self.masks, 0, &masks, 0, self.masks.size());
            queue.submit([encoder.finish()]);
            log::info!("rt primitive pool grew to {capacity} chunks");
            self.aabbs = aabbs;
            self.masks = masks;
            self.pool.capacity = capacity;
            self.generation += 1;
        }
    }
}

#[cfg(test)]
mod candidate_tests {
    use super::*;
    #[test]
    fn split_bounds_cover_every_possible_lod_cell_without_holes() {
        for split in [1,2,4] {
            let bounds=candidate_bounds(split);
            let mut cells=[0u8;32*32*32];
            for p in &bounds {
                let chunk=[p.chunk%4,p.chunk/4%4,p.chunk/16];
                assert_eq!(chunk.map(|v| v*8),p.min);
                for z in p.min[2]..p.max[2] { for y in p.min[1]..p.max[1] { for x in p.min[0]..p.max[0] {
                    cells[x as usize+y as usize*32+z as usize*1024]+=1;
                } } }
            }
            assert!(cells.iter().all(|&count| count==1),"split {split}");
        }
    }
}
