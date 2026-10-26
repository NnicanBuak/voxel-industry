//! One global face arena, one compacted visibility list, one GPU-generated draw command.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use rayon::prelude::*;
use vi_world::World;

use crate::meshing::{add_neighbours, initial_regions, MeshSnapshot, PackedFace, RegionMesh, SurfaceSampler};

const SNAPSHOT_BATCH: usize = 128;
const TRANSFER_BATCH: usize = 4 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct RegionMeta {
    /// Signed world origin. w reserved.
    origin: [i32; 4],
    /// Face offset, face count, publication generation, active.
    range: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullUniforms {
    planes: [[f32; 4]; 6],
    position: [f32; 4], // w = orthographic
    toward_camera: [f32; 4], // w = conservative epsilon in world voxels
    counts: [u32; 4], // region slots, dispatch width, flags, reserved
}

/// CPU observations only; GPU visible counts are available through an explicit benchmark
/// readback, never used to determine the draw size in a normal frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceStats {
    pub regions: u32,
    pub quads: u32,
    pub unit_faces: u64,
    pub gpu_bytes: u64,
    pub meshed_regions: u32,
    pub mesh_ms: f32,
    pub upload_ms: f32,
    pub upload_bytes: u64,
    pub pending_regions: u32,
    pub opaque_draws: u32,
}

#[derive(Clone)]
struct Entry {
    slot: usize,
    allocation: Range<usize>,
    count: usize,
    area: u64,
}

#[derive(Default)]
struct Arena {
    faces: Vec<PackedFace>,
    metadata: Vec<RegionMeta>,
    entries: HashMap<usize, Entry>,
    free: BTreeMap<usize, usize>,
    free_slots: Vec<usize>,
    quads: usize,
    area: u64,
    generation: u32,
}

impl Arena {
    fn release(&mut self, range: Range<usize>) {
        let mut start = range.start;
        let mut end = range.end;
        if let Some((&s, &len)) = self.free.range(..start).next_back() {
            if s + len == start { start = s; self.free.remove(&s); }
        }
        if let Some((&s, &len)) = self.free.range(end..).next() {
            if s == end { end = s + len; self.free.remove(&s); }
        }
        self.free.insert(start, end - start);
    }

    fn allocate(&mut self, len: usize, limit: usize) -> Range<usize> {
        let capacity = len.next_power_of_two();
        if let Some((start, size)) = self.free.iter().find_map(|(&s, &n)| (n >= capacity).then_some((s,n))) {
            self.free.remove(&start);
            if size > capacity { self.free.insert(start + capacity, size - capacity); }
            return start..start + capacity;
        }
        let start = self.faces.len();
        let end = start.checked_add(capacity).expect("surface arena address overflow");
        assert!(end <= limit, "opaque surface arena needs {} MiB, device permits {} MiB; geometry was not silently dropped", end * 12 / (1024*1024), limit * 12 / (1024*1024));
        self.faces.resize(end, PackedFace::default());
        start..end
    }

    fn replace(&mut self, world: &World, mut mesh: RegionMesh, max_faces: usize, max_regions: usize) -> (Option<Range<usize>>, Option<usize>) {
        let previous = self.entries.remove(&mesh.index);
        if let Some(old) = &previous { self.quads -= old.count; self.area -= old.area; }
        if mesh.faces.is_empty() {
            if let Some(old) = previous {
                self.release(old.allocation);
                self.metadata[old.slot].range[1] = 0;
                self.metadata[old.slot].range[3] = 0;
                self.free_slots.push(old.slot);
                return (None, Some(old.slot));
            }
            return (None, None);
        }
        let slot = previous.as_ref().map(|e| e.slot).unwrap_or_else(|| {
            self.free_slots.pop().unwrap_or_else(|| {
                assert!(self.metadata.len() < max_regions, "opaque surface metadata exceeds device storage limit");
                self.metadata.push(RegionMeta::default()); self.metadata.len()-1
            })
        });
        let count = mesh.faces.len();
        let allocation = match previous {
            Some(old) if old.allocation.len() >= count => old.allocation,
            Some(old) => { self.release(old.allocation); self.allocate(count, max_faces) },
            None => self.allocate(count, max_faces),
        };
        for face in &mut mesh.faces { face.region = slot as u32; }
        self.faces[allocation.start..allocation.start + count].copy_from_slice(&mesh.faces);
        self.generation = self.generation.wrapping_add(1);
        self.metadata[slot] = RegionMeta {
            origin: (world.chunk_coord(mesh.index) * 32).extend(0).to_array(),
            range: [allocation.start as u32, count as u32, self.generation, 1],
        };
        self.quads += count;
        self.area += mesh.unit_faces;
        let written = allocation.start..allocation.start + count;
        self.entries.insert(mesh.index, Entry { slot, allocation, count, area: mesh.unit_faces });
        (Some(written), Some(slot))
    }
}

struct MeshBatch {
    results: Vec<RegionMesh>,
    mesh_ms: f32,
}

pub struct SurfaceGpu {
    arena: Arena,
    pending: HashSet<usize>,
    worker: Option<Receiver<MeshBatch>>,
    worker_count: usize,
    initialized_sync: bool,
    hidden: HashSet<glam::IVec3>,
    flight_version: u64,
    max_faces: usize,
    max_regions: usize,
    dispatch_limit: u32,
    faces: wgpu::Buffer,
    regions: wgpu::Buffer,
    visible: wgpu::Buffer,
    pub indirect: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    compute_layout: wgpu::BindGroupLayout,
    compute_group: wgpu::BindGroup,
    pub render_layout: wgpu::BindGroupLayout,
    pub render_group: wgpu::BindGroup,
    reset: wgpu::ComputePipeline,
    cull: wgpu::ComputePipeline,
    pub culling: bool,
    pub wireframe: bool,
    pub stats: SurfaceStats,
}

fn storage(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

fn capacity(needed: usize, max: usize) -> usize { needed.max(1).next_power_of_two().min(max) }

/// wgpu orders queue writes after previous submissions, retains referenced resources and
/// inserts storage -> indirect/vertex barriers between passes. Publication happens before
/// encoding the next frame; no range from an unsubmitted encoder may be overwritten.
impl SurfaceGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, world: &World) -> Self {
        let limit = device.limits().max_buffer_size.min(device.limits().max_storage_buffer_binding_size as u64) as usize;
        let max_faces = limit / 12;
        let max_regions = limit / 32;
        let started = Instant::now();
        let sampler = SurfaceSampler::new(world);
        let mut candidates: Vec<_> = initial_regions(world).into_iter().collect();
        candidates.sort_unstable();
        let results: Vec<_> = candidates.par_iter().filter_map(|&i| {
            let mesh = MeshSnapshot::capture(&sampler, i).mesh();
            (!mesh.faces.is_empty()).then_some(mesh)
        }).collect();
        let mut arena = Arena::default();
        for mesh in results { arena.replace(world, mesh, max_faces, max_regions); }
        let mesh_ms = started.elapsed().as_secs_f32() * 1000.0;
        let faces_capacity = capacity(arena.faces.len(), max_faces);
        let regions_capacity = capacity(arena.metadata.len(), max_regions);
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let faces = buffer(device, "global packed voxel quads (12 bytes)", faces_capacity as u64 * 12, usage);
        let regions = buffer(device, "surface region metadata", regions_capacity as u64 * 32, usage);
        let visible = buffer(device, "compacted visible face IDs", faces_capacity as u64 * 4, usage | wgpu::BufferUsages::COPY_SRC);
        let indirect = buffer(device, "ONE opaque DrawIndirectArgs + diagnostic counters", 32, usage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC);
        let uniforms = buffer(device, "surface culling camera", std::mem::size_of::<CullUniforms>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surface culling"),
            entries: &[
                storage(0, wgpu::ShaderStages::COMPUTE, true), storage(1, wgpu::ShaderStages::COMPUTE, true),
                storage(2, wgpu::ShaderStages::COMPUTE, false), storage(3, wgpu::ShaderStages::COMPUTE, false),
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("one-draw voxel surface"),
            entries: &[storage(0, wgpu::ShaderStages::VERTEX, true), storage(1, wgpu::ShaderStages::VERTEX, true), storage(2, wgpu::ShaderStages::VERTEX, true)],
        });
        let compute_group = Self::compute_group(device, &compute_layout, &faces, &regions, &visible, &indirect, &uniforms);
        let render_group = Self::render_group(device, &render_layout, &faces, &regions, &visible);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("GPU face culling + workgroup compaction"),
            source: wgpu::ShaderSource::Wgsl(format!("{}\n{}", include_str!("shaders/packed.wgsl"), include_str!("shaders/cull.wgsl")).into()) });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("surface compute layout"), bind_group_layouts: &[&compute_layout], push_constant_ranges: &[] });
        let pipeline = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry), layout: Some(&pipeline_layout), module: &shader, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        let reset = pipeline("reset");
        let cull = pipeline("cull");
        let mut result = Self {
            arena, pending: HashSet::new(), worker: None, worker_count: 0, initialized_sync: false,
            hidden: world.flights().iter().take(131_072).filter(|f| f.hides_destination).map(|f| f.destination()).collect(),
            flight_version: world.flights_version(), max_faces, max_regions, dispatch_limit: device.limits().max_compute_workgroups_per_dimension,
            faces, regions, visible, indirect, uniforms, compute_layout, compute_group, render_layout, render_group, reset, cull,
            culling: std::env::var("VI_VOXEL_CULLING").as_deref() != Ok("0"),
            wireframe: std::env::var("VI_VOXEL_WIREFRAME").as_deref() == Ok("1"),
            stats: SurfaceStats { mesh_ms, meshed_regions: candidates.len() as u32, ..Default::default() },
        };
        let upload = Instant::now();
        write_chunks(queue, &result.faces, 0, bytemuck::cast_slice(&result.arena.faces));
        write_chunks(queue, &result.regions, 0, bytemuck::cast_slice(&result.arena.metadata));
        result.stats.upload_bytes = (result.arena.faces.len()*12 + result.arena.metadata.len()*32) as u64;
        result.stats.upload_ms = upload.elapsed().as_secs_f32()*1000.0;
        result.refresh_stats();
        log::info!("opaque surface: {} regions, {} quads ({} represented unit faces), meshing {:.1} ms, GPU {} MiB, one indirect draw", result.stats.regions, result.stats.quads, result.stats.unit_faces, mesh_ms, result.stats.gpu_bytes / (1024*1024));
        result
    }

    fn compute_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, faces: &wgpu::Buffer, regions: &wgpu::Buffer, visible: &wgpu::Buffer, indirect: &wgpu::Buffer, uniforms: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("surface compute resources"), layout,
            entries: &[faces, regions, visible, indirect, uniforms].into_iter().enumerate().map(|(i,b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>(), })
    }

    fn render_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, faces: &wgpu::Buffer, regions: &wgpu::Buffer, visible: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("surface draw resources"), layout,
            entries: &[faces, regions, visible].into_iter().enumerate().map(|(i,b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>(), })
    }

    fn refresh_stats(&mut self) {
        self.stats.regions = self.arena.entries.len() as u32;
        self.stats.quads = self.arena.quads as u32;
        self.stats.unit_faces = self.arena.area;
        self.stats.gpu_bytes = self.faces.size() + self.regions.size() + self.visible.size() + self.indirect.size() + self.uniforms.size();
        self.stats.pending_regions = (self.pending.len() + self.worker_count) as u32;
    }

    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &World, changed: &[usize], focus: Vec3) {
        self.stats.meshed_regions = 0; self.stats.mesh_ms = 0.0; self.stats.upload_bytes = 0; self.stats.upload_ms = 0.0;
        // The constructor already captured the initial resident world. Further calls consume
        // every dirty region, including proxy changes, and independently dirty its six seams.
        for &i in changed { add_neighbours(world, i, &mut self.pending); }
        if !self.initialized_sync && !self.pending.is_empty() {
            // Also covers edits made between construction and the first sync. Publish this
            // first batch synchronously so frozen benchmarks start with a complete snapshot.
            let started = Instant::now();
            let sampler = SurfaceSampler::new(world);
            let ids: Vec<_> = self.pending.drain().collect();
            let results = ids.par_iter().map(|&i| MeshSnapshot::capture(&sampler,i).mesh()).collect();
            self.stats.meshed_regions = ids.len() as u32;
            self.stats.mesh_ms = started.elapsed().as_secs_f32()*1000.0;
            self.publish(device, queue, world, results);
        }
        self.initialized_sync = true;
        if self.flight_version != world.flights_version() {
            let hidden: HashSet<_> = world.flights().iter().take(131_072).filter(|f| f.hides_destination).map(|f| f.destination()).collect();
            for p in self.hidden.symmetric_difference(&hidden) {
                if let Some(i) = world.chunk_index(World::chunk_of(*p)) { add_neighbours(world, i, &mut self.pending); }
            }
            self.hidden = hidden;
            self.flight_version = world.flights_version();
        }
        let ready = self.worker.as_ref().and_then(|rx| match rx.try_recv() {
            Ok(batch) => Some(batch),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => panic!("opaque surface meshing worker disconnected"),
        });
        if let Some(batch) = ready {
            self.worker = None; self.worker_count = 0;
            self.stats.meshed_regions = batch.results.len() as u32;
            self.stats.mesh_ms = batch.mesh_ms;
            self.publish(device, queue, world, batch.results);
        }
        if self.worker.is_none() && !self.pending.is_empty() {
            let capture_started = Instant::now();
            let mut candidates: Vec<_> = self.pending.iter().copied().collect();
            candidates.sort_unstable_by(|&a,&b| {
                let d = |i| ((world.chunk_coord(i)*32).as_vec3() + Vec3::splat(16.0)-focus).length_squared();
                d(a).total_cmp(&d(b)).then_with(|| a.cmp(&b))
            });
            candidates.truncate(SNAPSHOT_BATCH);
            for i in &candidates { self.pending.remove(i); }
            let sampler = SurfaceSampler::new(world);
            let snapshots: Vec<_> = candidates.par_iter().map(|&i| MeshSnapshot::capture(&sampler, i)).collect();
            let capture_ms = capture_started.elapsed().as_secs_f32()*1000.0;
            self.worker_count = snapshots.len();
            let (tx,rx) = mpsc::channel();
            self.worker = Some(rx);
            rayon::spawn(move || {
                let started = Instant::now();
                let results = snapshots.into_par_iter().map(MeshSnapshot::mesh).collect();
                let _ = tx.send(MeshBatch { results, mesh_ms: capture_ms + started.elapsed().as_secs_f32()*1000.0 });
            });
        }
        self.refresh_stats();
    }

    fn publish(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &World, results: Vec<RegionMesh>) {
        let started = Instant::now();
        let mut ranges = Vec::new();
        let mut slots = Vec::new();
        for mesh in results {
            let (range,slot) = self.arena.replace(world, mesh, self.max_faces, self.max_regions);
            if let Some(range) = range { ranges.push(range); }
            if let Some(slot) = slot { slots.push(slot..slot+1); }
        }
        let face_growth = self.arena.faces.len() as u64 * 12 > self.faces.size();
        let meta_growth = self.arena.metadata.len() as u64 * 32 > self.regions.size();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if face_growth {
            let cap = capacity(self.arena.faces.len(), self.max_faces) as u64;
            self.faces = buffer(device, "grown global packed voxel quads", cap*12, usage);
            self.visible = buffer(device, "grown visible face IDs", cap*4, usage | wgpu::BufferUsages::COPY_SRC);
            ranges = vec![0..self.arena.faces.len()];
        }
        if meta_growth {
            self.regions = buffer(device, "grown surface metadata", capacity(self.arena.metadata.len(), self.max_regions) as u64 * 32, usage);
            slots = vec![0..self.arena.metadata.len()];
        }
        if face_growth || meta_growth {
            self.compute_group = Self::compute_group(device, &self.compute_layout, &self.faces, &self.regions, &self.visible, &self.indirect, &self.uniforms);
            self.render_group = Self::render_group(device, &self.render_layout, &self.faces, &self.regions, &self.visible);
        }
        for range in merged(ranges) {
            let bytes = bytemuck::cast_slice(&self.arena.faces[range.clone()]);
            write_chunks(queue, &self.faces, (range.start*12) as u64, bytes);
            self.stats.upload_bytes += bytes.len() as u64;
        }
        for range in merged(slots) {
            let bytes = bytemuck::cast_slice(&self.arena.metadata[range.clone()]);
            write_chunks(queue, &self.regions, (range.start*32) as u64, bytes);
            self.stats.upload_bytes += bytes.len() as u64;
        }
        self.stats.upload_ms = started.elapsed().as_secs_f32()*1000.0;
    }

    pub fn prepare(&self, queue: &wgpu::Queue, position: Vec3, forward: Vec3, view_proj: Mat4, orthographic: bool) {
        let r = view_proj.transpose();
        // WebGPU clip Z is 0..w. The degenerate far plane of infinite reversed-Z always passes.
        let planes = [r.w_axis+r.x_axis, r.w_axis-r.x_axis, r.w_axis+r.y_axis, r.w_axis-r.y_axis, r.z_axis, r.w_axis-r.z_axis]
            .map(|p| if p.truncate().length() > 1e-8 { (p/p.truncate().length()).to_array() } else { [0.0,0.0,0.0,1.0] });
        let width = (self.arena.metadata.len() as u32).max(1).min(self.dispatch_limit);
        let data = CullUniforms {
            planes, position: position.extend(orthographic as u32 as f32).to_array(),
            toward_camera: (-forward).extend(1e-4).to_array(),
            counts: [self.arena.metadata.len() as u32, width, (!self.culling) as u32, 0],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&data));
    }

    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, reset_times: Option<wgpu::ComputePassTimestampWrites<'_>>, cull_times: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("opaque reset"), timestamp_writes: reset_times });
            pass.set_pipeline(&self.reset); pass.set_bind_group(0, &self.compute_group, &[]); pass.dispatch_workgroups(1,1,1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("opaque region/face culling + compaction"), timestamp_writes: cull_times });
            pass.set_pipeline(&self.cull); pass.set_bind_group(0, &self.compute_group, &[]);
            let count = (self.arena.metadata.len() as u32).max(1);
            let x = count.min(self.dispatch_limit);
            let y = count.div_ceil(x);
            assert!(y <= self.dispatch_limit, "surface compute dispatch exceeds device limit");
            pass.dispatch_workgroups(x,y,1);
        }
        self.stats.opaque_draws = 0;
    }

    pub fn draw(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(1, &self.render_group, &[]);
        pass.draw_indirect(&self.indirect, 0);
        self.stats.opaque_draws = 1;
    }

    /// Explicit diagnostic only. The first four words have the native DrawIndirectArgs ABI;
    /// words 4/5 are quads/regions retained by conservative region-frustum culling.
    pub fn read_counts(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<[u32; 8]> {
        let readback = buffer(device, "explicit surface diagnostic readback", 32, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.indirect, 0, &readback, 0, 32); queue.submit([encoder.finish()]);
        let (tx,rx) = mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _=tx.send(r); });
        device.poll(wgpu::PollType::Wait).ok()?; rx.recv().ok()?.ok()?;
        let counts = *bytemuck::from_bytes::<[u32;8]>(&readback.slice(..).get_mapped_range()); readback.unmap(); Some(counts)
    }
}

fn write_chunks(queue: &wgpu::Queue, target: &wgpu::Buffer, offset: u64, data: &[u8]) {
    for (i,bytes) in data.chunks(TRANSFER_BATCH).enumerate() {
        queue.write_buffer(target, offset + (i*TRANSFER_BATCH) as u64, bytes);
        // Bound staging for very large first uploads/growth. Later frames reuse their arena.
        if data.len() > TRANSFER_BATCH { queue.submit([]); }
    }
}

fn merged(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|r| r.start);
    let mut out: Vec<Range<usize>> = Vec::new();
    for range in ranges {
        if let Some(last) = out.last_mut() {
            if range.start <= last.end { last.end = last.end.max(range.end); continue; }
        }
        out.push(range);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::IVec3;

    #[test]
    fn arena_reuses_coalesced_ranges_and_invalidates_deleted_metadata() {
        let world = vi_world::test_util::small_world(64);
        let mut arena = Arena::default();
        let face = PackedFace::new(IVec3::ZERO,1,1,0,1,1);
        let mesh = |index,n| RegionMesh { index, faces: vec![face;n], unit_faces: n as u64 };
        arena.replace(&world,mesh(0,3),128,16);
        arena.replace(&world,mesh(1,3),128,16);
        let old_slot = arena.entries[&0].slot;
        arena.replace(&world,mesh(0,0),128,16);
        assert_eq!(arena.metadata[old_slot].range[3],0);
        arena.replace(&world,mesh(1,0),128,16);
        assert_eq!(arena.free.get(&0),Some(&8));
        arena.replace(&world,mesh(2,7),128,16);
        assert_eq!(arena.faces.len(),8);
        assert_eq!(arena.entries[&2].allocation,0..8);
        assert_eq!(arena.quads,7);
        assert_eq!(arena.area,7);
        assert!(arena.faces[..7].iter().all(|f| f.region == arena.entries[&2].slot as u32));
    }

    fn read_ids(surface: &SurfaceGpu, gpu: &crate::Gpu, count: usize) -> Vec<u32> {
        if count == 0 { return Vec::new(); }
        let size = count as u64*4;
        let readback = buffer(&gpu.device,"test visible IDs",size,wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&surface.visible,0,&readback,0,size);
        gpu.queue.submit([encoder.finish()]);
        let (tx,rx)=mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read,move |r| { tx.send(r).unwrap(); });
        gpu.device.poll(wgpu::PollType::Wait).unwrap();rx.recv().unwrap().unwrap();
        let ids = bytemuck::cast_slice::<u8,u32>(&readback.slice(..).get_mapped_range()).to_vec();
        readback.unmap();ids
    }

    #[test]
    #[ignore = "requires a native GPU; checks real compaction, projections, frustum, capacity and reset"]
    fn gpu_surface_culling_matches_face_planes_and_survives_growth_and_empty_frames() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(),None)).unwrap();
        let world = vi_world::test_util::small_world(64);
        let mut surface = SurfaceGpu::new(&gpu.device,&gpu.queue,&world);
        surface.arena = Arena::default();
        let faces: Vec<_> = [4,20].into_iter().flat_map(|k| (0..6).map(move |d| PackedFace::new(IVec3::splat(k),1,1,d,1,1))).collect();
        surface.publish(&gpu.device,&gpu.queue,&world,vec![RegionMesh {index:0,faces,unit_faces:12}]);
        let run = |surface: &mut SurfaceGpu, position: Vec3, forward: Vec3, projection: Mat4, ortho: bool| {
            let up = if forward.y.abs()>0.9 {Vec3::Z} else {Vec3::Y};
            surface.prepare(&gpu.queue,position,forward,projection*Mat4::look_to_rh(Vec3::ZERO,forward,up),ortho);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            surface.encode(&mut encoder,None,None);gpu.queue.submit([encoder.finish()]);
            surface.read_counts(&gpu.device,&gpu.queue).unwrap()
        };
        for origin in [IVec3::ZERO, IVec3::new(-320,-640,-960)] {
            surface.arena.metadata[0].origin = origin.extend(0).to_array();
            gpu.queue.write_buffer(&surface.regions,0,bytemuck::bytes_of(&surface.arena.metadata[0]));
            for relative in [Vec3::new(80.,16.,16.),Vec3::new(-40.,16.,16.),Vec3::new(16.,80.,16.),Vec3::new(16.,-40.,16.),Vec3::new(16.,16.,80.),Vec3::new(16.,16.,-40.),Vec3::splat(16.),Vec3::new(5.,4.,16.),Vec3::new(4.999,4.001,16.)] {
                let position = origin.as_vec3()+relative;
                let forward = (Vec3::splat(12.)-relative).normalize();
                for ortho in [false,true] {
                    let projection = if ortho {Mat4::orthographic_rh(-64.,64.,-64.,64.,1000.,0.05)} else {Mat4::perspective_infinite_reverse_rh(90f32.to_radians(),1.,0.05)};
                    let counts=run(&mut surface,position,forward,projection,ortho);
                    assert_eq!((counts[0],counts[2],counts[3]),(6,0,0));
                    assert_eq!(counts[4],12,"region intersecting the view must be kept");
                    let ids = read_ids(&surface,&gpu,counts[1] as usize);
                    let actual: HashSet<_>=ids.iter().copied().collect();
                    assert_eq!(actual.len(),ids.len(),"compaction duplicated an ID");
                    let expected: HashSet<_> = (0..12usize).filter_map(|i| {
                        let face=surface.arena.faces[i];
                        let (p,_,_,d,_,_)=face.decode();
                        let mut plane = p.as_vec3();if d%2==0 {plane[d as usize/2]+=1.;}
                        let n=vi_world::FACE_NEIGHBORS[d as usize].as_vec3();
                        let facing=if ortho {n.dot(-forward)} else {n.dot(position-origin.as_vec3()-plane)};
                        (facing>=-1e-4).then_some(i as u32)
                    }).collect();
                    assert_eq!(actual,expected,"camera {position:?}, orthographic={ortho}");
                }
            }
            let position=origin.as_vec3()+Vec3::new(16.,16.,80.);
            let counts=run(&mut surface,position,Vec3::Z,Mat4::perspective_infinite_reverse_rh(70f32.to_radians(),1.,0.05),false);
            assert_eq!(counts[1],0,"region behind camera must be rejected before reading faces");
            assert_eq!(counts[4],0);
        }
        // Force growth rather than trusting a large initial allocation. The ID capacity must
        // cover EVERY candidate, including a reference frame with all culling disabled.
        surface.faces=buffer(&gpu.device,"tiny face arena",12,wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST);
        surface.visible=buffer(&gpu.device,"tiny visible arena",4,wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        surface.culling=false;
        surface.publish(&gpu.device,&gpu.queue,&world,vec![RegionMesh {index:0,faces:vec![PackedFace::new(IVec3::ZERO,1,1,0,255,1);5000],unit_faces:5000}]);
        let proj=Mat4::perspective_infinite_reverse_rh(70f32.to_radians(),1.,0.05);
        let counts=run(&mut surface,Vec3::splat(80.),Vec3::NEG_Z,proj,false);
        assert_eq!(counts[1],5000);
        let ids=read_ids(&surface,&gpu,5000);
        assert_eq!(ids.iter().copied().collect::<HashSet<_>>().len(),5000);
        assert!(ids.iter().all(|&i| (i as usize)<surface.arena.faces.len() && surface.arena.faces[i as usize].decode().4==255));
        surface.publish(&gpu.device,&gpu.queue,&world,vec![RegionMesh {index:0,faces:Vec::new(),unit_faces:0}]);
        let counts=run(&mut surface,Vec3::splat(80.),Vec3::NEG_Z,proj,false);
        assert_eq!((counts[0],counts[1],counts[2],counts[3]),(6,0,0,0),"empty frame must reset the previous count");
    }
}
