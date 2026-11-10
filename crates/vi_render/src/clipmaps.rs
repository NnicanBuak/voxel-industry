//! Render-only, toroidal 3D density cache. World storage and simulation stay authoritative.
use crate::PipelineGate as _;
use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};

pub const CLIP_SIZE: i32 = 64;
pub const CLIP_LEVELS: usize = 8;
const BASE_STEP: i32 = 4;
const UPDATE_STRIDE: usize = 32;
const BLOCK_AXIS: usize = 9;
const MAX_UPDATES: usize = CLIP_LEVELS * BLOCK_AXIS * BLOCK_AXIS * BLOCK_AXIS;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ClipLevel {
    /// Minimum sample coordinate; w is the spacing in world voxels.
    pub origin_step: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Update {
    /// xyz minimum sample coordinate, w level.
    min_level: [i32; 4],
    extent: [u32; 4],
}

impl Update {
    fn new(min: IVec3, max: IVec3, level: usize) -> Option<Self> {
        let extent = max - min;
        (extent.cmpgt(IVec3::ZERO).all()).then(|| Self {
            min_level: min.extend(level as i32).to_array(),
            extent: extent.as_uvec3().extend(0).to_array(),
        })
    }
    fn samples(self) -> u32 {
        self.extent[0] * self.extent[1] * self.extent[2]
    }
}

/// Disjoint entering slabs, including negative motion and teleports. Retained toroidal
/// addresses are invariant under motion, so their samples need no copies or GPU writes.
fn entering(old: IVec3, new: IVec3, level: usize) -> Vec<Update> {
    let hi = new + IVec3::splat(CLIP_SIZE);
    let lo_overlap = old.max(new);
    let hi_overlap = (old + IVec3::splat(CLIP_SIZE)).min(hi);
    if hi_overlap.cmple(lo_overlap).any() {
        return Update::new(new, hi, level).into_iter().collect();
    }
    let mut updates = Vec::new();
    let mut lo = new;
    let mut end = hi;
    for axis in 0..3 {
        let mut cut = end;
        cut[axis] = lo_overlap[axis];
        updates.extend(Update::new(lo, cut, level));
        let mut cut = lo;
        cut[axis] = hi_overlap[axis];
        updates.extend(Update::new(cut, end, level));
        lo[axis] = lo_overlap[axis];
        end[axis] = hi_overlap[axis];
    }
    updates
}

/// A 64-sample window touches at most nine aligned eight-sample blocks per axis.
/// One nine-bit mask per y/z row deduplicates blocks without hashing or sorting.
struct UpdateBlocks {
    origin: IVec3,
    first: IVec3,
    rows: [u16; BLOCK_AXIS * BLOCK_AXIS],
}

impl UpdateBlocks {
    fn new(origin: IVec3) -> Self {
        Self {
            origin,
            first: origin.div_euclid(IVec3::splat(8)),
            rows: [0; BLOCK_AXIS * BLOCK_AXIS],
        }
    }

    fn mark(&mut self, lo: IVec3, end: IVec3) {
        let lo = lo.max(self.origin);
        let end = end.min(self.origin + IVec3::splat(CLIP_SIZE));
        if end.cmple(lo).any() { return; }
        let first = lo.div_euclid(IVec3::splat(8)) - self.first;
        let last = (end - IVec3::ONE).div_euclid(IVec3::splat(8)) - self.first;
        let mask = ((1u16 << (last.x - first.x + 1)) - 1) << first.x;
        for z in first.z..=last.z {
            for y in first.y..=last.y {
                self.rows[z as usize * BLOCK_AXIS + y as usize] |= mask;
            }
        }
    }

    fn append_updates(&self, pending: &mut Vec<Update>, level: usize) {
        let hi = self.origin + IVec3::splat(CLIP_SIZE);
        for (row, &mask) in self.rows.iter().enumerate() {
            let mut mask = mask;
            while mask != 0 {
                let x = mask.trailing_zeros() as i32;
                mask &= mask - 1;
                let b = self.first + IVec3::new(x, (row % BLOCK_AXIS) as i32, (row / BLOCK_AXIS) as i32);
                pending.extend(Update::new((b * 8).max(self.origin), (b * 8 + IVec3::splat(8)).min(hi), level));
            }
        }
    }
}
pub struct Clipmaps {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub levels: [ClipLevel; CLIP_LEVELS],
    initialized: bool,
    pipeline: wgpu::ComputePipeline,
    updates: wgpu::Buffer,
    update_group: wgpu::BindGroup,
    pending: Vec<Update>,
}

#[derive(Clone)]
pub(crate) struct ClipmapPipeline {
    update_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl Clipmaps {
    pub(crate) fn compile(
        device: &wgpu::Device, layout: &wgpu::BindGroupLayout, cache: Option<&wgpu::PipelineCache>,
    ) -> ClipmapPipeline {
        let update_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clipmap update bounds"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3D clipmap generation"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    crate::shader_src::COMMON,
                    include_str!("shaders/clipmaps.wgsl")
                )
                .into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clipmap generation"),
            bind_group_layouts: &[Some(layout), Some(&update_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
            label: Some("3D density clipmaps"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("update_clipmaps"),
            compilation_options: Default::default(),
            cache,
        });
        ClipmapPipeline { update_layout, pipeline }
    }

    pub fn new(device: &wgpu::Device, compiled: ClipmapPipeline) -> Self {
        let ClipmapPipeline { update_layout, pipeline } = compiled;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("3D density/normal clipmaps (16 MiB)"),
            size: wgpu::Extent3d {
                width: CLIP_SIZE as u32,
                height: CLIP_SIZE as u32,
                depth_or_array_layers: CLIP_SIZE as u32 * CLIP_LEVELS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("toroidal clipmap filtering"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let updates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clipmap incremental slabs"),
            size: (UPDATE_STRIDE * MAX_UPDATES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let update_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clipmap update bounds"),
            layout: &update_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &updates,
                        offset: 0,
                        size: None,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        Self {
            texture,
            view,
            sampler,
            levels: [ClipLevel {
                origin_step: [0; 4],
            }; CLIP_LEVELS],
            initialized: false,
            pipeline,
            updates,
            update_group,
            pending: Vec::new(),
        }
    }

    pub fn updated_texels(&self) -> u32 { self.pending.iter().map(|u|u.samples()).sum() }

    pub fn bytes(&self) -> u64 {
        let extent = self.texture.size();
        extent.width as u64 * extent.height as u64 * extent.depth_or_array_layers as u64 * 8
            + self.updates.size()
    }

    pub fn prepare(&mut self, queue: &wgpu::Queue, camera: Vec3, dirty: &[usize], dims: u32) {
        self.pending.clear();
        let n = dims as usize;
        let dirty_regions: Vec<_> = dirty.iter().map(|&i| IVec3::new(
            (i % n) as i32, (i / n % n) as i32, (i / (n*n)) as i32) * 32).collect();
        for level in 0..CLIP_LEVELS {
            let step = BASE_STEP << level;
            // Four-sample hysteresis limits slab dispatches during slow camera motion.
            let center = (camera / (step * 4) as f32).floor().as_ivec3() * 4;
            let origin = center - IVec3::splat(CLIP_SIZE / 2);
            let old = IVec3::from_array(self.levels[level].origin_step[..3].try_into().unwrap());
            // Nothing enters a stationary clipmap, and without world edits every sample stays valid.
            if self.initialized && old == origin && dirty_regions.is_empty() { continue; }
            let hi = origin + IVec3::splat(CLIP_SIZE);
            // World-space sample blocks deduplicate edits and entering slabs.
            // Distant edits never fill the space between them.
            let mut blocks = UpdateBlocks::new(origin);
            if !self.initialized { blocks.mark(origin, hi); }
            else {
                for slab in entering(old, origin, level) {
                    let lo = IVec3::from_array(slab.min_level[..3].try_into().unwrap());
                    blocks.mark(lo, lo + IVec3::new(slab.extent[0] as i32, slab.extent[1] as i32, slab.extent[2] as i32));
                }
                for &p in &dirty_regions {
                    blocks.mark(p.div_euclid(IVec3::splat(step)) - IVec3::ONE,
                        (p + IVec3::splat(32)).div_euclid(IVec3::splat(step)) + IVec3::splat(2));
                }
            }
            blocks.append_updates(&mut self.pending, level);
            self.levels[level].origin_step = origin.extend(step).to_array();
        }
        self.initialized = true;
        assert!(self.pending.len() <= MAX_UPDATES);
        if !self.pending.is_empty() {
            let data = bytemuck::cast_slice(&self.pending);
            queue.write_buffer(&self.updates, 0, data);
            crate::renderer::note_upload(data.len());
        }
    }

    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        group: &wgpu::BindGroup,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("incremental 3D clipmaps"),
            timestamp_writes: timestamps,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        if !self.pending.is_empty() {
            pass.set_bind_group(1, &self.update_group, &[]);
            pass.dispatch_workgroups(8, self.pending.len() as u32, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn reference_updates(origin: IVec3, bounds: &[(IVec3, IVec3)]) -> Vec<Update> {
        let hi = origin + IVec3::splat(CLIP_SIZE);
        let mut blocks = HashSet::new();
        for &(lo, end) in bounds {
            let lo = lo.max(origin);
            let end = end.min(hi);
            if end.cmple(lo).any() { continue; }
            let first = lo.div_euclid(IVec3::splat(8));
            let last = (end - IVec3::ONE).div_euclid(IVec3::splat(8));
            for z in first.z..=last.z { for y in first.y..=last.y { for x in first.x..=last.x {
                blocks.insert(IVec3::new(x, y, z));
            }}}
        }
        let mut blocks: Vec<_> = blocks.into_iter().collect();
        blocks.sort_unstable_by_key(|b| (b.z, b.y, b.x));
        blocks.into_iter().filter_map(|b| Update::new((b * 8).max(origin), (b * 8 + IVec3::splat(8)).min(hi), 3)).collect()
    }

    #[test]
    fn update_masks_match_hashed_blocks_at_negative_and_unaligned_origins() {
        for x in [-65, -64, -63, -9, -8, -7, -1, 0, 1, 4, 7, 8, 9, 63, 64] {
            for y in [-65, -8, -1, 0, 4, 7, 64] {
                let origin = IVec3::new(x, y, x - y);
                let hi = origin + IVec3::splat(CLIP_SIZE);
                let mut bounds = vec![
                    (origin - IVec3::ONE, origin + IVec3::ONE),
                    (hi - IVec3::ONE, hi + IVec3::ONE),
                    (origin, origin),
                    (hi, hi + IVec3::splat(8)),
                    (origin - IVec3::splat(32), origin - IVec3::ONE),
                ];
                for k in 0..32 {
                    let lo = origin + IVec3::new((k * 17 % 96) - 16, (k * 29 % 96) - 16, (k * 43 % 96) - 16);
                    bounds.push((lo, lo + IVec3::new(9, 13, 21)));
                }
                for full in [false, true] {
                    if full { bounds.push((origin - IVec3::splat(64), hi + IVec3::splat(64))); }
                    let mut blocks = UpdateBlocks::new(origin);
                    for &(lo, end) in &bounds { blocks.mark(lo, end); }
                    let mut actual = Vec::new();
                    blocks.append_updates(&mut actual, 3);
                    let expected = reference_updates(origin, &bounds);
                    assert_eq!(actual.len(), expected.len(), "origin {origin:?}");
                    for (a, b) in actual.iter().zip(&expected) {
                        assert_eq!((a.min_level, a.extent), (b.min_level, b.extent), "origin {origin:?}");
                    }
                    assert_eq!(bytemuck::cast_slice::<Update, u8>(&actual).len(), actual.len() * UPDATE_STRIDE);
                }
            }
        }
    }

    #[test]
    #[ignore = "CPU microbenchmark of clipmap block preparation; run explicitly without concurrent benchmarks"]
    fn update_masks_cpu_benchmark() {
        use std::hint::black_box;
        use std::time::Instant;
        let origin = IVec3::new(-28, -60, 4);
        let bounds: Vec<_> = (0..2048).map(|k| {
            let lo = origin + IVec3::new((k * 17 % 96) - 16, (k * 29 % 96) - 16, (k * 43 % 96) - 16);
            (lo, lo + IVec3::splat(11))
        }).collect();
        let rounds = 500;
        let start = Instant::now();
        for _ in 0..rounds { black_box(reference_updates(black_box(origin), black_box(&bounds))); }
        let reference = start.elapsed();
        let start = Instant::now();
        for _ in 0..rounds {
            let mut blocks = UpdateBlocks::new(black_box(origin));
            for &(lo, end) in black_box(&bounds) { blocks.mark(lo, end); }
            let mut pending = Vec::new();
            blocks.append_updates(&mut pending, 3);
            black_box(pending);
        }
        let masks = start.elapsed();
        println!("clipmap preparation ({rounds} x {} edit bounds): hash/sort {reference:?}, row masks {masks:?}, speedup {:.2}x", bounds.len(), reference.as_secs_f64() / masks.as_secs_f64());
    }
    #[test]
    fn toroidal_slabs_cover_only_new_samples_without_gaps_or_duplicates() {
        let old = IVec3::new(-32, 7, -9);
        for delta in [
            IVec3::ZERO,
            IVec3::new(4, -8, 12),
            IVec3::splat(-4),
            IVec3::new(64, 0, 0),
            IVec3::splat(130),
        ] {
            let new = old + delta;
            let mut actual = HashSet::new();
            for update in entering(old, new, 0) {
                let min = IVec3::from_array(update.min_level[..3].try_into().unwrap());
                for z in 0..update.extent[2] {
                    for y in 0..update.extent[1] {
                        for x in 0..update.extent[0] {
                            assert!(
                                actual.insert(min + IVec3::new(x as i32, y as i32, z as i32)),
                                "overlapping slabs"
                            );
                        }
                    }
                }
            }
            for z in 0..CLIP_SIZE {
                for y in 0..CLIP_SIZE {
                    for x in 0..CLIP_SIZE {
                        let p = new + IVec3::new(x, y, z);
                        let retained =
                            p.cmpge(old).all() && p.cmplt(old + IVec3::splat(CLIP_SIZE)).all();
                        assert_eq!(actual.contains(&p), !retained);
                        let address = p & IVec3::splat(CLIP_SIZE - 1);
                        assert!(address.cmpge(IVec3::ZERO).all());
                        assert!(address.cmplt(IVec3::splat(CLIP_SIZE)).all());
                    }
                }
            }
        }
    }
}
