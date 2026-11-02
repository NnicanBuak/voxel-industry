//! Render-only, toroidal 3D density cache. World storage and simulation stay authoritative.
use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};

pub const CLIP_SIZE: i32 = 64;
pub const CLIP_LEVELS: usize = 8;
const BASE_STEP: i32 = 4;
const UPDATE_STRIDE: usize = 32;
const MAX_UPDATES: usize = CLIP_LEVELS * 9 * 9 * 9;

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

impl Clipmaps {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, cache: Option<&wgpu::PipelineCache>) -> Self {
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
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3D clipmap generation"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    include_str!("shaders/common.wgsl"),
                    include_str!("shaders/clipmaps.wgsl")
                )
                .into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clipmap generation"),
            bind_group_layouts: &[layout, &update_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("3D density clipmaps"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("update_clipmaps"),
            compilation_options: Default::default(),
            cache,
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
            let hi = origin + IVec3::splat(CLIP_SIZE);
            // World-space sample blocks deduplicate edits and entering slabs.
            // Distant edits never fill the space between them.
            let mut blocks = std::collections::HashSet::new();
            let mut mark = |lo: IVec3, end: IVec3| {
                let lo = lo.max(origin); let end = end.min(hi);
                if end.cmple(lo).any() { return; }
                let first = lo.div_euclid(IVec3::splat(8));
                let last = (end - IVec3::ONE).div_euclid(IVec3::splat(8));
                for z in first.z..=last.z { for y in first.y..=last.y { for x in first.x..=last.x {
                    blocks.insert(IVec3::new(x,y,z));
                }}}
            };
            if !self.initialized { mark(origin, hi); }
            else {
                for slab in entering(old, origin, level) {
                    let lo = IVec3::from_array(slab.min_level[..3].try_into().unwrap());
                    mark(lo, lo + IVec3::new(slab.extent[0] as i32, slab.extent[1] as i32, slab.extent[2] as i32));
                }
                for &p in &dirty_regions {
                    mark(p.div_euclid(IVec3::splat(step)) - IVec3::ONE,
                        (p + IVec3::splat(32)).div_euclid(IVec3::splat(step)) + IVec3::splat(2));
                }
            }
            let mut blocks: Vec<_> = blocks.into_iter().collect();
            blocks.sort_unstable_by_key(|b| (b.z,b.y,b.x));
            for b in blocks {
                self.pending.extend(Update::new((b*8).max(origin), (b*8+IVec3::splat(8)).min(hi), level));
            }
            self.levels[level].origin_step = origin.extend(step).to_array();
        }
        self.initialized = true;
        assert!(self.pending.len() <= MAX_UPDATES);
        if !self.pending.is_empty() {
            let mut data = vec![0u8; self.pending.len() * UPDATE_STRIDE];
            for (i, update) in self.pending.iter().enumerate() {
                data[i * UPDATE_STRIDE..i * UPDATE_STRIDE + 32]
                    .copy_from_slice(bytemuck::bytes_of(update));
            }
            queue.write_buffer(&self.updates, 0, &data);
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
