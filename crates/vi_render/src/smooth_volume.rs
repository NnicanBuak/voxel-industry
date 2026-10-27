//! Render-only blurred occupancy around the camera for the experimental smooth voxel mode.
//! One texel per 2³ voxels holds the occupancy of the surrounding 4³ voxels; trilinear
//! sampling widens the kernel to about six voxels, so voxel stairs and small bumps merge into
//! continuous surfaces. Toroidal addressing keeps retained texels in place when the window
//! moves, as in the density clipmaps. All coordinates here are texels unless stated.
use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};

/// Window edge in texels; one texel spans `SMOOTH_SPACING` voxels. Four z-texels share one
/// Rgba8Unorm texel (one per channel): single-channel 8-bit textures cannot be written from
/// compute shaders.
pub const SMOOTH_SIZE: i32 = 128;
pub const SMOOTH_SPACING: i32 = 2;
/// Window recentring step, texels; must match `smooth_origin` in common.wgsl.
const RECENTER: i32 = 8;
const LAYERS: u32 = SMOOTH_SIZE as u32 / 4;
const UPDATE_STRIDE: usize = 256;
const MAX_UPDATES: usize = 96;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Update {
    /// Minimum voxel; z is a multiple of four.
    min: [i32; 4],
    /// Extent in voxels; z is a multiple of four.
    extent: [u32; 4],
}

impl Update {
    fn new(min: IVec3, max: IVec3) -> Option<Self> {
        let lo = IVec3::new(min.x, min.y, min.z.div_euclid(4) * 4);
        let hi = IVec3::new(max.x, max.y, (max.z + 3).div_euclid(4) * 4);
        let extent = hi - lo;
        extent.cmpgt(IVec3::ZERO).all().then(|| Self {
            min: lo.extend(0).to_array(),
            extent: extent.as_uvec3().extend(0).to_array(),
        })
    }

    fn texels(self) -> u32 {
        self.extent[0] * self.extent[1] * self.extent[2] / 4
    }
}

/// Disjoint slabs entering the window when its origin moves from `old` to `new`.
fn entering(old: IVec3, new: IVec3) -> Vec<Update> {
    let size = IVec3::splat(SMOOTH_SIZE);
    let hi = new + size;
    let lo_overlap = old.max(new);
    let hi_overlap = (old + size).min(hi);
    if hi_overlap.cmple(lo_overlap).any() {
        return Update::new(new, hi).into_iter().collect();
    }
    let mut updates = Vec::new();
    let mut lo = new;
    let mut end = hi;
    for axis in 0..3 {
        let mut cut = end;
        cut[axis] = lo_overlap[axis];
        updates.extend(Update::new(lo, cut));
        let mut cut = lo;
        cut[axis] = hi_overlap[axis];
        updates.extend(Update::new(cut, end));
        lo[axis] = lo_overlap[axis];
        end[axis] = hi_overlap[axis];
    }
    updates
}

pub struct SmoothVolume {
    pub view: wgpu::TextureView,
    /// Minimum texel of the window.
    pub origin: IVec3,
    texture: wgpu::Texture,
    initialized: bool,
    pipeline: Option<wgpu::ComputePipeline>,
    pub(crate) module: wgpu::ShaderModule,
    pub(crate) pipeline_layout: wgpu::PipelineLayout,
    updates: wgpu::Buffer,
    update_group: wgpu::BindGroup,
    pending: Vec<Update>,
}

impl SmoothVolume {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth voxel occupancy (2 MiB)"),
            size: wgpu::Extent3d {
                width: SMOOTH_SIZE as u32,
                height: SMOOTH_SIZE as u32,
                depth_or_array_layers: LAYERS,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let update_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth volume update bounds"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(32),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let updates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth volume updates"),
            size: (UPDATE_STRIDE * MAX_UPDATES) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let update_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth volume update bounds"),
            layout: &update_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &updates,
                        offset: 0,
                        size: std::num::NonZeroU64::new(32),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth voxel occupancy"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    include_str!("shaders/common.wgsl"),
                    include_str!("shaders/smooth_volume.wgsl")
                )
                .into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth voxel occupancy"),
            bind_group_layouts: &[layout, &update_layout],
            push_constant_ranges: &[],
        });
        Self {
            view,
            origin: IVec3::ZERO,
            texture,
            initialized: false,
            pipeline: None,
            module,
            pipeline_layout,
            updates,
            update_group,
            pending: Vec::new(),
        }
    }

    pub fn bytes(&self) -> u64 {
        let e = self.texture.size();
        e.width as u64 * e.height as u64 * e.depth_or_array_layers as u64 * 4 + self.updates.size()
    }

    pub(crate) fn pipeline_ready(&self) -> bool { self.pipeline.is_some() }

    pub(crate) fn set_pipeline(&mut self, pipeline: wgpu::ComputePipeline) {
        self.pipeline = Some(pipeline);
    }

    /// Plans this frame's texel updates. While `active` is false nothing is updated and the
    /// next activation refills the window, so the mode costs nothing when it is off.
    pub fn prepare(&mut self, queue: &wgpu::Queue, camera: Vec3, dirty: &[usize], dims: u32, active: bool) {
        self.pending.clear();
        if !active || self.pipeline.is_none() {
            self.initialized = false;
            return;
        }
        // Recentring hysteresis limits slab updates during slow camera motion.
        let origin = (camera / (SMOOTH_SPACING * RECENTER) as f32).floor().as_ivec3() * RECENTER
            - IVec3::splat(SMOOTH_SIZE / 2);
        let hi = origin + IVec3::splat(SMOOTH_SIZE);
        if !self.initialized {
            self.pending.extend(Update::new(origin, hi));
        } else {
            self.pending.extend(entering(self.origin, origin));
            // Texels whose 4³ voxel box touches an edited region.
            let n = dims as usize;
            for &i in dirty {
                let p = IVec3::new((i % n) as i32, (i / n % n) as i32, (i / (n * n)) as i32) * 32;
                let lo = (p - IVec3::splat(2)).div_euclid(IVec3::splat(SMOOTH_SPACING)).max(origin);
                let end = ((p + IVec3::splat(34)).div_euclid(IVec3::splat(SMOOTH_SPACING)) + IVec3::ONE).min(hi);
                if self.pending.len() < MAX_UPDATES {
                    self.pending.extend(Update::new(lo, end));
                } else {
                    // Too many separate regions this frame: refill the window once.
                    self.pending.clear();
                    self.pending.extend(Update::new(origin, hi));
                    break;
                }
            }
            let total: u64 = self.pending.iter().map(|u| u.texels() as u64).sum();
            if total >= (SMOOTH_SIZE as u64).pow(3) / 4 {
                self.pending.clear();
                self.pending.extend(Update::new(origin, hi));
            }
        }
        self.origin = origin;
        self.initialized = true;
        if !self.pending.is_empty() {
            let mut data = vec![0u8; self.pending.len() * UPDATE_STRIDE];
            for (i, update) in self.pending.iter().enumerate() {
                data[i * UPDATE_STRIDE..i * UPDATE_STRIDE + 32].copy_from_slice(bytemuck::bytes_of(update));
            }
            queue.write_buffer(&self.updates, 0, &data);
        }
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, group: &wgpu::BindGroup, timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        if self.pending.is_empty() && timestamps.is_none() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smooth voxel occupancy"),
            timestamp_writes: timestamps,
        });
        // Until the pipeline compiles the pass only carries timestamps; `prepare` plans nothing
        // then and refills the whole window once it is ready.
        let Some(pipeline) = &self.pipeline else { return };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        for (i, update) in self.pending.iter().enumerate() {
            pass.set_bind_group(1, &self.update_group, &[(i * UPDATE_STRIDE) as u32]);
            pass.dispatch_workgroups(update.texels().div_ceil(64), 1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entering_slabs_cover_exactly_the_new_voxels() {
        let old = IVec3::new(0, 0, 0);
        let new = IVec3::new(8, -16, 4);
        let mut covered = 0u64;
        for u in entering(old, new) {
            covered += u.texels() as u64 * 4;
        }
        let size = SMOOTH_SIZE as u64;
        let overlap = (size - 8) * (size - 16) * (size - 4);
        assert_eq!(covered, size.pow(3) - overlap);
    }
}
