//! Near-zone rasterization (prototype, after Vercidium's voxel engine): every exposed voxel side
//! within a radius of the camera becomes one packed rectangle, built on the GPU from the GPU copy of
//! the world and drawn by vertex pulling with one indirect draw. The raster pass only finds the
//! primary hit; lighting, AO and shadows of those pixels still use rays.
//!
//! Faces store a packed voxel side and rectangle extents. Experimental greedy meshing
//! merges coplanar sides of the same material inside each region slice.
//! Each region owns pages of the face pool; only regions that entered the near set, changed,
//! or border a change are meshed again.
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::Receiver;

use glam::{IVec3, Vec3};
use vi_core::{MaterialRegistry, AIR};

use crate::voxel_buffers::{GpuWorld, PROCEDURAL_FLAG, UNIFORM_FLAG};

/// Faces per page; a page stores its region slot. Mirrors `RASTER_PAGE` in the shaders.
const PAGE: u32 = 32;
/// Face pool, 8 bytes each. On overflow the world pass traces every pixel until a rebuild.
const MAX_FACES: u32 = 1 << 22;
const PAGES: u32 = MAX_FACES / PAGE;
/// Region slots; 4 workgroup layers per meshed region stay under the 65535 dispatch limit.
const SLOTS: u32 = 8192;
/// Camera travel before the near set is reselected, voxels. The set covers radius + this.
const MARGIN: f32 = 32.0;
/// Workgroups per region along z; x and y use 4 each (8x8x8 voxels per workgroup).
const GROUPS_Z: u32 = 4;
/// Allocator words before the free page stack; mirrors `ALLOC_STACK` in mesh.wgsl.
const ALLOC_STACK: u32 = 8;
const PAGE_FREE: u32 = u32::MAX;
const NEIGHBOURS: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
/// Default near radius, world voxels (12.8 m).
pub const DEFAULT_RASTER_RADIUS: u32 = 128;

/// Readback of the face pool, for benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct RasterStats {
    pub regions: u32,
    pub faces: u32,
    /// Pages in use, `PAGE` faces each, including empty page tails.
    pub pages: u32,
    /// Cached page high-water mark scanned by the visibility pass, before compaction.
    pub drawn_pages: u32,
    /// Faces submitted after screen-area, facing and frustum culling this frame.
    pub visible_faces: u32,
    pub overflow: bool,
    /// Regions meshed by the most recent update.
    pub meshed: u32,
}

pub struct NearRaster {
    release: Option<wgpu::ComputePipeline>,
    mesh: Option<wgpu::ComputePipeline>,
    greedy_mesh: Option<wgpu::ComputePipeline>,
    greedy: bool,
    pub(crate) module: wgpu::ShaderModule,
    pub(crate) pipeline_layout: wgpu::PipelineLayout,
    mesh_group: wgpu::BindGroup,
    cull: wgpu::ComputePipeline,
    cull_group: wgpu::BindGroup,
    prepare_cull: wgpu::ComputePipeline,
    prepare_cull_group: wgpu::BindGroup,
    cull_dispatch: wgpu::Buffer,
    pub draw: wgpu::Buffer,
    /// Faces, pages and regions for the raster pass (group 1).
    pub geometry_layout: wgpu::BindGroupLayout,
    pub geometry_group: wgpu::BindGroup,
    /// Geometry plus the per-pixel face ids and the allocator, for the hybrid world pass.
    pub hybrid_layout: wgpu::BindGroupLayout,
    faces: wgpu::Buffer,
    visible: wgpu::Buffer,
    pages: wgpu::Buffer,
    regions: wgpu::Buffer,
    /// Cached vertex high-water mark, free page stack and faces per slot (see mesh.wgsl).
    pub alloc: wgpu::Buffer,
    work: wgpu::Buffer,
    readback: wgpu::Buffer,
    readback_map: Option<Receiver<Result<(), wgpu::BufferAsyncError>>>,
    readback_recorded: bool,
    stops: [bool; 256],
    /// Region slot of every member of the near set.
    slots: HashMap<IVec3, u32>,
    free_slots: Vec<u32>,
    /// Camera position and radius the near set was selected for; `None` resets the pool.
    built: Option<(Vec3, f32)>,
    /// Work recorded by the next [`Self::encode`].
    release_pending: bool,
    mesh_pending: u32,
    meshed: u32,
}

impl NearRaster {
    pub fn new(device: &wgpu::Device, source_layout: &wgpu::BindGroupLayout, registry: &MaterialRegistry) -> Self {
        let buffer = |label, words: u32, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: words as u64 * 4, usage, mapped_at_creation: false })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let faces = buffer("near faces", MAX_FACES * 2, storage);
        let visible = buffer("near visible faces", MAX_FACES, storage);
        let draw_args = buffer("near visible draw", 4, storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC);
        let cull_dispatch = buffer("near visibility dispatch", 3, storage | wgpu::BufferUsages::INDIRECT);
        let pages = buffer("near face pages", PAGES, storage);
        let regions = buffer("near regions", SLOTS * 4, storage);
        let alloc = buffer(
            "near face allocator",
            ALLOC_STACK + PAGES + SLOTS,
            storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
        );
        let work = buffer("near mesh work", SLOTS * 2, storage);
        let readback = buffer("near allocator readback", ALLOC_STACK, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let entry = |binding, visibility, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let compute = wgpu::ShaderStages::COMPUTE;
        let mesh_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("near mesh"),
            entries: &[
                entry(0, compute, false),
                entry(1, compute, false),
                entry(2, compute, true),
                entry(3, compute, false),
                entry(4, compute, true),
            ],
        });
        let draw = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let geometry_entries = [entry(2, draw, true), entry(3, draw, true), entry(4, draw, true), entry(7, wgpu::ShaderStages::VERTEX, true)];
        let geometry_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("near geometry"),
            entries: &geometry_entries,
        });
        let mut hybrid_entries = geometry_entries.to_vec();
        hybrid_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        hybrid_entries.push(entry(6, wgpu::ShaderStages::FRAGMENT, true));
        let hybrid_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hybrid world"),
            entries: &hybrid_entries,
        });
        let group = |layout, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("near raster"), layout, entries: &entries })
        };
        let mesh_group = group(&mesh_layout, &[(0, &faces), (1, &pages), (2, &regions), (3, &alloc), (4, &work)]);
        let geometry_group = group(&geometry_layout, &[(2, &faces), (3, &pages), (4, &regions), (7, &visible)]);
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("near visibility"),
            entries: &[entry(2, compute, true), entry(3, compute, true), entry(4, compute, true),
                entry(6, compute, true), entry(7, compute, false), entry(8, compute, false)],
        });
        let cull_group = group(&cull_layout, &[(2, &faces), (3, &pages), (4, &regions), (6, &alloc), (7, &visible), (8, &draw_args)]);
        let cull_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("near visibility"),
            source: wgpu::ShaderSource::Wgsl(format!("{}\n{}\n{}", include_str!("shaders/common.wgsl"),
                include_str!("shaders/raster.wgsl").replace("var<storage, read> visible_faces", "var<storage, read_write> visible_faces"),
                include_str!("shaders/raster_cull.wgsl")).into()),
        });
        let cull_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("near visibility"), bind_group_layouts: &[source_layout, &cull_layout], push_constant_ranges: &[],
        });
        let cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("near visibility"), layout: Some(&cull_pipeline_layout), module: &cull_module,
            entry_point: Some("cull_raster"), compilation_options: Default::default(), cache: None,
        });
        let prepare_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("near visibility setup"),
            entries: &[entry(6, compute, true), entry(8, compute, false), entry(9, compute, false)],
        });
        let prepare_cull_group = group(&prepare_layout, &[(6, &alloc), (8, &draw_args), (9, &cull_dispatch)]);
        let prepare_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("near visibility setup"), bind_group_layouts: &[source_layout, &prepare_layout], push_constant_ranges: &[],
        });
        let prepare_cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("near visibility setup"), layout: Some(&prepare_pipeline_layout), module: &cull_module,
            entry_point: Some("prepare_cull"), compilation_options: Default::default(), cache: None,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("near meshing"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}\n{}", include_str!("shaders/common.wgsl"), include_str!("shaders/mesh.wgsl")).into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("near meshing"),
            bind_group_layouts: &[source_layout, &mesh_layout],
            push_constant_ranges: &[],
        });
        let mut stops = [false; 256];
        for m in registry.iter() {
            // Same rule as `stops(m, true)`: primary rays pass through invisible building hulls.
            stops[m.id as usize] = m.id != AIR && !m.invisible;
        }
        Self {
            release: None,
            mesh: None,
            greedy_mesh: None,
            greedy: false,
            module,
            pipeline_layout,
            mesh_group, geometry_layout, geometry_group, hybrid_layout,
            cull, cull_group, draw: draw_args,
            prepare_cull, prepare_cull_group, cull_dispatch,
            faces, visible, pages, regions, alloc, work, readback, readback_map: None, readback_recorded: false, stops,
            slots: HashMap::new(), free_slots: Vec::new(), built: None,
            release_pending: false, mesh_pending: 0, meshed: 0,
        }
    }

    pub fn hybrid_group(&self, device: &wgpu::Device, ids: &wgpu::TextureView) -> wgpu::BindGroup {
        fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hybrid world"),
            layout: &self.hybrid_layout,
            entries: &[
                buffer(2, &self.faces),
                buffer(3, &self.pages),
                buffer(4, &self.regions),
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ids) },
                buffer(6, &self.alloc),
                buffer(7, &self.visible),
            ],
        })
    }

    pub(crate) fn pipeline_ready(&self) -> bool { self.mesh.is_some() }

    pub(crate) fn set_pipelines(&mut self, release: wgpu::ComputePipeline, mesh: wgpu::ComputePipeline, greedy: wgpu::ComputePipeline) {
        self.release = Some(release);
        self.mesh = Some(mesh);
        self.greedy_mesh = Some(greedy);
    }

    pub fn set_greedy(&mut self, enabled: bool) {
        if self.greedy != enabled {
            self.greedy = enabled;
            self.invalidate();
        }
    }

    /// Drops every face; the next [`Self::prepare`] meshes the whole near set again.
    pub fn invalidate(&mut self) {
        self.built = None;
    }

    /// Empties the pool: every page free, the stack handing out low pages first.
    fn reset(&mut self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.pages, 0, bytemuck::cast_slice(&vec![PAGE_FREE; PAGES as usize]));
        let mut alloc = vec![0u32; (ALLOC_STACK + PAGES + SLOTS) as usize];
        alloc[1] = 1;
        alloc[4] = PAGES;
        for (i, page) in alloc[ALLOC_STACK as usize..(ALLOC_STACK + PAGES) as usize].iter_mut().enumerate() {
            *page = PAGES - 1 - i as u32;
        }
        queue.write_buffer(&self.alloc, 0, bytemuck::cast_slice(&alloc));
        self.slots.clear();
        self.free_slots = (0..SLOTS).rev().collect();
    }

    /// Updates the near set for `camera` and schedules release and meshing of the regions that
    /// left, entered or may have changed faces. Returns whether the faces cover `radius` around
    /// `camera` once this frame's [`Self::encode`] has run.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        gpu_world: &GpuWorld,
        camera: Vec3,
        radius: f32,
        changed: &[usize],
        moon: Vec3,
        terrain: (f32, f32),
    ) -> bool {
        // The copy was recorded last frame and has been submitted since.
        if self.readback_recorded {
            let (tx, rx) = std::sync::mpsc::channel();
            self.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.readback_map = Some(rx);
            self.readback_recorded = false;
        }
        if let Some(Ok(Ok(()))) = self.readback_map.as_ref().map(|rx| rx.try_recv()) {
            let overflow = bytemuck::cast_slice::<u8, u32>(&self.readback.slice(..).get_mapped_range())[5] != 0;
            self.readback.unmap();
            self.readback_map = None;
            if overflow {
                log::warn!("near raster: face pool of {MAX_FACES} faces overflowed; rebuilding");
                self.built = None;
            }
        }
        if self.built.is_some_and(|(_, built)| built != radius) {
            self.built = None;
        }
        let fresh = self.built.is_none();
        if fresh {
            self.reset(queue);
        }
        let dims = gpu_world.dims() as i32;
        let changed: Vec<IVec3> = changed
            .iter()
            .map(|&i| {
                let i = i as i32;
                IVec3::new(i % dims, i / dims % dims, i / (dims * dims))
            })
            .collect();
        let reselect = match self.built {
            None => true,
            Some((center, _)) => {
                // A change can add or remove a region's faces, so membership is reselected.
                center.distance(camera) > MARGIN
                    || changed.iter().any(|&c| region_distance(c, center) <= radius + MARGIN + 32.0)
            }
        };
        let mut release = Vec::new();
        let mut mesh = Vec::new();
        if reselect {
            let selected = select_regions(camera, radius + MARGIN, dims, |c| gpu_world.region_entry(c), &self.stops, moon, terrain);
            if selected.len() > SLOTS as usize {
                log::warn!("near raster: {} regions exceed {SLOTS} slots", selected.len());
                self.built = None;
                return false;
            }
            let selected: HashSet<IVec3> = selected.into_iter().collect();
            // A changed region alters its own faces and those on its neighbours' boundaries.
            let mut dirty: HashSet<IVec3> = changed.iter().copied().collect();
            dirty.extend(changed.iter().flat_map(|&c| NEIGHBOURS.map(|o| c + o)));
            let leaving: Vec<IVec3> = self.slots.keys().filter(|c| !selected.contains(c)).copied().collect();
            for c in leaving {
                let slot = self.slots.remove(&c).expect("member has a slot");
                release.push(slot);
                self.free_slots.push(slot);
            }
            for &c in &selected {
                if let Some(&slot) = self.slots.get(&c) {
                    if dirty.contains(&c) {
                        release.push(slot);
                        mesh.push(slot);
                    }
                    continue;
                }
                let slot = self.free_slots.pop().expect("selection fits the slots");
                self.slots.insert(c, slot);
                queue.write_buffer(&self.regions, slot as u64 * 16, bytemuck::cast_slice(&(c * 32).extend(0).to_array()));
                mesh.push(slot);
            }
            self.built = Some((camera, radius));
        }
        if !release.is_empty() || !mesh.is_empty() {
            let mut work = vec![0u32; SLOTS as usize + mesh.len()];
            for &slot in &release {
                work[slot as usize] = 1;
            }
            work[SLOTS as usize..].copy_from_slice(&mesh);
            queue.write_buffer(&self.work, 0, bytemuck::cast_slice(&work));
        }
        self.release_pending = !release.is_empty();
        self.mesh_pending = mesh.len() as u32;
        self.meshed = mesh.len() as u32;
        true
    }

    /// Records the release and mesh work scheduled by [`Self::prepare`], if any.
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, source_group: &wgpu::BindGroup, timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        if !self.release_pending && self.mesh_pending == 0 {
            // Supplied timers will be resolved even when no geometry needs rebuilding.
            // Waiting on unwritten Vulkan queries can lose the GPU device.
            if timestamps.is_some() {
                let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("idle near meshing timers"), timestamp_writes: timestamps,
                });
            }
            return;
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("near meshing"), timestamp_writes: timestamps });
            pass.set_bind_group(0, source_group, &[]);
            pass.set_bind_group(1, &self.mesh_group, &[]);
            if self.release_pending {
                pass.set_pipeline(self.release.as_ref().expect("near pipelines prepared"));
                pass.dispatch_workgroups(PAGES.max(SLOTS).div_ceil(64), 1, 1);
            }
            if self.mesh_pending > 0 {
                if self.greedy {
                    pass.set_pipeline(self.greedy_mesh.as_ref().expect("near pipelines prepared"));
                    pass.dispatch_workgroups(6, 32, self.mesh_pending);
                } else {
                    pass.set_pipeline(self.mesh.as_ref().expect("near pipelines prepared"));
                    pass.dispatch_workgroups(4, 4, self.mesh_pending * GROUPS_Z);
                }
            }
        }
        self.release_pending = false;
        self.mesh_pending = 0;
        if self.readback_map.is_none() && !self.readback_recorded {
            encoder.copy_buffer_to_buffer(&self.alloc, 0, &self.readback, 0, self.readback.size());
            self.readback_recorded = true;
        }
    }

    /// Regions meshed by the most recent [`Self::prepare`].
    pub fn meshed(&self) -> u32 {
        self.meshed
    }

    /// Cull and compact every frame, including camera rotation without remeshing.
    pub fn encode_visibility(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::BindGroup, setup_timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>, cull_timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("near visibility setup"), timestamp_writes: setup_timestamps,
            });
            pass.set_pipeline(&self.prepare_cull);
            pass.set_bind_group(0, source, &[]);
            pass.set_bind_group(1, &self.prepare_cull_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("near visibility"), timestamp_writes: cull_timestamps,
        });
        pass.set_pipeline(&self.cull);
        pass.set_bind_group(0, source, &[]);
        pass.set_bind_group(1, &self.cull_group, &[]);
        pass.dispatch_workgroups_indirect(&self.cull_dispatch, 0);
    }

    /// Blocking readback of the face pool. Benchmarks only.
    pub fn stats(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<RasterStats> {
        let size = self.alloc.size();
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("near allocator stats"),
            size: size + 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("near raster stats") });
        encoder.copy_buffer_to_buffer(&self.alloc, 0, &readback, 0, size);
        encoder.copy_buffer_to_buffer(&self.draw, 0, &readback, size, 16);
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait).ok()?;
        rx.recv().ok()?.ok()?;
        let data = readback.slice(..).get_mapped_range();
        let words: &[u32] = bytemuck::cast_slice(&data);
        Some(RasterStats {
            regions: self.slots.len() as u32,
            faces: words[(ALLOC_STACK + PAGES) as usize..size as usize / 4].iter().sum(),
            pages: PAGES - words[4],
            drawn_pages: words[0] / (PAGE * 6),
            visible_faces: words[size as usize / 4] / 6,
            overflow: words[5] != 0,
            meshed: self.meshed,
        })
    }
}

/// Distance from `p` to the box of region `c`, world voxels.
fn region_distance(c: IVec3, p: Vec3) -> f32 {
    let lo = (c * 32).as_vec3();
    (lo - p).max(p - lo - Vec3::splat(32.0)).max(Vec3::ZERO).length()
}

/// Regions within `radius` of `center` that can own a visible face. Skipped without meshing:
/// uniform regions of non-stopping material, uniform regions surrounded by the same entry,
/// and procedural regions entirely above the highest terrain or buried below the lowest one.
#[allow(clippy::too_many_arguments)]
fn select_regions(
    center: Vec3,
    radius: f32,
    dims: i32,
    entry: impl Fn(IVec3) -> u32,
    stops: &[bool; 256],
    moon: Vec3,
    terrain: (f32, f32),
) -> Vec<IVec3> {
    let lo = ((center - radius) / 32.0).floor().as_ivec3().max(IVec3::ZERO);
    let hi = ((center + radius) / 32.0).floor().as_ivec3().min(IVec3::splat(dims - 1));
    let mut regions = Vec::new();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let c = IVec3::new(x, y, z);
                if region_distance(c, center) > radius {
                    continue;
                }
                let e = entry(c);
                if e & UNIFORM_FLAG != 0 {
                    if !stops[(e & 0xff) as usize] || NEIGHBOURS.iter().all(|&o| entry(c + o) == e) {
                        continue;
                    }
                } else if e == PROCEDURAL_FLAG {
                    // Voxel centres of the region and of its one-voxel halo, padded for roundoff.
                    let box_lo = (c * 32).as_vec3() - 2.0;
                    let box_hi = box_lo + 36.0;
                    let near = (box_lo - moon).max(moon - box_hi).max(Vec3::ZERO).length();
                    let far = (box_lo - moon).abs().max((box_hi - moon).abs()).length();
                    if near > terrain.1 {
                        continue;
                    }
                    if far < terrain.0 && NEIGHBOURS.iter().all(|&o| entry(c + o) == PROCEDURAL_FLAG) {
                        continue;
                    }
                }
                regions.push(c);
            }
        }
    }
    regions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stops() -> [bool; 256] {
        let mut s = [true; 256];
        s[AIR as usize] = false;
        s[9] = false;
        s
    }

    #[test]
    fn selection_skips_regions_without_possible_faces() {
        let moon = Vec3::splat(320.0);
        let terrain = (200.0, 260.0);
        // Above the terrain: procedural air, skipped. A resident uniform rock region sits there.
        let rock = IVec3::new(10, 20, 10);
        let entry = |c: IVec3| {
            if c == rock { UNIFORM_FLAG | 3 } else if c == rock + IVec3::X { UNIFORM_FLAG | 9 } else { PROCEDURAL_FLAG }
        };
        let regions = select_regions(rock.as_vec3() * 32.0 + 16.0, 40.0, 32, entry, &stops(), moon, terrain);
        assert_eq!(regions, vec![rock], "air, hull and empty procedural regions own no faces");
    }

    #[test]
    fn selection_keeps_surface_and_buried_regions_next_to_edits() {
        let moon = Vec3::splat(320.0);
        let terrain = (200.0, 260.0);
        let surface = IVec3::new(10, 17, 10); // spans radius 224..256 above the centre
        let buried = IVec3::new(10, 13, 10); // radius 96..128, below the lowest terrain
        let cave = buried + IVec3::Z;
        let entry = |c: IVec3| if c == cave { 7 } else { PROCEDURAL_FLAG };
        let pick = |c: IVec3| select_regions(c.as_vec3() * 32.0 + 16.0, 1.0, 20, entry, &stops(), moon, terrain);
        assert_eq!(pick(surface), vec![surface]);
        assert_eq!(pick(buried), vec![buried], "a resident neighbour can expose buried faces");
        assert!(pick(buried - IVec3::Z).is_empty(), "buried among procedural neighbours");
    }

    #[test]
    fn uniform_regions_need_a_different_neighbour() {
        let stops = stops();
        let solid = UNIFORM_FLAG | 3;
        let inside = select_regions(Vec3::splat(48.0), 1.0, 8, |_| solid, &stops, Vec3::ZERO, (0.0, 0.0));
        assert!(inside.is_empty());
        // Outside the world reads as air, so a solid region at the edge keeps its outer faces.
        let edge = select_regions(Vec3::splat(16.0), 1.0, 8, |c| if c.cmpge(IVec3::ZERO).all() { solid } else { UNIFORM_FLAG }, &stops, Vec3::ZERO, (0.0, 0.0));
        assert_eq!(edge, vec![IVec3::ZERO]);
    }
}
