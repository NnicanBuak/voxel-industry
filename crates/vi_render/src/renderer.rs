use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Quat, Vec3};
use vi_core::MaterialRegistry;
use vi_world::World;

use crate::voxel_buffers::{GpuWorld, UploadStats};

/// Flights drawn at once; the rest of a very large event is not animated.
const MAX_PARTICLES: usize = 131_072;
/// Hidden-cell table entries at most (load factor 0.5 for [`MAX_PARTICLES`]).
const MAX_HIDDEN: usize = MAX_PARTICLES * 2;
/// Format of the distance target the particle pass depth-tests against.
const DIST_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Apparent angular radius of the sun disk, radians. Mirrors `SUN_RADIUS` in raymarch.wgsl.
pub const SUN_ANGULAR_RADIUS: f32 = 0.010;

/// Viewpoint in world voxel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    /// Vertical field of view, radians.
    pub fov_y: f32,
}

/// Oriented ghost box shown while placing a machine, world voxel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct PreviewBox {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
    /// Placement allowed (green) or blocked (red).
    pub valid: bool,
}

/// Per-frame scene inputs besides the camera.
#[derive(Clone, Copy, Debug)]
pub struct SceneParams {
    /// Unit vector towards the sun.
    pub sun_dir: Vec3,
    pub sun_intensity: f32,
    /// Fraction of the sun disk visible from the camera (0..1); scales lens glare.
    pub sun_visibility: f32,
    /// Unit vector towards Earth.
    pub earth_dir: Vec3,
    /// Earth angular radius, radians.
    pub earth_radius: f32,
    /// Voxel to outline under the crosshair.
    pub highlight: Option<IVec3>,
    /// Placement ghost.
    pub preview: Option<PreviewBox>,
    /// Tint chunks flagged via [`VoxelRenderer::set_flagged_chunks`].
    pub show_flagged_chunks: bool,
    /// Seconds since start, for animated effects.
    pub time: f32,
    /// Fraction (0..1) of the current simulation tick that has elapsed; positions in-flight
    /// voxels between ticks.
    pub tick_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    cam_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    sun_dir: [f32; 4],
    earth_dir: [f32; 4],
    world: [f32; 4],
    resolution: [f32; 4],
    highlight: [i32; 4],
    /// xyz centre, w = 0 hidden / 1 valid / 2 blocked.
    preview_center: [f32; 4],
    /// Unit box axes in xyz, half extent in w.
    preview_x: [f32; 4],
    preview_y: [f32; 4],
    preview_z: [f32; 4],
    /// Chunks per axis, debug flags, hidden table mask, hidden cell count.
    dims: [u32; 4],
    /// x = tick alpha.
    anim: [f32; 4],
}

/// One in-flight voxel as the particle shader reads it (48 bytes, matches `Flight` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFlight {
    from: [f32; 3],
    material: u32,
    to: [f32; 3],
    age: f32,
    arc: [f32; 3],
    duration: f32,
}

/// Same hash as `hidden_hash` in raymarch.wgsl.
fn hidden_hash(c: IVec3) -> u32 {
    (c.x as u32).wrapping_mul(73_856_093) ^ (c.y as u32).wrapping_mul(19_349_663) ^ (c.z as u32).wrapping_mul(83_492_791)
}

/// Distance target plus the bind group that samples it; rebuilt when the frame size changes.
struct DistanceTarget {
    size: (u32, u32),
    view: wgpu::TextureView,
    particle_bind_group: wgpu::BindGroup,
}

/// Draws the voxel world with a full-screen raymarching pass.
pub struct VoxelRenderer {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    bound_generation: u64,
    uniforms: wgpu::Buffer,
    materials: wgpu::Buffer,
    flags: wgpu::Buffer,
    flag_words: Vec<u32>,
    gpu_world: GpuWorld,
    center: Vec3,
    radius: f32,
    hidden: wgpu::Buffer,
    particles: wgpu::Buffer,
    particle_pipeline: wgpu::RenderPipeline,
    particle_layout: wgpu::BindGroupLayout,
    distance: Option<DistanceTarget>,
    flight_version: u64,
    particle_count: u32,
    hidden_mask: u32,
    hidden_count: u32,
}

impl VoxelRenderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, world: &World) -> Self {
        let gpu_world = GpuWorld::new(device, world);
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let materials = create_material_buffer(device, world.materials());
        let flag_words = vec![0u32; world.chunk_count().div_ceil(32)];
        let flags = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk flags"),
            size: (flag_words.len() * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1),
                storage(2),
                storage(3),
                storage(4),
                storage(5),
                storage(6),
                storage(7),
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raymarch"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/raymarch.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raymarch layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raymarch"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                    Some(wgpu::ColorTargetState { format: DIST_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let hidden = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hidden cells"),
            size: (MAX_HIDDEN * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flights"),
            size: (MAX_PARTICLES * std::mem::size_of::<GpuFlight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (particle_layout, particle_pipeline) = Self::make_particle_pipeline(device, format);

        let bind_group = Self::make_bind_group(device, &layout, &uniforms, &gpu_world, &materials, &flags, &hidden);
        Self {
            pipeline,
            layout,
            bind_group,
            bound_generation: gpu_world.generation,
            uniforms,
            materials,
            flags,
            flag_words,
            gpu_world,
            center: world.center(),
            radius: world.radius(),
            hidden,
            particles,
            particle_pipeline,
            particle_layout,
            distance: None,
            flight_version: 0,
            particle_count: 0,
            hidden_mask: 0,
            hidden_count: 0,
        }
    }

    fn make_particle_pipeline(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        let buffer = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle layout"),
            entries: &[
                buffer(0, wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::BufferBindingType::Uniform),
                buffer(1, wgpu::ShaderStages::VERTEX, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(2, wgpu::ShaderStages::FRAGMENT, wgpu::BufferBindingType::Storage { read_only: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particles.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        (layout, pipeline)
    }

    /// (Re)creates the distance target when the frame size changes.
    fn ensure_distance_target(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.distance.as_ref().is_some_and(|d| d.size == size) {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene distance"),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DIST_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let particle_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle bind group"),
            layout: &self.particle_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.particles.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.materials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        self.distance = Some(DistanceTarget { size, view, particle_bind_group });
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        gpu_world: &GpuWorld,
        materials: &wgpu::Buffer,
        flags: &wgpu::Buffer,
        hidden: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: gpu_world.grid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: gpu_world.table_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: gpu_world.brick_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: materials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: flags.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: gpu_world.brick_lod_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: hidden.as_entire_binding() },
            ],
        })
    }

    /// Uploads world changes made since the last call.
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut World) {
        self.gpu_world.sync(device, queue, world);
        if self.gpu_world.generation != self.bound_generation {
            self.bind_group = Self::make_bind_group(
                device,
                &self.layout,
                &self.uniforms,
                &self.gpu_world,
                &self.materials,
                &self.flags,
                &self.hidden,
            );
            self.bound_generation = self.gpu_world.generation;
        }
        self.sync_flights(queue, world);
    }

    /// Uploads the in-flight voxels and the table of destination cells the raymarcher must skip.
    /// Runs together with the voxel upload so the grid and the cubes always describe one tick.
    fn sync_flights(&mut self, queue: &wgpu::Queue, world: &World) {
        if world.flights_version() == self.flight_version {
            return;
        }
        self.flight_version = world.flights_version();
        let flights = &world.flights()[..world.flights().len().min(MAX_PARTICLES)];

        let instances: Vec<GpuFlight> = flights
            .iter()
            .map(|f| GpuFlight {
                from: f.from.as_vec3().to_array(),
                material: f.material as u32,
                to: f.to.as_vec3().to_array(),
                age: f.age as f32,
                arc: f.arc.to_array(),
                duration: f.duration.max(1) as f32,
            })
            .collect();
        if !instances.is_empty() {
            queue.write_buffer(&self.particles, 0, bytemuck::cast_slice(&instances));
        }
        self.particle_count = instances.len() as u32;

        let hidden: Vec<IVec3> = flights.iter().filter(|f| f.hides_destination).map(|f| f.to).collect();
        self.hidden_count = hidden.len() as u32;
        if hidden.is_empty() {
            self.hidden_mask = 0;
            return;
        }
        let capacity = (hidden.len() * 2).next_power_of_two().max(64);
        let mask = capacity as u32 - 1;
        let mut table = vec![[0i32; 4]; capacity];
        for c in hidden {
            let mut i = (hidden_hash(c) & mask) as usize;
            // The shader gives up after 64 probes; a cell that cannot be placed stays visible.
            for _ in 0..64 {
                if table[i][3] == 0 {
                    table[i] = [c.x, c.y, c.z, 1];
                    break;
                }
                i = (i + 1) & mask as usize;
            }
        }
        queue.write_buffer(&self.hidden, 0, bytemuck::cast_slice(&table));
        self.hidden_mask = mask;
    }

    pub fn upload_stats(&self) -> UploadStats {
        self.gpu_world.stats
    }

    /// Chunks tinted when `show_flagged_chunks` is on (e.g. active simulation chunks).
    pub fn set_flagged_chunks(&mut self, queue: &wgpu::Queue, chunks: impl Iterator<Item = u32>) {
        self.flag_words.fill(0);
        for c in chunks {
            if let Some(w) = self.flag_words.get_mut(c as usize / 32) {
                *w |= 1 << (c % 32);
            }
        }
        queue.write_buffer(&self.flags, 0, bytemuck::cast_slice(&self.flag_words));
    }

    /// Records the raymarch pass into `view`, clearing it.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: (u32, u32),
        camera: &Camera,
        scene: &SceneParams,
    ) {
        let forward = camera.forward.normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let (preview_center, preview_axes) = match scene.preview {
            Some(b) => {
                let flag = if b.valid { 1.0 } else { 2.0 };
                let axis = |v: Vec3, h: f32| (b.rotation * v).extend(h).to_array();
                (
                    b.center.extend(flag).to_array(),
                    [axis(Vec3::X, b.half_extents.x), axis(Vec3::Y, b.half_extents.y), axis(Vec3::Z, b.half_extents.z)],
                )
            }
            None => ([0.0; 4], [[0.0; 4]; 3]),
        };
        let uniforms = FrameUniforms {
            cam_pos: camera.position.extend((camera.fov_y * 0.5).tan()).to_array(),
            cam_right: right.extend(aspect).to_array(),
            cam_up: up.extend(0.0).to_array(),
            cam_fwd: forward.extend(0.0).to_array(),
            sun_dir: scene.sun_dir.normalize().extend(scene.sun_intensity).to_array(),
            earth_dir: scene.earth_dir.normalize().extend(scene.earth_radius).to_array(),
            world: self.center.extend(self.radius).to_array(),
            resolution: [size.0 as f32, size.1 as f32, scene.time, scene.sun_visibility.clamp(0.0, 1.0)],
            highlight: match scene.highlight {
                Some(c) => [c.x, c.y, c.z, 1],
                None => [0; 4],
            },
            preview_center,
            preview_x: preview_axes[0],
            preview_y: preview_axes[1],
            preview_z: preview_axes[2],
            dims: [self.gpu_world.dims(), scene.show_flagged_chunks as u32, self.hidden_mask, self.hidden_count],
            anim: [scene.tick_alpha.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        self.ensure_distance_target(device, size);
        let target = self.distance.as_ref().expect("created above");

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raymarch"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: 1e9, g: 0.0, b: 0.0, a: 0.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        if self.particle_count > 0 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.particle_pipeline);
            pass.set_bind_group(0, &target.particle_bind_group, &[]);
            pass.draw(0..36, 0..self.particle_count);
        }
    }
}

/// 256 vec4 entries: linear RGB albedo, w = 1 for self-lit materials.
fn create_material_buffer(device: &wgpu::Device, registry: &MaterialRegistry) -> wgpu::Buffer {
    let mut data = vec![[0.0f32; 4]; 256];
    for m in registry.iter() {
        let glow = if m.name == "glow" { 1.0 } else { 0.0 };
        data[m.id as usize] = [m.color[0], m.color[1], m.color[2], glow];
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("materials"),
        size: (data.len() * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    buffer.slice(..).get_mapped_range_mut().copy_from_slice(bytemuck::cast_slice(&data));
    buffer.unmap();
    buffer
}
