use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Quat, Vec3};
use vi_core::MaterialRegistry;
use vi_world::World;

use crate::voxel_buffers::{GpuWorld, UploadStats};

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
    dims: [u32; 4],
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
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bind_group = Self::make_bind_group(device, &layout, &uniforms, &gpu_world, &materials, &flags);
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
        }
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        gpu_world: &GpuWorld,
        materials: &wgpu::Buffer,
        flags: &wgpu::Buffer,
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
            ],
        })
    }

    /// Uploads world changes made since the last call.
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut World) {
        self.gpu_world.sync(device, queue, world);
        if self.gpu_world.generation != self.bound_generation {
            self.bind_group =
                Self::make_bind_group(device, &self.layout, &self.uniforms, &self.gpu_world, &self.materials, &self.flags);
            self.bound_generation = self.gpu_world.generation;
        }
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
        &self,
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
            dims: [self.gpu_world.dims(), scene.show_flagged_chunks as u32, 0, 0],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raymarch"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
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
