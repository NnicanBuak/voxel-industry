//! GPU ribbons for suction: CPU work is bounded by receivers and 32 influence bins.
use crate::PipelineGate as _;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

pub(crate) const AXIS_SAMPLES: usize = 17;
const TARGETS: usize = 32;
const MAX_RIBBONS: u32 = 24;
const MAX_SEGMENTS: u32 = 64;
const MAX_VORTICES: usize = 32;

/// Tuned in code (`Default`); distances are world voxels (0.1 m).
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct VortexSettings {
    pub ribbons: u32,
    pub segments: u32,
    pub length: f32,
    pub far_radius: f32,
    pub turns_min: f32,
    pub turns_max: f32,
    pub lifetime_min: f32,
    pub lifetime_max: f32,
    pub angular_speed: f32,
    pub width: f32,
    pub opacity: f32,
    pub noise: f32,
    pub smoothing: f32,
    pub influence_radius: f32,
    pub bend_strength: f32,
    pub local_strength: f32,
    pub soft_intersection: f32,
    pub color: [f32; 3],
}
impl Default for VortexSettings {
    fn default() -> Self {
        Self {
            ribbons: 16,
            segments: 32,
            length: 12.0,
            far_radius: 4.5,
            turns_min: 0.5,
            turns_max: 1.5,
            lifetime_min: 0.55,
            lifetime_max: 0.90,
            angular_speed: 0.65,
            width: 0.14,
            opacity: 0.58,
            noise: 0.22,
            smoothing: 0.18,
            influence_radius: 4.0,
            bend_strength: 0.60,
            local_strength: 0.50,
            soft_intersection: 0.45,
            color: [0.68, 0.82, 0.90],
        }
    }
}
impl VortexSettings {
    /// Keep hand-edited parameters finite and within GPU allocation limits.
    pub fn validated(mut self) -> Self {
        let defaults = Self::default();
        macro_rules! bound {
            ($field:ident, $lo:expr, $hi:expr) => {
                self.$field = (if self.$field.is_finite() {
                    self.$field
                } else {
                    defaults.$field
                })
                .clamp($lo, $hi);
            };
        }
        self.ribbons = self.ribbons.clamp(10, MAX_RIBBONS);
        self.segments = self.segments.clamp(8, MAX_SEGMENTS);
        bound!(length, 2.0, 200.0);
        bound!(far_radius, 0.5, 40.0);
        bound!(turns_min, 0.1, 3.0);
        bound!(turns_max, self.turns_min, 3.0);
        bound!(lifetime_min, 0.2, 4.0);
        bound!(lifetime_max, self.lifetime_min, 4.0);
        bound!(angular_speed, -4.0, 4.0);
        bound!(width, 0.01, 0.8);
        bound!(opacity, 0.0, 0.7);
        bound!(noise, 0.0, 0.5);
        bound!(smoothing, 0.1, 0.25);
        bound!(influence_radius, 0.5, 30.0);
        bound!(bend_strength, 0.0, 1.0);
        bound!(local_strength, 0.0, 1.0);
        bound!(soft_intersection, 0.01, 2.0);
        for c in &mut self.color {
            *c = if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.8
            };
        }
        self
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Influence {
    position: Vec3,
    velocity: Vec3,
    weight: f32,
}

#[derive(Clone, Debug)]
pub struct VacuumVortex {
    /// Stable receiver identity; avoids switching histories between nearby nozzles.
    pub id: u64,
    pub mouth: Vec3,
    pub axis: Vec3,
    pub near_radius: f32,
    pub length: f32,
    pub far_radius: f32,
    influences: [Influence; TARGETS],
}
impl VacuumVortex {
    pub fn new(mouth: Vec3, axis: Vec3, near_radius: f32, length: f32, far_radius: f32) -> Self {
        Self {
            id: 0,
            mouth,
            axis: axis.normalize_or(Vec3::Z),
            near_radius,
            length: length.max(1.0),
            far_radius: far_radius.max(near_radius),
            influences: [Influence::default(); TARGETS],
        }
    }
    pub fn add_influence(&mut self, position: Vec3, velocity: Vec3) {
        if !position.is_finite() || !velocity.is_finite() {
            return;
        }
        let relative = position - self.mouth;
        let along = relative.dot(self.axis).max(0.0);
        // Fixed spatial bins do not change identity when the furthest grain arrives.
        let right = self.axis.any_orthonormal_vector();
        let up = self.axis.cross(right);
        let sector = (relative.dot(right) >= 0.0) as usize + 2 * (relative.dot(up) >= 0.0) as usize;
        let bin = ((along / 4.0) as usize).min(7) * 4 + sector;
        let item = &mut self.influences[bin];
        let blend = 1.0 / (item.weight + 1.0);
        item.position = item.position.lerp(position, blend);
        item.velocity = item.velocity.lerp(velocity, blend);
        item.weight += 1.0;
        self.length = self.length.max(along + 1.0);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuVortex {
    mouth: [f32; 4],     // xyz, nozzle radius
    axis: [f32; 4],      // xyz, length
    right: [f32; 4],     // xyz, far radius
    motion: [f32; 4],    // min/max turns, min/max lifetime
    shape: [f32; 4],     // width, opacity, noise, angular speed
    influence: [f32; 4], // radius, local strength, soft intersection, stable seed
    color: [f32; 4],
    counts: [u32; 4], // ribbons, segments, reserved
    curve: [[f32; 4]; AXIS_SAMPLES],
    targets: [[f32; 4]; TARGETS], // xyz, smoothly appearing influence strength
    velocities: [[f32; 4]; TARGETS],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    eye_near: [f32; 4],
    forward_time: [f32; 4],
}

#[derive(Clone)]
struct FlowState {
    id: u64,
    mouth: Vec3,
    axis: Vec3,
    right: Vec3,
    length: f32,
    curve: [Vec4; AXIS_SAMPLES],
    targets: [Vec4; TARGETS],
    velocities: [Vec4; TARGETS],
}
impl FlowState {
    fn new(input: &VacuumVortex) -> Self {
        Self {
            id: input.id,
            mouth: input.mouth,
            axis: input.axis,
            right: input.axis.any_orthonormal_vector(),
            length: input.length,
            curve: std::array::from_fn(|i| {
                (input.mouth + input.axis * input.length * i as f32 / 16.0)
                    .extend(input.near_radius)
            }),
            targets: [Vec4::ZERO; TARGETS],
            velocities: [Vec4::ZERO; TARGETS],
        }
    }
    fn advance(&mut self, input: &VacuumVortex, settings: VortexSettings, dt: f32) {
        let blend = 1.0 - (-dt / settings.smoothing).exp();
        let rotation = Quat::from_rotation_arc(self.axis, input.axis);
        self.right = (rotation * self.right)
            .reject_from(input.axis)
            .normalize_or(input.axis.any_orthonormal_vector());
        self.length += (input.length - self.length) * blend;
        for i in 0..TARGETS {
            let item = input.influences[i];
            let strength = if item.weight > 0.0 {
                item.weight / (item.weight + 0.8)
            } else {
                0.0
            };
            let old = self.targets[i];
            // Empty bins fade at their last relative location instead of snapping to the origin.
            let carried = input.mouth + rotation * (old.truncate() - self.mouth);
            let position = if item.weight > 0.0 {
                if old.w < 0.001 {
                    item.position
                } else {
                    carried.lerp(item.position, blend)
                }
            } else {
                carried
            };
            self.targets[i] = position.extend(old.w + (strength - old.w) * blend);
            self.velocities[i] = self.velocities[i].lerp(item.velocity.extend(0.0), blend);
        }
        for i in 0..AXIS_SAMPLES {
            let s = self.length * i as f32 / 16.0;
            let mut offset = Vec3::ZERO;
            let mut weight = 0.0;
            for (target, velocity) in self.targets.iter().zip(&self.velocities) {
                if target.w < 0.001 {
                    continue;
                }
                let relative = target.truncate() - input.mouth;
                let along = relative.dot(input.axis);
                let d = (s - along + (-velocity.truncate().dot(input.axis) * 0.08).clamp(0.0, 1.5))
                    / settings.influence_radius;
                let w = (-0.5 * d * d).exp() * target.w;
                offset += (relative.reject_from(input.axis)
                    + velocity
                        .truncate()
                        .reject_from(input.axis)
                        .clamp_length_max(12.0)
                        * 0.04)
                    * w;
                weight += w;
            }
            let confidence = weight / (weight + 0.8);
            let bend = offset / weight.max(0.001)
                * confidence
                * settings.bend_strength
                * (s / 3.0).clamp(0.0, 1.0);
            let desired = input.mouth + input.axis * s + bend.clamp_length_max(self.length * 0.6);
            let carried = input.mouth + rotation * (self.curve[i].truncate() - self.mouth);
            let radius = input.near_radius
                + (input.far_radius - input.near_radius) * (s / self.length).powf(0.85);
            let radius = radius * (1.0 + (weight * 0.04).min(0.18));
            self.curve[i] = carried
                .lerp(desired, blend)
                .extend(self.curve[i].w + (radius - self.curve[i].w) * blend);
        }
        self.curve[0] = input.mouth.extend(input.near_radius);
        self.mouth = input.mouth;
        self.axis = input.axis;
    }
    fn gpu(&self, settings: VortexSettings, segments: u32, seed: f32) -> GpuVortex {
        GpuVortex {
            mouth: self.mouth.extend(self.curve[0].w).to_array(),
            axis: self.axis.extend(self.length).to_array(),
            right: self.right.extend(self.curve[16].w).to_array(),
            motion: [
                settings.turns_min,
                settings.turns_max,
                settings.lifetime_min,
                settings.lifetime_max,
            ],
            shape: [
                settings.width,
                settings.opacity,
                settings.noise,
                settings.angular_speed,
            ],
            influence: [
                settings.influence_radius,
                settings.local_strength,
                settings.soft_intersection,
                seed,
            ],
            color: [settings.color[0], settings.color[1], settings.color[2], 1.0],
            counts: [settings.ribbons, segments, 0, 0],
            curve: self.curve.map(|v| v.to_array()),
            targets: self.targets.map(|v| v.to_array()),
            velocities: self
                .velocities
                .map(|v| v.truncate().clamp_length_max(40.0).extend(0.0).to_array()),
        }
    }
}

pub(crate) struct VortexRenderer {
    pipeline: wgpu::RenderPipeline,
    camera: wgpu::Buffer,
    data: wgpu::Buffer,
    group: wgpu::BindGroup,
    depth_layout: wgpu::BindGroupLayout,
    depth_group: Option<((u32, u32), wgpu::BindGroup)>,
    indices: wgpu::Buffer,
    states: Vec<FlowState>,
    scratch: Vec<FlowState>,
    upload: Vec<GpuVortex>,
    last_time: Option<f32>,
}
impl VortexRenderer {
    pub fn new(device: &wgpu::Device, registry: Option<&crate::ShaderCache>) -> Self {
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vortex camera"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let data = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vortex curves and influences"),
            size: (std::mem::size_of::<GpuVortex>() * MAX_VORTICES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vortex data"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                buffer(1, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vortex data"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: data.as_entire_binding(),
                },
            ],
        });
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vortex scene depth"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let compile = || {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vortex"),
                bind_group_layouts: &[Some(&layout), Some(&depth_layout)],
                immediate_size: 0,
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("vortex"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/vortex.wgsl").into()),
            });
            device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
                multiview_mask: None,
                label: Some("depth-tested vortex ribbons"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_vortex"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_vortex"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                cache: registry.and_then(|registry| registry.pipeline.as_ref()),
            })
        };
        let pipeline = match registry {
            Some(registry) => registry.vortex.get_or_init(compile).clone(),
            None => compile(),
        };
        let indices: Vec<u16> = (0..MAX_SEGMENTS as u16)
            .flat_map(|s| {
                let a = s * 2;
                [a, a + 1, a + 3, a, a + 3, a + 2]
            })
            .collect();
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shared vortex strip indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            pipeline,
            camera,
            data,
            group,
            depth_layout,
            depth_group: None,
            indices,
            states: Vec::with_capacity(MAX_VORTICES),
            scratch: Vec::with_capacity(MAX_VORTICES),
            upload: Vec::with_capacity(MAX_VORTICES),
            last_time: None,
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &[VacuumVortex],
        settings: VortexSettings,
        camera: &crate::Camera,
        view_proj: Mat4,
        time: f32,
        near: f32,
        size: (u32, u32),
        depth: &wgpu::TextureView,
    ) {
        if inputs.is_empty() {
            self.states.clear();
            self.scratch.clear();
            self.upload.clear();
            self.last_time = Some(time);
            return;
        }
        let settings = settings.validated();
        let dt = self
            .last_time
            .map_or(settings.smoothing, |old| (time - old).clamp(0.0, 0.1));
        self.last_time = Some(time);
        self.scratch.clear();
        self.upload.clear();
        for input in inputs.iter().take(MAX_VORTICES) {
            if !input.mouth.is_finite() || !input.axis.is_finite() {
                continue;
            }
            let previous = self.states.iter().position(|state| {
                state.id == input.id
                    && state.axis.dot(input.axis) > -0.8
                    && state.mouth.distance_squared(input.mouth) < 400.0
            });
            let initial = previous.is_none();
            let mut state = previous
                .map(|i| self.states.swap_remove(i))
                .unwrap_or_else(|| FlowState::new(input));
            state.advance(
                input,
                settings,
                if initial {
                    settings.smoothing * 8.0
                } else {
                    dt
                },
            );
            let depth = (state.mouth + state.axis * (state.length * 0.5) - camera.position)
                .dot(camera.forward)
                .max(1.0);
            let pixels = (state.length + 2.0 * input.far_radius) / depth * size.1 as f32
                / (2.0 * (camera.fov_y * 0.5).tan());
            let segments = ((pixels / 7.0).ceil() as u32).clamp(8, settings.segments);
            self.upload
                .push(state.gpu(settings, segments, (input.id % 4093) as f32));
            self.scratch.push(state);
        }
        std::mem::swap(&mut self.states, &mut self.scratch);
        queue.write_buffer(
            &self.camera,
            0,
            bytemuck::bytes_of(&CameraUniform {
                view_proj: view_proj.to_cols_array_2d(),
                eye_near: camera.position.extend(near).to_array(),
                forward_time: camera.forward.normalize_or(Vec3::Z).extend(time).to_array(),
            }),
        );
        if !self.upload.is_empty() {
            queue.write_buffer(&self.data, 0, bytemuck::cast_slice(&self.upload));
        }
        if self
            .depth_group
            .as_ref()
            .is_none_or(|(old, _)| *old != size)
        {
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
            self.depth_group = Some((
                size,
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vortex scene depth"),
                    layout: &self.depth_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                }),
            ));
        }
    }
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.upload.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_bind_group(1, &self.depth_group.as_ref().unwrap().1, &[]);
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        // Identical unlit tint + premultiplied alpha makes the ribbon/ribbon blend
        // commutative. Opaque depth is never changed; no transparent sorting artifacts.
        for (i, input) in self.upload.iter().enumerate() {
            let first = i as u32 * MAX_RIBBONS;
            pass.draw_indexed(0..input.counts[1] * 6, 0, first..first + input.counts[0]);
        }
    }
}

#[cfg(test)]
#[path = "vortex_tests.rs"]
mod tests;
