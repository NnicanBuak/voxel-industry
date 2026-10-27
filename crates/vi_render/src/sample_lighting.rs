//! Full-resolution surface buffers and independent temporal lighting history for Samples.
use glam::{Mat4, Vec4};

use crate::renderer::{Camera, ShadowMode};

pub(crate) const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
pub(crate) const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

pub(crate) fn geometry_targets() -> [Option<wgpu::ColorTargetState>; 3] {
    [wgpu::TextureFormat::Rgba16Float, NORMAL_FORMAT, wgpu::TextureFormat::Rgba16Float].map(|format| {
        Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })
    })
}

#[derive(Clone)]
pub(crate) struct LightLayouts {
    pub geometry: wgpu::BindGroupLayout,
    pub history: wgpu::BindGroupLayout,
    pub compose: wgpu::BindGroupLayout,
    pub trace_pipeline: wgpu::PipelineLayout,
    pub history_pipeline: wgpu::PipelineLayout,
    pub compose_pipeline: wgpu::PipelineLayout,
    pub empty_group: wgpu::BindGroup,
}

impl LightLayouts {
    pub fn new(device: &wgpu::Device, scene: &wgpu::BindGroupLayout) -> Self {
        let texture = |binding, depth| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: if depth { wgpu::TextureSampleType::Depth } else { wgpu::TextureSampleType::Float { filterable: false } },
                view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
            }, count: None,
        };
        let geometry = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Samples full-resolution geometry"),
            entries: &[texture(0, false), texture(1, false), texture(2, true)],
        });
        let history = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Samples reprojected lighting"),
            entries: &[texture(0, false), texture(1, true), texture(2, false), texture(3, false)],
        });
        let compose = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Samples lighting compose"),
            entries: &[texture(0, false), texture(1, false)],
        });
        let empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("unused light group"), entries: &[] });
        let pipeline = |label, layouts: &[&wgpu::BindGroupLayout]| device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label), bind_group_layouts: layouts, push_constant_ranges: &[],
        });
        let trace_pipeline = pipeline("Samples light trace", &[scene, &geometry]);
        let history_pipeline = pipeline("Samples light history", &[scene, &geometry, &history]);
        let compose_pipeline = pipeline("Samples light composition", &[scene, &geometry, &empty, &compose]);
        let empty_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("unused light bindings"), layout: &empty, entries: &[] });
        Self { geometry, history, compose, trace_pipeline, history_pipeline, compose_pipeline, empty_group }
    }
}

pub(crate) struct Geometry {
    pub base: wgpu::TextureView,
    pub normal: wgpu::TextureView,
    pub emission: wgpu::TextureView,
    pub depth: wgpu::TextureView,
}

#[derive(Clone, Copy)]
struct PreviousView {
    camera: Camera,
    view_proj: Mat4,
    revision: u32,
    light: Vec4,
    shadows: ShadowMode,
    smooth: bool,
}

pub(crate) struct LightFrame {
    pub previous_view_proj: [[f32; 4]; 4],
    pub previous_camera: [f32; 4],
    pub state: [u32; 4],
    pub sample_index: u32,
}

pub(crate) struct SampleLighting {
    /// Internal resolution of every buffer, pixels.
    pub size: (u32, u32),
    pub geometry: [Geometry; 2],
    pub light: [wgpu::TextureView; 2],
    pub geometry_group: [wgpu::BindGroup; 2],
    pub history_group: [wgpu::BindGroup; 2],
    pub compose_group: [wgpu::BindGroup; 2],
    pub index: usize,
    previous: Option<PreviousView>,
    sample_index: u32,
}

impl SampleLighting {
    pub fn new(device: &wgpu::Device, size: (u32, u32), layouts: &LightLayouts, raw_light: &wgpu::TextureView) -> Self {
        let texture = |label, format| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }).create_view(&Default::default());
        let geometry = std::array::from_fn(|_| Geometry {
            base: texture("Samples current surface colour", wgpu::TextureFormat::Rgba16Float),
            normal: texture("Samples surface normals and material", NORMAL_FORMAT),
            emission: texture("Samples emission and selection", wgpu::TextureFormat::Rgba16Float),
            depth: texture("Samples full-resolution depth", wgpu::TextureFormat::Depth32Float),
        });
        let light = std::array::from_fn(|_| texture("Samples float32 lighting mean and count", LIGHT_FORMAT));
        let group = |label, layout, views: &[&wgpu::TextureView]| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label), layout,
            entries: &views.iter().enumerate().map(|(i, view)| wgpu::BindGroupEntry {
                binding: i as u32, resource: wgpu::BindingResource::TextureView(view),
            }).collect::<Vec<_>>(),
        });
        let geometry_group = std::array::from_fn(|i| group("Samples geometry inputs", &layouts.geometry,
            &[&geometry[i].base, &geometry[i].normal, &geometry[i].depth]));
        let history_group = std::array::from_fn(|i| group("Samples previous lighting", &layouts.history,
            &[&geometry[1-i].normal, &geometry[1-i].depth, &light[1-i], raw_light]));
        let compose_group = std::array::from_fn(|i| group("Samples current lighting", &layouts.compose,
            &[&geometry[i].emission, &light[i]]));
        Self { size, geometry, light, geometry_group, history_group, compose_group, index: 0, previous: None, sample_index: 0 }
    }

    pub fn begin(&mut self, camera: Camera, view_proj: Mat4, revision: u32, light: Vec4, shadows: ShadowMode, smooth: bool) -> LightFrame {
        let old = self.previous;
        let moving = old.is_some_and(|old| !camera.position.abs_diff_eq(old.camera.position, 0.1)
            || !camera.forward.abs_diff_eq(old.camera.forward, 0.00174533)
            || !camera.up.abs_diff_eq(old.camera.up, 0.00174533)
            || camera.fov_y != old.camera.fov_y);
        let world_changed = old.is_some_and(|old| old.revision != revision);
        let light_changed = old.is_some_and(|old| !old.light.abs_diff_eq(light, 0.001));
        let temporal = moving || light_changed;
        let compatible = old.is_some_and(|old| old.shadows == shadows && old.smooth == smooth);
        self.previous = Some(PreviousView { camera, view_proj, revision, light, shadows, smooth });
        LightFrame {
            previous_view_proj: old.map_or(Mat4::IDENTITY, |old| old.view_proj).to_cols_array_2d(),
            previous_camera: old.map_or(Vec4::ZERO, |old| old.camera.position.extend(compatible as u32 as f32)).to_array(),
            // World updates bound the old weight; they never reseed the whole screen.
            state: [temporal as u32, 0, world_changed as u32, 0],
            sample_index: self.sample_index,
        }
    }

    pub fn finish(&mut self) {
        self.index = 1 - self.index;
        self.sample_index = self.sample_index.wrapping_add(1) % 65536;
    }
}
