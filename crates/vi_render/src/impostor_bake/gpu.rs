use crate::PipelineGate as _;
use super::*;
use wgpu::util::DeviceExt;

pub(super) fn raster(
    scene: &Scene,
    center: Vec3,
    views: &[ImpostorView; 6],
    size: u32,
) -> Result<Vec<ImpostorTexel>> {
    pollster::block_on(run(scene, center, views, size))
}
async fn run(
    scene: &Scene,
    center: Vec3,
    views: &[ImpostorView; 6],
    size: u32,
) -> Result<Vec<ImpostorTexel>> {
    let instance = crate::GraphicsBackend::Auto.instance();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })
        .await?;
    ensure!(
        adapter.limits().max_color_attachment_bytes_per_sample >= 64,
        "GPU lacks 64-byte bake MRT support"
    );
    ensure!(
        adapter
            .get_texture_format_features(wgpu::TextureFormat::Rgba32Float)
            .allowed_usages
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT),
        "GPU cannot render float bake targets"
    );
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("build-time impostor baker"),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await?;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("impostor baker"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/impostor_bake.wgsl").into()),
    });
    let attributes = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x2,4=>Float32x4,5=>Float32x4,6=>Uint32];
    let targets: Vec<_> = (0..4)
        .map(|_| {
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        })
        .collect();
    let pipeline = device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
        label: Some("bake six orthographic views"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_bake"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<BakeVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_bake"),
            targets: &targets,
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let buffer = |name, data: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(name),
            contents: data,
            usage,
        })
    };
    let vertices = buffer(
        "bake vertices",
        bytemuck::cast_slice(&scene.vertices),
        wgpu::BufferUsages::VERTEX,
    );
    let materials = buffer(
        "bake materials",
        bytemuck::cast_slice(&scene.materials),
        wgpu::BufferUsages::STORAGE,
    );
    let texels = buffer(
        "bake source pixels",
        bytemuck::cast_slice(&scene.pixels),
        wgpu::BufferUsages::STORAGE,
    );
    let texture = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bake atlas target"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let maps: Vec<_> = (0..4)
        .map(|_| texture(wgpu::TextureFormat::Rgba32Float))
        .collect();
    let map_views: Vec<_> = maps
        .iter()
        .map(|t| t.create_view(&Default::default()))
        .collect();
    let depth = texture(wgpu::TextureFormat::Depth32Float);
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    for (i, view) in views.iter().enumerate() {
        let radius = scene
            .vertices
            .iter()
            .map(|v| (Vec3::from(v.position) - center).length())
            .fold(0.0f32, f32::max)
            .max(1e-3)
            * 1.01;
        let uniform = [
            center.extend(radius).to_array(),
            view.right.extend(view.half_extent[0]).to_array(),
            view.up.extend(view.half_extent[1]).to_array(),
            view.direction.extend(0.0).to_array(),
        ];
        let uniform = buffer(
            "bake projection",
            bytemuck::cast_slice(&uniform),
            wgpu::BufferUsages::UNIFORM,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake inputs"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: materials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: texels.as_entire_binding(),
                },
            ],
        });
        let attachments: Vec<_> = map_views
            .iter()
            .map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if i == 0 {
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                        } else {
                            wgpu::LoadOp::Load
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("orthographic bake"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if i == 0 {
                        wgpu::LoadOp::Clear(1.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        let [x, y, w, h] = view.rect;
        pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
        pass.set_scissor_rect(x, y, w, h);
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.draw(0..scene.vertices.len() as u32, 0..1);
    }
    let bytes = size as u64 * size as u64 * 16;
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bake readback"),
        size: bytes * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    for (i, map) in maps.iter().enumerate() {
        encoder.copy_texture_to_buffer(
            map.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: bytes * i as u64,
                    bytes_per_row: Some(size * 16),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
    }
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    if let Some(error) = scope.pop().await {
        anyhow::bail!("bake validation: {error}");
    }
    let mapped = read.slice(..).get_mapped_range()?;
    let data: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
    let count = (size * size) as usize;
    Ok((0..count)
        .map(|i| ImpostorTexel {
            base: data[i],
            normal_depth: data[i + count],
            material: data[i + count * 2],
            emission: data[i + count * 3],
        })
        .collect())
}
