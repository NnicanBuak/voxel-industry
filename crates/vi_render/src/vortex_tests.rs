use super::*;

#[test]
fn weighted_flow_bends_locally_and_stays_attached_to_the_nozzle() {
    let settings = VortexSettings::default();
    let mut input = VacuumVortex::new(Vec3::ZERO, Vec3::Z, 1.0, 16.0, 4.0);
    input.add_influence(Vec3::new(6.0, 0.0, 12.0), Vec3::new(-2.0, 0.0, -8.0));
    let mut state = FlowState::new(&input);
    for _ in 0..60 {
        state.advance(&input, settings, 1.0 / 60.0);
    }
    assert_eq!(state.curve[0].truncate(), input.mouth);
    assert!(state.curve[12].x > 1.0);
    assert!(state.curve[12].x > state.curve[1].x * 2.0);
    // An opposite stream balances the main axis, retaining two local influences.
    input.add_influence(Vec3::new(-6.0, 0.0, 12.0), Vec3::new(2.0, 0.0, -8.0));
    let before = state.curve[12].x;
    state.advance(&input, settings, 1.0 / 60.0);
    assert!(
        state.curve[12].x > before * 0.8,
        "no snap when another grain appears"
    );
    for _ in 0..180 {
        state.advance(&input, settings, 1.0 / 60.0);
    }
    assert!(state.curve[12].x.abs() < 0.1);
    assert_eq!(
        state.targets.iter().filter(|target| target.w > 0.1).count(),
        2
    );
}

#[test]
fn disappearing_grains_fade_without_moving_their_influence_to_the_origin() {
    let settings = VortexSettings::default();
    let mut input = VacuumVortex::new(Vec3::ZERO, Vec3::Z, 1.0, 12.0, 4.0);
    input.add_influence(Vec3::new(4.0, 2.0, 9.0), -Vec3::Z * 8.0);
    let mut state = FlowState::new(&input);
    state.advance(&input, settings, 1.0);
    let index = state
        .targets
        .iter()
        .position(|target| target.w > 0.1)
        .unwrap();
    let previous = state.targets[index];
    input.influences.fill(Influence::default());
    state.advance(&input, settings, 1.0 / 60.0);
    assert_eq!(state.targets[index].truncate(), previous.truncate());
    assert!(state.targets[index].w < previous.w && state.targets[index].w > previous.w * 0.8);
    for _ in 0..180 {
        state.advance(&input, settings, 1.0 / 60.0);
    }
    assert!(state.targets[index].w < 0.001);
    assert!(state.curve.iter().all(|point| point.x.abs() < 0.1));
}

#[test]
fn nozzle_turn_transports_the_frame_without_an_axis_flip() {
    let settings = VortexSettings::default();
    let mut input = VacuumVortex::new(Vec3::ZERO, Vec3::new(1.0, 0.0, 0.001), 1.0, 12.0, 4.0);
    let mut state = FlowState::new(&input);
    let right = state.right;
    input.axis = Vec3::new(1.0, 0.0, -0.001).normalize();
    input.mouth = Vec3::new(8.0, 1.0, 3.0);
    state.advance(&input, settings, 1.0 / 60.0);
    assert!(state.right.dot(right) > 0.99);
    assert!(state.right.dot(input.axis).abs() < 1e-5);
    assert_eq!(state.curve[0].truncate(), input.mouth);
}

#[test]
fn thousands_of_grains_use_only_the_fixed_influence_bins() {
    let mut input = VacuumVortex::new(Vec3::ZERO, Vec3::Z, 1.0, 12.0, 4.0);
    for i in 0..10000 {
        input.add_influence(
            Vec3::new((i % 5) as f32 - 2.0, (i % 7) as f32 - 3.0, (i % 30) as f32),
            -Vec3::Z,
        );
    }
    assert_eq!(input.influences.len(), TARGETS);
    assert_eq!(
        input.influences.iter().map(|item| item.weight).sum::<f32>(),
        10000.0
    );
    assert!(input
        .influences
        .iter()
        .all(|item| item.position.is_finite()));
}

#[test]
fn edited_settings_are_bounded_and_finite() {
    let settings = VortexSettings {
        ribbons: u32::MAX,
        segments: u32::MAX,
        turns_min: 3.0,
        turns_max: f32::NAN,
        width: f32::NAN,
        opacity: 4.0,
        ..Default::default()
    }
    .validated();
    assert_eq!(settings.ribbons, 24);
    assert_eq!(settings.segments, 64);
    assert!(settings.width.is_finite());
    assert!(settings.turns_max >= settings.turns_min);
    assert_eq!(settings.opacity, 0.7);
}

// This small fixture tests the actual GPU pipeline, reversed depth, and a read-only
// depth attachment sampled for soft intersections. It avoids planet generation.
#[test]
#[ignore = "requires a native GPU; real per-pixel vortex/opaque depth regression"]
fn gpu_depth_hides_only_occluded_ribbons_and_preserves_side_and_front_flow() {
    let gpu = pollster::block_on(crate::Gpu::new(
        crate::GraphicsBackend::Vulkan.instance(),
        None,
    ))
    .unwrap();
    let device = &gpu.device;
    let texture = |label, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let hdr = texture("vortex depth test", wgpu::TextureFormat::Rgba16Float);
    let target = hdr.create_view(&Default::default());
    let depth = texture("vortex depth", wgpu::TextureFormat::Depth32Float);
    let depth_view = depth.create_view(&Default::default());
    let camera = crate::Camera {
        position: Vec3::new(0.0, 0.0, -10.0),
        forward: Vec3::Z,
        up: Vec3::Y,
        fov_y: 60f32.to_radians(),
    };
    let near = 0.1;
    let view_proj = Mat4::perspective_infinite_reverse_rh(camera.fov_y, 1.0, near)
        * Mat4::look_to_rh(Vec3::ZERO, camera.forward, camera.up);
    let mut renderer = VortexRenderer::new(device, None);
    let input = VacuumVortex::new(Vec3::ZERO, Vec3::Z, 0.8, 12.0, 5.0);
    let settings = VortexSettings::default();
    let blocker_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("opaque center blocker"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
                return vec4f(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.025, 1.0);
            }
            @fragment fn fs() -> @location(0) vec4f { return vec4f(0.0); }
        "#
            .into(),
        ),
    });
    let blocker = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        multiview_mask: None,
        label: Some("opaque center blocker"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &blocker_shader,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &blocker_shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::empty(),
            })],
        }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        cache: None,
    });
    let mut render = |surface_depth: f32, ribbons: bool, size: (u32, u32), time: f32| -> Vec<u8> {
        renderer.prepare(
            device,
            &gpu.queue,
            if ribbons {
                std::slice::from_ref(&input)
            } else {
                &[]
            },
            settings,
            &camera,
            view_proj,
            time,
            near,
            size,
            &depth_view,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            // Clear represents a broad opaque cube face at the chosen depth.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some("opaque fixture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view: &target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(surface_depth.max(0.0)),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if surface_depth < 0.0 {
                pass.set_pipeline(&blocker);
                pass.set_scissor_rect(54, 16, 20, 96);
                pass.draw(0..3, 0..1);
            }
        }
        if ribbons {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some("vortex fixture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view: &target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            renderer.draw(&mut pass);
        }
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vortex fixture readback"),
            size: 128 * 128 * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            hdr.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(128 * 8),
                    rows_per_image: None,
                },
            },
            hdr.size(),
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                tx.send(result).unwrap();
            });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap().to_vec();
        readback.unmap();
        bytes
    };
    let visible = render(0.0, true, (128, 128), 1.15);
    let behind = render(near / 40.0, true, (128, 128), 1.15);
    let hidden = render(near / 4.0, true, (128, 128), 1.15);
    let partial = render(near / 16.0, true, (128, 128), 1.15);
    let center_blocked = render(-1.0, true, (128, 128), 1.15);
    let colored = |image: &[u8]| {
        image
            .chunks_exact(8)
            .filter(|pixel| pixel[..6].iter().any(|value| *value != 0))
            .count()
    };
    let all = colored(&visible);
    assert!(all > 50, "ribbons must render: {all}");
    assert_eq!(
        visible, behind,
        "all ribbons in front of the opaque face remain visible"
    );
    assert_eq!(
        colored(&hidden),
        0,
        "an opaque face in front must hide every ribbon fragment"
    );
    let some = colored(&partial);
    assert!(
        some > 10 && some < all,
        "depth cuts only the rear flow: {some}/{all}"
    );
    // The retained pixels must form a volume, with flow on both sides of the centerline.
    let sides = partial
        .chunks_exact(8)
        .enumerate()
        .filter(|(_, pixel)| pixel[..6].iter().any(|v| *v != 0))
        .fold((0, 0), |(left, right), (i, _)| {
            (
                left + (i % 128 < 60) as usize,
                right + (i % 128 > 68) as usize,
            )
        });
    assert!(
        sides.0 > 5 && sides.1 > 5,
        "side ribbons survive: {sides:?}"
    );
    let mut masked = 0;
    for (i, (before, after)) in visible
        .chunks_exact(8)
        .zip(center_blocked.chunks_exact(8))
        .enumerate()
    {
        if (54..74).contains(&(i % 128)) && (16..112).contains(&(i / 128)) {
            assert!(
                after[..6].iter().all(|value| *value == 0),
                "no fragments through the center cube"
            );
            masked += (before[..6].iter().any(|value| *value != 0)) as usize;
        } else {
            assert_eq!(before, after, "the cube must not mask side ribbons");
        }
    }
    assert!(masked > 10 && colored(&center_blocked) > 10);
    // Empty suction clears the renderer history; starting again remains valid.
    let empty = render(0.0, false, (128, 128), 1.15);
    assert_eq!(colored(&empty), 0);
    // Cross several strand births/arrivals: animation must stay alive without a global reset.
    let mut previous = visible;
    for frame in 1..=90 {
        let current = render(0.0, true, (128, 128), 1.15 + frame as f32 / 60.0);
        assert!(
            colored(&current) > 20,
            "the entire vortex vanished at frame {frame}"
        );
        assert_ne!(previous, current, "animation must advance every frame");
        previous = current;
    }
}
