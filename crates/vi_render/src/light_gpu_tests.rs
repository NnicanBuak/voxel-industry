//! Native-GPU check that the shader reads the brick light window exactly like the CPU field:
//! toroidal addressing, trilinear weights, packed sky/block nibbles.
use super::*;
use wgpu::util::DeviceExt;

/// CPU twin of `light_levels` in common.wgsl, away from the window border (no fade).
fn reference(samples: &[f32], origin: IVec3, n: i32, p: Vec3) -> [f32; 2] {
    let bp = p * 0.125 - Vec3::splat(0.5);
    let b0 = bp.floor().as_ivec3();
    let f = bp - b0.as_vec3();
    let mut acc = [0.0f32; 2];
    for k in 0..8 {
        let o = IVec3::new(k & 1, (k >> 1) & 1, k >> 2);
        let w = Vec3::new(
            if o.x == 1 { f.x } else { 1.0 - f.x },
            if o.y == 1 { f.y } else { 1.0 - f.y },
            if o.z == 1 { f.z } else { 1.0 - f.z },
        );
        let b = b0 + o;
        assert!((b - origin).cmpge(IVec3::ZERO).all() && (b - origin).cmplt(IVec3::splat(n)).all());
        let m = n - 1;
        let v = samples[((b.x & m) + (b.y & m) * n + (b.z & m) * n * n) as usize] as u32;
        let weight = w.x * w.y * w.z;
        acc[0] += (v & 15) as f32 * weight;
        acc[1] += (v >> 4) as f32 * weight;
    }
    [acc[0] / 15.0, acc[1] / 15.0]
}

#[test]
#[ignore = "requires native GPU"]
fn shader_light_levels_match_cpu_field() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let focus = world.center() + Vec3::Y * (world.radius() + 6.0);
    renderer.set_focus(focus);
    renderer.volumetric_light = true;
    renderer.light.flashlight = true;
    for _ in 0..2000 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light.ready {
            break;
        }
    }
    assert!(renderer.light.ready, "light window never settled");
    renderer.sync(&gpu.device, &gpu.queue, &mut world);

    let n = LIGHT_WINDOW;
    let origin = renderer.light.field.origin();
    let mut samples = vec![0.0f32; (n * n * n) as usize];
    let mut slab = Vec::new();
    for z in 0..n as usize {
        renderer.light.field.slab_samples(z, &mut slab);
        samples[z * (n * n) as usize..(z + 1) * (n * n) as usize].copy_from_slice(&slab);
    }

    // Points around the camera, in open air and in the ground, at least 8 bricks from the border.
    let mut points = Vec::new();
    let mut seed = 77u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 40) as f32 / 16777216.0
    };
    for _ in 0..256 {
        let p = focus + Vec3::new(random() - 0.5, random() - 0.5, random() - 0.5) * 120.0;
        points.push([p.x, p.y, p.z, 0.0]);
    }
    let queries = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("light queries"),
        contents: bytemuck::cast_slice(&points),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("light probe"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "const BUILDING_GRID_INV: f32 = 0.2;\n{}\n{}",
                crate::shader_src::COMMON,
                r#"
                @group(1) @binding(0) var<storage, read> queries: array<vec4f>;
                @group(1) @binding(1) var<storage, read_write> answers: array<vec4f>;
                @compute @workgroup_size(64)
                fn probe(@builtin(global_invocation_id) gid: vec3u) {
                    if (gid.x >= arrayLength(&queries)) { return; }
                    answers[gid.x] = vec4f(light_levels(queries[gid.x].xyz), 0.0, 0.0);
                }"#
            )
            .into(),
        ),
    });
    let io_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("light probe IO"),
        entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: binding == 0 },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    });
    let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&renderer.layout), Some(&io_layout)],
        immediate_size: 0,
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [origin.x, origin.y, origin.z, n.trailing_zeros() as i32];
    gpu.queue.write_buffer(&renderer.uniforms, 0, bytemuck::bytes_of(&frame));
    let size = (points.len() * 16) as u64;
    let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &io_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: queries.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &renderer.bind_group, &[]);
        pass.set_bind_group(1, &group, &[]);
        pass.dispatch_workgroups(points.len().div_ceil(64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let answers: Vec<[f32; 4]> = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();

    let (mut checked, mut lit_ground, mut lamp) = (0, 0, 0);
    for (p, a) in points.iter().zip(&answers) {
        let pos = Vec3::new(p[0], p[1], p[2]);
        let rel = pos * 0.125 - Vec3::splat(0.5) - origin.as_vec3();
        // Skip the border fade zone (6 bricks) and points that would sample outside the window.
        if rel.min_element() < 7.0 || rel.max_element() > (n - 8) as f32 {
            continue;
        }
        let expected = reference(&samples, origin, n, pos);
        assert!((a[0] - expected[0]).abs() < 2e-3, "sky at {pos}: gpu {} cpu {}", a[0], expected[0]);
        assert!((a[1] - expected[1]).abs() < 2e-3, "block at {pos}: gpu {} cpu {}", a[1], expected[1]);
        checked += 1;
        if expected[0] < 0.5 {
            lit_ground += 1;
        }
        if expected[1] > 0.0 {
            lamp += 1;
        }
    }
    assert!(checked > 100, "only {checked} usable samples");
    assert!(lamp > 0, "flashlight light never sampled");
    println!("checked {checked} samples, {lit_ground} dark, {lamp} lamp-lit");
}
