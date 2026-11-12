//! GPU regression against uncached world queries, including page and region boundaries.
use super::*;
use wgpu::util::DeviceExt;

fn read_words(gpu: &crate::Gpu, buffer: &wgpu::Buffer, bytes: u64) -> Vec<u32> {
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("normal regression readback"), size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, bytes);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| { tx.send(r).unwrap(); });
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&data).to_vec()
}

#[test]
#[ignore = "requires Vulkan; compares compact cached gradients to direct world queries"]
fn gpu_normal_pages_match_world_queries_after_edits_and_filter_changes() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let material = world.materials().require("regolith").unwrap();
    // A staircase crossing x/z page and region boundaries; all three gradient axes vary.
    let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 8.0)).floor().as_ivec3();
    for x in -12..=12 { for z in -12..=12 { for y in -3..=(x+z)/6 {
        world.set(base + IVec3::new(x,y,z), material);
    } } }
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("normal regression target"), size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
    renderer.wait_for_active_pipelines(&gpu.device);
    let camera = Camera { position: base.as_vec3() + Vec3::new(12.0, 16.0, 18.0),
        forward: Vec3::new(-12.0,-16.0,-18.0).normalize(), up: Vec3::Y, fov_y: 50f32.to_radians() };
    let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y,
        sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0, earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0,
        voxel_highlight: None, highlight: None, preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
    let points: Vec<[i32; 4]> = (-3..=3).flat_map(|y| (-17..=17).flat_map(move |z|
        (-17..=17).map(move |x| [base.x+x, base.y+y, base.z+z, 0]))).collect();
    let inputs = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("normal regression cells"), contents: bytemuck::cast_slice(&points), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let bytes = points.len() as u64 * 32;
    let results = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("normal regression results"), size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let test_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("normal regression queries"), entries: &[0,1].map(|binding| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: binding == 0 },
                has_dynamic_offset: false, min_binding_size: None }, count: None,
        }),
    });
    let test_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("normal regression queries"), layout: &test_layout, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: inputs.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: results.as_entire_binding() },
        ],
    });
    // Use direct world queries for the reference, not the shared-memory precompute halo.
    let update = include_str!("shaders/voxel_normal_update.wgsl").replace("\r\n", "\n");
    let reference = update[update.find("// Local derivative").unwrap()..update.find("@compute @workgroup_size(64)\nfn update_normal_pages").unwrap()]
        .replace("normal_density(", "solid_at(");
    let cached_source = include_str!("shaders/cached.wgsl").replace("\r\n", "\n");
    let cache_header = &cached_source[..cached_source.find("@compute").unwrap()];
    let cache_unpack = &cached_source[cached_source.find("fn unpack_cached(").unwrap()..cached_source.find("@fragment").unwrap()];
    let source = format!("const BUILDING_GRID_INV: f32 = 0.2;\n{}\n{reference}\n{cache_header}\n{cache_unpack}\n{}", crate::shader_src::COMMON, r#"
        @group(1) @binding(0) var<storage, read> points: array<vec4i>;
        struct Result { cached: vec4f, reference: vec4f };
        @group(1) @binding(1) var<storage, read_write> results: array<Result>;
        @compute @workgroup_size(64)
        fn query(@builtin(global_invocation_id) id: vec3u) {
            if (id.x >= arrayLength(&points)) { return; }
            let p = points[id.x].xyz;
            results[id.x].cached = cached_voxel_gradient(p);
            results[id.x].reference = vec4f(local_voxel_normal(p), 1.0);
        }
        @compute @workgroup_size(1)
        fn query_collision() { results[0].cached = cached_voxel_gradient(points[0].xyz); }
        @compute @workgroup_size(1)
        fn validate_cached_planes() {
            let pixel = vec2f(32.5);
            let ray = pixel_ray(pixel);
            let p = frame.cam_pos.xyz + ray*10.0;
            let shift = select(vec3f(0.02,0.0,0.02),vec3f(-0.02,0.0,-0.02),fract(p)>vec3f(0.5));
            var a: CachedHit;
            a.point_age = vec4f(p+shift,1.0);
            a.normal_lod = vec4f(0.0,1.0,0.0,1.0);
            a.cell_tags = vec4i(vec3i(floor(p)),bitcast<i32>(0x3000000u | 1u | (1u<<8u) | (1u<<10u)));
            var b = a;
            b.normal_lod = vec4f(normalize(vec3f(0.7,0.4,0.6)),1.0);
            let ha = unpack_cached(a,pixel);
            let hb = unpack_cached(b,pixel);
            results[0].cached = vec4f(ha.t,hb.t,select(0.0,1.0,ha.hit),select(0.0,1.0,hb.hit));
        }
        @compute @workgroup_size(64)
        fn validate_limits(@builtin(global_invocation_id) id: vec3u) {
            if (id.x >= arrayLength(&points)) { return; }
            let g = vec3f(vec3i(i32(id.x % 17u) - 8, i32((id.x / 17u) % 17u) - 4, i32(id.x / 289u) - 4));
            let strength = f32(id.x % 3u) * 0.5;
            results[id.x].cached = vec4f(bounded_voxel_normal(g, vec3f(0.0,1.0,0.0), strength), strength);
            results[id.x].reference = vec4f(g, 1.0);
        }
        @compute @workgroup_size(64)
        fn bench_cached(@builtin(global_invocation_id) id: vec3u) {
            if (id.x >= arrayLength(&points)) { return; }
            results[id.x].cached = cached_voxel_gradient(points[id.x].xyz);
        }
        @compute @workgroup_size(64)
        fn bench_reference(@builtin(global_invocation_id) id: vec3u) {
            if (id.x >= arrayLength(&points)) { return; }
            results[id.x].cached = vec4f(local_voxel_normal(points[id.x].xyz), 1.0);
        }
    "#);
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("normal regression reference"), source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[Some(&renderer.layout), Some(&test_layout)], immediate_size: 0,
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("normal regression reference"), layout: Some(&layout), module: &module,
        entry_point: Some("query"), compilation_options: Default::default(), cache: None,
    });
    for (phase, (radius, hashdag)) in [(1, false), (2, false), (2, false), (2, true), (1, true), (1, false)].into_iter().enumerate() {
        renderer.hashdag = hashdag;
        renderer.normals.set_settings(crate::NormalSettings { filter_radius: radius, ..Default::default() });
        // Remove and add material across storage boundaries on every iteration.
        for x in -5..=5 { for z in -5..=5 {
            world.set(base + IVec3::new(x, 0, z), if phase % 2 == 1 { vi_core::AIR } else { material });
        } }
        for _ in 0..16 {
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (64,64), &camera, &scene);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &renderer.bind_group, &[]);
                pass.set_bind_group(1, &test_group, &[]);
                pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
            }
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        let words = read_words(&gpu, &results, bytes);
        let mut nonzero = 0;
        for (index, sample) in words.chunks_exact(8).enumerate() {
            let value: Vec<f32> = sample.iter().copied().map(f32::from_bits).collect();
            assert_eq!(value[3], 1.0, "page not ready at {:?}", points[index]);
            let cached = Vec3::from_slice(&value[..3]);
            let reference = Vec3::from_slice(&value[4..7]);
            if reference.length() < 1e-6 { assert_eq!(cached, Vec3::ZERO); }
            else {
                nonzero += 1;
                assert!(cached.normalize().dot(reference.normalize()) > 0.999, "gradient direction differs at {:?}: {cached:?} != {reference:?}", points[index]);
                assert!((cached.length()/reference.length() - 1.0).abs() < 0.001, "gradient magnitude differs");
            }
        }
        assert!(nonzero > 100, "test must exercise actual surface gradients");
        let stats = renderer.normals.stats();
        assert!(stats.updated_pages <= 32);
        assert!(stats.ready_pages > 0, "normal counters did not arrive: {stats:?}");
        assert_eq!(stats.pending_pages, 0, "unprocessed normal work: {stats:?}");
        println!("normal cache radius={radius}, hashdag={hashdag}: {stats:?}; tested {nonzero} nonzero gradients");
        if phase == 3 {
            compare_rendered_frame(&gpu, &mut renderer, &mut world, &camera, &scene, &reference);
        }
        if phase == 1 || phase == 3 {
            let make_pipeline = |entry| gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&layout), module: &module, entry_point: Some(entry),
                compilation_options: Default::default(), cache: None,
            });
            let cached = make_pipeline("bench_cached");
            let reference = make_pipeline("bench_reference");
            let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("normal lookup comparison"), ty: wgpu::QueryType::Timestamp, count: 4,
            });
            let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("normal lookup timestamps"), size: 256,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
            });
            let mut samples = [Vec::new(), Vec::new()];
            for sample in 0..68 {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                // Alternate order to reduce systematic cache-warming bias.
                for index in if sample % 2 == 0 { [0, 1] } else { [1, 0] } {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("normal lookup comparison"), timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                            query_set: &queries, beginning_of_pass_write_index: Some(index*2), end_of_pass_write_index: Some(index*2+1),
                        }),
                    });
                    pass.set_pipeline(if index == 0 { &cached } else { &reference });
                    pass.set_bind_group(0, &renderer.bind_group, &[]);
                    pass.set_bind_group(1, &test_group, &[]);
                    pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
                }
                encoder.resolve_query_set(&queries, 0..4, &resolve, 0);
                gpu.queue.submit([encoder.finish()]);
                let ticks = read_words(&gpu, &resolve, 32);
                let ticks: Vec<u64> = ticks.chunks_exact(2).map(|w| w[0] as u64 | ((w[1] as u64) << 32)).collect();
                if sample >= 8 {
                    for i in 0..2 { samples[i].push((ticks[i*2+1]-ticks[i*2]) as f64 * gpu.queue.get_timestamp_period() as f64 / 1e6); }
                }
            }
            for (name, values) in ["cached", "reference"].iter().zip(samples.iter_mut()) {
                values.sort_by(f64::total_cmp);
                println!("normal query GPU: mode={name}, radius={radius}, hashdag={hashdag}, cells={}, warmup=8, samples=60, p50={:.4} ms, p95={:.4} ms, p99={:.4} ms", points.len(), values[30], values[57], values[59]);
            }
        }
    }
    let limits = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("bounded normals invariants"), layout: Some(&layout), module: &module,
        entry_point: Some("validate_limits"), compilation_options: Default::default(), cache: None,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&limits);
        pass.set_bind_group(0, &renderer.bind_group, &[]);
        pass.set_bind_group(1, &test_group, &[]);
        pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    let limits = read_words(&gpu, &results, bytes);
    for sample in limits.chunks_exact(8) {
        let value: Vec<f32> = sample.iter().copied().map(f32::from_bits).collect();
        let n = Vec3::from_slice(&value[..3]);
        assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-5);
        assert!(n.y >= 0.17, "normal escaped the face's outward cone: {n:?}");
        if value[3] == 0.0 { assert_eq!(n, Vec3::Y, "zero strength changed a face normal"); }
    }

    let planes = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cached geometric plane invariants"), layout: Some(&layout), module: &module,
        entry_point: Some("validate_cached_planes"), compilation_options: Default::default(), cache: None,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&planes);
        pass.set_bind_group(0, &renderer.bind_group, &[]);
        pass.set_bind_group(1, &test_group, &[]);
        pass.dispatch_workgroups(1,1,1);
    }
    gpu.queue.submit([encoder.finish()]);
    let plane = read_words(&gpu, &results, 32);
    let plane: Vec<f32> = plane[..4].iter().copied().map(f32::from_bits).collect();
    assert_eq!(plane[2..], [1.0,1.0], "cached test hits must remain valid");
    assert_eq!(plane[0],plane[1], "changing a shading normal tilted the cubic intersection plane");
    assert!((plane[0]-10.0).abs()<0.001);

    // Dirty pages exceeding a frame's update budget must keep their published normals.
    let page_words = 516usize;
    let before = read_words(&gpu,renderer.normals.buffer(),renderer.normals.buffer().size());
    let live: Vec<_> = before.chunks_exact(page_words).enumerate().filter(|(_,p)| p[3] != 0).map(|(i,_)| i).collect();
    assert!(live.len()>32,"the stale-data test must exceed the per-frame budget");
    let dims=renderer.gpu_world.dims();
    let mut regions=std::collections::HashSet::new();
    for &slot in &live {
        let page=&before[slot*page_words..];
        let region=[page[0]/4,page[1]/4,page[2]/4];
        regions.insert((region[0]+region[1]*dims+region[2]*dims*dims) as usize);
    }
    renderer.normals.prepare(&gpu.queue,&regions.into_iter().collect::<Vec<_>>(),&[],dims);
    let mut encoder=gpu.device.create_command_encoder(&Default::default());
    renderer.normals.encode(&mut encoder,&renderer.source_group,None);
    gpu.queue.submit([encoder.finish()]);
    let after=read_words(&gpu,renderer.normals.buffer(),renderer.normals.buffer().size());
    for &slot in &live {
        assert_eq!(&before[slot*page_words..(slot+1)*page_words],&after[slot*page_words..(slot+1)*page_words],"an unchanged dirty page flashed while queued");
    }
    let control=read_words(&gpu,renderer.normals.control(),renderer.normals.control().size());
    assert!(control[556..].chunks_exact(8).any(|p| p[3]==2),"test did not leave any page waiting for an update");

    // Simply ageing data must not discard it when there is no allocation pressure.
    for _ in 0..121 {
        renderer.normals.prepare(&gpu.queue, &[], &[], renderer.gpu_world.dims());
    }
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.normals.encode(&mut encoder, &renderer.source_group, None);
    gpu.queue.submit([encoder.finish()]);
    let header = read_words(&gpu, renderer.normals.control(), 2224);
    assert_eq!(header[516 + 6],0,"age alone evicted previously published normals");
    assert!(header[516 + 4]>0,"normal pages vanished without memory pressure");

    // Removing an earlier probe-chain entry must not hide a surviving colliding page.
    let hash = |k: [u32;3]| (k[0].wrapping_mul(73856093)^k[1].wrapping_mul(19349663)^k[2].wrapping_mul(83492791)) & 2047;
    let mut seen = std::collections::HashMap::new();
    let mut collision = None;
    'find: for z in 0..16 { for y in 0..16 { for x in 0..16 {
        let key = [x,y,z];
        let slot = hash(key);
        if let Some(old) = seen.insert(slot,key) { collision=Some((slot,old,key)); break 'find; }
    } } }
    let (slot,old,key) = collision.expect("find a collision within the world");
    let second = (slot+1)&2047;
    renderer.normals.prepare(&gpu.queue,&[],&[],renderer.gpu_world.dims());
    let evicted = [old[0],old[1],old[2],3,header[0].saturating_sub(121),1,0,0];
    let queued = [key[0],key[1],key[2],2,header[0],0,0,0];
    gpu.queue.write_buffer(renderer.normals.control(),2224+slot as u64*32,bytemuck::cast_slice(&evicted));
    gpu.queue.write_buffer(renderer.normals.control(),2224+second as u64*32,bytemuck::cast_slice(&queued));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.normals.encode(&mut encoder,&renderer.source_group,None);
    gpu.queue.submit([encoder.finish()]);
    let point = [key[0] as i32*8,key[1] as i32*8,key[2] as i32*8,0];
    gpu.queue.write_buffer(&inputs,0,bytemuck::cast_slice(&point));
    let collision_query = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("normal cache collision after eviction"), layout: Some(&layout), module: &module,
        entry_point: Some("query_collision"), compilation_options: Default::default(), cache: None,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&collision_query);
        pass.set_bind_group(0,&renderer.bind_group,&[]);
        pass.set_bind_group(1,&test_group,&[]);
        pass.dispatch_workgroups(1,1,1);
    }
    gpu.queue.submit([encoder.finish()]);
    let result = read_words(&gpu,&results,32);
    assert_eq!(f32::from_bits(result[3]),1.0,"an evicted page hid a surviving colliding key");
    let control = read_words(&gpu,renderer.normals.control(),2224+(slot as u64+1)*32);
    assert_eq!(control[556+slot as usize*8+3],4,"a duplicate page replaced the tombstone");

}

/// Test-only reference shader keeps occupancy sampling out of production lighting modules.
fn compare_rendered_frame(gpu: &crate::Gpu, renderer: &mut VoxelRenderer, world: &mut VoxelWorld,
    camera: &Camera, scene: &SceneParams, reference: &str) {
    let info = gpu.adapter.get_info();
    println!("normal frame GPU: {} / {:?}, 256x256, Vulkan offscreen, frozen world, no UI/vsync, no simulation budget", info.name, info.backend);
    renderer.progressive = 1;
    renderer.gi = false;
    renderer.hvic = false;
    renderer.normals.set_settings(crate::NormalSettings { strength: 1.0, filter_radius: 2, interpolation: true });
    let common = crate::shader_src::COMMON.replace("fn normal_page_slot(", "fn unused_normal_page_slot(")
        .replace("fn gradient_from_page(", "fn unused_gradient_from_page(");
    let common = format!("{common}\n{reference}\nfn normal_page_slot(p: vec3i) -> u32 {{ if (any(p<vec3i(0)) || any(p>=vec3i(world_size()))) {{ return 0xffffffffu; }} return 0u; }}\nfn gradient_from_page(slot: u32,p: vec3i) -> vec3f {{ return local_voxel_normal(p); }}");
    let shader = create_world_shader_module(&gpu.device, "uncached normals (test only)", &common, include_str!("shaders/world.wgsl"));
    let pipeline = VoxelRenderer::make_world_mode_pipeline(&gpu.device, &shader, &renderer.scene_pipeline_layout,
        "uncached normals (test only)", "vs_fullscreen", "fs_world", &VoxelRenderer::hdr_targets(),
        Some(wgpu::DepthStencilState { format: DEPTH_FORMAT, depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }), None);
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("normal image comparison"), size: wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let timer = GpuTimer::new(&gpu.device, &gpu.queue).expect("GPU timestamp support");
    assert!(timer.frame_span, "full-frame encoder timestamps unavailable");
    let mut images = Vec::new();
    let mut reference_pipeline = Some(pipeline);
    for mode in ["off", "cached", "reference"] {
        renderer.normals.set_settings(crate::NormalSettings { strength: if mode == "off" { 0.0 } else { 1.0 }, filter_radius: 2, interpolation: true });
        if mode == "reference" { reference_pipeline = renderer.full_world_pipeline.replace(reference_pipeline.take().unwrap()); }
        let mut times = Vec::new();
        for frame in 0..68 {
            renderer.sync(&gpu.device, &gpu.queue, world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            timer.frame_writes(&mut encoder, false);
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (256,256), camera, scene);
            timer.frame_writes(&mut encoder, true);
            timer.resolve_written(&mut encoder, false, true);
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            timer.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| { tx.send(r).unwrap(); });
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let ticks: Vec<u64> = bytemuck::cast_slice(&timer.readback.slice(..).get_mapped_range().unwrap()).to_vec();
            timer.readback.unmap();
            if frame >= 8 { times.push(PassTimes::from_ticks(&ticks, timer.period).frame); }
        }
        times.sort_by(f32::total_cmp);
        println!("normal full render GPU: mode={mode}, warmup=8, samples=60, p50={:.4} ms, p95={:.4} ms, p99={:.4} ms, cache={:?}", times[30], times[57], times[59], renderer.normals.stats());
        if mode != "off" { images.push(crate::read_texture_rgba8(gpu, &texture).unwrap()); }
    }
    renderer.full_world_pipeline = reference_pipeline;
    let differences: Vec<u32> = images[0].iter().zip(&images[1]).enumerate().filter(|(i,_)| i%4 != 3)
        .map(|(_, (a,b))| a.abs_diff(*b) as u32).collect();
    let mean = differences.iter().sum::<u32>() as f64 / differences.len() as f64;
    let large = differences.iter().filter(|&&d| d > 8).count() as f64 / differences.len() as f64;
    println!("normal image error: mean={mean:.4}/255, fraction above 8/255={large:.6}");
    let output = std::env::temp_dir().join("voxel-industry/normal-cache-gpu");
    std::fs::create_dir_all(&output).unwrap();
    for (image, name) in images.iter().zip(["cached.png", "reference.png"]) {
        image::save_buffer(output.join(name), image, 256, 256, image::ColorType::Rgba8).unwrap();
    }
    println!("normal image artifacts: {}", output.display());
    assert!(mean < 1.5 && large < 0.01, "compact cache changed the image substantially");
}
