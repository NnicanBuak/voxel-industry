//! Cross-backend checks of exact material reads and software rays, including in-flight updates.
use super::*;
use wgpu::util::DeviceExt;

struct Probe {
    pipeline: wgpu::ComputePipeline,
    queries: wgpu::Buffer,
    count: usize,
    hardware: bool,
    lod_pixels: f32,
    camera_position: Option<Vec3>,
}
impl Probe {
    fn new(gpu: &crate::Gpu, renderer: &VoxelRenderer, queries: &[[f32; 8]]) -> Self {
        Self::with_hardware(gpu, renderer, queries, false)
    }

    fn with_hardware(gpu: &crate::Gpu, renderer: &VoxelRenderer, queries: &[[f32; 8]], hardware: bool) -> Self {
        let common = if hardware { crate::rt::frame::trace_source(0.2) } else {
            format!("const BUILDING_GRID_INV: f32 = 0.2;\n{}", crate::shader_src::COMMON)
        };
        let io_group = if hardware { 2 } else { 1 };
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DAG material and ray regression"),
            source: wgpu::ShaderSource::Wgsl(format!("{common}\n{}", r#"
                struct Query { origin: vec4f, direction: vec4f };
                struct Answer { cell_material: vec4i, distance_lod_axis_hit: vec4f };
                @group(1) @binding(0) var<storage, read> queries: array<Query>;
                @group(1) @binding(1) var<storage, read_write> answers: array<Answer>;
                @compute @workgroup_size(64)
                fn probe(@builtin(global_invocation_id) gid: vec3u) {
                    if (gid.x >= arrayLength(&queries)) { return; }
                    let q = queries[gid.x];
                    var answer: Answer;
                    if (q.direction.w == 0.0) {
                        answer.cell_material = vec4i(vec3i(floor(q.origin.xyz)), i32(voxel_at(vec3i(floor(q.origin.xyz)))));
                    } else {
                        let hit = trace(q.origin.xyz, q.direction.xyz, q.direction.w, MAX_STEPS, q.origin.w, false, false);
                        answer.cell_material = vec4i(hit.cell, i32(hit.mat));
                        answer.distance_lod_axis_hit = vec4f(hit.t, f32(hit.lod), f32(hit.axis), select(0.0, 1.0, hit.hit));
                    }
                    answers[gid.x] = answer;
                }"#.replace("@group(1)", &format!("@group({io_group})"))).into()),
        });
        let output_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("DAG probe IO"),
                entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: binding == 0,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }),
            });
        let rt_layout = hardware.then(|| gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resident HW query"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        }));
        let groups = if let Some(rt_layout) = &rt_layout {
            vec![Some(&renderer.layout), Some(rt_layout), Some(&output_layout)]
        } else { vec![Some(&renderer.layout), Some(&output_layout)] };
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: Some("probe"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("HARDWARE_TRAVERSAL", hardware as u8 as f64)], ..Default::default()
                },
                cache: None,
            });
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("DAG queries"),
                contents: bytemuck::cast_slice(queries),
                usage: wgpu::BufferUsages::STORAGE,
            });
        Self {
            pipeline,
            queries: buffer,
            count: queries.len(),
            hardware,
            lod_pixels: 0.25,
            camera_position: None,
        }
    }

    // Submit without waiting: subsequent updates must not corrupt this result.
    fn submit(&self, gpu: &crate::Gpu, renderer: &VoxelRenderer, world: &VoxelWorld, exact: bool) -> wgpu::Buffer {
        self.submit_with_hybrid(gpu, renderer, world, exact, false)
    }

    fn submit_with_hybrid(
        &self,
        gpu: &crate::Gpu,
        renderer: &VoxelRenderer,
        world: &VoxelWorld,
        exact: bool,
        hybrid: bool,
    ) -> wgpu::Buffer {
        let mut frame = FrameUniforms::zeroed();
        frame.world = world.center().extend(world.radius()).to_array();
        frame.cam_pos = self.camera_position.unwrap_or_else(|| world.center())
            .extend(if exact { 0.0001 } else { 0.04 })
            .to_array();
        frame.dims = [
            renderer.gpu_world.dims(),
            if renderer.hashdag {
                4096
            } else if renderer.svo {
                1024
            } else {
                0
            },
            0,
            renderer.gpu_world.root_height(),
        ];
        frame.fog_color[3] = self.lod_pixels;
        frame.terrain = renderer.terrain;
        frame.helmet = [
            0.0,
            renderer.gpu_world.explicit_radius(),
            0.0,
            renderer.terrain_lipschitz,
        ];
        frame.lod_distances = [0.0, exact as u8 as f32, hybrid as u8 as f32, 1000.0];
        gpu.queue
            .write_buffer(&renderer.uniforms, 0, bytemuck::bytes_of(&frame));
        let size = self.count as u64 * 32;
        let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(if self.hardware { 2 } else { 1 }),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.queries.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let rt_group = self.hardware.then(|| {
            let scene = &renderer.rt.runtime().unwrap().scene;
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident HW query"), layout: &self.pipeline.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scene.tlas().as_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: scene.aabb_buffer().as_entire_binding() },
                ],
            })
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &renderer.bind_group, &[]);
            if let Some(rt_group) = &rt_group { pass.set_bind_group(1, rt_group, &[]); }
            pass.set_bind_group(if self.hardware { 2 } else { 1 }, &group, &[]);
            pass.dispatch_workgroups(self.count.div_ceil(64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, size);
        gpu.queue.submit([encoder.finish()]);
        read
    }
}
fn read(gpu: &crate::Gpu, buffer: &wgpu::Buffer) -> Vec<[u32; 8]> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();
    let result = bytemuck::cast_slice(&buffer.slice(..).get_mapped_range().unwrap()).to_vec();
    buffer.unmap();
    result
}
fn source(world: &VoxelWorld, p: IVec3, hidden: &[IVec3]) -> u32 {
    if hidden.contains(&p) {
        return 0;
    }
    let Some(id) = world.chunk_index(VoxelWorld::chunk_of(p)) else {
        return 0;
    };
    let local = p & IVec3::splat(31);
    match world.chunk(id) {
        vi_world::Chunk::Coarse(chunks) => {
            chunks[vi_world::chunk::brick_index(local.x, local.y, local.z)] as u32
        }
        chunk => chunk.get(local.x, local.y, local.z).unwrap_or(0) as u32,
    }
}
fn validate(world: &VoxelWorld, queries: &[[f32; 8]], rows: &[[u32; 8]], hidden: &[IVec3]) {
    for (i, (q, row)) in queries.iter().zip(rows).enumerate() {
        let origin = Vec3::from_slice(q);
        if q[7] == 0.0 {
            assert_eq!(
                row[3],
                source(world, origin.floor().as_ivec3(), hidden),
                "material query {i}"
            );
        } else {
            // Independent voxel-by-voxel f64 DDA, with no DAG/region skipping.
            let direction = Vec3::from_slice(&q[4..7]).as_dvec3();
            let o = origin.as_dvec3();
            let mut p = origin.floor().as_ivec3();
            let step = IVec3::new(
                if direction.x < 0.0 { -1 } else { 1 },
                if direction.y < 0.0 { -1 } else { 1 },
                if direction.z < 0.0 { -1 } else { 1 },
            );
            let mut next = glam::DVec3::splat(f64::INFINITY);
            let mut delta = glam::DVec3::splat(f64::INFINITY);
            for axis in 0..3 {
                if direction[axis] != 0.0 {
                    next[axis] =
                        ((p[axis] + (step[axis] > 0) as i32) as f64 - o[axis]) / direction[axis];
                    delta[axis] = direction[axis].recip().abs();
                }
            }
            let mut t = 0.0;
            let mut entered_axis = -1;
            let mut found = None;
            for _ in 0..512 {
                if t > q[7] as f64 {
                    break;
                }
                let material = source(world, p, hidden);
                if material != 0 {
                    found = Some((p, material, t, entered_axis));
                    break;
                }
                let axis = if next.x <= next.y && next.x <= next.z {
                    0
                } else if next.y <= next.z {
                    1
                } else {
                    2
                };
                entered_axis = axis as i32;
                t = next[axis];
                next[axis] += delta[axis];
                p[axis] += step[axis];
            }
            assert_eq!(
                f32::from_bits(row[7]) > 0.0,
                found.is_some(),
                "ray {i}: hit/miss"
            );
            if let Some((cell, material, t, axis)) = found {
                assert_eq!(
                    [row[0] as i32, row[1] as i32, row[2] as i32],
                    cell.to_array(),
                    "ray {i}"
                );
                assert_eq!(row[3], material, "ray material {i}");
                assert_eq!(f32::from_bits(row[6]) as i32, axis, "ray entry face {i}");
                assert!(
                    (f32::from_bits(row[4]) as f64 - t.max(0.0)).abs() < 0.001,
                    "ray distance {i}"
                );
            }
        }
    }
}
#[test]
#[ignore = "requires native GPU; HashDAG/Grid/SVO queries, slot reuse, coarse promotion and queued updates"]
fn hashdag_gpu_materials_rays_and_updates_match_reference_backends() {
    let gpu = pollster::block_on(crate::Gpu::new(
        crate::GraphicsBackend::Vulkan.instance(),
        None,
    ))
    .unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let clear: Vec<_> = world
        .resident_chunks()
        .map(|(id, _)| (id as u32, u64::MAX, vi_world::Chunk::Uniform(0), true))
        .collect();
    world.apply_simulation_updates(clear);
    let base = (world.center() + Vec3::Y * (world.radius() + 16.0))
        .floor()
        .as_ivec3()
        & IVec3::splat(-32);
    let ids =
        [base, base + IVec3::X * 32].map(|p| world.chunk_index(VoxelWorld::chunk_of(p)).unwrap() as u32);
    let rock = world.materials().require("anorthosite").unwrap();
    let sand = world.materials().require("regolith").unwrap();
    let mut region = vi_world::Chunk::Uniform(0);
    for z in 1..31 {
        for y in 1..10 {
            for x in 4..28 {
                if (x + z) % 5 != 0 {
                    region.set(x, y, z, if (x + z) % 2 == 0 { rock } else { sand });
                }
            }
        }
    }
    region.set(31, 31, 31, rock);
    world.apply_simulation_updates(ids.map(|id| (id, u64::MAX, region.clone(), true)).to_vec());
    let mut queries = Vec::new();
    for z in 0..32 {
        for y in 0..32 {
            for x in 0..64 {
                let p = (base + IVec3::new(x, y, z)).as_vec3() + Vec3::splat(0.5);
                queries.push([p.x, p.y, p.z, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }
        }
    }
    for z in 0..32 {
        for y in 0..32 {
            for direction in [-1.0, 1.0] {
                let p = base.as_vec3()
                    + Vec3::new(
                        if direction > 0.0 { 0.5 } else { 63.5 },
                        y as f32 + 0.5,
                        z as f32 + 0.5,
                    );
                queries.push([p.x, p.y, p.z, 100.0, direction, 0.0, 0.0, 63.0]);
            }
        }
    }
    // Two occurrences of the same initial root request different LODs in one dispatch.
    for offset in [0.0, 32.0] {
        for distance in [0.0, 100.0, 500.0] {
            let o = base.as_vec3() + Vec3::new(offset + 0.5, 5.5, 15.5);
            queries.push([o.x, o.y, o.z, distance, 1.0, 0.0, 0.0, 31.0]);
        }
    }
    let mut ray_seed = 409u64;
    let mut random = || {
        ray_seed = ray_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (ray_seed >> 40) as f32 / 16777216.0
    };
    for _ in 0..256 {
        let o =
            base.as_vec3() + Vec3::new(random() * 62.0 + 0.381, 24.731, random() * 30.0 + 0.427);
        let target = base.as_vec3()
            + Vec3::new(
                random() * 62.0 + 0.719,
                random() * 9.0 + 0.318,
                random() * 30.0 + 0.133,
            );
        let d = (target - o).normalize();
        queries.push([o.x, o.y, o.z, 100.0, d.x, d.y, d.z, 96.0]);
    }
    for d in [Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
        let mut local = Vec3::new(14.5, 5.5, 15.5);
        if d.y != 0.0 {
            local.y = if d.y < 0.0 { 31.5 } else { 0.5 };
        }
        if d.z != 0.0 {
            local.z = if d.z < 0.0 { 31.5 } else { 0.5 };
        }
        let o = base.as_vec3() + local;
        queries.push([o.x, o.y, o.z, 100.0, d.x, d.y, d.z, 31.0]);
    }
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    renderer.set_focus(base.as_vec3() + Vec3::new(16.0, 36.0, 40.0));
    let probe = Probe::new(&gpu, &renderer, &queries);
    for (svo, hashdag) in [(false, false), (true, false), (false, true)] {
        renderer.svo = svo;
        renderer.hashdag = hashdag;
        let started = std::time::Instant::now();
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        println!("backend svo={svo} hashdag={hashdag}: CPU mirror-sync enqueue {:.3} ms, upload {} bytes, allocated GPU {} bytes",
            started.elapsed().as_secs_f64() * 1000.0, renderer.upload_stats().upload_bytes, renderer.upload_stats().gpu_bytes);
        let reference = read(&gpu, &probe.submit(&gpu, &renderer, &world, true));
        validate(&world, &queries, &reference, &[]);
        let hybrid = read(&gpu, &probe.submit_with_hybrid(&gpu, &renderer, &world, true, true));
        assert_eq!(reference, hybrid, "secondary rays must not skip resident geometry in hybrid mode");
    }
    assert_eq!(renderer.upload_stats().bricks_in_use, 0);
    assert!(renderer.upload_stats().dag_nodes > 0);
    renderer.gpu_world.sync(&gpu.device, &gpu.queue, &mut world);
    assert_eq!(
        renderer.upload_stats().upload_bytes,
        0,
        "unchanged DAG has no uploads"
    );

    let changed = IVec3::new(7, 5, 8);
    region.set(changed.x, changed.y, changed.z, rock);
    let mask = 1u64 << vi_world::chunk::brick_index(changed.x, changed.y, changed.z);
    world.apply_simulation_updates(vec![(ids[0], mask, region.clone(), true)]);
    let started = std::time::Instant::now();
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    println!("HashDAG one-chunk edit: CPU mirror-sync enqueue {:.3} ms, upload {} bytes, live nodes {}, allocated slots {}",
        started.elapsed().as_secs_f64() * 1000.0, renderer.upload_stats().upload_bytes,
        renderer.upload_stats().dag_nodes, renderer.upload_stats().dag_slots);
    validate(
        &world,
        &queries,
        &read(&gpu, &probe.submit(&gpu, &renderer, &world, true)),
        &[],
    );

    // The old dispatch is submitted but not waited for when shared nodes are edited/recycled.
    let before = probe.submit(&gpu, &renderer, &world, true);
    let old_world = world.simulation_snapshot();
    let old_size = renderer.gpu_world.brick_buf.size();
    let mut seed = 1u64;
    for z in 0..32 {
        for y in 0..32 {
            for x in 0..32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                region.set(x, y, z, [0, rock, sand][((seed >> 32) % 3) as usize]);
            }
        }
    }
    world.apply_simulation_updates(vec![(ids[0], u64::MAX, region.clone(), true)]);
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    let after = probe.submit(&gpu, &renderer, &world, true);
    validate(&old_world, &queries, &read(&gpu, &before), &[]);
    validate(&world, &queries, &read(&gpu, &after), &[]);
    assert!(
        renderer.gpu_world.brick_buf.size() > old_size,
        "test must exercise node-buffer growth"
    );

    let hidden = (0..32768)
        .map(|i| base + IVec3::new(i % 32, i / 32 % 32, i / 1024))
        .find(|&p| world.get(p) != 0)
        .unwrap();
    world.fly_into(hidden.as_vec3() + Vec3::Y, hidden, world.get(hidden), 5);
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    validate(
        &world,
        &queries,
        &read(&gpu, &probe.submit(&gpu, &renderer, &world, true)),
        &[hidden],
    );
    world.set_flights(Vec::new());
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    validate(
        &world,
        &queries,
        &read(&gpu, &probe.submit(&gpu, &renderer, &world, true)),
        &[],
    );

    // The shared second region stays intact while the first becomes a coarse proxy and returns.
    world.apply_simulation_updates(vec![(
        ids[0],
        u64::MAX,
        vi_world::Chunk::Coarse(Box::new([rock; 64])),
        true,
    )]);
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    validate(
        &world,
        &queries,
        &read(&gpu, &probe.submit(&gpu, &renderer, &world, true)),
        &[],
    );
    world.apply_simulation_updates(vec![(ids[0], 1, region, true)]);
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    let exact = read(&gpu, &probe.submit(&gpu, &renderer, &world, true));
    validate(&world, &queries, &exact, &[]);
    let lod = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
    renderer.hashdag = false;
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    let grid_lod = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
    for (a, b) in lod.iter().zip(&grid_lod) {
        assert_eq!(&a[..4], &b[..4], "LOD material/cell parity");
        assert_eq!(a[7], b[7], "LOD hit/miss parity");
        assert_eq!(a[5], b[5], "LOD tag parity");
        assert_eq!(a[6], b[6], "LOD entry-face parity");
        if f32::from_bits(a[7]) > 0.0 {
            assert!((f32::from_bits(a[4]) - f32::from_bits(b[4])).abs() < 0.001);
        }
    }
    renderer.hashdag = true;
    renderer.svo = true; // HashDAG takes precedence without changing the persisted SVO choice.
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    assert!(renderer.gpu_world.hashdag_enabled());
    assert!(renderer.svo, "the persisted SVO choice is kept");
    // NOTE: HashDAG with RT is supported since stage 3; its HW/SW parity is checked by
    // `hardware_resident_contract_matches_all_geometry_backends`.
}

/// Material of `p` as the far tier mirrors it: the coarse silhouette of its 8³ chunk.
fn far_source(world: &VoxelWorld, p: IVec3) -> u32 {
    let id = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
    let local = p & IVec3::splat(31);
    world.chunk(id).coarse_proxy()[vi_world::chunk::brick_index(local.x, local.y, local.z)] as u32
}

#[test]
#[ignore = "requires native GPU; exact-detail budget, far tier, edits under pressure and promotion"]
fn detail_budget_demotes_to_coarse_voxels_without_holes_or_lost_edits() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let clear: Vec<_> = world.resident_chunks()
        .map(|(id, _)| (id as u32, u64::MAX, vi_world::Chunk::Uniform(0), true)).collect();
    world.apply_simulation_updates(clear);
    let base = (world.center() + Vec3::Y * (world.radius() + 16.0)).floor().as_ivec3() & IVec3::splat(-32);
    let origins: Vec<IVec3> = (0..4).map(|i| base + IVec3::X * 32 * i).collect();
    let ids: Vec<u32> = origins.iter().map(|&p| world.chunk_index(VoxelWorld::chunk_of(p)).unwrap() as u32).collect();
    let rock = world.materials().require("anorthosite").unwrap();
    let sand = world.materials().require("regolith").unwrap();
    let mut regions = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        let mut region = vi_world::Chunk::Uniform(0);
        for z in 0..32 { for y in 0..(6 + 4 * i as i32) { for x in 0..32 {
            if (x * 7 + z * 3 + y + i as i32) % 5 != 0 { region.set(x, y, z, if (x + z) % 2 == 0 { rock } else { sand }); }
        } } }
        regions.push((id, u64::MAX, region, true));
    }
    world.apply_simulation_updates(regions.clone());
    let mut cells = Vec::new();
    for &o in &origins { for z in 0..32 { for y in 0..32 { for x in 0..32 { cells.push(o + IVec3::new(x, y, z)); } } } }
    let mut queries: Vec<[f32; 8]> = cells.iter()
        .map(|p| { let c = p.as_vec3() + Vec3::splat(0.5); [c.x, c.y, c.z, 0.0, 0.0, 0.0, 0.0, 0.0] }).collect();
    let materials = queries.len();
    // Both tiers must select the same level, at least as coarse as the far tier's minimum.
    for z in 0..32 { for x in 0..128 {
        let o = base.as_vec3() + Vec3::new(x as f32 + 0.5, 40.5, z as f32 + 0.5);
        queries.push([o.x, o.y, o.z, 800.0, 0.0, -1.0, 0.0, 64.0]);
    } }
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb,
        &world, gpu.pipeline_cache.clone());
    let focus = base.as_vec3() + Vec3::new(16.0, 40.0, 16.0);
    // Use a focus outside the protected neighborhood to exercise all far-tier transitions.
    let far_focus = focus + Vec3::Y * 96.0;
    renderer.set_focus(far_focus);
    let mut probe = Probe::new(&gpu, &renderer, &queries);
    probe.lod_pixels = 8.0;
    let check_materials = |rows: &[[u32; 8]], world: &VoxelWorld, far: &dyn Fn(usize) -> bool| {
        for (i, (p, row)) in cells.iter().zip(rows).enumerate() {
            let id = world.chunk_index(VoxelWorld::chunk_of(*p)).unwrap();
            let expected = if far(id) { far_source(world, *p) } else { source(world, *p, &[]) };
            assert_eq!(row[3], expected, "material {i} at {p}");
        }
    };
    for (svo, hashdag) in [(false, false), (true, false), (false, true)] {
        renderer.svo = svo;
        renderer.hashdag = hashdag;
        renderer.set_voxel_detail_budget(None);
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        assert_eq!(renderer.upload_stats().far_regions, 0, "default budget keeps a small scene exact");
        let exact = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
        check_materials(&exact[..materials], &world, &|_| false);

        // A region in the position-based neighborhood keeps exact data even with no feedback.
        renderer.set_focus(focus);
        renderer.set_voxel_detail_budget(Some(1));
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(!renderer.gpu_world.is_far(ids[0] as usize));
        renderer.set_focus(far_focus);

        // Pressure: no exact detail fits. Every edited region keeps a voxel tier, never the generator.
        renderer.set_voxel_detail_budget(Some(1));
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        let stats = renderer.upload_stats();
        println!("svo={svo} hashdag={hashdag}: demotions {}, far {}, detail {} B", stats.demotions, stats.far_regions, stats.detail_bytes);
        assert_eq!(stats.far_regions, ids.len() as u32);
        assert!(stats.detail_bytes <= 1, "exact detail fits the budget");
        assert!(ids.iter().all(|&id| renderer.gpu_world.is_far(id as usize)));
        let far = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
        check_materials(&far[..materials], &world, &|_| true);
        assert!(exact[materials..] == far[materials..], "far tier keeps the exact pyramid for coarse LODs");
        // Fine detail (lod_pixels 0.25: level 0 reaches 8x farther than at 2): the far tier must not
        // fall back to 8-voxel chunk cells where the pyramid has 2-voxel cells. Hit LOD is 32 + level.
        probe.lod_pixels = 0.25;
        let fine = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
        probe.lod_pixels = 8.0;
        let hit_levels: Vec<u32> = fine[materials..].iter().filter(|r| f32::from_bits(r[7]) > 0.5)
            .map(|r| { let lod = f32::from_bits(r[5]) as u32; lod.saturating_sub(32) }).collect();
        let coarse_hits = hit_levels.iter().filter(|&&l| l >= 3).count();
        println!("far tier fine rays: {} hits, {} with cells of 8+ voxels, mean level {:.2}",
            hit_levels.len(), coarse_hits, hit_levels.iter().sum::<u32>() as f32 / hit_levels.len().max(1) as f32);
        assert!(hit_levels.len() > 100);
        assert_eq!(coarse_hits, 0, "far tier shows chunk-sized cells next to the camera");

        // An edit under pressure reaches the world and the far tier; nothing is dropped.
        let mut edited = regions[0].2.clone();
        for z in 0..8 { for y in 0..8 { for x in 0..8 { edited.set(x, y, z, 0); } } }
        world.apply_simulation_updates(vec![(ids[0], 1, edited.clone(), true)]);
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        assert_eq!(renderer.upload_stats().far_regions, ids.len() as u32);
        check_materials(&read(&gpu, &probe.submit(&gpu, &renderer, &world, false))[..materials], &world, &|_| true);

        // Budget restored: visible regions return to exact data after the anti-thrash cooldown.
        renderer.set_voxel_detail_budget(None);
        for _ in 0..=crate::voxel_buffers::PROMOTE_COOLDOWN {
            renderer.gpu_world.note_visible(&ids, far_focus);
        }
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        assert_eq!(renderer.upload_stats().promotions, ids.len() as u32);
        assert_eq!(renderer.upload_stats().far_regions, 0);
        let restored = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
        check_materials(&restored[..materials], &world, &|_| false);
        assert_eq!(world.get(origins[0]), 0, "the edit made under pressure is shown exactly");
        world.apply_simulation_updates(vec![(ids[0], 1, regions[0].2.clone(), true)]);
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
    }
}


#[test]
#[ignore = "requires Vulkan ray query; compares the shared HW/SW resident contract"]
fn hardware_resident_contract_matches_all_geometry_backends() {
    let gpu = pollster::block_on(crate::Gpu::with_ray_tracing(
        crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    assert!(gpu.ray_tracing);
    let mut world = vi_world::test_util::small_world(64);
    let clear = world.resident_chunks().map(|(id, _)|
        (id as u32, u64::MAX, vi_world::Chunk::Uniform(0), true)).collect();
    world.apply_simulation_updates(clear);
    let base = (world.center() + Vec3::Y * (world.radius() + 16.0)).floor().as_ivec3() & IVec3::splat(-32);
    let ids = [base, base + IVec3::X * 32].map(|p| world.chunk_index(VoxelWorld::chunk_of(p)).unwrap() as u32);
    let rock = world.materials().require("anorthosite").unwrap();
    let sand = world.materials().require("regolith").unwrap();
    let mut region = vi_world::Chunk::Uniform(0);
    // Shared roots, different materials, internal air and geometry across every LOD boundary.
    for z in 3..29 { for y in 2..13 { for x in 5..30 {
        if (x+y+z)%7 != 0 { region.set(x,y,z,if x%2 == 0 { rock } else { sand }); }
    } } }
    region.set(31,31,31,rock);
    region.set(15,8,31,rock);
    world.apply_simulation_updates(ids.map(|id| (id,u64::MAX,region.clone(),true)).to_vec());
    let empty_id=world.chunk_index(VoxelWorld::chunk_of(base+IVec3::Z*32)).unwrap() as u32;
    world.apply_simulation_updates(vec![(empty_id,u64::MAX,vi_world::Chunk::Coarse(Box::new([0;64])),true)]);
    let mut queries = Vec::new();
    // The interval ends inside an empty coarse region: skipping it must not test a solid
    // boundary in the next region at a truncated, falsely short distance.
    let o=base.as_vec3()+Vec3::new(15.5,8.5,47.5);
    queries.push([o.x,o.y,o.z,0.0,0.0,0.0,-1.0,3.0]);
    for distance in [0.0, 50.0, 100.0, 200.0, 400.0, 800.0] {
        for x in 0..64 { for z in [0.371, 7.371, 15.371, 23.371, 31.371, 47.371] {
            for dir in [-1.0, 1.0] {
                let o = base.as_vec3() + Vec3::new(x as f32 + 0.371, if dir < 0.0 { 33.371 } else { -1.371 },z);
                queries.push([o.x,o.y,o.z,distance,0.0,dir,0.0,70.0]);
            }
        } }
        for i in 0..128 {
            let o = base.as_vec3() + Vec3::new(-1.371, (i%32) as f32+0.371, (i/4%32) as f32+0.731);
            let d = Vec3::new(1.0,-0.071,0.131).normalize();
            queries.push([o.x,o.y,o.z,distance,d.x,d.y,d.z,70.0]);
        }
    }
    let mut renderer = VoxelRenderer::new_cached(&gpu.device,&gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,&world,gpu.pipeline_cache.clone());
    renderer.set_focus(base.as_vec3() + Vec3::new(16.0,36.0,40.0));
    renderer.render_mode = crate::RenderMode::Rt;
    renderer.rt_build_budget = usize::MAX;
    let sw = Probe::new(&gpu,&renderer,&queries);
    let hw = Probe::with_hardware(&gpu,&renderer,&queries,true);
    for (svo,hashdag) in [(false,false),(true,false),(false,true)] {
        renderer.svo=svo; renderer.hashdag=hashdag;
        assert!(renderer.wait_for_rt(&gpu.device,&gpu.queue,&mut world,std::time::Duration::from_secs(60)));
        for exact in [true,false] {
            let reference=read(&gpu,&sw.submit_with_hybrid(&gpu,&renderer,&world,exact,true));
            let actual=read(&gpu,&hw.submit_with_hybrid(&gpu,&renderer,&world,exact,true));
            assert_eq!(reference,actual,"svo={svo} hashdag={hashdag} exact={exact}");
        }
        // No BLAS update: removing and adding cells must immediately use the current geometry.
        renderer.rt_build_budget=0;
        let edited=base+IVec3::new(6,7,8);
        world.set(edited, if hashdag { rock } else { sand });
        world.set(base+IVec3::new(15,8,47), if hashdag { sand } else { rock });
        renderer.gpu_world.set_hidden([base+IVec3::new(7,8,9)]);
        renderer.sync(&gpu.device,&gpu.queue,&mut world);
        for exact in [true,false] {
            let reference=read(&gpu,&sw.submit_with_hybrid(&gpu,&renderer,&world,exact,false));
            let actual=read(&gpu,&hw.submit_with_hybrid(&gpu,&renderer,&world,exact,false));
            assert_eq!(reference,actual,"queued edits svo={svo} hashdag={hashdag} exact={exact}");
        }
        renderer.rt_build_budget=usize::MAX;
        renderer.gpu_world.set_hidden([]);
    }
    println!("{} rays, three geometry backends, exact/LOD and queued edits: identical HW/SW results",queries.len());
}

#[test]
#[ignore = "requires native GPU; level-1 aggregate pages follow the reachable footprint"]
fn level_one_pages_follow_footprint_and_fall_back_to_exact_children() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let clear: Vec<_> = world.resident_chunks()
        .map(|(id, _)| (id as u32, u64::MAX, vi_world::Chunk::Uniform(0), true)).collect();
    world.apply_simulation_updates(clear);
    let base = (world.center() + Vec3::Y * (world.radius() + 16.0)).floor().as_ivec3() & IVec3::splat(-32);
    let id = world.chunk_index(VoxelWorld::chunk_of(base)).unwrap();
    let rock = world.materials().require("anorthosite").unwrap();
    let mut region = vi_world::Chunk::Uniform(0);
    // A closed floor (every downward ray hits) with a relief that 2-voxel cells resolve.
    for z in 0..32 { for x in 0..32 { for y in 0..(4 + (x * 3 + z * 5) % 7) { region.set(x, y, z, rock); } } }
    world.apply_simulation_updates(vec![(id as u32, u64::MAX, region, true)]);
    // The probe's camera and pixel angle place the floor inside the level-1 footprint.
    let mut queries = Vec::new();
    for z in 0..32 { for x in 0..32 {
        let o = base.as_vec3() + Vec3::new(x as f32 + 0.37, 20.5, z as f32 + 0.61);
        queries.push([o.x, o.y, o.z, 60.0, 0.0, -1.0, 0.0, 30.0]);
    } }
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb,
        &world, gpu.pipeline_cache.clone());
    let near = base.as_vec3() + Vec3::new(16.0, 40.0, 16.0);
    renderer.set_focus(near);
    let mut probe = Probe::new(&gpu, &renderer, &queries);
    probe.camera_position = Some(near);
    probe.lod_pixels = 2.0;
    for (svo, hashdag) in [(false, false), (true, false), (false, true)] {
        renderer.svo = svo;
        renderer.hashdag = hashdag;
        renderer.gpu_world.set_pixel_angle(0.04);
        renderer.set_focus(near);
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(renderer.gpu_world.has_lod_page(id), "a nearby region holds level 1");
        renderer.gpu_world.sync(&gpu.device, &gpu.queue, &mut world);
        assert_eq!(renderer.upload_stats().lod_page_candidates, 0, "a fixed view does not revisit existing slots");
        let paged = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
        // Far focus: the minimum footprint exceeds the release limit, so the page is freed.
        renderer.set_focus(near + Vec3::Y * 2000.0);
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(!renderer.gpu_world.has_lod_page(id), "a distant region frees its level-1 page");
        assert_eq!(renderer.upload_stats().lod_pages, 0);
        let coarse = read(&gpu, &probe.submit(&gpu, &renderer, &world, false));
        let mut fine = 0;
        for (i, (a, b)) in paged.iter().zip(&coarse).enumerate() {
            assert!(f32::from_bits(a[7]) > 0.0 && f32::from_bits(b[7]) > 0.0, "ray {i}: no hole with or without the page");
            assert_eq!(f32::from_bits(b[5]) as i32, 1, "ray {i}: exact child without the page");
            fine += (f32::from_bits(a[5]) as i32 == 33) as u32;
        }
        assert!(fine > 0, "with its page the region shows 2-voxel cells");
        println!("svo={svo} hashdag={hashdag}: {fine} of {} rays used level 1 with the page", queries.len());
        renderer.set_focus(near);
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        assert!(renderer.gpu_world.has_lod_page(id), "the page returns when the camera comes back");
        assert_eq!(read(&gpu, &probe.submit(&gpu, &renderer, &world, false)), paged, "restored page is identical");
    }
}
