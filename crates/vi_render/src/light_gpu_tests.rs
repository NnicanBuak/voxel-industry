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

/// Runs the light probe at `points` with `frame` bound; returns (sky, block, lit with sun gated by
/// sky access, lit with the sun fully shadowed) per point.
fn run_probe(gpu: &crate::Gpu, renderer: &VoxelRenderer, frame: &FrameUniforms, points: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let queries = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("light queries"),
        contents: bytemuck::cast_slice(points),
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
                    let p = queries[gid.x].xyz;
                    let up = vec3f(0.0, 1.0, 0.0);
                    if (queries[gid.x].w == -8.0) {
                        let field = light_channels(p, up, 0.0).artificial;
                        let emission = ore_emission(ORE_LIGHT_COLOR);
                        answers[gid.x] = vec4f(ORE_LIGHT_COLOR * field + emission, emission.b);
                        return;
                    }
                    if (queries[gid.x].w == -10.0 || queries[gid.x].w == -11.0 || queries[gid.x].w == -12.0) {
                        var hit: Hit;
                        hit.hit = true;
                        hit.t = length(frame.cam_pos.xyz - p);
                        hit.cell = (vec3i(floor(p)) & vec3i(-16)) + vec3i(8);
                        hit.lod = select(select(20, 17, queries[gid.x].w == -12.0), 1, queries[gid.x].w == -11.0);
                        let sample = procedural_shell_sky_receiver(hit, p);
                        let receiver = select(p, sample.xyz, sample.w > 0.0);
                        let sun = sun_shadow_surface_with_sky(p, p, hit.t, 0.0, receiver);
                        let radial_normal = normalize(p - frame.world.xyz);
                        let ambient = light_channels_with_sky(p, radial_normal, radial_normal, 1.0, vec4f(receiver, sample.w)).sky_visibility;
                        answers[gid.x] = vec4f(sample.w, sun, ambient, coarse_sky_level(p));
                        return;
                    }
                    if (queries[gid.x].w == -9.0) {
                        let raw = light_levels(p).x;
                        let sky = surface_sky_level(p, raw);
                        answers[gid.x] = vec4f(sky, gi_sky_visibility(p), raw, 0.0);
                        return;
                    }
                    if (queries[gid.x].w > 6.5) {
                        answers[gid.x] = vec4f(select(0.0, 1.0, surface_reaches_sky(vec3i(floor(p)))), light_levels(p).x, coarse_sky_level(p), f32(world_size()));
                        return;
                    }
                    if (queries[gid.x].w > 5.5) {
                        let a = light_channels(p, vec3f(1.0, 0.0, 0.0), 1.0).sun_diffuse;
                        let b = light_channels(p, vec3f(-1.0, 0.0, 0.0), 1.0).sun_diffuse;
                        answers[gid.x] = vec4f(a, b, light_channels(p, up, 1.0).sun_diffuse, 0.0);
                        return;
                    }
                    if (queries[gid.x].w > 4.5) {
                        let c = light_channels(p, up, 1.0);
                        answers[gid.x] = vec4f(c.sky_ambient, c.sky_visibility);
                        return;
                    }
                    if (queries[gid.x].w > 3.5) {
                        let t = length(frame.cam_pos.xyz - p);
                        answers[gid.x] = vec4f(sun_shadow_surface(p, p, t), light_channels(p, up, 1.0).sky_visibility, 0.0, 0.0);
                        return;
                    }
                    if (queries[gid.x].w > 2.5) {
                        answers[gid.x] = vec4f(far_sun_access(p), 0.0, 0.0, 0.0);
                        return;
                    }
                    if (queries[gid.x].w > 1.5) {
                        answers[gid.x] = vec4f(fog_sky_access(p), 0.0, 0.0, 0.0);
                        return;
                    }
                    if (queries[gid.x].w > 0.5) {
                        answers[gid.x] = vec4f(lighting_raw(p, up, 0.0, 1.0).r, lighting(p, up, 0.0, 1.0).r, 0.0, 0.0);
                        return;
                    }
                    let gated = lighting_with(p, up, sun_sky_access(p), 1.0, 1.0);
                    let shadowed = lighting_with(p, up, 0.0, 1.0, 1.0);
                    answers[gid.x] = vec4f(light_levels(p), dot(gated, vec3f(0.333)), dot(shadowed, vec3f(0.333)));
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
    gpu.queue.write_buffer(&renderer.uniforms, 0, bytemuck::bytes_of(frame));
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
    bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec()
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
    renderer.cave_ambient = 0.0;
    renderer.light.flashlight = true;
    for _ in 0..2000 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light.field.is_settled() {
            break;
        }
    }
    assert!(renderer.light.field.is_settled(), "light window never settled");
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
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [origin.x, origin.y, origin.z, n.trailing_zeros() as i32];
    let answers = run_probe(&gpu, &renderer, &frame, &points);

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

/// A cavity sealed inside rock is black with Shadows Off (sun gated by sky access) and with a
/// fully shadowed sun (what a shadow ray gives in rock); open sky keeps its normal brightness.
#[test]
#[ignore = "requires native GPU"]
fn sealed_cavity_is_black_and_open_sky_is_lit() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let centre = world.center();
    let sky_point = centre + Vec3::Y * (world.radius() + 6.0);
    // 24³ voxels of air (3×3×3 bricks), 40 voxels under the surface, aligned to bricks.
    let lo: IVec3 = ((centre + Vec3::Y * (world.radius() - 40.0)).as_ivec3() >> 3) << 3;
    for z in 0..24 {
        for y in 0..24 {
            for x in 0..24 {
                world.set(lo + IVec3::new(x, y, z), vi_core::AIR);
            }
        }
    }
    renderer.set_focus(sky_point);
    renderer.cave_ambient = 0.0;
    for _ in 0..4000 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light.field.is_settled() && renderer.light.far.is_settled() {
            break;
        }
    }
    assert!(renderer.light.field.is_settled() && renderer.light.far.is_settled(), "light never settled");
    renderer.sync(&gpu.device, &gpu.queue, &mut world);

    let o = renderer.light.field.origin();
    let f = renderer.light.far.origin();
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [o.x, o.y, o.z, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [f.x, f.y, f.z, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.world = [centre.x, centre.y, centre.z, 0.0];
    frame.cam_pos = [centre.x, centre.y, centre.z, 0.0];
    frame.cam_fwd = [0.0, 0.0, 1.0, 0.0];
    frame.params = [0.0, 1.0, 1.0, -1.0];

    let cavity = (lo + IVec3::splat(12)).as_vec3();
    let points = [
        [cavity.x, cavity.y, cavity.z, 0.0],
        [sky_point.x, sky_point.y, sky_point.z, 0.0],
    ];
    let a = run_probe(&gpu, &renderer, &frame, &points);
    assert!(a[0][0] < 0.01, "cavity sky level {}", a[0][0]);
    assert!(a[0][2] < 0.03, "cavity lit with sun gate (shadows off): {}", a[0][2]);
    assert!(a[0][3] < 0.03, "cavity lit with shadowed sun: {}", a[0][3]);
    assert!(a[1][2] > 0.3, "open sky too dark: {}", a[1][2]);
}

/// While both cascades are pending, open terrain keeps its sky light, but a roof blocks it.
#[test]
#[ignore = "requires native GPU"]
fn pending_light_uses_geometry_to_distinguish_open_sky_from_cover() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let centre = world.center();
    let surface = world.generator().surface_radius(Vec3::Y);
    let open_cell = (centre + Vec3::Y * (surface + 3.0)).floor().as_ivec3();
    let covered_cell = open_cell + 4 * IVec3::X;
    let rock = world.generator().surface_material();
    let roof = covered_cell + 2 * IVec3::Y;
    world.set(roof, rock);
    // Keep every crossed cell nonuniform so the radial walk needs more than 12 steps.
    let shaft = open_cell - 26 * IVec3::Y;
    for y in 0..=26 {
        let cell = shaft + y * IVec3::Y;
        world.set(cell, vi_core::AIR);
        world.set(cell + 2 * IVec3::X, rock);
    }
    let sky_point = open_cell.as_vec3() + Vec3::splat(0.5);
    let covered_point = covered_cell.as_vec3() + Vec3::splat(0.5);
    assert_eq!(world.get(open_cell), vi_core::AIR);
    assert_eq!(world.get(covered_cell), vi_core::AIR);
    renderer.set_focus(sky_point);
    renderer.cave_ambient = 0.0;
    let roof_region = world.chunk_index(VoxelWorld::chunk_of(roof)).unwrap();
    let shaft_region = world.chunk_index(VoxelWorld::chunk_of(shaft)).unwrap();
    for _ in 0..32 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if !renderer.gpu_world.region_unsettled(&world, roof_region)
            && !renderer.gpu_world.region_unsettled(&world, shaft_region) {
            break;
        }
    }
    assert!(!renderer.gpu_world.region_unsettled(&world, roof_region), "roof was not uploaded");
    let (o, f) = (renderer.light.field.origin(), renderer.light.far.origin());
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [o.x, o.y, o.z, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [f.x, f.y, f.z, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.world = [centre.x, centre.y, centre.z, 0.0];
    frame.dims = [renderer.gpu_world.dims(), 0, 0, renderer.gpu_world.root_height()];
    frame.terrain = renderer.terrain;
    frame.generator = renderer.generator;
    frame.helmet[1] = renderer.gpu_world.explicit_radius();
    frame.helmet[3] = renderer.terrain_lipschitz;
    frame.cam_pos = [centre.x, centre.y, centre.z, 0.0];
    frame.cam_fwd = [0.0, 0.0, 1.0, 0.0];
    frame.params = [0.0, 1.0, 1.0, -1.0];
    let points = [
        [sky_point.x, sky_point.y, sky_point.z, 0.0],
        [covered_point.x, covered_point.y, covered_point.z, 0.0],
        [sky_point.x, sky_point.y, sky_point.z, 3.0],
        [covered_point.x, covered_point.y, covered_point.z, 3.0],
    ];

    // Everything unclassified: both windows hold the unknown flag.
    let unknown = vec![vi_world::light::UNKNOWN_SAMPLE as f32; LIGHT_WINDOW.pow(3) as usize + FAR_LIGHT_WINDOW.pow(3) as usize];
    gpu.queue.write_buffer(&renderer.materials, LIGHT_BASE_VEC4 * 16, bytemuck::cast_slice(&unknown));
    frame.light_origin[3] *= -1;
    frame.light_far[3] *= -1;
    let samples = run_probe(&gpu, &renderer, &frame, &points);
    assert!(samples[0][2] > 1.0 && samples[0][3] > 0.2, "open sky: {:?}", samples[0]);
    assert!(samples[1][2] < 0.03 && samples[1][3] < 0.03, "under roof: {:?}", samples[1]);
    assert!(samples[2][0] > 0.99, "open sky at far LOD: {:?}", samples[2]);
    assert!(samples[3][0] < 0.01, "under roof at far LOD: {:?}", samples[3]);

    // A nearby roof blocks the vertical ray, but the sides admit diffuse light.
    // Moving the fine window away must not discard the known far flood.
    frame.light_origin[0] += LIGHT_WINDOW as i32;
    let offset = LIGHT_FAR_BASE_VEC4 * 16;
    let far = vec![12.0f32; FAR_LIGHT_WINDOW.pow(3) as usize];
    gpu.queue.write_buffer(&renderer.materials, offset, bytemuck::cast_slice(&far));
    let bottom = shaft.as_vec3() + Vec3::splat(0.5);
    let receiver = [
        [covered_point.x, covered_point.y, covered_point.z, 7.0],
        [bottom.x, bottom.y, bottom.z, 5.0],
        [bottom.x, bottom.y, bottom.z, 7.0],
    ];
    let mut settled_bottom = 0.0;
    for (fine_sign, far_sign) in [(1, 1), (-1, 1), (1, -1), (-1, -1)] {
        frame.light_origin[3] = fine_sign * frame.light_origin[3].abs();
        frame.light_far[3] = far_sign * frame.light_far[3].abs();
        let result = run_probe(&gpu, &renderer, &frame, &receiver);
        let level = result[0][2];
        assert!((level - 0.8).abs() < 0.001, "window signs {fine_sign}/{far_sign}: {level}");
        assert_eq!(result[2][0], 0.0, "short probe must exhaust its budget");
        if fine_sign == 1 && far_sign == 1 { settled_bottom = result[1][3]; }
        assert!(settled_bottom > 0.1 && result[1][3] >= settled_bottom - 0.01,
            "shaft lost ambient light: {settled_bottom} -> {:?}", result[1]);
    }
}

/// Fog sky access (probe mode w = 2) must be 1 outside light coverage and for unclassified cells
/// (else the fog goes black while light streams in), and 0 in known sealed rock.
#[test]
#[ignore = "requires native GPU"]
fn fog_sky_access_ignores_unloaded_light() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let centre = world.center();
    let sky_point = centre + Vec3::Y * (world.radius() + 6.0);
    // 24³ voxels of air sealed 40 voxels under the surface, aligned to bricks.
    let lo: IVec3 = ((centre + Vec3::Y * (world.radius() - 40.0)).as_ivec3() >> 3) << 3;
    for z in 0..24 {
        for y in 0..24 {
            for x in 0..24 {
                world.set(lo + IVec3::new(x, y, z), vi_core::AIR);
            }
        }
    }
    renderer.set_focus(sky_point);
    renderer.cave_ambient = 0.0;
    for _ in 0..4000 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light.field.is_settled() && renderer.light.far.is_settled() {
            break;
        }
    }
    assert!(renderer.light.field.is_settled() && renderer.light.far.is_settled(), "light never settled");
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    let (o, f) = (renderer.light.field.origin(), renderer.light.far.origin());
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [o.x, o.y, o.z, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [f.x, f.y, f.z, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.world = [centre.x, centre.y, centre.z, 0.0];
    frame.params = [0.0, 1.0, 1.0, -1.0];
    let cavity = (lo + IVec3::splat(12)).as_vec3();
    let far_away = sky_point + Vec3::X * 1.0e6;
    let points = [
        [cavity.x, cavity.y, cavity.z, 2.0],
        [sky_point.x, sky_point.y, sky_point.z, 2.0],
        [far_away.x, far_away.y, far_away.z, 2.0],
    ];
    let a = run_probe(&gpu, &renderer, &frame, &points);
    assert!(a[0][0] < 0.01, "sealed cavity fog access {}", a[0][0]);
    assert!(a[1][0] > 0.9, "open sky fog access {}", a[1][0]);
    assert!(a[2][0] > 0.99, "outside coverage fog access {}", a[2][0]);

    // Everything unclassified: fog must read open sky, even in the known cavity.
    let unknown = vec![vi_world::light::UNKNOWN_SAMPLE as f32; LIGHT_WINDOW.pow(3) as usize + FAR_LIGHT_WINDOW.pow(3) as usize];
    gpu.queue.write_buffer(&renderer.materials, LIGHT_BASE_VEC4 * 16, bytemuck::cast_slice(&unknown));
    let b = run_probe(&gpu, &renderer, &frame, &points);
    for (i, r) in b.iter().enumerate() {
        assert!(r[0] > 0.99, "unclassified point {i} fog access {}", r[0]);
    }
}

/// The cave ambient layer must never reach the light field: the same world settles to
/// identical field samples whatever the Cave Light slider says.
#[test]
#[ignore = "requires native GPU"]
fn light_field_ignores_cave_ambient() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let field_for = |ambient: f32| {
        let mut world = vi_world::test_util::small_world(64);
        let mut renderer = VoxelRenderer::new_cached(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &world,
            gpu.pipeline_cache.clone(),
        );
        renderer.set_focus(world.center() + Vec3::Y * (world.radius() + 6.0));
        renderer.cave_ambient = ambient;
        for _ in 0..2000 {
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            if renderer.light.field.is_settled() {
                break;
            }
        }
        assert!(renderer.light.field.is_settled(), "light window never settled");
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        let n = LIGHT_WINDOW as usize;
        let mut all = Vec::new();
        let mut slab = Vec::new();
        for z in 0..n {
            renderer.light.field.slab_samples(z, &mut slab);
            all.extend_from_slice(&slab);
        }
        all
    };
    let off = field_for(0.0);
    let on = field_for(crate::cave_ambient::strength(3.0));
    assert!(off == on, "cave ambient leaked into the light field");
}

/// The ambient layer depends on the distance to the camera and the slider only: the same
/// camera-relative offset lifts the same amount at any absolute position (any depth).
#[test]
#[ignore = "requires native GPU"]
fn cave_ambient_ignores_depth() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let world = vi_world::test_util::small_world(64);
    let renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let slider = 1.0;
    let mut frame = FrameUniforms::zeroed();
    frame.light_params = [
        crate::cave_ambient::strength(slider),
        0.0,
        0.0,
        crate::cave_ambient::radius_m(slider) * crate::cave_ambient::VOXELS_PER_METRE,
    ];
    // Cameras at 0, 40, 80 and 500 m below a surface at y = 0 (10 voxels per metre).
    let depths = [0.0f32, 400.0, 800.0, 5000.0];
    let offsets = [50.0f32, 150.0, 250.0];
    let mut lifts = Vec::new();
    for depth in depths {
        let cam = Vec3::new(30.0, -depth, -20.0);
        frame.cam_pos = [cam.x, cam.y, cam.z, 0.0];
        let points: Vec<[f32; 4]> = offsets.iter().map(|d| [cam.x + d, cam.y, cam.z, 1.0]).collect();
        lifts.push(run_probe(&gpu, &renderer, &frame, &points));
    }
    for (i, d) in offsets.iter().enumerate() {
        for (k, depth) in depths.iter().enumerate() {
            let [raw, lifted, ..] = lifts[k][i];
            let expected = crate::cave_ambient::lift(raw, slider, d * 0.1);
            assert!((lifted - expected).abs() < 1e-4, "depth {depth} d {d}: gpu {lifted} cpu {expected}");
        }
    }
    assert!(lifts[0][0][1] > lifts[0][0][0], "no lift at all");
}

/// Base light must not depend on Shadows hard/off, camera distance (either side of the far
/// footprint), residency (light settled vs still unknown) or whether a spot was edited: open sky
/// keeps one sun gate and one sky visibility, a sealed cavity stays dark in every combination.
#[test]
#[ignore = "requires native GPU"]
fn base_light_is_stable_across_shadows_distance_and_residency() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let centre = world.center();
    let sky_point = centre + Vec3::Y * (world.radius() + 6.0);
    // Edited: 24^3 voxels of air sealed 40 voxels under the surface. Pristine: the open ground above.
    let lo: IVec3 = ((centre + Vec3::Y * (world.radius() - 40.0)).as_ivec3() >> 3) << 3;
    for z in 0..24 {
        for y in 0..24 {
            for x in 0..24 {
                world.set(lo + IVec3::new(x, y, z), vi_core::AIR);
            }
        }
    }
    renderer.set_focus(sky_point);
    renderer.cave_ambient = 0.0;
    for _ in 0..4000 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light.field.is_settled() && renderer.light.far.is_settled() {
            break;
        }
    }
    assert!(renderer.light.field.is_settled() && renderer.light.far.is_settled(), "light never settled");
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    let (o, f) = (renderer.light.field.origin(), renderer.light.far.origin());
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [o.x, o.y, o.z, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [f.x, f.y, f.z, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.world = [centre.x, centre.y, centre.z, 0.0];
    frame.dims = [renderer.gpu_world.dims(), 0, 0, renderer.gpu_world.root_height()];
    frame.terrain = renderer.terrain;
    frame.generator = renderer.generator;
    frame.helmet[1] = renderer.gpu_world.explicit_radius();
    frame.helmet[3] = renderer.terrain_lipschitz;
    frame.cam_fwd = [0.0, 0.0, 1.0, 0.0];
    // Shadow ray reach in voxels (zero would make every trace miss).
    frame.lod_distances = [0.0, 0.0, 0.0, 1000.0];
    // Far footprint: 1.4 / (0.001 * 1) = 1400 voxels; the shadow fade starts at 980.
    frame.fog_color = [0.0, 0.0, 0.0, 1.0];
    let cavity = (lo + IVec3::splat(12)).as_vec3();
    let points = [
        [sky_point.x, sky_point.y, sky_point.z, 4.0],
        [cavity.x, cavity.y, cavity.z, 4.0],
    ];
    let check = |frame: &mut FrameUniforms, resident: bool| {
        for shadows in [1.0f32, -1.0] {
            // Near, mid-band and far on the camera side; the point stays put.
            for distance in [20.0f32, 1200.0, 5000.0] {
                let cam = sky_point + Vec3::X * distance;
                frame.cam_pos = [cam.x, cam.y, cam.z, 0.001];
                frame.params = [0.0, 1.0, 1.0, shadows];
                let r = run_probe(&gpu, &renderer, frame, &points);
                let tag = format!("resident={resident} shadows={shadows} distance={distance}");
                assert!(r[0][0] > 0.95, "{tag}: open sun gate {:?}", r[0]);
                assert!(r[0][1] > 0.5, "{tag}: open sky visibility {:?}", r[0]);
                assert!(r[1][0] < 0.05, "{tag}: cavity sun {:?}", r[1]);
                // The 32-voxel far cascade smears a little sky into the cavity (~0.06 vs ~0 near).
                assert!(r[1][1] < 0.1, "{tag}: cavity sky visibility {:?}", r[1]);
                // Sky visibility ignores both the shadow mode and the camera distance.
                assert!((r[0][1] - 1.0).abs() < 0.05, "{tag}: open sky drifted {:?}", r[0]);
            }
        }
    };
    check(&mut frame, true);

    // Demoted: nothing classified yet; the geometry probe stands in for the light field.
    let unknown = vec![vi_world::light::UNKNOWN_SAMPLE as f32; LIGHT_WINDOW.pow(3) as usize + FAR_LIGHT_WINDOW.pow(3) as usize];
    gpu.queue.write_buffer(&renderer.materials, LIGHT_BASE_VEC4 * 16, bytemuck::cast_slice(&unknown));
    frame.light_origin[3] *= -1;
    frame.light_far[3] *= -1;
    check(&mut frame, false);
}

/// Shared setup of the cavity tests: a world with a sealed 24^3 air cavity whose top lies `roof`
/// voxels under the surface, light settled. Returns (frame, cavity centre, open point).
fn cavity_scene(gpu: &crate::Gpu, roof: f32) -> (VoxelRenderer, FrameUniforms, Vec3, Vec3) {
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let centre = world.center();
    let sky_point = centre + Vec3::Y * (world.radius() + 6.0);
    let lo: IVec3 = ((centre + Vec3::Y * (world.radius() - roof - 24.0)).as_ivec3() >> 3) << 3;
    for z in 0..24 {
        for y in 0..24 {
            for x in 0..24 {
                world.set(lo + IVec3::new(x, y, z), vi_core::AIR);
            }
        }
    }
    renderer.set_focus(sky_point);
    renderer.cave_ambient = 0.0;
    for _ in 0..4000 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light.field.is_settled() && renderer.light.far.is_settled() {
            break;
        }
    }
    assert!(renderer.light.field.is_settled() && renderer.light.far.is_settled(), "light never settled");
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    let (o, f) = (renderer.light.field.origin(), renderer.light.far.origin());
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [o.x, o.y, o.z, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [f.x, f.y, f.z, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.world = [centre.x, centre.y, centre.z, 0.0];
    frame.dims = [renderer.gpu_world.dims(), 0, 0, renderer.gpu_world.root_height()];
    frame.terrain = renderer.terrain;
    frame.generator = renderer.generator;
    frame.helmet[1] = renderer.gpu_world.explicit_radius();
    frame.helmet[3] = renderer.terrain_lipschitz;
    frame.cam_fwd = [0.0, 0.0, 1.0, 0.0];
    frame.fog_color = [0.0, 0.0, 0.0, 1.0];
    frame.lod_distances = [0.0, 0.0, 0.0, 1000.0];
    frame.params = [0.0, 1.0, 1.0, 1.0];
    let cavity = (lo + IVec3::splat(12)).as_vec3();
    (renderer, frame, cavity, sky_point)
}

/// Worst case for a continuous ore wall: every interpolated sample has maximum glow.
#[test]
#[ignore = "requires native GPU"]
fn dense_ore_keeps_headroom_for_surface_lighting() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let (renderer, mut frame, cavity, _) = cavity_scene(&gpu, 40.0);
    frame.light_params = [0.0, 1.0, 1.0, 0.0];
    let samples = vec![(15 << 8) as f32; LIGHT_WINDOW.pow(3) as usize + FAR_LIGHT_WINDOW.pow(3) as usize];
    gpu.queue.write_buffer(&renderer.materials, LIGHT_BASE_VEC4 * 16, bytemuck::cast_slice(&samples));
    let [r, g, b, emission] = run_probe(&gpu, &renderer, &frame, &[cavity.extend(-8.0).to_array()])[0];
    println!("dense ore RGB {r} {g} {b}, blue emission {emission}");
    assert!(b > r && r > g && emission > 0.04 && b > emission + 0.03 && b < 0.25);
}

/// A far cave under a thin roof (inside one 32-voxel far-cascade cell with open sky) stays dark when
/// its light settles: settled and pending light give the same, dark, sky visibility.
#[test]
#[ignore = "requires native GPU"]
fn far_cave_stays_dark_when_light_settles() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let (renderer, mut frame, cavity, sky_point) = cavity_scene(&gpu, 14.0);
    let points = [[cavity.x, cavity.y, cavity.z, 4.0], [sky_point.x, sky_point.y, sky_point.z, 4.0]];
    let cam = sky_point + Vec3::X * 5000.0;
    frame.cam_pos = [cam.x, cam.y, cam.z, 0.001];
    let settled = run_probe(&gpu, &renderer, &frame, &points);
    let unknown = vec![vi_world::light::UNKNOWN_SAMPLE as f32; LIGHT_WINDOW.pow(3) as usize + FAR_LIGHT_WINDOW.pow(3) as usize];
    gpu.queue.write_buffer(&renderer.materials, LIGHT_BASE_VEC4 * 16, bytemuck::cast_slice(&unknown));
    frame.light_origin[3] *= -1;
    frame.light_far[3] *= -1;
    let pending = run_probe(&gpu, &renderer, &frame, &points);
    println!("settled {settled:?} pending {pending:?}");

    assert!(settled[0][1] < 0.1, "settled far cave sky visibility {:?}", settled[0]);
    assert!(settled[0][0] < 0.05, "settled far cave sun {:?}", settled[0]);
    assert!((settled[0][1] - pending[0][1]).abs() < 0.05, "cave drifts on settle: {:?} vs {:?}", settled[0], pending[0]);
    assert!(settled[1][1] > 0.95 && pending[1][1] > 0.95, "open sky must stay open");
    // A real edited/covered column cannot gain a projected sky receiver,
    // even if an old cached record were to tag it as a procedural LOD.
    for shadows in [-1.0, 1.0] {
        frame.params[3] = shadows;
        let v = run_probe(&gpu, &renderer, &frame, &[cavity.extend(-10.0).to_array()])[0];
        assert_eq!(v[0], 0.0, "an edited cave received procedural sky projection: {v:?}");
        assert!(v[1] < 0.05 && v[2] < 0.1, "projected sky leaked through a real roof: {v:?}");
    }
}

/// Night (sun below the horizon): the ambient floor is identical near and far, resident or not, and
/// sealed space keeps a dark but non-zero share of it.
#[test]
#[ignore = "requires native GPU"]
fn night_ambient_floor_is_the_same_near_and_far() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let (renderer, mut frame, cavity, sky_point) = cavity_scene(&gpu, 40.0);
    frame.sun_dir = [0.0, -1.0, 0.0, 1.0];
    let points = [[sky_point.x, sky_point.y, sky_point.z, 5.0], [cavity.x, cavity.y, cavity.z, 5.0]];
    let mut open = Vec::new();
    for distance in [20.0f32, 1200.0, 5000.0] {
        let cam = sky_point + Vec3::X * distance;
        frame.cam_pos = [cam.x, cam.y, cam.z, 0.001];
        let r = run_probe(&gpu, &renderer, &frame, &points);
        assert!(r[0][0] > 0.03, "night open ground is black at {distance}: {:?}", r[0]);
        assert!(r[1][0] > 0.005 && r[1][0] < 0.6 * r[0][0], "night cavity floor at {distance}: {:?} vs {:?}", r[1], r[0]);
        open.push(r[0][0]);
    }
    assert!(open.iter().all(|v| (v - open[0]).abs() < 0.005), "night ambient drifts with distance: {open:?}");
}

/// Shadows Off shades a whole voxel: the sun term no longer depends on the face normal. With shadows
/// on it still does (sun at the horizon, faces turned to and away from it).
#[test]
#[ignore = "requires native GPU"]
fn shadows_off_sun_term_ignores_face_normal() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let (renderer, mut frame, _cavity, sky_point) = cavity_scene(&gpu, 40.0);
    frame.sun_dir = [1.0, 0.0, 0.0, 1.0];
    frame.cam_pos = [sky_point.x, sky_point.y, sky_point.z, 0.001];
    let points = [[sky_point.x, sky_point.y, sky_point.z, 6.0]];
    frame.params[3] = 1.0;
    let on = run_probe(&gpu, &renderer, &frame, &points)[0];
    frame.params[3] = -1.0;
    let off = run_probe(&gpu, &renderer, &frame, &points)[0];
    assert!((on[0] - on[1]).abs() > 0.5, "shadows on keeps Lambert: {on:?}");
    assert!((off[0] - off[1]).abs() < 1e-4 && (off[0] - off[2]).abs() < 1e-4, "shadows off varies by face: {off:?}");
}

/// Sky visibility (ambient channel) of open ground and of a sealed cave must not depend on whether
/// the light field is settled: pending state flips the sign of the window log-size, the data stays
/// the same. An inconclusive sky probe once read as open sky and flashed caves white while light streamed.
#[test]
#[ignore = "requires native GPU"]
fn sky_visibility_of_open_ground_ignores_light_settle_state() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
        gpu.pipeline_cache.clone(),
    );
    let centre = world.center();
    let cam = centre + Vec3::Y * (world.radius() + 6.0);
    // 24³ voxels of air sealed 40 voxels under the surface, aligned to bricks.
    let lo: IVec3 = ((centre + Vec3::Y * (world.radius() - 40.0)).as_ivec3() >> 3) << 3;
    for z in 0..24 {
        for y in 0..24 {
            for x in 0..24 {
                world.set(lo + IVec3::new(x, y, z), vi_core::AIR);
            }
        }
    }
    // One stray rock voxel off the radial column in every brick of the cave: each brick turns
    // non-uniform, the sky probe walks it voxel by voxel and runs out of its 12 steps in mid air.
    let column = IVec3::new(centre.x.floor() as i32, 0, centre.z.floor() as i32) - IVec3::new(lo.x, 0, lo.z);
    let rock = world.generator().surface_material();
    for bz in 0..3 {
        for by in 0..3 {
            for bx in 0..3 {
                let local = IVec3::new((column.x + 4) & 7, 4, (column.z + 4) & 7);
                world.set(lo + IVec3::new(bx, by, bz) * 8 + local, rock);
            }
        }
    }
    renderer.set_focus(cam);
    renderer.cave_ambient = 0.0;
    for _ in 0..4000 {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light.field.is_settled() && renderer.light.far.is_settled() {
            break;
        }
    }
    assert!(renderer.light.field.is_settled() && renderer.light.far.is_settled(), "light never settled");
    renderer.sync(&gpu.device, &gpu.queue, &mut world);
    let (o, f) = (renderer.light.field.origin(), renderer.light.far.origin());
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [o.x, o.y, o.z, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [f.x, f.y, f.z, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.world = [centre.x, centre.y, centre.z, 0.0];
    frame.dims = [renderer.gpu_world.dims(), 0, 0, renderer.gpu_world.root_height()];
    frame.terrain = renderer.terrain;
    frame.generator = renderer.generator;
    frame.helmet[1] = renderer.gpu_world.explicit_radius();
    frame.helmet[3] = renderer.terrain_lipschitz;
    frame.cam_pos = [cam.x, cam.y, cam.z, 0.0];
    frame.cam_fwd = [0.0, 0.0, 1.0, 0.0];
    frame.params = [0.0, 1.0, 1.0, -1.0];
    // Air one voxel above the ground on a grid around the camera.
    let mut points = Vec::new();
    for ix in -8..=8 {
        for iz in -8..=8 {
            let dir = (Vec3::Y + Vec3::new(ix as f32, 0.0, iz as f32) * 0.02).normalize();
            let p = centre + dir * (world.generator().surface_radius(dir) + 1.5);
            points.push([p.x, p.y, p.z, 5.0]);
        }
    }
    let open_points = points.len();
    for y in [1, 2, 3, 12, 20] {
        let p = (lo + IVec3::new(column.x, y, column.z)).as_vec3() + Vec3::splat(0.5);
        points.push([p.x, p.y, p.z, 5.0]);
    }
    let settled = run_probe(&gpu, &renderer, &frame, &points);
    frame.light_origin[3] *= -1;
    frame.light_far[3] *= -1;
    let pending = run_probe(&gpu, &renderer, &frame, &points);
    let mean = |a: &[[f32; 4]]| a.iter().map(|v| v[3]).sum::<f32>() / a.len() as f32;
    let cave_mean = settled[open_points..].iter().map(|v| v[3]).sum::<f32>() / (points.len() - open_points) as f32;
    assert!(cave_mean < 0.01, "sealed cave sky visibility {cave_mean}");
    let max_diff = settled.iter().zip(&pending).map(|(s, p)| (s[3] - p[3]).abs()).fold(0.0, f32::max);
    println!("cave mean {cave_mean} sky visibility mean settled {} pending {} max diff {}", mean(&settled), mean(&pending), max_diff);
    assert!(max_diff < 0.05, "pending light changes open-ground sky visibility by {max_diff}");

    // Moving the window can invalidate the entire fine sample while its coarse replacement
    // still reports sky from outside the roof. Test this with a deliberately bright cascade.
    let fine = vec![vi_world::light::UNKNOWN_SAMPLE as f32; LIGHT_WINDOW.pow(3) as usize];
    let coarse = vec![15.0f32; FAR_LIGHT_WINDOW.pow(3) as usize];
    gpu.queue.write_buffer(&renderer.materials, LIGHT_BASE_VEC4 * 16, bytemuck::cast_slice(&fine));
    gpu.queue.write_buffer(&renderer.materials, LIGHT_FAR_BASE_VEC4 * 16, bytemuck::cast_slice(&coarse));
    for query in &mut points { query[3] = -9.0; }
    let shifted = run_probe(&gpu, &renderer, &frame, &points);
    for v in &shifted[open_points..] {
        assert!(v[2] > 0.95 && v[0] < 0.01 && v[1] < 0.01, "coarse sky leaked into an unclassified cave: {v:?}");
    }
    for v in &shifted[..open_points] {
        assert!(v[0] > 0.95 && v[1] > 0.95, "shifting the window darkened open sky: {v:?}");
    }
}

/// Mean neighbour-to-neighbour jump of the sun gate (`sun_sky_access`) along a dense grid of ground
/// points that sit on the surface, alternately `jitter` voxels above and below it. `settle_steps` limits
/// the light flood, so a small count leaves the field pending (as it is while the camera moves).
fn ground_gate_roughness(jitter: f32, settle_steps: usize) -> (f32, f32) {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(64);
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
    let centre = world.center();
    let cam = centre + Vec3::Y * (world.radius() + 6.0);
    renderer.set_focus(cam);
    for _ in 0..settle_steps {
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        if renderer.light_settled() {
            break;
        }
    }
    let (o, f) = (renderer.light.field.origin(), renderer.light.far.origin());
    let mut frame = FrameUniforms::zeroed();
    frame.light_origin = [o.x, o.y, o.z, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [f.x, f.y, f.z, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    if !renderer.light_settled() {
        frame.light_origin[3] *= -1;
        frame.light_far[3] *= -1;
    }
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.world = [centre.x, centre.y, centre.z, 0.0];
    frame.dims = [renderer.gpu_world.dims(), 0, 0, renderer.gpu_world.root_height()];
    frame.terrain = renderer.terrain;
    frame.generator = renderer.generator;
    frame.helmet[1] = renderer.gpu_world.explicit_radius();
    frame.helmet[3] = renderer.terrain_lipschitz;
    frame.cam_pos = [cam.x, cam.y, cam.z, 0.0];
    frame.cam_fwd = [0.0, 0.0, 1.0, 0.0];
    frame.params = [0.0, 1.0, 1.0, -1.0];
    const N: i32 = 48;
    let mut points = Vec::new();
    for iz in 0..N {
        for ix in 0..N {
            let off = Vec3::new(ix as f32 * 0.4, 0.0, iz as f32 * 0.4);
            let dir = (Vec3::Y * (world.radius() * 0.9) + off).normalize();
            let lift = if (ix + iz) % 2 == 0 { jitter } else { -jitter };
            // The terrain top is on the voxel boundary: snap to it so the cell below is solid.
            let r = world.generator().surface_radius(dir);
            let p = centre + dir * (r + lift);
            points.push([p.x, p.y, p.z, 0.0]);
        }
    }
    let a = run_probe(&gpu, &renderer, &frame, &points);
    let n = N as usize;
    let mut sum = 0.0;
    let mut cnt = 0.0;
    for z in 0..n {
        for x in 0..n - 1 {
            sum += (a[z * n + x][2] - a[z * n + x + 1][2]).abs();
            cnt += 1.0;
        }
    }
    (sum / cnt, a.iter().map(|v| v[2]).sum::<f32>() / a.len() as f32)
}

/// While the light field is pending the sun gate used to flip from pixel to pixel on open ground: a
/// surface hit lies on a voxel face, so the sky probe started in the solid voxel or in the air above
/// it. Measured before the fix (pending after 1 flood step, points 0.002 voxel around the surface):
/// roughness 0.177, mean 0.663. After: 0.0009 and 1.313, equal to the settled field.
#[test]
#[ignore = "requires native GPU"]
fn sun_gate_on_open_ground_does_not_speckle_while_light_is_pending() {
    let (_, settled_mean) = ground_gate_roughness(0.002, 4000);
    for steps in [1, 2] {
        let (rough, mean) = ground_gate_roughness(0.002, steps);
        println!("pending after {steps} steps: roughness {rough:.4} mean {mean:.3} (settled mean {settled_mean:.3})");
        assert!(rough < 0.01, "neighbouring ground points differ by {rough} on average");
        // A lit silhouette or surface never drops to black on the neighbouring frame.
        assert!(mean > 0.9 * settled_mean, "pending mean {mean} vs settled {settled_mean}");
    }
}

/// A far procedural cell may represent a surface even when its raster/shadow
/// intersection is a few voxels beneath the generator's true shell. When light
/// windows move outside the moon, the fine field has zero coverage; the probe
/// must not mistake the cell's own approximation error for a cave ceiling.
#[test]
#[ignore = "requires native GPU"]
fn orbital_procedural_proxy_sky_is_stable_when_windows_move() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let world = vi_world::test_util::small_world(128);
    let renderer = VoxelRenderer::new_cached(
        &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb,
        &world, gpu.pipeline_cache.clone(),
    );
    let centre = world.center();
    let cam = centre + Vec3::Y * 15000.0;
    let mut frame = FrameUniforms::zeroed();
    frame.world = [centre.x, centre.y, centre.z, world.radius()];
    frame.dims = [renderer.gpu_world.dims(), 0, 0, renderer.gpu_world.root_height()];
    frame.terrain = renderer.terrain;
    frame.generator = renderer.generator;
    frame.helmet[1] = renderer.gpu_world.explicit_radius();
    frame.helmet[3] = renderer.terrain_lipschitz;
    frame.cam_pos = [cam.x, cam.y, cam.z, 0.001];
    frame.cam_fwd = [0.0, -1.0, 0.0, 0.0];
    frame.sun_dir = [0.0, 1.0, 0.0, 1.0];
    frame.fog_color = [0.0, 0.0, 0.0, 1.0];
    frame.params = [0.0, 1.0, 1.0, -1.0];
    // Exactly reproduce the orbital moving-window case: neither light
    // window covers the moon. Changing the sign models unsettled residency.
    frame.light_origin = [4096, 4096, 4096, LIGHT_WINDOW.trailing_zeros() as i32];
    frame.light_far = [1024, 1024, 1024, FAR_LIGHT_WINDOW.trailing_zeros() as i32];
    let mut points = Vec::new();
    for x in -5..=5 {
        for z in -5..=5 {
            let up = (Vec3::Y + Vec3::new(x as f32, 0.0, z as f32) * 0.10).normalize();
            // The first coarse proxy intersection is not on the analytic
            // shell. Simulate a four-voxel inward displacement at LOD 4.
            let p = centre + up * (world.generator().surface_radius(up) - 4.0);
            points.push(p.extend(-10.0).to_array());
        }
    }
    for shadows in [-1.0, 1.0] {
        frame.params[3] = shadows;
        frame.light_origin[3] = frame.light_origin[3].abs();
        frame.light_far[3] = frame.light_far[3].abs();
        let settled = run_probe(&gpu, &renderer, &frame, &points);
        frame.light_origin[3] *= -1;
        frame.light_far[3] *= -1;
        let moving = run_probe(&gpu, &renderer, &frame, &points);
        let mut count = 0;
        let mut old_black = 0;
        for (a, b) in settled.iter().zip(&moving) {
            // Procedural cave mouths or any explicit regions are deliberately
            // excluded from this correction; verify only proven shell samples.
            if a[0] < 0.5 { continue; }
            count += 1;
            old_black += usize::from(b[3] < 0.05);
            assert!(b[0] > 0.5 && b[1] > 0.95 && b[2] > 0.95,
                "shadows={shadows}: orbital open procedural shell blackened during light movement: settled={a:?}, moving={b:?}");
            assert!((a[1] - b[1]).abs() < 0.05 && (a[2] - b[2]).abs() < 0.05,
                "shadows={shadows}: orbital sky changed with window residency: settled={a:?}, moving={b:?}");
        }
        assert!(count > 20 && old_black > 20, "test must reproduce original self-cover: corrected={count}, old black={old_black}");
        println!("orbital shell: shadows={shadows}, {count} corrected, {old_black} formerly black");
    }
    for q in &mut points { q[3] = -11.0; }
    let exact = run_probe(&gpu, &renderer, &frame, &points);
    assert!(exact.iter().all(|v| v[0] == 0.0), "exact hits must not project their receiver");
    let up = Vec3::Y;
    // At level one (2 voxels) the uncertainty is smaller than this depth.
    // Even in a pristine leaf, a genuinely deep point may not be projected.
    let depth = 1.733 * 2.0 * renderer.terrain_lipschitz.max(1.0) + 4.0;
    let buried = centre + up * (world.generator().surface_radius(up) - depth);
    let far_inside = run_probe(&gpu, &renderer, &frame, &[buried.extend(-12.0).to_array()])[0];
    assert_eq!(far_inside[0], 0.0, "a far-inside procedural point exceeded the conservative projection bound");
}

/// Lightweight driver execution of the actual projection WGSL with controlled
/// procedural leaves. No full renderer or ray-tracing pipeline is necessary.
#[test]
#[ignore = "requires Vulkan compute"]
fn procedural_shell_projection_guard_shader() {
    let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let common = crate::shader_src::COMMON;
    let source_block = |start: &str, end: &str| {
        let (_, tail) = common.split_once(start).expect("projection regression source");
        format!("{start}{}", tail.split_once(end).expect("projection regression source end").0)
    };
    let source = format!(r#"
        struct Frame {{ world: vec4f, terrain: vec4f, helmet: vec4f, light_origin: vec4i, light_far: vec4i, cam_pos: vec4f }}
        var<private> frame: Frame;
        var<private> scenario: u32;
        const LOD_SUPER_MAX_LEVEL: i32 = 8;
        const LOD_MAX_LEVEL: i32 = 5;
        const PROCEDURAL_FLAG: u32 = 0x40000000u;
        const UNIFORM_FLAG: u32 = 0x80000000u;
        const PTR_FLAG: u32 = 0x10000000u;
        const COARSE_FLAG: u32 = 0x20000000u;
        fn region_has_edited_history(word: u32) -> bool {{ return (word & 1u) != 0u; }}
        struct SvoCell {{ word: u32, min: vec3i, size: i32 }}
        struct ChunkCell {{ word: u32, min: vec3i, size: i32 }}
        fn region_chunk(word: u32, p: vec3i) -> ChunkCell {{
            // Exact generated voxels under the shell; the edited pointer above
            // it represents a real roof and may not be skipped.
            let solid = p.y <= 702 || ((word & 1u) != 0u && p.y >= 704);
            let size = select(1, 8, p.y >= 704 && !solid);
            return ChunkCell(UNIFORM_FLAG | select(0u, 1u, solid), p & vec3i(-size), size);
        }}
        fn brick_voxel(word: u32, p: vec3i) -> u32 {{ return word & 255u; }}
        struct LightWindow {{ levels: vec4f, weight: f32 }}
        const LIGHT_BASE: u32 = 256u;
        const LIGHT_FAR_BASE: u32 = 65792u;
        fn light_window(p: vec3f, cell: f32, origin: vec4i, base: u32, unknown_dark: bool) -> LightWindow {{
            return LightWindow(vec4f(0.0), 0.0);
        }}
        // Model the stale dark cascade and no fine light; only geometry can
        // prove daylight here. The production sky gates must agree for
        // both signs of the light-window readiness flag.
        fn light_levels(p: vec3f) -> vec2f {{ return vec2f(0.0); }}
        // Force a half-way near/far blend to reproduce a false dark raw proxy.
        fn far_shadow_fade(distance_voxels: f32) -> f32 {{ return 0.5; }}
        fn world_size() -> i32 {{ return 1024; }}
        fn exact_voxels() -> bool {{ return scenario == 2u; }}
        fn surface_height(d: vec3f) -> f32 {{ return 191.0 + 0.25 * d.x; }}
        fn heightmap_texel() -> f32 {{ return 1.0; }}
        fn flat_shading() -> bool {{ return false; }}
        const DETAIL_SHADING_FADE: f32 = 0.5;
        const FAR_FOOTPRINT: f32 = 1.4;
        fn surface_cave_distance(d: vec3f) -> f32 {{ return select(1000.0, -1.0, scenario == 5u || scenario == 19u); }}
        fn svo_cell(p: vec3i) -> SvoCell {{
            // The analytic shell is near y=703, and the projected sample
            // crosses into the y>=704 region. A resident roof there must
            // block projection even if the original hit is procedural.
            let known = (scenario == 3u && p.y >= 704) || scenario == 4u;
            var word = select(PROCEDURAL_FLAG, UNIFORM_FLAG | 1u, known);
            // Residency transitions do not change the analytic shell.
            if (scenario == 9u || scenario == 10u || scenario == 11u || scenario == 18u || scenario == 19u || scenario == 21u) {{ word = PTR_FLAG; }}
            if (scenario == 11u && p.y >= 704) {{ word = PROCEDURAL_FLAG; }}
            if (scenario == 12u) {{ word = PTR_FLAG | 1u; }}
            if (scenario == 13u) {{ word = select(PTR_FLAG, PTR_FLAG | 1u, p.y >= 704); }}
            if (scenario == 14u) {{ word = PTR_FLAG | COARSE_FLAG | 1u; }}
            if (scenario == 15u) {{ word = UNIFORM_FLAG | 1u; }}
            if (scenario == 16u) {{ word = select(PTR_FLAG, UNIFORM_FLAG, p.y >= 704); }}
            if (scenario == 17u && p.y >= 704) {{ word = PTR_FLAG; }}
            // New cases: pristine coarse (incl. missing L1 page), a
            // procedural-to-coarse transition, and a real edited coarse roof.
            if (scenario == 22u || scenario == 23u || scenario == 25u) {{ word = PTR_FLAG | COARSE_FLAG; }}
            if (scenario == 24u && p.y >= 704) {{ word = PTR_FLAG | COARSE_FLAG; }}
            if (scenario == 25u && p.y >= 704) {{ word = PTR_FLAG | COARSE_FLAG | 1u; }}
            if (scenario == 26u) {{ word = PTR_FLAG | COARSE_FLAG | select(1u, 0u, p.y >= 704); }}
            return SvoCell(word, p & vec3i(-32), 32);
        }}
        {}
        {}
        {}
        {}
        {}
        {}
        {}
        @group(0) @binding(0) var<storage, read_write> answers: array<vec4f>;
        @compute @workgroup_size(1)
        fn probe(@builtin(global_invocation_id) id: vec3u) {{
            scenario = id.x;
            frame.world = vec4f(512.0, 512.0, 512.0, 191.0);
            frame.terrain.y = 191.0;
            frame.terrain.z = 16.0;
            frame.helmet.y = select(220.0, 260.0, scenario >= 22u);
            frame.helmet.w = 1.0;
            frame.cam_pos = vec4f(512.0, 15000.0, 512.0, 0.0);
            var p = vec3f(512.0, 699.0, 512.0);
            var lod = 20;
            if (scenario == 1u) {{ lod = 1; }}
            if (scenario == 6u) {{ p.y = 650.0; lod = 17; }}
            if (scenario == 7u) {{ p.y = 715.0; }}
            if (scenario == 8u) {{ lod = 24; }}
            if (scenario >= 9u && scenario <= 16u) {{ lod = 36; }}
            if (scenario == 10u) {{ lod = 33; p.y = 702.0; }}
            if (scenario == 18u) {{ lod = 1; }}
            if (scenario == 19u || scenario == 20u || scenario == 22u || scenario == 25u || scenario == 26u) {{ lod = 36; }}
            if (scenario == 23u) {{ lod = 1; }}
            var hit: Hit;
            hit.hit = true;
            hit.lod = lod;
            hit.cell = vec3i(floor(p));
            let projection = procedural_shell_sky_receiver(hit, p);
            answers[id.x] = projection;
            let receiver = select(p, projection.xyz, projection.w > 0.0);
            frame.light_origin.w = 6;
            frame.light_far.w = 6;
            let settled = coarse_sky_level(receiver);
            let settled_sun = far_sun_access(receiver);
            let blended_settled = ambient_sky_level(p, receiver, 0.0, projection.w > 0.0);
            frame.light_origin.w = -6;
            frame.light_far.w = -6;
            let pending = coarse_sky_level(receiver);
            let pending_sun = far_sun_access(receiver);
            let blended_pending = ambient_sky_level(p, receiver, 0.0, projection.w > 0.0);
            answers[id.x + 81u] = vec4f(blended_settled, blended_pending, 0.0, 0.0);
            answers[id.x + 27u] = vec4f(settled, settled_sun, pending, pending_sun);
            let top = vec3f(0.0, 1.0, 0.0);
            let side = vec3f(1.0, 0.0, 0.0);
            let a = terrain_ambient_normal(hit, p, top, 4.0, projection);
            let b = terrain_ambient_normal(hit, p, side, 4.0, projection);
            let near = terrain_ambient_normal(hit, p, side, 0.25, projection);
            answers[id.x + 54u] = vec4f(length(a - b), a.x, a.y, near.x);
        }}"#,
        source_block("struct Hit {", "// Moves the ray out of the cell"),
        source_block("fn advance(", "// Shading fades independently"),
        source_block("fn pristine_resident_shell_leaf(", "// Shadow traversal"),
        source_block("const FAR_SKY_LIFT:", "fn sun_shadow("),
        source_block("const SKY_PROBE_STEPS:", "// Share (0..1) of open sky at"),
        source_block("fn procedural_normal(", "// Far LOD shading normal"),
        source_block("fn ambient_sky_level(", "fn light_channels("),
    );
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("orbital projection guard"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("orbital projection guard"), layout: None, module: &module, entry_point: Some("probe"),
        compilation_options: Default::default(), cache: None,
    });
    let size = 108 * 16;
    let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: output.as_entire_binding() }],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(27, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let answers: Vec<[f32; 4]> = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    for index in [0, 8, 9, 10, 11, 16, 17, 22, 23, 24] {
        assert!(answers[index][3] > 0.5 && answers[index][1] > 704.0,
            "coarse exterior shell should project at case {index}: {:?}", answers[index]);
        assert!(answers[index + 27].iter().all(|v| *v > 0.95),
            "projected exterior must stay lit with a dark cascade, settled or pending, case {index}: {:?}", answers[index + 27]);
        assert!(answers[index + 81][..2].iter().all(|v| *v > 0.95),
            "projected exterior must not blend raw buried proxy sky back in, case {index}: {:?}", answers[index + 81]);
    }
    for index in [1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 18, 19, 20, 21, 25, 26] {
        assert_eq!(answers[index][3], 0.0, "projection must be rejected at case {index}: {:?}", answers[index]);
        if index != 7 {
            assert!(answers[index + 54][0] > 1.4, "unproven surfaces must keep their original ambient normals, case {index}");
        }
    }
    for index in [0, 7, 8, 9, 10, 11, 16, 17] {
        let [face_difference, slope_x, slope_y, near_x] = answers[index + 54];
        assert!(face_difference < 0.001 && slope_x < -0.2 && slope_y > 0.9 && near_x == 1.0,
            "distant ambient must retain the terrain slope across proxy faces and preserve the near normal, case {index}: {:?}", answers[index + 54]);
    }
    for index in [3, 4, 6, 12, 13, 15, 25, 26] {
        assert!(answers[index + 27].iter().all(|v| *v < 0.05),
            "an unproven/covered receiver cannot invent sky, case {index}: {:?}", answers[index + 27]);
        assert!(answers[index + 81][..2].iter().all(|v| *v < 0.05),
            "covered unprojected receiver must remain dark in the near/far blend, case {index}: {:?}", answers[index + 81]);
    }
    println!("projection guard on {}: {answers:?}", gpu.adapter.get_info().name);
}
