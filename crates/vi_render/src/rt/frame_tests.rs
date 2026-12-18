//! Frame-level checks of the ray tracing path against the DDA renderer on one scene.

use glam::{IVec3, Vec3};

use crate::{Camera, Gpu, GraphicsBackend, RenderMode, SceneParams, ShadowMode, VoxelRenderer};

const SIZE: (u32, u32) = (320, 200);

struct Rig {
    gpu: Gpu,
    world: vi_world::VoxelWorld,
    renderer: VoxelRenderer,
    texture: wgpu::Texture,
    target: wgpu::TextureView,
    camera: Camera,
    scene: SceneParams,
}

impl Rig {
    fn new() -> Self {
        let gpu = pollster::block_on(Gpu::with_ray_tracing(GraphicsBackend::Vulkan.instance(), None)).unwrap();
        assert!(gpu.ray_tracing, "this test needs ray query");
        Self::with_gpu(gpu)
    }

    fn with_gpu(gpu: Gpu) -> Self {
        let mut world = vi_world::test_util::small_world(64);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
        // A stair block casts shadows on the ground and on itself; a slab overhead shades part of it.
        for y in 0..12 {
            for x in 0..6 {
                for z in 0..6 {
                    if x + z > y / 2 {
                        world.set(base + IVec3::new(x, y, z), rock);
                    }
                }
            }
        }
        for x in 8..20 {
            for z in -4..8 {
                world.set(base + IVec3::new(x, 5, z), rock);
            }
        }
        // A floor to receive the shadows.
        for x in -10..30 {
            for z in -12..16 {
                world.set(base + IVec3::new(x, -1, z), rock);
            }
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rt frame test"),
            size: wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &world,
            gpu.pipeline_cache.clone(),
        );
        renderer.progressive = 1;
        renderer.shadows = ShadowMode::Hard;
        renderer.exact_voxels = true;
        renderer.rt_build_budget = usize::MAX;
        let aim = base.as_vec3() + Vec3::new(6.0, 5.0, 2.5);
        let position = aim + Vec3::new(-16.0, 9.0, -20.0);
        let camera = Camera { position, forward: (aim - position).normalize(), up: Vec3::Y, fov_y: 55f32.to_radians() };
        let scene = SceneParams {
            helmet_visible: false,
            flashlight: false,
            sun_dir: Vec3::new(-0.5, 0.7, 0.4).normalize(),
            sun_intensity: 1.0, exposure: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02,
            earth_rotation: 0.0,
            voxel_highlight: None, highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 0.5,
        };
        Self { gpu, world, renderer, texture, target, camera, scene }
    }

    fn draw(&mut self, frames: u32) -> Vec<u8> {
        self.renderer.wait_for_active_pipelines(&self.gpu.device);
        for _ in 0..frames {
            self.renderer.sync(&self.gpu.device, &self.gpu.queue, &mut self.world);
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            self.renderer.render(&self.gpu.device, &self.gpu.queue, &mut encoder, &self.target, SIZE, &self.camera, &self.scene);
            self.gpu.queue.submit([encoder.finish()]);
            self.gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        crate::read_texture_rgba8(&self.gpu, &self.texture).unwrap()
    }

    /// Draws until the G-buffer passes take over (the RT self-test runs in the background).
    fn draw_mode(&mut self, mode: RenderMode) -> Vec<u8> {
        self.renderer.render_mode = mode;
        // Let the driver's cold BLAS/probe compilation finish without competing frame work.
        assert!(self.renderer.wait_for_rt(&self.gpu.device, &self.gpu.queue, &mut self.world,
            std::time::Duration::from_secs(120)), "{:?}", self.renderer.rt_status());
        for _ in 0..1200 {
            self.draw(1);
            if self.renderer.rt_status().active {
                return self.draw(3);
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        panic!("the RT path never became active: {:?}", self.renderer.rt_status());
    }
}

/// (mean absolute channel difference, pixels with a channel off by more than 8/255)
fn difference(a: &[u8], b: &[u8]) -> (f64, usize) {
    let mean = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as u64).sum::<u64>() as f64 / a.len() as f64;
    let large = a
        .chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(p, q)| p.iter().zip(q.iter()).take(3).any(|(x, y)| x.abs_diff(*y) > 8))
        .count();
    (mean, large)
}

#[test]
#[ignore = "requires a native GPU with Vulkan ray query"]
fn edited_lod_recovers_after_archive_restore() {
    let mut rig = Rig::new();
    rig.renderer.exact_voxels = false;
    rig.renderer.render_scale = 0.5;
    rig.renderer.voxel_lod_pixels = 4.0;
    let edits = rig.world.export_edits();
    assert!(!edits.is_empty());
    let indices: Vec<u32> = edits.iter().map(|(index, _)| *index).collect();

    for distance in [0.0, 64.0] {
        let original_camera = rig.camera;
        rig.camera.position -= rig.camera.forward * distance;
        rig.renderer.render_mode = RenderMode::Standard;
        let before = rig.draw(32);
        rig.world.import_edits(edits.clone());
        assert!(indices.iter().all(|&index| matches!(
            rig.world.chunk(index as usize),
            vi_world::Chunk::Coarse(_)
        )));
        for _ in &indices {
            rig.world.stream_visible(&indices, rig.camera.position);
        }
        assert!(indices.iter().all(|&index| !matches!(
            rig.world.chunk(index as usize),
            vi_world::Chunk::Coarse(_)
        )));
        assert!(rig.world.export_edits() == edits);
        let dda = rig.draw(32);
        let rt = rig.draw_mode(RenderMode::Rt);
        for (mode, image) in [("DDA", dda), ("RT", rt)] {
            let (mean, large) = difference(&before, &image);
            assert!(
                mean < 1.0 && large * 100 < (SIZE.0 * SIZE.1) as usize,
                "{mode} after archive restore at offset {distance}: {mean:.4}/255, {large} pixels"
            );
        }
        rig.camera = original_camera;
    }
}

#[test]
#[ignore = "requires Vulkan ray query; validates cached local normals in actual RT and GI passes"]
fn rt_frame_local_normal_cache_matches_standard_after_edits() {
    let mut rig = Rig::new();
    rig.renderer.exact_voxels = false;
    rig.renderer.hashdag = true;
    rig.renderer.normals.set_settings(crate::NormalSettings {
        strength: 1.0, filter_radius: 2, interpolation: true,
    });
    let standard = rig.draw(40);
    let rt = rig.draw_mode(RenderMode::Rt);
    let (mean, large) = difference(&standard, &rt);
    println!("cached local normals: standard vs RT mean {mean:.4}/255, {large} pixels over 8/255");
    assert!(rig.renderer.rt_status().active);
    assert!(mean < 1.0 && large * 100 < (SIZE.0 * SIZE.1) as usize);
    let base = (rig.world.center() + Vec3::Y * (rig.world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
    for y in 0..14 { for z in 0..6 {
        rig.world.set(base + IVec3::new(2, y, z), vi_core::AIR);
    } }
    let rt = rig.draw(8);
    rig.renderer.render_mode = RenderMode::Standard;
    let standard = rig.draw(8);
    let (mean, large) = difference(&standard, &rt);
    println!("cached local normals after trench: standard vs RT mean {mean:.4}/255, {large} pixels over 8/255");
    assert!(mean < 1.0 && large * 100 < (SIZE.0 * SIZE.1) as usize);
    assert_eq!(rig.renderer.normals.stats().pending_pages, 0);

    // The secondary-hit GI shaders use the same cache and bind-group layout.
    rig.renderer.gi = true;
    rig.renderer.render_mode = RenderMode::Rt;
    rig.renderer.set_profiling(true);
    rig.renderer.blocking_timer_readback = true;
    let gi = rig.draw(16);
    if let Some(times) = rig.renderer.read_pass_times(&rig.gpu.device) {
        println!("RT GI GPU ms: gi={}, normal precomputation={}", times.gi, times.normals);
        assert!(times.gi>0.0 && times.normals>0.0);
    }
    // Quality switches reach the same live RT frame without resetting the scene or its BLAS.
    let mut captures = Vec::new();
    for quality in [crate::LightingQuality::Low, crate::LightingQuality::Medium, crate::LightingQuality::High] {
        rig.renderer.gi = false;
        rig.draw(1);
        rig.renderer.gi = true;
        rig.renderer.indirect_quality = quality;
        captures.push(rig.draw(4));
        let status = rig.renderer.rt_status();
        assert!(status.active);
        assert_eq!(status.build.regions, 0);
        assert!(!status.build.tlas_built);
    }
    for pair in captures.windows(2) {
        assert!(difference(&pair[0], &pair[1]).0 > 0.0, "changing indirect light quality did not affect the image");
    }
    rig.renderer.indirect_quality = crate::LightingQuality::Medium;
    rig.renderer.set_profiling(false);
    rig.renderer.blocking_timer_readback = false;
    assert!(rig.renderer.rt_status().active);
    assert!(gi.chunks_exact(4).any(|p| p[0] > 20 || p[1] > 20 || p[2] > 20));
    rig.renderer.render_mode = RenderMode::Standard;
    rig.renderer.progressive = 2;
    rig.renderer.hvic = true;
    rig.draw(1); // Cached/HVIC pipelines are independently prepared in the background.
    let ready_started = std::time::Instant::now();
    while rig.renderer.preparing() {
        assert!(ready_started.elapsed() < std::time::Duration::from_secs(60), "cached pipelines did not finish");
        rig.draw(1);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    rig.draw(32);
    println!("warmed cache stats: {:?}", rig.renderer.cache_stats());
    assert!(rig.renderer.cache_stats().reused > 0, "warmed cached geometry did not reuse intersections");
    rig.renderer.normals.set_settings(crate::NormalSettings { strength: 0.0, ..Default::default() });
    rig.draw(4);
    assert_eq!(rig.renderer.normals.gpu_bytes(), 4352);
    rig.renderer.normals.set_settings(crate::NormalSettings {
        strength: 1.0, filter_radius: 2, interpolation: true,
    });
    rig.draw(16);
    assert!(rig.renderer.normals.stats().ready_pages > 0);
    assert!(rig.renderer.normals.stats().updated_pages <= 32);
}

#[test]
#[ignore = "requires a native GPU with Vulkan ray query"]
fn rt_frame_matches_the_dda_frame_in_exact_mode() {
    let mut rig = Rig::new();
    // Streaming must settle before both paths can see the same world.
    let dda = rig.draw(64);
    assert!(dda.chunks_exact(4).any(|p| p[0] > 20 || p[1] > 20 || p[2] > 20), "black reference frame");
    let g_buffer_dda = rig.draw_mode(RenderMode::Dda);
    let (mean, large) = difference(&dda, &g_buffer_dda);
    println!("dda g-buffer vs dda: mean difference {mean:.4}/255, {large} pixels over 8/255");
    assert!(mean < 0.5 && large * 200 < (SIZE.0 * SIZE.1) as usize, "the G-buffer path changed the DDA image ({mean}, {large} pixels)");
    let rt = rig.draw_mode(RenderMode::Rt);
    let status = rig.renderer.rt_status();
    let (mean, large) = difference(&dda, &rt);
    println!("rt vs dda: mean difference {mean:.4}/255, {large} of {} pixels over 8/255; {status:?}", SIZE.0 * SIZE.1);
    assert!(status.active && status.stats.prims > 0, "{status:?}");
    assert!(mean < 0.5 && large * 200 < (SIZE.0 * SIZE.1) as usize, "RT frame differs from the DDA frame ({mean}, {large} pixels)");

    // The shadow pass matters (the stairs shade the floor) and the Off setting reaches it.
    rig.renderer.shadows = ShadowMode::Off;
    let rt_off = rig.draw(3);
    rig.renderer.render_mode = RenderMode::Standard;
    let dda_off = rig.draw(3);
    let (shadowed, _) = difference(&rt, &rt_off);
    let (off_mean, off_large) = difference(&dda_off, &rt_off);
    println!("shadows on vs off: mean {shadowed:.4}; rt off vs dda off: mean {off_mean:.4}, {off_large} pixels");
    assert!(shadowed > 0.2, "shadows should change the RT frame");
    assert!(off_mean < 0.5 && off_large * 200 < (SIZE.0 * SIZE.1) as usize, "unshadowed frames differ");
    rig.renderer.shadows = ShadowMode::Hard;
    rig.renderer.render_mode = RenderMode::Rt;
    rig.draw(3);

    // The timed passes ran: trace and shadow are separate compute passes, lighting is the world pass.
    rig.renderer.blocking_timer_readback = true;
    rig.renderer.set_profiling(true);
    for mode in [RenderMode::Dda, RenderMode::Rt] {
        rig.renderer.render_mode = mode;
        rig.draw(3);
        if let Some(times) = rig.renderer.read_pass_times(&rig.gpu.device) {
            println!("{mode:?} passes ms: trace {:.3}, shadows {:.3}, light {:.3}", times.rt_trace, times.rt_shadow, times.world);
            assert!(times.rt_trace > 0.0 && times.rt_shadow > 0.0 && times.world > 0.0, "{times:?}");
        }
    }
    rig.renderer.set_profiling(false);
    rig.renderer.render_mode = RenderMode::Rt;

    // After edits the mirror must follow: dig a trench through the stair block and compare again.
    let base = (rig.world.center() + Vec3::Y * (rig.world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
    for y in 0..14 {
        for z in 0..6 {
            rig.world.set(base + IVec3::new(2, y, z), vi_core::AIR);
        }
    }
    let rt = rig.draw(4);
    rig.renderer.render_mode = RenderMode::Standard;
    let dda = rig.draw(4);
    let (mean, large) = difference(&dda, &rt);
    println!("after edits: mean difference {mean:.4}/255, {large} pixels over 8/255");
    assert!(mean < 0.5 && large * 200 < (SIZE.0 * SIZE.1) as usize, "RT frame differs after edits ({mean}, {large} pixels)");

    // A new internal resolution reallocates the G-buffer and keeps drawing.
    rig.renderer.render_mode = RenderMode::Rt;
    let before = rig.draw(3);
    rig.renderer.render_scale = 0.5;
    rig.draw(3);
    assert!(rig.renderer.rt_status().active, "{:?}", rig.renderer.rt_status());
    rig.renderer.render_scale = 1.0;
    let after = rig.draw(3);
    assert_eq!(difference(&before, &after).1, 0, "the image changed after a resolution round trip");

    let self_test_ms = rig.renderer.rt_status().self_test_ms.unwrap();
    let mut second = VoxelRenderer::new_cached(
        &rig.gpu.device, &rig.gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb,
        &rig.world, rig.gpu.pipeline_cache.clone(),
    );
    second.set_focus(rig.camera.position);
    second.render_mode = RenderMode::Rt;
    assert!(second.wait_for_rt(
        &rig.gpu.device, &rig.gpu.queue, &mut rig.world, std::time::Duration::from_secs(10),
    ));
    assert_eq!(second.rt_status().self_test_ms, Some(self_test_ms));
}

#[test]
#[ignore = "requires a native GPU with Vulkan ray query"]
fn camera_inside_a_voxel_skips_the_world_in_every_mode() {
    let mut rig = Rig::new();
    let base = (rig.world.center() + Vec3::Y * (rig.world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
    let outside_camera = rig.camera;
    for mode in [RenderMode::Standard, RenderMode::Dda, RenderMode::Rt] {
        // The G-buffer paths start from outside; they only become active once the mirror is built.
        rig.camera = outside_camera;
        rig.renderer.set_world_visible(true);
        if mode == RenderMode::Standard {
            rig.renderer.render_mode = mode;
        } else {
            rig.draw_mode(mode);
        }
        // Inside the stair block, looking at its own faces.
        rig.camera.position = base.as_vec3() + Vec3::new(5.5, 0.5, 5.5);
        rig.camera.forward = Vec3::new(1.0, 0.3, 0.2).normalize();
        let inside = rig.draw(3);
        rig.renderer.set_world_visible(false);
        let no_world = rig.draw(3);
        let (mean, large) = difference(&inside, &no_world);
        println!("{mode:?}: inside the voxel vs no world: mean {mean:.4}, {large} pixels");
        assert_eq!(large, 0, "{mode:?} still traced the world from inside a voxel");
    }
    // Stepping out into the air brings the world back.
    rig.renderer.set_world_visible(true);
    rig.camera.position = base.as_vec3() + Vec3::new(-6.0, 4.0, -6.0);
    rig.camera.forward = Vec3::new(1.0, -0.2, 1.0).normalize();
    rig.renderer.render_mode = RenderMode::Standard;
    let outside = rig.draw(3);
    rig.renderer.set_world_visible(false);
    let no_world = rig.draw(3);
    assert!(difference(&outside, &no_world).1 > 100, "the world should be drawn from the air");
}

// Pure source test: separation is real, rather than only selection of a specialization
// constant in one native shader. In particular the DDA material module has no trace routine.
#[test]
fn software_dda_stages_have_independent_shader_ir() {
    let source = super::frame::dda_trace_source(0.2);
    for entry in ["dda_primary", "dda_sun", "dda_reflect"] {
        let selected = crate::shader_shake::shake_selected(&source, &[entry]);
        assert!(selected.contains(&format!("fn {entry}(")));
        assert!(!selected.contains("fn shade_hit_with_normal("));
        assert!(!selected.contains("enable wgpu_ray_query"));
        assert!(!selected.contains("acceleration_structure"));
        let module = naga::front::wgsl::parse_str(&selected).expect("parse software trace");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).expect("validate software trace");
    }
    let source = super::frame::dda_light_source(0.2);
    let selected = crate::shader_shake::shake_selected(&source, &["vs_fullscreen", "fs_world_dda"]);
    assert!(!selected.contains("fn trace("));
    assert!(!selected.contains("fn sun_shadow_setup("));
    assert!(!selected.contains("fn reflection_radiance("));
    assert!(selected.contains("fn shade_hit_with_normal("));
    let module = naga::front::wgsl::parse_str(&selected).expect("parse software light");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module).expect("validate software light");
}

#[test]
#[ignore = "requires a native GPU; run on a device created without ray query"]
fn software_dda_draws_without_ray_query_and_preserves_shadows() {
    let gpu = pollster::block_on(Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
    assert!(!gpu.ray_tracing);
    let mut rig = Rig::with_gpu(gpu);
    rig.renderer.render_mode = RenderMode::Dda;
    rig.renderer.blocking_timer_readback = true;
    rig.renderer.set_profiling(true);
    let lit = rig.draw_mode(RenderMode::Dda);
    assert!(rig.renderer.rt_status().active);
    assert!(lit.chunks_exact(4).any(|p| p[0] > 20 || p[1] > 20 || p[2] > 20));
    if let Some(times) = rig.renderer.read_pass_times(&rig.gpu.device) {
        assert!(times.rt_trace > 0.0 && times.rt_shadow > 0.0 && times.world > 0.0, "{times:?}");
    }
    rig.renderer.shadows = ShadowMode::Off;
    let off = rig.draw(3);
    assert!(difference(&lit, &off).0 > 0.2, "sun shadow pass did not alter the scene");
    rig.renderer.shadows = ShadowMode::Hard;
    rig.renderer.normals_debug = true;
    let normal = rig.draw(3);
    assert!(difference(&normal, &lit).0 > 0.2, "normal diagnostic did not alter the scene");
    rig.renderer.normals_debug = false;
    rig.renderer.render_mode = RenderMode::Standard;
    let standard = rig.draw(3);
    assert!(difference(&lit, &standard).0 < 0.5, "explicit and automatic software paths differ");
}
