use super::*;
use crate::{
    Camera, Gpu, GraphicsBackend, ModelInstance, ModelLodPolicy, SceneParams, ShadowMode,
    VoxelRenderer,
};
use glam::Mat4;
use std::sync::Arc;
const SIZE: (u32, u32) = (512, 512);
struct Rig {
    gpu: Gpu,
    world: vi_world::VoxelWorld,
    renderer: VoxelRenderer,
    texture: wgpu::Texture,
    camera: Camera,
    scene: SceneParams,
    aim: Vec3,
}
impl Rig {
    fn new() -> Self {
        let gpu = pollster::block_on(Gpu::with_ray_tracing(
            GraphicsBackend::Vulkan.instance(),
            None,
        ))
        .unwrap();
        let world = vi_world::test_util::small_world(32);
        let aim = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0);
        let mut renderer = VoxelRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &world,
        );
        renderer.set_world_visible(false);
        renderer.model_shadows = true;
        renderer.fog_density = 0.0;
        renderer.object_draw_radius = 80.0;
        renderer.set_profiling(true);
        renderer.blocking_timer_readback = true;
        renderer.wait_for_active_pipelines(&gpu.device);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("impostor test output"),
            size: wgpu::Extent3d {
                width: SIZE.0,
                height: SIZE.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let offset = Vec3::new(0.0, 8.0, 28.0);
        let camera = Camera {
            position: aim + offset,
            forward: -offset.normalize(),
            up: Vec3::Y,
            fov_y: 55f32.to_radians(),
        };
        let scene = SceneParams {
            helmet_visible: false,
            flashlight: false,
            sun_dir: Vec3::new(0.6, 1.0, 0.4).normalize(),
            sun_intensity: 3.0, exposure: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.01,
            earth_rotation: 0.0,
            voxel_highlight: None, highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 0.0,
        };
        Self {
            gpu,
            world,
            renderer,
            texture,
            camera,
            scene,
            aim,
        }
    }
    fn draw(&mut self, models: &[ModelInstance], frames: u32) -> (Vec<u8>, crate::PassTimes) {
        self.renderer
            .set_models(&self.gpu.device, &self.gpu.queue, models)
            .unwrap();
        let target = self.texture.create_view(&Default::default());
        let mut times = crate::PassTimes::default();
        for _ in 0..frames {
            self.renderer.set_focus(self.camera.position);
            self.renderer
                .sync(&self.gpu.device, &self.gpu.queue, &mut self.world);
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            self.renderer.render(
                &self.gpu.device,
                &self.gpu.queue,
                &mut encoder,
                &target,
                SIZE,
                &self.camera,
                &self.scene,
            );
            self.gpu.queue.submit([encoder.finish()]);
            self.gpu
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            times = self
                .renderer
                .read_pass_times(&self.gpu.device)
                .unwrap_or_default();
        }
        (
            crate::read_texture_rgba8(&self.gpu, &self.texture).unwrap(),
            times,
        )
    }
    fn save(&self, name: &str, pixels: &[u8]) {
        if let Some(dir) = std::env::var_os("VI_IMPOSTOR_TEST_OUT") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            image::save_buffer(
                dir.join(format!("{name}.png")),
                pixels,
                SIZE.0,
                SIZE.1,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    }
}
fn asset(resolution: u32) -> Arc<ModelAsset> {
    let mut model =
        ModelAsset::from_slice(include_bytes!("../../../../assets/models/compressor.glb")).unwrap();
    let (data, _) = bake(&model, resolution, "cpu").unwrap();
    model.attach_impostor(&data.to_bytes().unwrap()).unwrap();
    Arc::new(model)
}
fn instance(asset: &Arc<ModelAsset>, center: Vec3, size: f32, id: u64) -> ModelInstance {
    let (min, max) = asset.bounds().unwrap();
    let scale = size / (max - min).max_element();
    ModelInstance {
        asset: asset.clone(),
        transform: Mat4::from_translation(center)
            * Mat4::from_scale(Vec3::splat(scale))
            * Mat4::from_translation(-(min + max) * 0.5),
        animation: None,
        time: 0.0,
        looping: false,
        shadow_only: false, layer: crate::ModelLayer::World,
        lod: ModelLodPolicy::Auto { id }, build: None, pose_tweak: None,
    }
}
fn changed(a: &[u8], b: &[u8]) -> usize {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(a, b)| a.abs_diff(*b) > 8))
        .count()
}

#[test]
#[ignore = "requires native GPU; LOD variants, depth, shadows, transforms and renderer modes"]
fn impostor_visual_regression() {
    let mut rig = Rig::new();
    let asset = asset(256);
    let model = instance(&asset, rig.aim, 5.0, 1);
    rig.renderer.shadows = ShadowMode::Off;
    let (empty, _) = rig.draw(&[], 2);
    rig.renderer.impostor_lod.enabled = false;
    let (mesh, _) = rig.draw(&[model.clone()], 2);
    rig.save("mesh", &mesh);
    assert!(changed(&mesh, &empty) > 500);
    rig.renderer.impostor_lod = ImpostorLodSettings {
        automatic: false,
        impostor_pixels: 1000.0,
        mesh_pixels: 2000.0,
        ..Default::default()
    };
    for quality in [
        ImpostorQuality::Low,
        ImpostorQuality::Medium,
        ImpostorQuality::High,
    ] {
        for geometry in [ImpostorGeometry::SinglePlane, ImpostorGeometry::TriPlanar] {
            rig.renderer.impostor_lod.quality = quality;
            rig.renderer.impostor_lod.geometry = geometry;
            let (image, _) = rig.draw(&[model.clone()], 2);
            rig.save(&format!("{quality:?}-{geometry:?}"), &image);
            let visible = changed(&image, &empty);
            println!(
                "{quality:?}/{geometry:?}: {visible} visible pixels, {} pixels differ from mesh",
                changed(&image, &mesh)
            );
            assert!(visible > 500, "impostor missing: {quality:?}/{geometry:?}");
            let stats = rig.renderer.frame_stats();
            assert_eq!(stats.impostors_drawn, 1);
            assert_eq!(stats.impostor_draw_calls, 1);
            assert_eq!(stats.model_draw_calls, 1);
        }
    }
    rig.renderer.impostor_lod.quality = ImpostorQuality::High;
    for angle in [0.0f32, 0.8, 1.6, 2.4, 3.2, 4.0, 4.8, 5.6] {
        let offset = Vec3::new(angle.sin() * 28.0, 8.0, angle.cos() * 28.0);
        rig.camera.position = rig.aim + offset;
        rig.camera.forward = -offset.normalize();
        let (bg, _) = rig.draw(&[], 1);
        let (image, _) = rig.draw(&[model.clone()], 1);
        assert!(
            changed(&bg, &image) > 200,
            "orbit silhouette disappeared at {angle}"
        );
        rig.save(&format!("orbit-{angle}"), &image);
    }
    // An independent receiver verifies that impostors do not cast sun shadows.
    let points = [
        [-12.0, -3.0, -12.0],
        [-12.0, -3.0, 12.0],
        [12.0, -3.0, 12.0],
        [-12.0, -3.0, -12.0],
        [12.0, -3.0, 12.0],
        [12.0, -3.0, -12.0],
    ];
    let ground = ModelInstance {
        asset: Arc::new(
            ModelAsset::colored_triangles(&points, &[[0.7, 0.7, 0.7, 1.0]; 6], false).unwrap(),
        ),
        transform: Mat4::from_translation(rig.aim),
        animation: None,
        time: 0.0,
        looping: false,
        shadow_only: false, layer: crate::ModelLayer::World,
        lod: ModelLodPolicy::MeshOnly, build: None, pose_tweak: None,
    };
    rig.renderer.shadows = ShadowMode::Off;
    let (unshadowed, _) = rig.draw(&[ground.clone(), model.clone()], 2);
    rig.renderer.shadows = ShadowMode::Voxel;
    let (far, _) = rig.draw(&[ground.clone(), model.clone()], 2);
    assert!(changed(&unshadowed, &far) < 5, "impostor must not cast a sun shadow");
    let (receiver, _) = rig.draw(&[ground.clone()], 2);
    let mut caster = model.clone();
    caster.shadow_only = true;
    rig.renderer.impostor_lod.enabled = false;
    let (near, _) = rig.draw(&[ground.clone(), caster.clone()], 2);
    rig.save("mesh-shadow", &near);
    assert!(
        changed(&receiver, &near) > 30,
        "control mesh must cast a shadow"
    );
    rig.renderer.impostor_lod.enabled = true;
    rig.save("impostor-shadow", &far);
    let px = projected_pixels(
        asset.impostor().unwrap().bounds_min,
        asset.impostor().unwrap().bounds_max,
        model.transform,
        &rig.camera,
        SIZE,
    );
    rig.renderer.impostor_lod = ImpostorLodSettings {
        automatic: false,
        impostor_pixels: px * 0.5,
        mesh_pixels: px * 1.5,
        hysteresis_pixels: 0.0,
        ..Default::default()
    };
    let (transition_shadow, _) = rig.draw(&[ground.clone(), caster], 2);
    assert!(
        changed(&receiver, &transition_shadow) > 30,
        "transition must preserve sun shadows"
    );
    rig.renderer.impostor_lod = ImpostorLodSettings {
        automatic: false,
        impostor_pixels: 1000.0,
        mesh_pixels: 2000.0,
        ..Default::default()
    };
    let models = [ground, model.clone()];
    // The isolated model scene has no resident voxel geometry; materialize a region for a live TLAS.
    let probe = rig.world.center().floor().as_ivec3();
    let material = rig.world.materials().require("machine_light").unwrap();
    assert!(rig.world.set(probe, material));
    rig.renderer.set_world_visible(true);
    rig.renderer.exact_voxels = true;
    rig.renderer.rt_build_budget = usize::MAX;
    for (name, mode, progressive) in [
        ("standard", crate::RenderMode::Standard, 1),
        ("cached", crate::RenderMode::Standard, 2),
        ("dda", crate::RenderMode::Dda, 1),
        ("rt", crate::RenderMode::Rt, 1),
    ] {
        rig.renderer.render_mode = mode;
        rig.renderer.progressive = progressive;
        if mode != crate::RenderMode::Standard {
            let started = std::time::Instant::now();
            while !rig.renderer.rt_status().active
                && started.elapsed() < std::time::Duration::from_secs(120)
            {
                rig.draw(&models, 1);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            println!("{name} status: {:?}", rig.renderer.rt_status());
            assert!(
                rig.renderer.rt_status().active,
                "{name} failed to activate: {:?}",
                rig.renderer.rt_status()
            );
        }
        let (image, _) = rig.draw(&models, 3);
        assert_eq!(rig.renderer.frame_stats().impostors_drawn, 1);
        if mode != crate::RenderMode::Standard {
            assert!(rig.renderer.rt_status().active, "{name} silently fell back");
        }
        rig.save(&format!("mode-{name}"), &image);
    }
    rig.renderer.set_world_visible(false);
    rig.renderer.render_mode = crate::RenderMode::Standard;
    rig.renderer.progressive = 1;
    let mut mirrored = model.clone();
    mirrored.transform *= Mat4::from_scale(Vec3::new(-1.0, 1.5, 0.7));
    rig.draw(&[mirrored], 2);
    let px = projected_pixels(
        asset.impostor().unwrap().bounds_min,
        asset.impostor().unwrap().bounds_max,
        model.transform,
        &rig.camera,
        SIZE,
    );
    rig.renderer.impostor_lod = ImpostorLodSettings {
        automatic: false,
        impostor_pixels: px * 0.5,
        mesh_pixels: px * 1.5,
        hysteresis_pixels: 0.0,
        ..Default::default()
    };
    let (transition, _) = rig.draw(&[model.clone()], 2);
    rig.save("transition", &transition);
    assert!(rig.renderer.frame_stats().model_draw_calls > 1);
    let mut second = model.clone();
    second.lod = ModelLodPolicy::Auto { id: 2 };
    second.transform = Mat4::from_translation(Vec3::X * 6.0) * second.transform;
    let (a, _) = rig.draw(&[model.clone(), second.clone()], 1);
    let (b, _) = rig.draw(&[second, model], 1);
    assert_eq!(a, b, "LOD state depends on instance order");
}

#[test]
#[ignore = "short native GPU render-only comparison, 100/1000 static instances"]
fn impostor_render_comparison() {
    let mut rig = Rig::new();
    let asset = asset(1024);
    rig.renderer.object_draw_radius = 512.0;
    rig.renderer.shadows = ShadowMode::Voxel;
    println!("adapter={:?}; offscreen 512x512; simulation stopped; no UI/vsync; atlas=1024; 5 warmup + 12 measured frames",rig.gpu.adapter.get_info());
    rig.camera.position = rig.aim + Vec3::new(0.0, 30.0, 220.0);
    rig.camera.forward = (rig.aim - rig.camera.position).normalize();
    for count in [100usize, 1000] {
        let columns = if count == 100 { 10 } else { 40 };
        let models: Vec<_> = (0..count)
            .map(|i| {
                instance(
                    &asset,
                    rig.aim
                        + Vec3::new(
                            (i % columns) as f32 * 5.0 - columns as f32 * 2.5,
                            (i / columns) as f32 * 5.0 - 60.0,
                            0.0,
                        ),
                    4.0,
                    i as u64,
                )
            })
            .collect();
        for enabled in [false, true] {
            rig.renderer.impostor_lod = ImpostorLodSettings {
                automatic: false,
                enabled,
                impostor_pixels: 1000.0,
                mesh_pixels: 2000.0,
                ..Default::default()
            };
            let (_, warmup) = rig.draw(&models, 1);
            println!(
                "count={count} impostors={enabled} shadow_update_gpu_ms={:.4}",
                warmup.model_shadows
            );
            rig.draw(&models, 4);
            let mut samples = Vec::new();
            let mut wall = Vec::new();
            let (mut model_ms, mut shadow_ms) = (0.0, 0.0);
            for _ in 0..12 {
                let start = std::time::Instant::now();
                let (_, time) = rig.draw(&models, 1);
                wall.push(start.elapsed().as_secs_f64() * 1000.0);
                samples.push(time.total());
                model_ms += time.models;
                shadow_ms += time.model_shadows;
            }
            samples.sort_by(f32::total_cmp);
            wall.sort_by(f64::total_cmp);
            let stats = rig.renderer.frame_stats();
            println!("count={count} impostors={enabled} actual={} skipped={} model_gpu_mean_ms={:.4} shadow_gpu_mean_ms={:.4} gpu_pass_sum_p50_ms={:.4} gpu_pass_sum_max_ms={:.4} host_render_submit_wait_readback_p50_ms={:.4} draws={} atlas_instance_bytes={}",stats.models_drawn,count as u32-stats.models_drawn,model_ms/12.0,shadow_ms/12.0,samples[6],samples[11],wall[6],stats.model_draw_calls,stats.impostor_gpu_bytes);
            assert_eq!(stats.models_drawn, count as u32);
            if enabled {
                assert_eq!(stats.impostor_draw_calls, 1);
            }
        }
    }
}

#[test]
#[ignore = "native GPU distance/FOV/resolution matrix and 192/256/384px comparisons"]
fn impostor_distance_quality_matrix() {
    let mut rig = Rig::new();
    rig.renderer.shadows = ShadowMode::Off;
    // Deliberately leave the legacy object radius at 8 metres.
    rig.renderer.object_draw_radius = 80.0;
    println!("adapter={:?}; voxel_size_m={}; offscreen 512x512; simulation stopped; no UI/vsync; one real model per scene; bake=1024",rig.gpu.adapter.get_info(),vi_core::units::WORLD_VOXEL_SIZE_M);
    for (name, bytes) in [
        (
            "compressor",
            include_bytes!("../../../../assets/models/compressor.glb").as_slice(),
        ),
        (
            "rocket",
            include_bytes!("../../../../assets/models/rocket.glb").as_slice(),
        ),
        (
            "launch_pad",
            include_bytes!("../../../../assets/models/launch_pad.glb").as_slice(),
        ),
    ] {
        let mut model = ModelAsset::from_slice(bytes).unwrap();
        let (data, _) = bake(&model, 1024, "cpu").unwrap();
        println!(
            "{name} metrics={:?} bytes={}",
            data.metrics,
            data.byte_size()
        );
        model.attach_impostor(&data.to_bytes().unwrap()).unwrap();
        let asset = Arc::new(model);
        let (min, max) = asset.bounds().unwrap();
        // GLB coordinates are metres, as in the game registry; preserve actual model size.
        let model = instance(
            &asset,
            rig.aim,
            (max - min).max_element() * vi_core::units::VOXELS_PER_METRE,
            1,
        );
        for distance in [10.0f32, 25.0, 50.0, 100.0, 250.0, 500.0] {
            for fov in [40.0f32, 75.0] {
                for scale in [0.5f32, 1.0] {
                    rig.camera.fov_y = fov.to_radians();
                    let offset = Vec3::new(0.35, 0.2, 1.0).normalize()
                        * distance
                        * vi_core::units::VOXELS_PER_METRE;
                    rig.camera.position = rig.aim + offset;
                    rig.camera.forward = -offset.normalize();
                    rig.renderer.render_scale = scale;
                    rig.renderer.impostor_lod = ImpostorLodSettings {
                        automatic: false,
                        impostor_pixels: 1e7,
                        mesh_pixels: 2e7,
                        ..Default::default()
                    };
                    let (bg, _) = rig.draw(&[], 1);
                    let (image, time) = rig.draw(&[model.clone()], 2);
                    let visible = changed(&bg, &image);
                    let internal = (
                        (SIZE.0 as f32 * scale) as u32,
                        (SIZE.1 as f32 * scale) as u32,
                    );
                    let pixels = projected_pixels(min, max, model.transform, &rig.camera, internal);
                    println!("{name} distance_m={distance} fov={fov} internal={internal:?} pixels={pixels:.3} visible={visible} model_gpu_ms={:.4} gpu_pass_sum_ms={:.4}",time.models,time.total());
                    assert_eq!(
                        rig.renderer.frame_stats().impostors_drawn,
                        u32::from(pixels.is_finite()),
                        "distance radius removed an impostor (or near-plane fallback failed)"
                    );
                    // Subpixel primitives need not cover a sample in every frame; no promise of nonzero coverage below two pixels.
                    if pixels >= 2.0 {
                        assert!(
                            visible > 0,
                            "{name} disappeared at {distance}m fov={fov} scale={scale}"
                        );
                    }
                    if scale == 1.0 && fov == 40.0 {
                        rig.save(&format!("distance-{name}-{distance}m"), &image);
                    }
                    rig.renderer.impostor_lod = ImpostorLodSettings {
                        early_transition: true,
                        ..Default::default()
                    };
                    let (auto, _) = rig.draw(&[model.clone()], 2);
                    if pixels >= 2.0 {
                        assert!(changed(&bg, &auto) > 0, "auto lost {name} at {distance}m");
                    }
                }
            }
        }
        rig.renderer.render_scale = 1.0;
        rig.camera.fov_y = 55f32.to_radians();
        let diameter = (max - min).length() * vi_core::units::VOXELS_PER_METRE;
        for threshold in [192.0f32, 256.0, 384.0] {
            let radius = diameter * 0.5;
            let depth =
                radius + radius * SIZE.1 as f32 / ((rig.camera.fov_y * 0.5).tan() * threshold);
            rig.camera.position = rig.aim + Vec3::Z * depth;
            rig.camera.forward = -Vec3::Z;
            for enabled in [false, true] {
                rig.renderer.impostor_lod = ImpostorLodSettings {
                    automatic: false,
                    enabled,
                    impostor_pixels: threshold + 1.0,
                    mesh_pixels: threshold * 1.5,
                    hysteresis_pixels: 0.0,
                    ..Default::default()
                };
                rig.draw(&[model.clone()], 3);
                let mut times = Vec::new();
                let mut wall = Vec::new();
                for _ in 0..5 {
                    let start = std::time::Instant::now();
                    let (_, t) = rig.draw(&[model.clone()], 1);
                    wall.push(start.elapsed().as_secs_f64() * 1000.0);
                    times.push(t.models);
                }
                times.sort_by(f32::total_cmp);
                wall.sort_by(f64::total_cmp);
                println!("comparison {name} threshold_px={threshold} impostor={enabled} warmup=3 measured=5 model_gpu_p50_ms={:.4} model_gpu_max_ms={:.4} host_render_submit_wait_readback_p50_ms={:.4}",times[2],times[4],wall[2]);
            }
        }
    }
}
