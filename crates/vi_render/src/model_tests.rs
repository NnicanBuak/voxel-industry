use crate::{
    wgpu, Camera, GraphicsBackend, ModelAsset, ModelInstance, SceneParams, ShadowMode,
    VoxelRenderer,
};
use glam::{Mat4, Vec3};
use std::sync::Arc;

#[test]
#[ignore = "requires a native GPU; glTF textures, PBR, animation and world depth"]
fn gltf_pbr_gpu_regression() {
    let backend = if cfg!(target_os = "macos") { GraphicsBackend::Metal } else { GraphicsBackend::Vulkan };
    let gpu = pollster::block_on(crate::Gpu::new(backend.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(32);
    let mut renderer = VoxelRenderer::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &world,
    );
    renderer.fog_density = 0.0;
    renderer.shadows = ShadowMode::Off;
    renderer.wait_for_active_pipelines(&gpu.device);
    let size = 192;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("glTF regression"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let aim = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 12.0);
    let camera = Camera {
        position: aim + Vec3::new(5.0, 5.0, 15.0),
        forward: Vec3::new(-5.0, -5.0, -15.0).normalize(),
        up: Vec3::Y,
        fov_y: 55f32.to_radians(),
    };
    let scene = SceneParams {
        helmet_visible: false, flashlight: false,
        sun_dir: Vec3::new(0.2, 0.5, 1.0).normalize(),
        sun_intensity: 3.0, exposure: 1.0,
        sun_visibility: 1.0,
        earth_dir: Vec3::Z,
        earth_radius: 0.01,
        earth_rotation: 0.0,
        voxel_highlight: None, highlight: None,
        preview: None,
        show_flagged_chunks: false,
        time: 0.0,
        tick_alpha: 0.0,
    };
    let draw_scene = |renderer: &mut VoxelRenderer, world: &mut vi_world::VoxelWorld, scene: &SceneParams| {
        renderer.set_focus(camera.position);
        for _ in 0..4 {
            renderer.sync(&gpu.device, &gpu.queue, world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &target,
                (size, size),
                &camera,
                scene,
            );
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        crate::read_texture_rgba8(&gpu, &texture).unwrap()
    };
    let draw = |renderer: &mut VoxelRenderer, world: &mut vi_world::VoxelWorld| draw_scene(renderer, world, &scene);
    // Settle terrain feedback before comparing exact model-only changes.
    for _ in 0..16 { draw(&mut renderer, &mut world); }
    let baseline = draw(&mut renderer, &mut world);
    let asset = Arc::new(
        ModelAsset::from_slice(include_bytes!("../../../assets/models/animated_cube.glb")).unwrap(),
    );
    // Keep the red/blue texture boundary off the half-voxel lattice so its
    // quantization is observable independently of subtle solid-color grain.
    let transform = Mat4::from_translation(aim - Vec3::Y * 3.0 + Vec3::X * 0.21)
        * Mat4::from_scale(Vec3::splat(6.0));
    let mut instance = ModelInstance {
        asset,
        transform,
        animation: Some(0),
        time: 0.0,
        looping: false,
        shadow_only: false, layer: crate::ModelLayer::World, build: None, pose_tweak: None,
    };
    renderer
        .set_models(&gpu.device, &gpu.queue, &[instance.clone()])
        .unwrap();
    let start = draw(&mut renderer, &mut world);
    // Repeated input must preserve both placement and animation when the GPU state is reused.
    renderer.set_models(&gpu.device, &gpu.queue, &[instance.clone()]).unwrap();
    assert_eq!(draw(&mut renderer, &mut world), start, "cached model state changed the image");
    let difference = |a: &[u8], b: &[u8]| {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(&a, &b)| a.abs_diff(b) > 8))
            .count()
    };
    assert!(difference(&start, &baseline) > 500, "model not visible");
    renderer.model_texel_splatting = true;
    let splatted = draw(&mut renderer, &mut world);
    if let Some(dir) = std::env::var_os("VI_TEXEL_CAPTURE_DIR") {
        for (name, pixels) in [("original.png", &start), ("texels.png", &splatted)] {
            image::save_buffer(std::path::Path::new(&dir).join(name), pixels, size, size, image::ColorType::Rgba8).unwrap();
        }
    }
    assert!(difference(&splatted, &start) > 10, "surface sampling had no visible effect");
    for ((original, styled), background) in start.chunks_exact(4)
        .zip(splatted.chunks_exact(4)).zip(baseline.chunks_exact(4))
    {
        if original == background {
            assert_eq!(styled, background, "surface texels expanded the silhouette");
        } else if original[..3].iter().zip(background).any(|(&a, &b)| a.abs_diff(b) > 40) {
            assert_ne!(styled, background, "background visible through a model");
        }
    }
    assert!(difference(&splatted, &baseline) > 500, "splat model is not visible");
    renderer.model_texel_splatting = false;
    assert_eq!(draw(&mut renderer, &mut world), start, "disabling splats restores the original PBR mesh");
    assert!(
        start
            .chunks_exact(4)
            .any(|p| p[2] > p[0].saturating_add(20)),
        "blue texture texels missing"
    );
    assert!(
        start
            .chunks_exact(4)
            .any(|p| p[0] > p[2].saturating_add(20)),
        "red texture texels missing"
    );
    let draw_radius = renderer.object_draw_radius;
    renderer.object_draw_radius = 0.0;
    assert!(draw(&mut renderer, &mut world) == baseline, "distant glTF must be culled");
    renderer.object_draw_radius = draw_radius;
    assert_eq!(draw(&mut renderer, &mut world), start, "changing radius must restore PBR");

    renderer.wireframe = true;
    renderer.object_draw_radius = 0.0;
    let empty_wire = draw(&mut renderer, &mut world);
    renderer.object_draw_radius = draw_radius;
    let model_wire = draw(&mut renderer, &mut world);
    assert!(difference(&model_wire, &empty_wire) > 100, "glTF triangle edges missing in wireframe");
    assert!(model_wire.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]), "wireframe must be monochrome");
    renderer.wireframe = false;
    assert_eq!(draw(&mut renderer, &mut world), start, "wireframe must preserve PBR state");

    instance.time = 0.5;
    renderer
        .set_models(&gpu.device, &gpu.queue, &[instance.clone()])
        .unwrap();
    let animated = draw(&mut renderer, &mut world);
    assert!(
        difference(&start, &animated) > 500,
        "animation did not move geometry"
    );
    instance.time = 0.0;
    let text = include_str!("../../../assets/models/animated_cube.gltf");
    for (label, modified) in [
        (
            "metallic",
            text.replace("\"metallicFactor\": 0.8", "\"metallicFactor\": 0.0"),
        ),
        (
            "roughness",
            text.replace("\"roughnessFactor\": 0.7", "\"roughnessFactor\": 0.1"),
        ),
        ("normal", text.replace("\"scale\": 0.5", "\"scale\": 0.0")),
    ] {
        assert_ne!(text, modified);
        instance.asset = Arc::new(ModelAsset::from_slice(modified.as_bytes()).unwrap());
        renderer
            .set_models(&gpu.device, &gpu.queue, &[instance.clone()])
            .unwrap();
        let image = draw(&mut renderer, &mut world);
        assert!(
            difference(&start, &image) > 10,
            "{label} has no visible effect"
        );
    }
    // With no sun, both moving-light quality settings must illuminate a glTF model.
    instance.asset = Arc::new(ModelAsset::from_slice(text.as_bytes()).unwrap());
    renderer.set_models(&gpu.device, &gpu.queue, &[instance.clone()]).unwrap();
    let original_mode = renderer.dynamic_light;
    let mut dark = scene;
    dark.sun_intensity = 0.0;
    let model_pixels = start.chunks_exact(4).zip(baseline.chunks_exact(4))
        .map(|(a,b)| a[..3].iter().zip(&b[..3]).any(|(&a,&b)| a.abs_diff(b)>8))
        .collect::<Vec<_>>();
    for mode in [crate::DynamicLight::Low, crate::DynamicLight::High] {
        renderer.dynamic_light = mode;
        dark.flashlight = false;
        let off = draw_scene(&mut renderer, &mut world, &dark);
        dark.flashlight = true;
        let on = draw_scene(&mut renderer, &mut world, &dark);
        let brighter = on.chunks_exact(4).zip(off.chunks_exact(4)).zip(&model_pixels)
            .filter(|((a,b),mask)| **mask && a[..3].iter().zip(&b[..3]).any(|(&a,&b)| a > b.saturating_add(8))).count();
        assert!(brighter > 10, "flashlight did not illuminate model in {mode:?}");
    }
    renderer.dynamic_light = original_mode;
    // Mirrored nodes must preserve the same visible surface instead of being culled away.
    instance.asset = Arc::new(ModelAsset::from_slice(text.as_bytes()).unwrap());
    instance.transform = transform * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    renderer
        .set_models(&gpu.device, &gpu.queue, &[instance.clone()])
        .unwrap();
    let mirrored = draw(&mut renderer, &mut world);
    assert!(
        difference(&baseline, &mirrored) > 500,
        "mirrored model disappeared"
    );
    // Place it inside the opaque moon: world depth must hide every model fragment.
    renderer.set_models(&gpu.device, &gpu.queue, &[]).unwrap();
    let depth_reference = draw(&mut renderer, &mut world);
    instance.transform =
        Mat4::from_translation(world.center()) * Mat4::from_scale(Vec3::splat(0.1));
    renderer
        .set_models(&gpu.device, &gpu.queue, &[instance])
        .unwrap();
    let buried = draw(&mut renderer, &mut world);
    assert_eq!(
        difference(&depth_reference, &buried),
        0,
        "model drawn through terrain"
    );
    // Save the actually rendered image for visual inspection.
    let folder = std::env::var_os("VI_GLTF_CAPTURE_DIR").map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("voxel-industry/gltf-regression"));
    std::fs::create_dir_all(&folder).unwrap();
    image::save_buffer(
        folder.join("pbr.png"),
        &start,
        size,
        size,
        image::ColorType::Rgba8,
    )
    .unwrap();
    image::save_buffer(
        folder.join("animated.png"),
        &animated,
        size,
        size,
        image::ColorType::Rgba8,
    )
    .unwrap();
}

#[test]
fn meshes_following_picks_the_parts_skinned_to_the_given_bones() {
    let asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/human.glb")).unwrap();
    let hands: Vec<_> = ["hand.l", "hand.r", "forearm_stretch.l", "forearm_stretch.r", "arm_stretch.l", "arm_stretch.r"]
        .iter().map(|n| asset.node_index(n).unwrap()).collect();
    let arms = asset.meshes_following(&hands);
    let all = asset.mesh_nodes();
    assert!(!arms.is_empty() && arms.len() < all.len(), "{} of {} meshes", arms.len(), all.len());
    let head = asset.meshes_following(&[asset.node_index("head.x").unwrap()]);
    assert!(!head.is_empty() && head.iter().all(|n| !arms.contains(n)));
}

#[test]
fn hidden_meshes_do_not_change_the_pose() {
    let asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/human.glb")).unwrap();
    let clip = asset.animation_index("Anim_Run_Full");
    let plain = asset.pose_with(clip, 0.2, true, None);
    let tweak = crate::PoseTweak { hidden_meshes: asset.mesh_nodes(), ..Default::default() };
    assert_eq!(plain, asset.pose_with(clip, 0.2, true, Some(&tweak)));
}

/// CPU mirror of `build_level` / `build_above` in `model_build.wgsl`; keep the constants in step.
fn build_level(progress: f32, height: f32) -> f32 {
    if progress >= crate::BuildFx::SCAN_END { return 1e9; }
    (progress / crate::BuildFx::SCAN_END).clamp(0.0, 1.0).mul_add(height, 0.0).floor()
}

fn shader(name: &str) -> String {
    std::fs::read_to_string(format!("{}/src/shaders/{name}.wgsl", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn node_uniform_matches_the_wgsl_model_transform() {
    let source = shader("model_build").to_string();
    let module = naga::front::wgsl::parse_str(&source).expect("model_build parses");
    let node = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("ModelTransform")).expect("ModelTransform").1;
    let naga::TypeInner::Struct { span, .. } = node.inner else { panic!("struct") };
    assert_eq!(span as usize, std::mem::size_of::<crate::model_gpu::DrawUniform>());
    // The sun pass and the colour pass read the same struct.
    assert!(!shader("model").contains("struct ModelTransform") && !shader("model_shadow").contains("struct ShadowNode"));
}

#[test]
fn build_uniform_flags_only_buildings_under_construction() {
    let fx = crate::BuildFx { progress: 0.5, base: Vec3::new(1.0, 2.0, 3.0), up: Vec3::Y * 2.0, height: 12.0 };
    let [a, b] = fx.uniform();
    assert_eq!(a, [0.5, 12.0, 0.0, 1.0]);
    assert_eq!(b, [0.0, 1.0, 0.0, 2.0]);
    assert!(fx.uniform()[0][3] > 0.5, "flag set");
    // Finished models upload zeros, which the shader reads as "old path".
    assert_eq!(None::<crate::BuildFx>.map_or([[0.0f32; 4]; 2], |b| b.uniform()), [[0.0; 4]; 2]);
    let model = shader("model");
    assert!(model.contains("if (node.build.w > 0.5)"), "colour pass skips the effect without the flag");
}

#[test]
fn scan_plane_cuts_at_half_progress_in_whole_voxels() {
    let height = 20.0;
    let level = build_level(0.5, height);
    assert_eq!(level, (0.5 / 0.9 * height).floor());
    assert_eq!(level, 11.0);
    // Below the level is solid, at and above is hologram and casts no shadow.
    let above = |y: f32| y.floor() >= level;
    assert!(!above(10.99) && above(11.0) && above(19.5));
    // Steps are whole voxels: heights within one voxel agree.
    assert_eq!(above(11.1), above(11.9));
    // Level never decreases with progress and passes the roof before the flash.
    let mut last = -1.0;
    for i in 0..=100 {
        let l = build_level(i as f32 / 100.0 * 0.89, height);
        assert!(l >= last);
        last = l;
    }
    assert!(build_level(0.89, height) >= height - 1.0);
    assert!((0..20).all(|y| (y as f32) < build_level(0.95, height)), "nothing is hologram during the flash");
}

#[test]
fn shaders_cut_shadow_and_dither_with_the_same_plane() {
    let shadow = shader("model_shadow");
    assert!(shadow.contains("build_above(v.build_height, v.build_level)") && shadow.contains("discard"));
    let build = shader("model_build");
    assert!(build.contains("const BUILD_SCAN_END: f32 = 0.9;"), "SCAN_END mirrored");
    assert!(build.contains("BUILD_CYAN * 6.0"), "rim is HDR, above 1 for bloom");
    assert!(build.contains("build_dither(pixel, BUILD_DITHER_SEED)"), "dither, no alpha blending");
}
