//! Numeric stability of the sun-shadow mask under tiny camera and sun motion (no image viewing).
//! A frame pair is compared pixel by pixel on the cast-shadow light channel; a change counts as
//! unexplained when no pixel in the 3x3 neighbourhood of either frame has a gradient that could
//! account for it (a fixed world function sampled at a shifted pixel grid only changes next to edges).
use crate::{wgpu, Camera, GraphicsBackend, ModelInstance, SceneParams, ShadowMode, VoxelRenderer};
use glam::{IVec3, Mat4, Quat, Vec3};
use std::sync::Arc;

const W: usize = 256;
const H: usize = 192;
/// Channel difference (0..255) that counts as a visible change.
const VISIBLE: i32 = 24;

/// Pairs of frames compared by [`Stability`].
struct Stability {
    changed: usize,
    unexplained: usize,
    edge: usize,
    largest_unexplained: i32,
    /// Largest single-pixel change, channel units (0..255).
    max_delta: i32,
}

fn compare(a: &[u8], b: &[u8]) -> Stability {
    let at = |img: &[u8], x: usize, y: usize| img[(y * W + x) * 4] as i32;
    let range = |img: &[u8], x: usize, y: usize| {
        let (mut lo, mut hi) = (255, 0);
        for yy in y.saturating_sub(1)..=(y + 1).min(H - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(W - 1) {
                let v = at(img, xx, yy);
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        hi - lo
    };
    let mut out = Stability { changed: 0, unexplained: 0, edge: 0, largest_unexplained: 0, max_delta: 0 };
    for y in 0..H {
        for x in 0..W {
            let (va, vb) = (at(a, x, y), at(b, x, y));
            let local = range(a, x, y).max(range(b, x, y));
            if local >= VISIBLE { out.edge += 1; }
            let delta = (va - vb).abs();
            out.max_delta = out.max_delta.max(delta);
            if delta >= VISIBLE {
                out.changed += 1;
                // Explained: the neighbourhood spans at least the change (an edge or gradient is here).
                if local < delta { out.unexplained += 1; out.largest_unexplained = out.largest_unexplained.max(delta); }
            }
        }
    }
    out
}

struct Rig {
    gpu: crate::Gpu,
    world: vi_world::VoxelWorld,
    renderer: VoxelRenderer,
    texture: wgpu::Texture,
    base: Vec3,
}

impl Rig {
    fn new() -> Self {
        let gpu = pollster::block_on(crate::Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let rock = world.materials().require("anorthosite").unwrap();
        let ground = world.generator().surface_radius(Vec3::Y);
        let base = (world.center() + Vec3::Y * ground).floor();
        // A wall and a stepped block on the regolith cast shadows over natural ground.
        let b = base.as_ivec3();
        for x in 0..14 { for y in -1..9 { for z in 0..2 { world.set(b + IVec3::new(x - 7, y, z - 12), rock); } } }
        for x in 0..5 { for y in 0..(5 - x) { for z in 0..5 { world.set(b + IVec3::new(x + 6, y, z + 4), rock); } } }
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world);
        renderer.fog_density = 0.0;
        renderer.object_draw_radius = 200.0;
        renderer.progressive = 1;
        renderer.normals_debug = true;
        renderer.light_debug = 3;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow stability"),
            size: wgpu::Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        Self { gpu, world, renderer, texture, base }
    }

    fn model(&self, at: Vec3, scale: Vec3) -> ModelInstance {
        ModelInstance {
            asset: Arc::new(crate::ModelAsset::from_slice(&crate::unit_box_glb([0.7, 0.7, 0.7], false)).unwrap()),
            transform: Mat4::from_scale_rotation_translation(scale, Quat::from_rotation_y(0.4), at),
            animation: None, time: 0.0, looping: false, shadow_only: false, layer: crate::ModelLayer::World,
            build: None, pose_tweak: None,
        }
    }

    fn draw(&mut self, camera: &Camera, sun: Vec3) -> Vec<u8> {
        let scene = SceneParams {
            helmet_visible: false, flashlight: false, sun_dir: sun.normalize(), sun_intensity: 1.0, exposure: 1.0,
            sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.01, earth_rotation: 0.0, voxel_highlight: None,
            highlight: None, preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 0.0,
        };
        let target = self.texture.create_view(&Default::default());
        self.renderer.set_focus(camera.position);
        for _ in 0..4 {
            self.renderer.sync(&self.gpu.device, &self.gpu.queue, &mut self.world);
            self.renderer.wait_for_active_pipelines(&self.gpu.device);
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            self.renderer.render(&self.gpu.device, &self.gpu.queue, &mut encoder, &target, (W as u32, H as u32), camera, &scene);
            self.gpu.queue.submit([encoder.finish()]);
            self.gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        crate::read_texture_rgba8(&self.gpu, &self.texture).unwrap()
    }
}

/// Runs the pair measurements for the current renderer settings and prints one line per case.
fn measure(rig: &mut Rig, label: &str) -> Vec<(String, Stability)> {
    let models = [rig.model(rig.base + Vec3::new(-14.0, 4.0, 2.0), Vec3::new(5.0, 8.0, 5.0)),
        rig.model(rig.base + Vec3::new(14.0, 3.0, -4.0), Vec3::new(4.0, 6.0, 4.0))];
    rig.renderer.set_models(&rig.gpu.device, &rig.gpu.queue, &models).unwrap();
    let eye = rig.base + Vec3::new(2.0, 9.0, 34.0);
    let aim = rig.base + Vec3::new(0.0, 1.0, -4.0);
    let forward = (aim - eye).normalize();
    let camera = |yaw_deg: f32| Camera {
        position: eye, forward: Quat::from_axis_angle(Vec3::Y, yaw_deg.to_radians()) * forward, up: Vec3::Y,
        fov_y: 55f32.to_radians(),
    };
    let sun = Vec3::new(0.55, 0.42, 0.35);
    let sun_turned = |deg: f32| Quat::from_axis_angle(Vec3::Y, deg.to_radians()) * sun;
    let reference = rig.draw(&camera(0.0), sun);
    let soft = reference.chunks_exact(4).filter(|p| (VISIBLE..255 - VISIBLE).contains(&(p[0] as i32))).count();
    println!("{label:>10} | reference frame: {soft} pixels with a partial shadow value");
    let mut out = Vec::new();
    let again = rig.draw(&camera(0.0), sun);
    out.push(("same frame".to_string(), compare(&reference, &again)));
    for deg in [0.05, 0.15, 0.25] {
        let image = rig.draw(&camera(deg), sun);
        out.push((format!("camera yaw {deg} deg"), compare(&reference, &image)));
    }
    for deg in [0.05, 0.15, 0.25] {
        let image = rig.draw(&camera(0.0), sun_turned(deg));
        out.push((format!("sun azimuth {deg} deg"), compare(&reference, &image)));
    }
    for (name, s) in &out {
        println!("{label:>10} | {name:<20} | changed {:5} unexplained {:5} edge px {:5} largest {:3} max delta {:3}", s.changed, s.unexplained, s.edge, s.largest_unexplained, s.max_delta);
    }
    out
}

#[test]
#[ignore = "requires a native GPU; shadow mask stability under tiny camera and sun motion"]
fn shadow_mask_is_stable_under_camera_and_sun_motion() {
    let mut rig = Rig::new();
    for (label, mode) in [("hard", ShadowMode::Hard), ("smooth", ShadowMode::Smooth)] {
        rig.renderer.shadows = mode;
        let results = measure(&mut rig, label);
        for (name, s) in &results {
            if name == "same frame" {
                assert_eq!(s.changed, 0, "{label}: identical inputs gave different masks");
            }
            if name.starts_with("camera") {
                // Every change must sit on an edge or gradient of the mask: no noise, no flicker.
                assert_eq!(s.unexplained, 0, "{label} {name}: {} pixels changed away from any edge", s.unexplained);
                assert!(s.changed <= s.edge, "{label} {name}: {} changes but only {} edge pixels", s.changed, s.edge);
            }
            if name.starts_with("sun") {
                assert_eq!(s.unexplained, 0, "{label} {name}: changes away from edges");
                if mode == ShadowMode::Smooth {
                    // Continuous: a small sun step never flips a pixel from lit to shadow.
                    assert!(s.max_delta <= 128, "{label} {name}: jump of {} channel units", s.max_delta);
                }
            }
        }
    }
}

/// The exact production stencil, with a synthetic stepped receiver and visibility
/// oracle. An empty adjacent column must not become a lit tap in a shadowed face.
#[test]
#[ignore = "requires Vulkan compute"]
fn smooth_shadow_preserves_covered_face_across_missing_receivers() {
    let gpu = pollster::block_on(crate::Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let world = include_str!("shaders/world.wgsl");
    let setup = world.split_once("struct ShadowSetup {").unwrap().1.split_once("fn terrain_sun_uses_shading_normal").unwrap().0;
    let stencil = world.split_once("fn shadow_stencil_shift(").unwrap().1.split_once("fn world_hit(").unwrap().0;
    let wgsl = format!(r#"
        struct Frame {{ params: vec4f }}
        var<private> frame: Frame;
        var<private> scenario: u32;
        struct ShadowSetup {{{setup}
        fn solid_at(p: vec3i) -> f32 {{
            // Cases 0/3/4: isolated top face on a step. Case 1: contiguous
            // receiver plane. Case 2: raised neighbour occupies that face.
            let base = p.y <= 0 && ((p.x == 0 && p.z == 0) || scenario == 1u || scenario == 2u || scenario >= 5u);
            let raised = scenario == 2u && p.y == 1 && (p.x != 0 || p.z != 0);
            return select(0.0, 1.0, base || raised);
        }}
        fn sun_shadow_surface_with_sky(surface: vec3f, start: vec3f, t: f32, margin: f32, sky: vec3f) -> f32 {{
            // The center is occluded; fake rays in neighbouring empty columns
            // pass above the occluder. On a real flat receiver these are genuine
            // silhouette samples, so the interpolation must remain partial.
            if (scenario >= 5u) {{ return select(0.0, 1.0, scenario == 6u); }}
            return select(0.0, 1.0, frame.params.w < 0.0 || start.x > 1.0 || start.z > 1.0);
        }}
        fn shadow_stencil_shift({stencil}
        @group(0) @binding(0) var<storage, read_write> samples: array<f32>;
        @compute @workgroup_size(1)
        fn probe(@builtin(global_invocation_id) id: vec3u) {{
            scenario = id.x;
            frame.params.w = select(1.0, select(0.0, -1.0, scenario == 4u), scenario == 3u || scenario == 4u);
            var s: ShadowSetup;
            s.needed = true;
            s.point = vec3f(0.99, 1.0, 0.99);
            s.surface = s.point + vec3f(0.0, 0.05, 0.0);
            s.start = vec3f(0.5, 1.05, 0.5);
            s.face = vec3f(0.0, 1.0, 0.0);
            samples[id.x] = sun_shadow_setup(s, 1.0);
        }}"#);
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("smooth-shadow receiver regression"), source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("smooth-shadow receiver regression"), layout: None, module: &module, entry_point: Some("probe"),
        compilation_options: Default::default(), cache: None,
    });
    let size = 7 * 4;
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
        pass.dispatch_workgroups(7, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let answers: Vec<f32> = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    assert_eq!(answers[0], 0.0, "missing lower tread must not leak light");
    assert!((answers[1] - (1.0 - 0.51 * 0.51)).abs() < 1e-5,
        "valid flat shadow edge must retain its bilinear blend: {:?}", answers);
    assert_eq!(answers[2], 0.0, "raised tread must not leak light");
    assert_eq!(answers[3], 0.0, "hard remains center ray");
    assert_eq!(answers[4], 1.0, "off bypasses cast shadow");
    assert_eq!(answers[5], 0.0, "fully covered plane has no interior holes");
    assert_eq!(answers[6], 1.0, "fully lit plane does not acquire a shadow");
}
