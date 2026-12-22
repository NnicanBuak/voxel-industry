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

#[test]
#[ignore = "requires a native Vulkan GPU"]
fn smooth_shadow_fills_steps_and_keeps_a_soft_boundary() {
    let mut rig = Rig::new();
    rig.renderer.shadows = ShadowMode::Smooth;
    let rock = rig.world.materials().require("anorthosite").unwrap();
    for x in -18..18 {
        for z in -10..10 {
            let height = 6 + (z + 10) / 4;
            for y in 4..=height {
                rig.world.set(rig.base.as_ivec3() + IVec3::new(x, y, z), rock);
            }
        }
    }
    let camera = Camera {
        position: rig.base + Vec3::Y * 30.0,
        forward: -Vec3::Y, up: -Vec3::Z, fov_y: 55f32.to_radians(),
    };
    // Two adjacent model parts leave a subvoxel seam above several steps.
    let parts = [-2.0, 2.0].map(|x| {
        let mut part = rig.model(rig.base, Vec3::ONE);
        part.transform = Mat4::from_scale_rotation_translation(
            Vec3::new(3.875, 2.0, 16.0), Quat::IDENTITY, rig.base + Vec3::new(x, 17.0, 0.0),
        );
        part.shadow_only = true;
        part
    });
    rig.renderer.set_models(&rig.gpu.device, &rig.gpu.queue, &parts).unwrap();
    let image = rig.draw(&camera, Vec3::Y);
    let at = |x: usize, y: usize| image[4 * (y * W + x)];
    for y in 64..128 {
        for x in 112..144 {
            assert!(at(x, y) < 24, "gap at {x},{y}: {}", at(x, y));
        }
        let edge = (144..216).map(|x| at(x, y)).collect::<Vec<_>>();
        assert!(edge.iter().any(|&v| v > 230), "missing lit ground at {y}");
        assert!(edge.iter().any(|&v| (24..230).contains(&v)), "hard edge at {y}");
    }
}
