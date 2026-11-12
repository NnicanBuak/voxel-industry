//! Candidate references for the geometry-shadow experiment; never overwrite approved images.
use crate::{wgpu, Camera, GraphicsBackend, ModelAsset, ModelInstance, SceneParams, ShadowMode, VoxelRenderer};
use glam::{IVec3, Mat4, Vec3};
use std::sync::Arc;

#[test]
#[ignore = "requires a native GPU; tilted foundation hull self-shadow regression"]
fn foundation_models_do_not_shadow_their_own_voxel_hulls() {
    let gpu = pollster::block_on(crate::Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(32);
    let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 45.0)).floor();
    let rotation = glam::Quat::from_rotation_z(0.31);
    let normal = rotation * Vec3::Y;
    let half = Vec3::new(25.0, 5.0, 25.0);
    let top = base + normal * half.y;
    let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world);
    renderer.fog_density = 0.0;
    renderer.shadows = ShadowMode::Voxel;
    renderer.object_draw_radius = 200.0;
    renderer.wait_for_active_pipelines(&gpu.device);
    let receiver = ModelInstance {
        asset: Arc::new(ModelAsset::from_slice(&crate::unit_box_glb([0.7, 0.4, 0.1], false)).unwrap()),
        transform: Mat4::from_scale_rotation_translation(half * 2.0, rotation, base),
        animation: None, time: 0.0, looping: false, shadow_only: false, layer: crate::ModelLayer::World, lod: crate::ModelLodPolicy::MeshOnly, build: None, pose_tweak: None,
    };
    renderer.set_models(&gpu.device, &gpu.queue, &[receiver]).unwrap();
    let size = 192;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("foundation hull regression"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let position = top + rotation * Vec3::new(0.0, 65.0, 55.0);
    let camera = Camera { position, forward: (top - position).normalize(), up: normal, fov_y: 55f32.to_radians() };
    let scene = SceneParams {
        helmet_visible: false, flashlight: false,
        sun_dir: rotation * Vec3::new(1.0, 0.3, 0.0).normalize(), sun_intensity: 3.0, exposure: 1.0,
        sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.01, earth_rotation: 0.0,
        voxel_highlight: None, highlight: None, preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 0.0,
    };
    let draw = |renderer: &mut VoxelRenderer, world: &mut vi_world::VoxelWorld| {
        for _ in 0..4 {
            renderer.sync(&gpu.device, &gpu.queue, world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (size,size), &camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        crate::read_texture_rgba8(&gpu, &texture).unwrap()
    };
    let clear = draw(&mut renderer, &mut world);
    let hull = world.materials().require("machine_hull").unwrap();
    // Match machine hull voxelization: cell centres inside the rotated box.
    for z in -30..=30 { for y in -15..=15 { for x in -30..=30 {
        let cell = base.as_ivec3() + IVec3::new(x,y,z);
        let local = rotation.inverse() * (cell.as_vec3() + Vec3::splat(0.5) - base);
        if local.abs().cmple(half).all() { world.set(cell, hull); }
    }}}
    let with_hull = draw(&mut renderer, &mut world);
    // Sample the top face away from silhouette pixels; hulls must not change direct light.
    let sample = |image: &[u8], p: Vec3| {
        let view = Mat4::look_to_rh(Vec3::ZERO,camera.forward,camera.up);
        let clip = Mat4::perspective_infinite_reverse_rh(camera.fov_y,1.0,0.1) * view * (p-camera.position).extend(1.0);
        let ndc = clip.truncate()/clip.w;
        let x = ((ndc.x*0.5+0.5)*size as f32) as usize;
        let y = ((0.5-ndc.y*0.5)*size as f32) as usize;
        image[(y*size as usize+x)*4] as i32
    };
    let mut changed = 0;
    for x in -18..=18 { for z in -18..=18 {
        let p = top + rotation * Vec3::new(x as f32, 0.0, z as f32);
        if (sample(&clear,p)-sample(&with_hull,p)).abs() > 3 { changed += 1; }
    }}
    assert_eq!(changed, 0, "own voxel hull darkened {changed} top-face samples");
    // An independent voxel object above the deck must still cast a shadow.
    let opaque = world.materials().require("machine_light").unwrap();
    let caster = top + scene.sun_dir * 16.0;
    for x in -4..=4 { for y in -4..=4 { for z in -4..=4 {
        world.set(caster.floor().as_ivec3()+IVec3::new(x,y,z), opaque);
    }}}
    let occluded = draw(&mut renderer, &mut world);
    assert!(sample(&with_hull,top)-sample(&occluded,top)>20, "external voxel shadow disappeared");
    if let Some(dir) = std::env::var_os("VI_SHADOW_CANDIDATE_DIR") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name,image) in [("clear",clear),("hull",with_hull),("caster",occluded)] {
            image::save_buffer(dir.join(format!("foundation-{name}.png")),&image,size,size,image::ColorType::Rgba8).unwrap();
        }
    }
}

fn rectangle(out: &mut Vec<[f32; 3]>, x0: f32, x1: f32, z0: f32, z1: f32, y: f32) {
    out.extend([[x0,y,z0], [x0,y,z1], [x1,y,z1], [x0,y,z0], [x1,y,z1], [x1,y,z0]]);
}

fn mesh(points: &[[f32; 3]], at: Vec3) -> ModelInstance {
    ModelInstance { asset: Arc::new(ModelAsset::colored_triangles(points, &vec![[0.8,0.8,0.8,1.0]; points.len()], false).unwrap()),
        transform: Mat4::from_translation(at), animation: None, time: 0.0, looping: false, shadow_only: false, layer: crate::ModelLayer::World, lod: crate::ModelLodPolicy::MeshOnly, build: None, pose_tweak: None }
}

#[test]
#[ignore = "requires exclusive native GPU; candidate geometry shadows and apertures"]
fn model_geometry_shadows_follow_triangles_and_ignore_collision_hulls() {
    let gpu = pollster::block_on(crate::Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(32);
    let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 24.0)).floor();
    let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world);
    renderer.fog_density = 0.0;
    renderer.model_shadows = true;
    renderer.object_draw_radius = 80.0;
    renderer.shadows = ShadowMode::Voxel;
    renderer.wait_for_active_pipelines(&gpu.device);
    let size = 256;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("candidate geometry shadows"), size: wgpu::Extent3d { width:size, height:size, depth_or_array_layers:1 },
        mip_level_count:1, sample_count:1, dimension:wgpu::TextureDimension::D2,
        format:wgpu::TextureFormat::Rgba8UnormSrgb,
        usage:wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats:&[],
    });
    let target = texture.create_view(&Default::default());
    let aim = base + Vec3::new(-8.0, 0.0, 0.0);
    let camera = Camera { position:base + Vec3::new(-25.0,30.0,46.0),
        forward:(aim - base - Vec3::new(-25.0,30.0,46.0)).normalize(), up:Vec3::Y, fov_y:55f32.to_radians() };
    let scene = SceneParams { helmet_visible:false, flashlight:false, sun_dir:Vec3::new(1.0,1.0,0.0).normalize(),
        sun_intensity:3.0, exposure: 1.0, sun_visibility:0.0, earth_dir:Vec3::Z, earth_radius:0.01, earth_rotation:0.0,
        voxel_highlight:None,highlight:None, preview:None, show_flagged_chunks:false, time:0.0, tick_alpha:0.0 };
    let draw = |renderer: &mut VoxelRenderer, world: &mut vi_world::VoxelWorld, models: &[ModelInstance]| {
        renderer.set_models(&gpu.device, &gpu.queue, models).unwrap();
        renderer.set_focus(camera.position);
        for _ in 0..4 {
            renderer.sync(&gpu.device,&gpu.queue,world);
            let mut encoder=gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device,&gpu.queue,&mut encoder,&target,(size,size),&camera,&scene);
            gpu.queue.submit([encoder.finish()]); gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        crate::read_texture_rgba8(&gpu,&texture).unwrap()
    };
    let sample = |image: &[u8], p: Vec3| {
        let view = Mat4::look_to_rh(Vec3::ZERO,camera.forward,camera.up);
        let clip = Mat4::perspective_infinite_reverse_rh(camera.fov_y,1.0,0.1) * view * (p-camera.position).extend(1.0);
        let ndc=clip.truncate()/clip.w;
        let x=((ndc.x*0.5+0.5)*size as f32) as i32;
        let y=((0.5-ndc.y*0.5)*size as f32) as i32;
        let mut total=0.0;
        for dy in -1..=1 { for dx in -1..=1 {
            let i=(((y+dy) as u32*size+(x+dx) as u32)*4) as usize;
            total += (image[i] as f32+image[i+1] as f32+image[i+2] as f32)/3.0;
        }}
        total/9.0
    };
    let mut receiver_points=Vec::new(); rectangle(&mut receiver_points,-30.0,30.0,-24.0,24.0,0.0);
    let receiver=mesh(&receiver_points,base);
    let mut ring_points=Vec::new();
    rectangle(&mut ring_points,-6.0,-3.0,-6.0,6.0,12.0);
    rectangle(&mut ring_points,3.0,6.0,-6.0,6.0,12.0);
    rectangle(&mut ring_points,-3.0,3.0,-6.0,-3.0,12.0);
    rectangle(&mut ring_points,-3.0,3.0,3.0,6.0,12.0);
    let ring=mesh(&ring_points,base);
    // Terrain streaming must settle before exact shadow-only image comparisons.
    for _ in 0..16 { draw(&mut renderer,&mut world,&[receiver.clone()]); }
    let empty=draw(&mut renderer,&mut world,&[receiver.clone()]);
    let with_ring=draw(&mut renderer,&mut world,&[receiver.clone(),ring.clone()]);
    let hole=base+Vec3::new(-12.0,0.0,0.0);
    let rim=base+Vec3::new(-17.0,0.0,0.0);
    assert!((sample(&with_ring,hole)-sample(&empty,hole)).abs()<3.0,"triangle aperture became opaque");
    assert!(sample(&empty,rim)-sample(&with_ring,rim)>20.0,"glTF does not shadow glTF");
    let removed=draw(&mut renderer,&mut world,&[receiver.clone()]);
    assert!(empty==removed,"removed caster left a stale shadow");
    let mut moved=ring.clone(); moved.transform*=Mat4::from_translation(Vec3::new(12.0,0.0,0.0));
    let moved_image=draw(&mut renderer,&mut world,&[receiver.clone(),moved]);
    assert!((sample(&moved_image,rim)-sample(&empty,rim)).abs()<3.0,"moved caster left a stale shadow");

    // MASK textures retain their real apertures; changing map controls invalidates the depth cache.
    let mut panel_points=Vec::new(); rectangle(&mut panel_points,-6.0,6.0,-6.0,6.0,12.0);
    let mut panel=mesh(&panel_points,base);
    let asset=Arc::get_mut(&mut panel.asset).unwrap();
    asset.document=gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},"materials":[{"alphaMode":"MASK","alphaCutoff":0.5,"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":1,"baseColorTexture":{"index":0}}}],"textures":[{"source":0,"sampler":0}],"samplers":[{"magFilter":9728,"minFilter":9728,"wrapS":33071,"wrapT":33071}],"images":[{"uri":"synthetic-mask.png"}]}"#).unwrap().document;
    let mut pixels=vec![255;3*3*4]; pixels[(1*3+1)*4+3]=0;
    asset.images=vec![gltf::image::Data { pixels,format:gltf::image::Format::R8G8B8A8,width:3,height:3 }];
    for vertex in &mut asset.meshes[0][0].vertices {
        vertex.uv0=[(vertex.position[0]+6.0)/12.0,(vertex.position[2]+6.0)/12.0];
    }
    let masked=draw(&mut renderer,&mut world,&[receiver.clone(),panel.clone()]);
    assert!((sample(&masked,hole)-sample(&empty,hole)).abs()<3.0,"alpha-mask aperture became opaque");
    assert!(sample(&empty,rim)-sample(&masked,rim)>20.0,"alpha-mask solid rim lost its shadow");
    renderer.model_pbr.maps[0]=false;
    let unmasked=draw(&mut renderer,&mut world,&[receiver.clone(),panel.clone()]);
    assert!(sample(&empty,hole)-sample(&unmasked,hole)>20.0,"material switch left a stale masked depth map");
    renderer.model_pbr.maps[0]=true;
    let remasked=draw(&mut renderer,&mut world,&[receiver.clone(),panel.clone()]);
    assert_eq!(masked,remasked,"restored material controls did not restore the shadow");
    panel.transform*=Mat4::from_scale(Vec3::new(-1.0,1.0,1.0));
    let mirrored=draw(&mut renderer,&mut world,&[receiver.clone(),panel]);
    assert!((sample(&mirrored,hole)-sample(&empty,hole)).abs()<3.0,"mirrored mask aperture became opaque");
    assert!(sample(&empty,rim)-sample(&mirrored,rim)>20.0,"back-facing triangles stopped casting shadows");

    // A real imported node animation moves the shadow; revisiting a pose restores the depth cache.
    let mut animated=ModelInstance {
        asset:Arc::new(ModelAsset::from_slice(include_bytes!("../../../assets/models/animated_cube.glb")).unwrap()),
        transform:Mat4::from_translation(base+Vec3::Y*12.0)*Mat4::from_scale(Vec3::splat(8.0)),
        animation:Some(0),time:0.0,looping:false,shadow_only: false, layer: crate::ModelLayer::World, lod: crate::ModelLodPolicy::MeshOnly, build: None, pose_tweak: None,
    };
    let old_shadow=base+Vec3::new(-20.0,0.0,0.0);
    let animation_start=draw(&mut renderer,&mut world,&[receiver.clone(),animated.clone()]);
    assert!(sample(&empty,old_shadow)-sample(&animation_start,old_shadow)>20.0,"animated glTF has no initial shadow");
    animated.time=1.0;
    let animation_end=draw(&mut renderer,&mut world,&[receiver.clone(),animated.clone()]);
    assert!((sample(&empty,old_shadow)-sample(&animation_end,old_shadow)).abs()<3.0,"animated caster left a stale shadow");
    animated.time=0.0;
    let animation_revisited=draw(&mut renderer,&mut world,&[receiver.clone(),animated]);
    assert_eq!(animation_start,animation_revisited,"revisiting an animated pose changed its image");

    // Invisible machine collision hulls are still present in storage, but no longer cast geometry shadows.
    let hull=world.materials().require("machine_hull").unwrap();
    for x in 0..6 { for y in 10..14 { for z in -6..6 { world.set(base.as_ivec3()+IVec3::new(x,y,z),hull); }}}
    let hull_only=draw(&mut renderer,&mut world,&[receiver.clone()]);
    assert!((sample(&hull_only,hole)-sample(&empty,hole)).abs()<3.0,"invisible collision hull still casts a shadow");
    for x in 0..6 { for y in 10..14 { for z in -6..6 { world.set(base.as_ivec3()+IVec3::new(x,y,z),vi_core::AIR); }}}

    // Voxel caster -> glTF receiver remains exact world traversal.
    let opaque=world.materials().require("machine_light").unwrap();
    for x in -4..4 { for y in 10..14 { for z in -6..6 { world.set(base.as_ivec3()+IVec3::new(x,y,z),opaque); }}}
    let voxel_cast=draw(&mut renderer,&mut world,&[receiver.clone()]);
    assert!(sample(&empty,hole)-sample(&voxel_cast,hole)>20.0,"Voxel -> glTF shadow missing");
    for x in -4..4 { for y in 10..14 { for z in -6..6 { world.set(base.as_ivec3()+IVec3::new(x,y,z),vi_core::AIR); }}}

    // glTF caster -> manufactured voxel receiver.
    for x in -30..30 { for z in -24..24 { world.set(base.as_ivec3()+IVec3::new(x,-1,z),opaque); }}
    let voxel_empty=draw(&mut renderer,&mut world,&[]);
    let voxel_ring=draw(&mut renderer,&mut world,&[ring]);
    assert!(sample(&voxel_empty,rim)-sample(&voxel_ring,rim)>20.0,"glTF -> Voxel shadow missing");
    assert!((sample(&voxel_empty,hole)-sample(&voxel_ring,hole)).abs()<3.0,"voxel receiver lost triangle aperture");
    if let Some(dir)=std::env::var_os("VI_SHADOW_CANDIDATE_DIR") {
        let dir=std::path::PathBuf::from(dir); std::fs::create_dir_all(&dir).unwrap();
        for (name,image) in [("gltf-receiver-clear",empty),("gltf-receiver-ring",with_ring),("voxel-caster",voxel_cast),("voxel-receiver",voxel_ring)] {
            image::save_buffer(dir.join(format!("proposed-{name}.png")),&image,size,size,image::ColorType::Rgba8).unwrap();
        }
    }
}


#[test]
#[ignore = "requires exclusive native GPU; first-person foreground and shadow regression"]
fn viewmodel_overlays_world_and_receives_only_environment_shadows() {
    let gpu = pollster::block_on(crate::Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(32);
    let base = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 60.0);
    let make_renderer = |world: &vi_world::VoxelWorld| VoxelRenderer::new_cached(
        &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, world, gpu.pipeline_cache.clone(),
    );
    let mut renderer = make_renderer(&world);
    renderer.fog_density = 0.0;
    renderer.reflections = false;
    renderer.model_shadows = true;
    renderer.object_draw_radius = 80.0;
    renderer.shadows = ShadowMode::Voxel;
    renderer.wait_for_active_pipelines(&gpu.device);
    let size = 128;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("viewmodel regression"), size: wgpu::Extent3d { width:size, height:size, depth_or_array_layers:1 },
        mip_level_count:1, sample_count:1, dimension:wgpu::TextureDimension::D2,
        format:wgpu::TextureFormat::Rgba8UnormSrgb,
        usage:wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats:&[],
    });
    let target = texture.create_view(&Default::default());
    let camera = Camera { position:base + Vec3::new(0.0,20.0,20.0),
        forward:Vec3::new(0.0,-1.0,-1.0).normalize(), up:Vec3::Y, fov_y:55f32.to_radians() };
    let scene = SceneParams { helmet_visible:false, flashlight:false, sun_dir:Vec3::new(1.0,1.0,0.0).normalize(),
        sun_intensity:3.0, exposure: 1.0, sun_visibility:0.0, earth_dir:Vec3::Z, earth_radius:0.01, earth_rotation:0.0,
        voxel_highlight:None,highlight:None, preview:None, show_flagged_chunks:false, time:0.0, tick_alpha:0.0 };
    let draw = |renderer: &mut VoxelRenderer, world: &mut vi_world::VoxelWorld, models: &[ModelInstance]| {
        renderer.set_models(&gpu.device, &gpu.queue, models).unwrap();
        renderer.set_focus(camera.position);
        for _ in 0..4 {
            renderer.sync(&gpu.device,&gpu.queue,world);
            let mut encoder=gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device,&gpu.queue,&mut encoder,&target,(size,size),&camera,&scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        crate::read_texture_rgba8(&gpu,&texture).unwrap()
    };
    let sample = |image: &[u8]| {
        let mut total = 0.0;
        for y in size/2-2..size/2+2 { for x in size/2-2..size/2+2 {
            let i = ((y*size+x)*4) as usize;
            total += (image[i] as f32+image[i+1] as f32+image[i+2] as f32)/3.0;
        }}
        total/16.0
    };
    let mut points=Vec::new(); rectangle(&mut points,-8.0,8.0,-8.0,8.0,0.0);
    let mut receiver=mesh(&points,base);
    let mut caster=mesh(&points,base+Vec3::new(12.0,12.0,0.0));
    caster.shadow_only=true;
    caster.layer=crate::ModelLayer::Player;
    // Settle streaming before comparisons.
    for _ in 0..4 { draw(&mut renderer,&mut world,&[receiver.clone()]); }
    let clear=sample(&draw(&mut renderer,&mut world,&[receiver.clone()]));
    let world_shadow=sample(&draw(&mut renderer,&mut world,&[receiver.clone(),caster.clone()]));
    assert!(clear-world_shadow>20.0,"player must still shadow world: {clear} / {world_shadow}");
    receiver.layer=crate::ModelLayer::Viewmodel;
    let player=sample(&draw(&mut renderer,&mut world,&[receiver.clone(),caster.clone()]));
    assert!((clear-player).abs()<3.0,"player shadow reached viewmodel: {clear} / {player}");
    caster.layer=crate::ModelLayer::World;
    let environment=sample(&draw(&mut renderer,&mut world,&[receiver.clone(),caster]));
    assert!(clear-environment>20.0,"environment model shadow missing: {clear} / {environment}");
    // A world surface closer to the camera must not cover the tool.
    let mut blocker_points=Vec::new(); rectangle(&mut blocker_points,-4.0,4.0,-4.0,4.0,0.0);
    let mut blocker=mesh(&blocker_points,base+Vec3::new(0.0,8.0,8.0));
    blocker.asset=Arc::new(ModelAsset::colored_triangles(&blocker_points,
        &vec![[0.8,0.05,0.05,1.0];blocker_points.len()],true).unwrap());
    let overlay=sample(&draw(&mut renderer,&mut world,&[receiver.clone(),blocker.clone()]));
    assert!((clear-overlay).abs()<3.0,"world depth covered foreground: {clear} / {overlay}");
    receiver.layer=crate::ModelLayer::World;
    let covered=sample(&draw(&mut renderer,&mut world,&[receiver.clone(),blocker]));
    assert!((clear-covered).abs()>3.0,"occlusion fixture must cover world receiver");
    receiver.layer=crate::ModelLayer::Viewmodel;
    let opaque=world.materials().require("machine_light").unwrap();
    let center=(base+Vec3::new(12.0,12.0,0.0)).floor().as_ivec3();
    for x in -4..=4 { for y in -4..=4 { for z in -4..=4 {
        world.set(center+IVec3::new(x,y,z),opaque);
    }}}
    let voxel = sample(&draw(&mut renderer, &mut world, std::slice::from_ref(&receiver)));
    assert!(clear-voxel>20.0,"voxel environment shadow missing: {clear} / {voxel}");

    // The same smooth dielectric is below the Low reflection threshold at the centre
    // of the plate and above the High threshold. Put a lit surface in the mirror ray.
    renderer.shadows = ShadowMode::Off;
    renderer.model_pbr.roughness_override = Some(0.15);
    receiver.layer = crate::ModelLayer::World;
    let glow = world.materials().require("glow").unwrap();
    let mirror_target = (base + Vec3::new(0.0, 12.0, -12.0)).floor().as_ivec3();
    for z in -4..=4 {
        for x in -4..=4 {
            world.set(mirror_target + IVec3::new(x, 0, z), glow);
        }
    }
    let models = std::slice::from_ref(&receiver);
    let off = sample(&draw(&mut renderer, &mut world, models));
    renderer.reflections = true;
    renderer.reflection_quality = crate::LightingQuality::Low;
    let low = sample(&draw(&mut renderer, &mut world, models));
    renderer.reflection_quality = crate::LightingQuality::High;
    let high = sample(&draw(&mut renderer, &mut world, models));
    assert_eq!(off, low, "low quality should skip the faint reflection");
    assert!(high > low, "high quality should draw the reflection: {high} / {low}");

    let mut second = make_renderer(&world);
    second.fog_density = renderer.fog_density;
    second.shadows = renderer.shadows;
    second.object_draw_radius = renderer.object_draw_radius;
    second.model_pbr = renderer.model_pbr;
    second.reflections = true;
    second.reflection_quality = renderer.reflection_quality;
    second.wait_for_active_pipelines(&gpu.device);
    let reused = sample(&draw(&mut second, &mut world, models));
    assert_eq!(high, reused, "registered pipelines must work with a second renderer's bind groups");
}

#[test]
#[ignore = "requires exclusive native GPU; player body must not shadow itself"]
fn player_layer_models_ignore_their_own_shadow_casters() {
    let gpu = pollster::block_on(crate::Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(32);
    let base = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 60.0);
    let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
    renderer.fog_density = 0.0;
    renderer.reflections = false;
    renderer.model_shadows = true;
    renderer.object_draw_radius = 80.0;
    renderer.shadows = ShadowMode::Voxel;
    renderer.wait_for_active_pipelines(&gpu.device);
    let size = 128;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("player self shadow"), size: wgpu::Extent3d { width:size, height:size, depth_or_array_layers:1 },
        mip_level_count:1, sample_count:1, dimension:wgpu::TextureDimension::D2,
        format:wgpu::TextureFormat::Rgba8UnormSrgb,
        usage:wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats:&[],
    });
    let target = texture.create_view(&Default::default());
    let camera = Camera { position:base + Vec3::new(0.0,20.0,20.0),
        forward:Vec3::new(0.0,-1.0,-1.0).normalize(), up:Vec3::Y, fov_y:55f32.to_radians() };
    let scene = SceneParams { helmet_visible:false, flashlight:false, sun_dir:Vec3::new(1.0,1.0,0.0).normalize(),
        sun_intensity:3.0, exposure: 1.0, sun_visibility:0.0, earth_dir:Vec3::Z, earth_radius:0.01, earth_rotation:0.0,
        voxel_highlight:None,highlight:None, preview:None, show_flagged_chunks:false, time:0.0, tick_alpha:0.0 };
    let mut points=Vec::new(); rectangle(&mut points,-8.0,8.0,-8.0,8.0,0.0);
    let mut receiver=mesh(&points,base);
    receiver.layer=crate::ModelLayer::Player;
    // Same sun-facing offset as the viewmodel fixture: the caster's shadow lands on the receiver centre.
    let caster=mesh(&points,base+Vec3::new(12.0,12.0,0.0));
    for size_px in [1024u32,2048,4096] {
        for pixelated in [false,true] {
            renderer.object_shadow_map_size=size_px;
            renderer.voxel_object_shadows=pixelated;
            let mut draw = |world: &mut vi_world::VoxelWorld, models: &[ModelInstance]| {
                renderer.set_models(&gpu.device, &gpu.queue, models).unwrap();
                renderer.set_focus(camera.position);
                for _ in 0..4 {
                    renderer.sync(&gpu.device,&gpu.queue,world);
                    let mut encoder=gpu.device.create_command_encoder(&Default::default());
                    renderer.render(&gpu.device,&gpu.queue,&mut encoder,&target,(size,size),&camera,&scene);
                    gpu.queue.submit([encoder.finish()]);
                    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                }
                let image=crate::read_texture_rgba8(&gpu,&texture).unwrap();
                let mut total=0.0;
                for y in size/2-2..size/2+2 { for x in size/2-2..size/2+2 {
                    let i=((y*size+x)*4) as usize;
                    total+=(image[i] as f32+image[i+1] as f32+image[i+2] as f32)/3.0;
                }}
                total/16.0
            };
            for _ in 0..4 { draw(&mut world,&[receiver.clone()]); }
            let clear=draw(&mut world,&[receiver.clone()]);
            let mut own=caster.clone(); own.layer=crate::ModelLayer::Player;
            let own_shadow=draw(&mut world,&[receiver.clone(),own.clone()]);
            assert!((clear-own_shadow).abs()<3.0,"player self-shadow at {size_px} pixelated={pixelated}: {clear} / {own_shadow}");
            let foreign=draw(&mut world,&[receiver.clone(),caster.clone()]);
            assert!(clear-foreign>20.0,"foreign shadow lost at {size_px} pixelated={pixelated}: {clear} / {foreign}");
            // The player still shadows the world.
            let mut world_receiver=receiver.clone(); world_receiver.layer=crate::ModelLayer::World;
            let world_clear=draw(&mut world,&[world_receiver.clone()]);
            let on_world=draw(&mut world,&[world_receiver,own]);
            assert!(world_clear-on_world>20.0,"player shadow on world lost at {size_px} pixelated={pixelated}: {world_clear} / {on_world}");
        }
    }
}
