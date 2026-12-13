//! Bridge between Bevy's renderer and `vi_render::VoxelRenderer`.
//!
//! The voxel renderer keeps its own pipelines, HDR chain, TAA and tonemapping; Bevy supplies the
//! device, the window surface and the frame schedule. The renderer lives in the render world, is
//! fed from the main world during extraction and draws straight into the camera's output texture.

use std::sync::Mutex;

use bevy::app::{App, Plugin};
use bevy::core_pipeline::upscaling::upscaling;
use bevy::core_pipeline::{Core3d, Core3dSystems};
use bevy::ecs::prelude::*;
use bevy::ecs::world::World;
use bevy::log::{info, warn};
use bevy::render::camera::ExtractedCamera;
use bevy::render::renderer::{RenderAdapterInfo, RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::view::ViewTarget;
use bevy::render::{ExtractSchedule, MainWorld, RenderApp};
use vi_render::{
    Camera, DebrisBody, ModelInstance, ObjectInstance, RenderFrameStats, RtStatus, SceneParams, UploadStats, VacuumVortex,
    VortexSettings, VoxelRenderer,
};
use vi_world::VoxelWorld;

/// Deferred edit of the renderer's settings, run in the render world before the next sync.
pub type RendererCommand = Box<dyn FnOnce(&mut VoxelRenderer) + Send + Sync>;

/// Returns the voxel world of the main world, if it exists yet.
pub type WorldAccess = fn(&mut World) -> Option<&mut VoxelWorld>;

/// Draws the voxel world into every `Camera3d` view.
///
/// The main world must hold a [`VoxelFrame`] (inserted by the plugin) and the voxel world that
/// `world` reaches. Nothing is drawn until both the world and the surface format are known.
pub struct VoxelRenderPlugin {
    /// Where the voxel world lives; [`voxel_world_resource`] reads [`VoxelWorldRes`].
    pub world: WorldAccess,
    /// Keep the camera target available to egui before Bevy presents it.
    pub overlay: bool,
}

impl Default for VoxelRenderPlugin {
    fn default() -> Self {
        Self { world: voxel_world_resource, overlay: false }
    }
}

/// Voxel world as a main-world resource, for apps that do not keep it elsewhere.
#[derive(Resource)]
pub struct VoxelWorldRes(pub VoxelWorld);

/// [`WorldAccess`] for [`VoxelWorldRes`].
pub fn voxel_world_resource(world: &mut World) -> Option<&mut VoxelWorld> {
    world.get_resource_mut::<VoxelWorldRes>().map(|res| &mut res.into_inner().0)
}

/// Per-frame inputs of the voxel renderer; the main world fills it before extraction.
#[derive(Resource)]
pub struct VoxelFrame {
    pub camera: Camera,
    pub scene: SceneParams,
    /// Streaming focus, world voxels; the camera position when `None`.
    pub focus: Option<glam::Vec3>,
    /// Extra block-light emitters: position in world voxels and light level 0..=15.
    pub extra_lights: Vec<(glam::Vec3, u8)>,
    pub objects: Vec<ObjectInstance>,
    pub models: Vec<ModelInstance>,
    pub debris: Vec<DebrisBody>,
    pub vortices: Vec<VacuumVortex>,
    pub vortex_settings: VortexSettings,
    /// Settings edits for the renderer; drained on extraction, dropped while it does not exist.
    pub commands: Vec<RendererCommand>,
    /// Runs once on the renderer right after it is created.
    pub setup: Option<RendererCommand>,
}

impl Default for VoxelFrame {
    fn default() -> Self {
        Self {
            camera: Camera { position: glam::Vec3::ZERO, forward: glam::Vec3::NEG_Z, up: glam::Vec3::Y, fov_y: 70f32.to_radians() },
            scene: SceneParams {
                helmet_visible: false,
                flashlight: false,
                sun_dir: glam::Vec3::new(0.4, 0.8, 0.3).normalize(),
                sun_intensity: 1.2,
                exposure: 1.0,
                sun_visibility: 1.0,
                earth_dir: glam::Vec3::X,
                earth_radius: 0.0,
                earth_rotation: 0.0,
                highlight: None,
                voxel_highlight: None,
                preview: None,
                show_flagged_chunks: false,
                time: 0.0,
                tick_alpha: 0.0,
            },
            focus: None,
            extra_lights: Vec::new(),
            objects: Vec::new(),
            models: Vec::new(),
            debris: Vec::new(),
            vortices: Vec::new(),
            vortex_settings: VortexSettings::default(),
            commands: Vec::new(),
            setup: None,
        }
    }
}

/// Renderer state after the previous frame, copied to the main world on extraction.
#[derive(Resource, Default)]
pub struct VoxelRenderReport {
    /// The renderer exists (world and surface format were known).
    pub ready: bool,
    /// Frames drawn by the voxel renderer so far.
    pub frames_drawn: u64,
    /// Output size of the last drawn frame, physical pixels.
    pub size: (u32, u32),
    pub rt: Option<RtStatus>,
    pub frame: RenderFrameStats,
    pub upload: Option<UploadStats>,
    /// Pipelines are still compiling.
    pub preparing: bool,
}

/// Render-world side of the bridge.
#[derive(Resource)]
struct VoxelRenderState {
    overlay: bool,
    warming: Option<std::thread::JoinHandle<Option<std::sync::Arc<vi_render::ShaderCache>>>>,
    access: WorldAccess,
    // NOTE: the renderer holds mpsc receivers (`!Sync`); the mutex only supplies `Sync`, access
    // goes through `get_mut` and never blocks.
    renderer: Option<Mutex<VoxelRenderer>>,
    /// Output format seen by the draw system; the renderer is created for it on the next extract.
    format: Option<wgpu::TextureFormat>,
    camera: Camera,
    scene: SceneParams,
    frames_drawn: u64,
    size: (u32, u32),
}

impl Plugin for VoxelRenderPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<VoxelFrame>().init_resource::<VoxelRenderReport>();
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            warn!("VoxelRenderPlugin: no render app, the voxel world is not drawn");
            return;
        };
        let frame = VoxelFrame::default();
        render_app
            .insert_resource(VoxelRenderState {
                overlay: self.overlay,
                warming: None,
                access: self.world,
                renderer: None,
                format: None,
                camera: frame.camera,
                scene: frame.scene,
                frames_drawn: 0,
                size: (0, 0),
            })
            .add_systems(ExtractSchedule, extract_voxels);
        let draw = draw_voxels.after(Core3dSystems::PostProcess);
        if self.overlay {
            render_app.add_systems(Core3d, draw.before(bevy_egui::render::egui_pass).before(upscaling));
        } else {
            render_app.add_systems(Core3d, draw.after(upscaling));
        }
    }
}

/// Creates the renderer when possible, mirrors the world to the GPU and takes the frame inputs.
fn extract_voxels(
    mut main: ResMut<MainWorld>,
    mut state: ResMut<VoxelRenderState>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    adapter: Res<RenderAdapterInfo>,
) {
    let state = &mut *state;
    let device = device.wgpu_device();
    let queue: &wgpu::Queue = &queue;
    let access = state.access;
    main.resource_scope(|main: &mut World, mut frame: Mut<VoxelFrame>| {
        let Some(world) = access(main) else { return };
        if state.renderer.is_none() {
            let Some(format) = state.format else { return };
            let job = state.warming.get_or_insert_with(|| {
                let device = device.clone();
                let adapter = (**adapter).clone();
                std::thread::Builder::new().name("voxel-warmup".into()).stack_size(16 << 20).spawn(move || {
                    let cache = vi_render::ShaderCache::load(&device, &adapter);
                    if let Some(cache) = &cache {
                        cache.warm_base(&device, format);
                    }
                    cache
                }).expect("start shader warmup")
            });
            if !job.is_finished() { return; }
            let cache = state.warming.take().unwrap().join().expect("shader warmup failed");
            let mut renderer = VoxelRenderer::new_cached(device, queue, format, world, cache);
            if let Some(setup) = frame.setup.take() {
                setup(&mut renderer);
            }
            info!(
                "voxel renderer created: target {format:?}, tracer {:?}, ray query on device: {}",
                renderer.render_mode,
                device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            );
            state.renderer = Some(Mutex::new(renderer));
        }
        let Some(renderer) = state.renderer.as_mut().and_then(|r| r.get_mut().ok()) else { return };
        for command in frame.commands.drain(..) {
            command(renderer);
        }
        renderer.set_focus(frame.focus.unwrap_or(frame.camera.position));
        renderer.set_extra_lights(&frame.extra_lights);
        renderer.sync(device, queue, world);
        renderer.set_objects(device, queue, &frame.objects);
        renderer.set_debris(queue, &frame.debris);
        if let Err(error) = renderer.set_models(device, queue, &frame.models) {
            warn!("voxel renderer: models rejected: {error:#}");
        }
        renderer.set_vortices(frame.vortices.clone(), frame.vortex_settings);
        state.camera = frame.camera;
        state.scene = frame.scene;
    });
    let report = VoxelRenderReport {
        ready: state.renderer.is_some(),
        frames_drawn: state.frames_drawn,
        size: state.size,
        preparing: false,
        ..Default::default()
    };
    let report = match state.renderer.as_mut().and_then(|r| r.get_mut().ok()) {
        Some(renderer) => VoxelRenderReport {
            rt: Some(renderer.rt_status()),
            frame: renderer.frame_stats(),
            upload: Some(renderer.upload_stats()),
            preparing: renderer.preparing(),
            ..report
        },
        None => report,
    };
    main.insert_resource(report);
}

/// Draws the frame into the view's output texture (the window surface).
fn draw_voxels(
    view: ViewQuery<(&ViewTarget, &ExtractedCamera)>,
    mut state: ResMut<VoxelRenderState>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let (target, camera) = view.into_inner();
    let Some(size) = camera.physical_target_size else { return };
    let (out, format) = if state.overlay {
        (target.main_texture_view(), target.main_texture_format())
    } else {
        let (Some(out), Some(format)) = (target.out_texture(), target.out_texture_view_format()) else { return };
        (out, format)
    };
    let state = &mut *state;
    if state.format != Some(format) {
        if state.renderer.is_some() {
            // FIXME: recreate the renderer when the surface format changes (HDR output toggle).
            warn!("voxel renderer: output format changed to {format:?}; frame skipped");
            return;
        }
        state.format = Some(format);
    }
    let Some(renderer) = state.renderer.as_mut().and_then(|r| r.get_mut().ok()) else { return };
    renderer.render(device.wgpu_device(), &queue, ctx.command_encoder(), out, (size.x, size.y), &state.camera, &state.scene);
    state.frames_drawn += 1;
    state.size = (size.x, size.y);
}
