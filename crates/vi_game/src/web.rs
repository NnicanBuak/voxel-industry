//! Browser entry point: asynchronous WebGPU startup and inline simulation (no OS threads).
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use anyhow::{Context, Result};
use glam::Vec2;
use vi_core::{config::WorldConfig, MaterialRegistry};
use vi_physics::PlayerInput;
use vi_render::{wgpu, Gpu, VoxelRenderer};
use wasm_bindgen::{prelude::*, JsCast};
use web_time::Instant;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    platform::web::{EventLoopExtWebSys, WindowAttributesExtWebSys},
    window::{CursorGrabMode, Window, WindowId},
};

use crate::{
    game::{FrameInput, Game},
    graphics,
    hud::{self, HudState},
};

#[wasm_bindgen(inline_js = "
let dbPromise;
let writes = Promise.resolve();
function database() {
    if (!dbPromise) dbPromise = new Promise((resolve, reject) => {
        const request = indexedDB.open('voxel-industry', 1);
        request.onupgradeneeded = () => request.result.createObjectStore('saves');
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
        request.onblocked = () => reject(new Error('Save database is blocked by another tab'));
    });
    return dbPromise;
}
export async function load_world() {
    const db = await database();
    return new Promise((resolve, reject) => {
        const transaction = db.transaction('saves', 'readonly');
        const request = transaction.objectStore('saves').get('world');
        request.onsuccess = () => resolve(request.result ?? null);
        request.onerror = () => reject(request.error);
        transaction.onabort = () => reject(transaction.error);
    });
}
export function save_world(bytes) {
    const copy = bytes.slice();
    const write = writes.catch(() => {}).then(async () => {
        const db = await database();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction('saves', 'readwrite');
            transaction.objectStore('saves').put(copy, 'world');
            transaction.oncomplete = () => resolve();
            transaction.onerror = () => reject(transaction.error);
            transaction.onabort = () => reject(transaction.error);
        });
    });
    writes = write;
    return write;
}
")]
extern "C" {
    #[wasm_bindgen(catch)]
    async fn load_world() -> std::result::Result<JsValue, JsValue>;
    #[wasm_bindgen(catch)]
    async fn save_world(bytes: &[u8]) -> std::result::Result<JsValue, JsValue>;
}

pub fn report_error(message: &str) {
    log::error!("{message}");
    if let Some(status) = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.get_element_by_id("status"))
    {
        status.set_text_content(Some(message));
        let _ = status.remove_attribute("hidden");
        let _ = status.set_attribute("class", "error");
    }
}

pub async fn run() -> Result<()> {
    let browser = web_sys::window().context("browser window unavailable")?;
    let document = browser.document().context("document unavailable")?;
    let canvas = document
        .get_element_by_id("game")
        .context("game canvas missing")?
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .map_err(|_| anyhow::anyhow!("game must be a canvas"))?;
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let attributes = Window::default_attributes()
        .with_title("Voxel Industry")
        .with_canvas(Some(canvas.clone()))
        .with_inner_size(canvas_size(&canvas));
    // Created before awaiting the device: the browser must keep servicing its event loop.
    #[allow(deprecated)]
    let window = event_loop.create_window(attributes)?;
    let instance = Gpu::default_instance();
    let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))?;
    let gpu = Gpu::new(instance, Some(&surface)).await?;
    let caps = surface.get_capabilities(&gpu.adapter);
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| f.is_srgb())
        .or_else(|| caps.formats.first().copied())
        .context("no surface format")?;
    // Browser surfaces commonly expose only Unorm; opt into an sRGB texture view.
    let render_format = format.add_srgb_suffix();
    let size = window.inner_size();
    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: size.width.max(1),
        height: size.height.max(1),
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 1,
        alpha_mode: caps.alpha_modes[0],
        view_formats: if render_format == format {
            vec![]
        } else {
            vec![render_format]
        },
    };
    surface.configure(&gpu.device, &config);
    let materials = Arc::new(MaterialRegistry::from_ron_str(include_str!(
        "../../../assets/materials.ron"
    ))?);
    // Use the same world and production balance as a new native game.
    let world: WorldConfig = ron::from_str(include_str!("../../../assets/world.ron"))?;
    let mut game = Game::new(world, materials)?;
    game.graphics.render_scale = 0.75;
    game.graphics.dust = false;
    if let Some(settings) = load_graphics() { game.graphics = settings; }
    else if let Some(volume) = load_sound_volume() { game.graphics.sound_volume = volume; }
    let mut save_error = None;
    match load_world().await {
        Ok(value) if value.is_null() || value.is_undefined() => game.install_launch_site(),
        Ok(value) => {
            let bytes = js_sys::Uint8Array::new(&value).to_vec();
            match crate::save::decode(&bytes) {
                Ok((meta, state)) if meta.matches(&game.config) => game.apply_save(state),
                Ok(_) => { save_error = Some("Saved world does not match this game version".to_owned()); game.install_launch_site(); }
                Err(error) => { save_error = Some(format!("Could not read saved world: {error:#}")); game.install_launch_site(); }
            }
        }
        Err(error) => { save_error = Some(format!("Browser storage unavailable: {error:?}")); game.install_launch_site(); }
    }
    let mut renderer =
        VoxelRenderer::new_cached(&gpu.device, &gpu.queue, render_format, &game.world, None);
    renderer.set_world_visible(true);
    renderer.dust = game.graphics.dust;
    renderer.prepare_active_pipelines(&gpu.device);
    let egui_ctx = egui::Context::default();
    let egui_state = egui_winit::State::new(
        egui_ctx.clone(),
        egui_ctx.viewport_id(),
        &window,
        Some(window.scale_factor() as f32),
        None,
        Some(gpu.device.limits().max_texture_dimension_2d as usize),
    );
    let egui_renderer = egui_wgpu::Renderer::new(&gpu.device, render_format, None, 1, false);
    event_loop.spawn_app(WebApp {
        audio: crate::audio::SuitAudio::new(),
        window,
        canvas,
        surface,
        config,
        gpu,
        renderer,
        game,
        egui_ctx,
        egui_state,
        egui_renderer,
        hud: HudState::new(),
        keys: HashMap::new(),
        mouse: Vec2::ZERO,
        primary: false,
        secondary: false,
        grabbed: false,
        focused: true,
        show_debug: false,
        graphics_menu_open: false,
        page_ready: false,
        save_error,
        last_save: Instant::now(),
        last_frame: Instant::now(),
        frametimes: VecDeque::new(),
    });
    Ok(())
}

const SOUND_VOLUME_KEY: &str = "voxel-industry.sound-volume";
const GRAPHICS_KEY: &str = "voxel-industry.graphics";

fn load_graphics() -> Option<graphics::GraphicsSettings> {
    let value = web_sys::window()?.local_storage().ok()??.get_item(GRAPHICS_KEY).ok()??;
    ron::from_str(&value).ok()
}

fn save_graphics(settings: &graphics::GraphicsSettings) -> Result<()> {
    let text = ron::to_string(settings)?;
    let storage = web_sys::window().context("browser window unavailable")?.local_storage()
        .map_err(|error| anyhow::anyhow!("browser storage unavailable: {error:?}"))?
        .context("browser storage unavailable")?;
    storage.set_item(GRAPHICS_KEY, &text).map_err(|error| anyhow::anyhow!("saving settings: {error:?}"))
}

fn load_sound_volume() -> Option<f32> {
    let value = web_sys::window()?.local_storage().ok()??.get_item(SOUND_VOLUME_KEY).ok()??;
    let volume: f32 = value.parse().ok()?;
    (volume.is_finite() && (0.0..=1.0).contains(&volume)).then_some(volume)
}

fn canvas_size(canvas: &web_sys::HtmlCanvasElement) -> PhysicalSize<u32> {
    let ratio = web_sys::window().map_or(1.0, |w| w.device_pixel_ratio());
    PhysicalSize::new(
        (canvas.client_width() as f64 * ratio).max(1.0) as u32,
        (canvas.client_height() as f64 * ratio).max(1.0) as u32,
    )
}

struct WebApp {
    audio: Option<crate::audio::SuitAudio>,
    window: Window,
    canvas: web_sys::HtmlCanvasElement,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    renderer: VoxelRenderer,
    game: Game,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    hud: HudState,
    keys: HashMap<KeyCode, Instant>,
    mouse: Vec2,
    primary: bool,
    secondary: bool,
    grabbed: bool,
    focused: bool,
    show_debug: bool,
    graphics_menu_open: bool,
    page_ready: bool,
    save_error: Option<String>,
    last_save: Instant,
    last_frame: Instant,
    frametimes: VecDeque<f32>,
}

impl WebApp {
    fn save_game(&mut self) {
        if self.save_error.is_some() { return; }
        self.last_save = Instant::now();
        match self.game.browser_save() {
            Ok(bytes) => wasm_bindgen_futures::spawn_local(async move {
                if let Err(error) = save_world(&bytes).await {
                    report_error(&format!("Could not save world: {error:?}"));
                }
            }),
            Err(error) => report_error(&format!("Could not save world: {error:#}")),
        }
    }

    fn toggle_graphics_menu(&mut self) {
        self.graphics_menu_open = !self.graphics_menu_open;
        self.game.rocket_menu_open = false;
        self.release_input();
        if !self.graphics_menu_open { self.save_game(); }
        self.window.request_redraw();
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        if (self.config.width, self.config.height) != (size.width, size.height) {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.gpu.device, &self.config);
            self.window.request_redraw();
        }
    }

    fn sync_canvas_size(&mut self) {
        let size = canvas_size(&self.canvas);
        if self.window.inner_size() != size {
            let _ = self.window.request_inner_size(size);
        }
        self.resize(size);
    }

    fn release_input(&mut self) {
        self.keys.clear();
        self.primary = false;
        self.secondary = false;
        self.mouse = Vec2::ZERO;
        self.game.cancel_remove();
        self.grabbed = false;
        let _ = self.window.set_cursor_grab(CursorGrabMode::None);
        self.window.set_cursor_visible(true);
    }

    fn request_game_input(&mut self) {
        if !self.graphics_menu_open && !self.game.rocket_menu_open {
            let _ = self.window.set_cursor_grab(CursorGrabMode::Locked);
            if let Some(audio) = &mut self.audio { audio.unlock(); }
        }
    }

    fn key(&self, key: KeyCode) -> f32 {
        if self.keys.contains_key(&key) {
            1.0
        } else {
            0.0
        }
    }

    fn frame(&mut self) -> Result<()> {
        self.sync_canvas_size();
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.frametimes.push_back(dt * 1000.0);
        if self.frametimes.len() > 120 {
            self.frametimes.pop_front();
        }
        // Escape can release browser pointer lock without a winit keyboard event.
        let locked = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.pointer_lock_element())
            .is_some_and(|element| wasm_bindgen::JsValue::from(element) == wasm_bindgen::JsValue::from(self.canvas.clone()));
        if self.grabbed && !locked {
            self.release_input();
        } else if locked && !self.grabbed && !self.game.rocket_menu_open && !self.graphics_menu_open {
            self.grabbed = true;
            self.window.set_cursor_visible(false);
        }
        let playing = self.grabbed && !self.game.rocket_menu_open && !self.graphics_menu_open;
        let movement = if playing {
            PlayerInput {
                forward: self.key(KeyCode::KeyW) - self.key(KeyCode::KeyS),
                right: self.key(KeyCode::KeyD) - self.key(KeyCode::KeyA),
                up: self.key(KeyCode::Space) - self.key(KeyCode::ControlLeft),
                jump: self.keys.contains_key(&KeyCode::Space),
                sprint: self.keys.contains_key(&KeyCode::ShiftLeft),
                crouch: self.keys.contains_key(&KeyCode::ControlLeft) && !self.game.player.noclip,
                look: self.mouse * 0.0022,
            }
        } else {
            PlayerInput::default()
        };
        self.mouse = Vec2::ZERO;
        let age = |positive, negative| match (self.keys.get(&positive), self.keys.get(&negative)) {
            (Some(since), None) | (None, Some(since)) => now.duration_since(*since).as_secs_f32(),
            _ => f32::INFINITY,
        };
        let timing = crate::game::MovementTiming {
            forward: age(KeyCode::KeyW, KeyCode::KeyS),
            right: age(KeyCode::KeyD, KeyCode::KeyA),
            up: age(KeyCode::Space, KeyCode::ControlLeft),
            jump: self
                .keys
                .get(&KeyCode::Space)
                .map_or(f32::INFINITY, |since| {
                    now.duration_since(*since).as_secs_f32()
                }),
            sprint: age(KeyCode::ShiftLeft, KeyCode::ShiftRight),
            crouch: age(KeyCode::ControlLeft, KeyCode::ControlRight),
        };
        self.game.update(
            dt,
            &FrameInput {
                movement,
                movement_timing: Some(timing),
                primary: playing && self.primary,
                secondary: playing && self.secondary,
            },
        )?;
        if self.last_save.elapsed().as_secs() >= 60 { self.save_game(); }
        if let Some(audio) = &mut self.audio {
            let moving = playing && !self.game.player.noclip
                && (!self.game.player.grounded || self.game.player.walk_amount > 0.03);
            let active = self.focused && !self.game.paused;
            let signal = audio.update(active, moving, dt, self.game.graphics.sound_volume, &self.game, playing && self.primary, playing && self.secondary);
            self.hud.sound_captions.update(&self.game, &signal, moving, active, dt);
        }
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.gpu.device, &self.config);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.config.format.add_srgb_suffix()),
            ..Default::default()
        });
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        let renderer = &mut self.renderer;
        renderer.sync(&self.gpu.device, &self.gpu.queue, &mut self.game.world);
        renderer.set_objects(
            &self.gpu.device,
            &self.gpu.queue,
            &self.game.object_instances(),
        );
        if let Err(error) = renderer.set_models(&self.gpu.device, &self.gpu.queue, &self.game.model_instances()) {
            log::error!("glTF rendering: {error:#}");
            self.game.imported_models.clear();
        }
        renderer.render_scale = self.game.graphics.render_scale;
        renderer.progressive = self.game.graphics.progressive;
        renderer.gi = self.game.graphics.gi;
        renderer.shadows = self.game.graphics.shadows;
        renderer.raster_near = self.game.graphics.raster_near as f32;
        renderer.smooth_voxels = self.game.graphics.smooth_voxels;
        renderer.dust = self.game.graphics.dust;
        renderer.fog_density = self.game.graphics.fog_density;
        renderer.fog_color = self.game.graphics.fog_color;
        renderer.render(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &view,
            (self.config.width, self.config.height),
            &self.game.camera(),
            &self.game.scene_params(false),
        );
        let raw = self.egui_state.take_egui_input(&self.window);
        let mut actions = hud::HudActions::default();
        let mut close_graphics = false;
        let output = self.egui_ctx.run(raw, |ctx| {
            actions = hud::draw(
                ctx,
                &self.game,
                &mut self.hud,
                self.renderer.upload_stats(),
                self.grabbed,
                None,
                self.show_debug,
                &self.frametimes,
            );
            if self.graphics_menu_open {
                let previous = self.game.graphics;
                close_graphics = graphics::draw(ctx, &mut self.game.graphics, false);
                if self.game.graphics != previous {
                    if let Err(error) = save_graphics(&self.game.graphics) {
                        report_error(&format!("Could not save settings: {error:#}"));
                    }
                }
            }
        });
        self.egui_state
            .handle_platform_output(&self.window, output.platform_output);
        let primitives = self
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: output.pixels_per_point,
        };
        for (id, delta) in &output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
        }
        let extra = self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &primitives,
            &screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("web HUD"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer
                .render(&mut pass.forget_lifetime(), &primitives, &screen);
        }
        self.gpu
            .queue
            .submit(extra.into_iter().chain([encoder.finish()]));
        frame.present();
        if !self.page_ready {
            self.page_ready = true;
            if let Some(status) = web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id("status"))
            {
                status.set_text_content(None);
                let _ = status.set_attribute("hidden", "");
            }
            if let Some(error) = &self.save_error { report_error(error); }
        }
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        for index in actions.reward_toggles {
            self.game.queue_reward_toggle(index);
        }
        if actions.close_rocket_menu {
            self.game.rocket_menu_open = false;
            self.request_game_input();
        }
        if let Some(tool) = actions.select_tool {
            self.game.tools.select(tool);
        }
        if let Some(material) = actions.select_resource {
            self.game.tools.select_material(material);
        }
        if close_graphics {
            self.toggle_graphics_menu();
        }
        self.game.tools.message = None;
        Ok(())
    }
}

impl ApplicationHandler for WebApp {
    fn resumed(&mut self, _: &ActiveEventLoop) {}

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let response = self.egui_state.on_window_event(&self.window, &event);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(focused) => {
                self.focused = focused;
                if !focused {
                    if let Some(audio) = &mut self.audio { audio.pause(); }
                    self.release_input();
                    self.save_game();
                }
                self.last_frame = Instant::now();
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.resize(size);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Released {
                        self.keys.remove(&code);
                        if code == KeyCode::KeyF {
                            self.game.release_remove();
                        }
                    } else if !event.repeat {
                        if code == KeyCode::Backspace {
                            self.toggle_graphics_menu();
                        } else if !self.graphics_menu_open && (self.grabbed || !response.consumed) {
                            self.keys.insert(code, Instant::now());
                            match code {
                                KeyCode::KeyP => self.game.paused = !self.game.paused,
                                KeyCode::KeyF if self.game.tools.build_menu => {
                                    self.game.press_remove()
                                }
                                KeyCode::Tab => {
                                    self.game.tools.toggle_build_menu();
                                    if !self.game.tools.build_menu {
                                        self.game.cancel_remove();
                                    }
                                }
                                KeyCode::KeyX => self.game.tools.tool = crate::tools::Tool::Empty,
                                KeyCode::KeyG => self.game.tools.reset_rotation(),
                                KeyCode::F7 => self.game.player.noclip = !self.game.player.noclip,
                                KeyCode::KeyE => {
                                    if self.game.rocket_menu_open {
                                        self.game.rocket_menu_open = false;
                                        self.request_game_input();
                                    } else if self.game.pickup_reward() {
                                    } else if self.game.toggle_rocket_menu() {
                                        self.release_input();
                                    } else {
                                        let pitch = self.keys.contains_key(&KeyCode::AltLeft)
                                            || self.keys.contains_key(&KeyCode::AltRight);
                                        let axis = if pitch {
                                            vi_machines::RotateAxis::Pitch
                                        } else {
                                            vi_machines::RotateAxis::Yaw
                                        };
                                        let on_grid = self
                                            .game
                                            .build_plan()
                                            .is_some_and(|plan| plan.grid_aligned);
                                        self.game.tools.rotate(axis, 1.0, false, on_grid);
                                    }
                                }
                                KeyCode::F3 => self.show_debug = !self.show_debug,
                                KeyCode::F12
                                    if (self.keys.contains_key(&KeyCode::ControlLeft)
                                        || self.keys.contains_key(&KeyCode::ControlRight))
                                        && (self.keys.contains_key(&KeyCode::AltLeft)
                                            || self.keys.contains_key(&KeyCode::AltRight))
                                        && (self.keys.contains_key(&KeyCode::ShiftLeft)
                                            || self.keys.contains_key(&KeyCode::ShiftRight)) =>
                                {
                                    self.game.debug_grant_all_upgrades_and_buildings();
                                }
                                KeyCode::F1 => {
                                    self.game.graphics.player_model_visible =
                                        !self.game.graphics.player_model_visible;
                                    if let Err(error) = save_graphics(&self.game.graphics) {
                                        report_error(&format!("Could not save settings: {error:#}"));
                                    }
                                }
                                KeyCode::KeyR
                                | KeyCode::KeyQ
                                | KeyCode::ArrowLeft
                                | KeyCode::ArrowRight
                                | KeyCode::ArrowUp
                                | KeyCode::ArrowDown => {
                                    let fine = self.keys.contains_key(&KeyCode::AltLeft)
                                        || self.keys.contains_key(&KeyCode::AltRight);
                                    let (axis, direction, fine) = match code {
                                        KeyCode::ArrowLeft => {
                                            (vi_machines::RotateAxis::Yaw, 1.0, fine)
                                        }
                                        KeyCode::ArrowUp => {
                                            (vi_machines::RotateAxis::Pitch, -1.0, fine)
                                        }
                                        KeyCode::ArrowDown => {
                                            (vi_machines::RotateAxis::Pitch, 1.0, fine)
                                        }
                                        KeyCode::KeyQ => (
                                            if fine {
                                                vi_machines::RotateAxis::Pitch
                                            } else {
                                                vi_machines::RotateAxis::Yaw
                                            },
                                            -1.0,
                                            false,
                                        ),
                                        _ => (vi_machines::RotateAxis::Yaw, -1.0, fine),
                                    };
                                    let on_grid = self
                                        .game
                                        .build_plan()
                                        .is_some_and(|plan| plan.grid_aligned);
                                    self.game.tools.rotate(axis, direction, fine, on_grid);
                                }
                                code => {
                                    let digits = [
                                        KeyCode::Digit1,
                                        KeyCode::Digit2,
                                        KeyCode::Digit3,
                                        KeyCode::Digit4,
                                        KeyCode::Digit5,
                                        KeyCode::Digit6,
                                        KeyCode::Digit7,
                                        KeyCode::Digit8,
                                        KeyCode::Digit9,
                                        KeyCode::Digit0,
                                    ];
                                    if let Some(slot) = digits.iter().position(|&key| key == code) {
                                        self.game.tools.select_slot(slot);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                if !self.grabbed {
                    if pressed
                        && button == MouseButton::Left
                        && !self.graphics_menu_open
                        && !self.game.rocket_menu_open
                        && !self.egui_ctx.wants_pointer_input()
                    {
                        self.request_game_input();
                    }
                } else {
                    match button {
                        MouseButton::Left => {
                            self.primary = pressed;
                            if pressed {
                                self.game.press_primary();
                            }
                        }
                        MouseButton::Right => {
                            self.secondary = pressed;
                            if pressed {
                                self.game.press_secondary();
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } if self.grabbed => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                if amount != 0.0 {
                    let steps = if amount > 0.0 { -1 } else { 1 };
                    let ctrl = self.keys.contains_key(&KeyCode::ControlLeft)
                        || self.keys.contains_key(&KeyCode::ControlRight);
                    let alt = self.keys.contains_key(&KeyCode::AltLeft)
                        || self.keys.contains_key(&KeyCode::AltRight);
                    if ctrl && self.game.tools.build_menu {
                        let on_grid = self.game.build_plan().is_some_and(|plan| plan.grid_aligned);
                        self.game
                            .tools
                            .adjust_build(-steps, false, self.game.tilt_sign(), on_grid);
                    } else if alt && self.game.tools.pours() {
                        self.game.tools.cycle_resource(steps);
                    } else {
                        self.game.tools.cycle(steps);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.frame() {
                    report_error(&format!("{error:#}"));
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.grabbed {
                self.mouse += Vec2::new(delta.0 as f32, delta.1 as f32);
            }
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        self.sync_canvas_size();
        if self.focused {
            self.window.request_redraw();
        }
    }
}
