use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use glam::{Vec2, Vec3};
use vi_machines::RotateAxis;
use vi_physics::PlayerInput;
use vi_render::{wgpu, Camera, GraphicsBackend, Gpu, SceneParams, StartupPreview, VoxelRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::monitor::MonitorHandle;
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

use crate::background;
use crate::game::{FrameInput, Game, MovementTiming};
use crate::graphics::{self, GraphicsSettings};
use crate::hud::{self, HudState};
use crate::profiling::{FrameCpu, FrameSample, PerfCollector, PerfSnapshot, ProfilingMode};
use crate::save::AutoSaver;
use crate::tools::Tool;
use crate::worldgen::WorldGenPanel;

/// Mouse look sensitivity, radians per pixel.
/// Fixed seed of the effect generator; effects are cosmetic but replay deterministically.
const VFX_SEED: u64 = 0x5EED_0FF5;
const MOUSE_SENSITIVITY: f32 = 0.0022;
/// Poll GPU completion without blocking the window's input queue.
const GPU_POLL_INTERVAL: Duration = Duration::from_millis(1);
/// How often an unfocused window checks on a moon still being generated.
const BACKGROUND_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Keep the simulation responsive while rendering only one background frame per second.
const BACKGROUND_SIMULATION_INTERVAL: Duration = Duration::from_millis(16);
const BACKGROUND_RENDER_INTERVAL: Duration = Duration::from_secs(1);
const FRAMETIME_HISTORY: usize = 120;

/// Scene diagnostics are independent of the F3 statistics window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DebugView {
    #[default]
    Normal,
    ActiveChunks,
    SurfaceGrid,
    Normals,
    Wireframe,
    RayTraversal,
    #[cfg(any(debug_assertions, test))]
    TraversalTree,
    #[cfg(any(debug_assertions, test))]
    Residency,
    Hvic,
    LightSun,
    LightSky,
    LightCastShadow,
    LightAo,
    LightAmbient,
}

impl DebugView {
    fn name(self) -> &'static str {
        match self {
            Self::Normal => "default",
            Self::ActiveChunks => "Active Chunks",
            Self::SurfaceGrid => "Surface Grid",
            Self::Normals => "Normals",
            Self::Wireframe => "Wireframe",
            Self::RayTraversal => "Ray Traversal Cost",
            #[cfg(any(debug_assertions, test))]
            Self::TraversalTree => "Traversal Tree",
            #[cfg(any(debug_assertions, test))]
            Self::Residency => "Residency",
            Self::Hvic => "HVIC",
            Self::LightSun => "Light: Sun Diffuse",
            Self::LightSky => "Light: Sky Visibility",
            Self::LightCastShadow => "Light: Cast Shadow",
            Self::LightAo => "Light: AO",
            Self::LightAmbient => "Light: Sky Ambient",
        }
    }

    /// Light channel shown by the view (1..5), 0 for every other view.
    fn light_channel(self) -> u32 {
        match self {
            Self::LightSun => 1,
            Self::LightSky => 2,
            Self::LightCastShadow => 3,
            Self::LightAo => 4,
            Self::LightAmbient => 5,
            _ => 0,
        }
    }

    #[cfg(any(debug_assertions, test))]
    fn next(self) -> Self {
        match self {
            Self::Normal => Self::ActiveChunks,
            Self::ActiveChunks => Self::SurfaceGrid,
            Self::SurfaceGrid => Self::Normals,
            Self::Normals => Self::Wireframe,
            Self::Wireframe => Self::RayTraversal,
            Self::RayTraversal => Self::TraversalTree,
            Self::TraversalTree => Self::Residency,
            Self::Residency => Self::Hvic,
            Self::Hvic => Self::LightSun,
            Self::LightSun => Self::LightSky,
            Self::LightSky => Self::LightCastShadow,
            Self::LightCastShadow => Self::LightAo,
            Self::LightAo => Self::LightAmbient,
            Self::LightAmbient => Self::Normal,
        }
    }
}

struct KeyboardState {
    held: HashMap<KeyCode, Instant>,
    modifiers: ModifiersState,
}

impl KeyboardState {
    fn new() -> Self {
        Self { held: HashMap::new(), modifiers: ModifiersState::empty() }
    }

    fn contains(&self, code: &KeyCode) -> bool {
        self.held.contains_key(code)
    }

    fn set(&mut self, code: KeyCode, pressed: bool, now: Instant) {
        if pressed {
            self.held.entry(code).or_insert(now);
        } else {
            self.held.remove(&code);
        }
    }

    fn clear(&mut self) {
        self.held.clear();
        self.modifiers = ModifiersState::empty();
    }

    fn alt_pressed(&self) -> bool {
        self.modifiers.alt_key()
            || self.contains(&KeyCode::AltLeft)
            || self.contains(&KeyCode::AltRight)
    }

    fn control_pressed(&self) -> bool {
        self.modifiers.control_key()
            || self.contains(&KeyCode::ControlLeft)
            || self.contains(&KeyCode::ControlRight)
    }



    fn age(&self, code: KeyCode, now: Instant) -> f32 {
        self.held.get(&code).map_or(f32::INFINITY, |&since| now.duration_since(since).as_secs_f32())
    }

    fn either_age(&self, left: KeyCode, right: KeyCode, now: Instant) -> f32 {
        [left, right].iter().filter_map(|code| self.held.get(code)).min()
            .map_or(f32::INFINITY, |&since| now.duration_since(since).as_secs_f32())
    }

    fn axis_age(&self, positive: KeyCode, negative: KeyCode, now: Instant) -> f32 {
        match (self.contains(&positive), self.contains(&negative)) {
            (true, false) => self.age(positive, now),
            (false, true) => self.age(negative, now),
            _ => f32::INFINITY,
        }
    }

    fn movement_timing(&self, now: Instant) -> MovementTiming {
        MovementTiming {
            forward: self.axis_age(KeyCode::KeyW, KeyCode::KeyS, now),
            right: self.axis_age(KeyCode::KeyD, KeyCode::KeyA, now),
            up: self.axis_age(KeyCode::Space, KeyCode::ControlLeft, now),
            jump: self.age(KeyCode::Space, now),
            sprint: self.either_age(KeyCode::ShiftLeft, KeyCode::ShiftRight, now),
            crouch: self.either_age(KeyCode::ControlLeft, KeyCode::ControlRight, now),
        }
    }
}

/// A moon built off the window thread: the game and the renderer that already holds its terrain.
type Prepared = Result<(Game, VoxelRenderer)>;

#[derive(Clone, Copy)]
struct LoadingPreview {
    camera: Camera,
    scene: SceneParams,
    center: Vec3,
    radius: f32,
}

/// Moon whose renderer is being built in the background.
struct Handover {
    receiver: Receiver<Prepared>,
    started: Instant,
    /// Warm-up progress of the background thread, shown on the loading screen.
    progress: Arc<crate::warmup::Progress>,
}

/// A live multiplayer game is admitted before its local renderer. The pending
/// renderer owns only a terrain snapshot; it never owns the session or player.
struct NetworkRendererPreparation {
    receiver: Option<Receiver<Result<VoxelRenderer>>>,
    started: Instant,
}

#[cfg(debug_assertions)]
#[derive(Default)]
struct StagedStartupSmoke {
    requested: Option<Instant>,
    first_world: Option<Instant>,
    base_visible: bool,
    last_pending_tick: u64,
    requested_mode: Option<vi_render::RenderMode>,
    requested_gi: bool,
}

#[cfg(debug_assertions)]
fn staged_startup_smoke_enabled() -> bool {
    std::env::var("VI_TEST_STAGED_MENU").as_deref() == Ok("1")
        && ["VI_DATA", "VI_SHADER_CACHE_DIR", "VI_LOG_DIR"].iter().all(|key|
            std::env::var_os(key).is_some_and(|value| PathBuf::from(value).is_absolute()))
}

/// With `stand_in` the window shows the sky while the real moon is generated and uploaded.
/// `saves` is the save root for autosaves and the save on exit; `None` turns saving off.
pub fn run(game: Game, worldgen: WorldGenPanel, graphics_path: PathBuf, stand_in: bool, saves: Option<PathBuf>) -> Result<()> {
    run_with(game, worldgen, graphics_path, stand_in, saves, #[cfg(any(debug_assertions, test))] None)
}

/// Visible replay of a recording (`--replay-window`): no saves, no settings files, no input.
#[cfg(any(debug_assertions, test))]
pub fn run_replay(game: Game, worldgen: WorldGenPanel, driver: crate::recording::window::ReplayDriver) -> Result<()> {
    run_with(game, worldgen, PathBuf::new(), false, None, Some(driver))
}

fn run_with(
    mut game: Game,
    mut worldgen: WorldGenPanel,
    graphics_path: PathBuf,
    stand_in: bool,
    saves: Option<PathBuf>,
    #[cfg(any(debug_assertions, test))] replay: Option<crate::recording::window::ReplayDriver>,
) -> Result<()> {
    let main_menu = saves
        .as_ref()
        .filter(|_| stand_in)
        .map(|root| crate::main_menu::MainMenu::new(root.clone(), worldgen.current_config()));
    if stand_in && main_menu.is_none() {
        // Started before the window exists, so generation overlaps window and GPU set-up.
        worldgen.generate_now();
    } else if !stand_in {
        game.start_background_simulation()?;
    }
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let frame_interval = game.graphics.frame_interval();
    let debug_view = if cfg!(debug_assertions) && game.graphics.ray_cost { DebugView::RayTraversal } else { DebugView::Normal };
    let mut app = App {
        voice: Default::default(),
        audio: crate::audio::SuitAudio::new(),
        vfx: crate::vfx::Vfx::new(VFX_SEED, game.world.body().voxel_m()),
        game,
        gfx: None,
        keys: KeyboardState::new(),
        mouse_delta: Vec2::ZERO,
        primary: false,
        secondary: false,
        wheel: 0.0,
        grabbed: false,
        profiling: ProfilingMode::Off,
        perf: PerfCollector::default(),
        publish_perf: false,
        last_perf_log: Instant::now(),
        calibration: None,
        adaptive: Default::default(),
        save_graphics_soon: false,
        hardware_monitor: None,
        debug_view,
        graphics_menu_open: false,
        graphics_close_requested: false,
        restart: false,
        graphics_path,
        frametimes_ms: VecDeque::with_capacity(FRAMETIME_HISTORY),
        last_frame: Instant::now(),
        last_game_update: Instant::now(),
        gpu_recovery_attempted: false,
        frame_interval,
        next_frame: Instant::now(),
        next_background_simulation: Instant::now(),
        focused: true,
        fps_timer: (Instant::now(), 0, 0),
        hud: HudState::new(),
        #[cfg(any(debug_assertions, test))]
        recordings: Default::default(),
        console: Default::default(),
        #[cfg(any(debug_assertions, test))]
        replay,
        worldgen,
        error: None,
        stand_in,
        handover: None,
        loading_preview: None,
        started: Instant::now(),
        first_frame_logged: false,
        autosave: saves.map(AutoSaver::new),
        main_menu,
        #[cfg(vi_eos)]
        lobby_worker: None,
        #[cfg(vi_eos)]
        eos_worker_failed: false,
        #[cfg(vi_eos)]
        lobby_poll_error_visible: false,
        menu_job: None,
        menu_preflight: None,
        menu_preflight_pending: false,
        menu_base_ready: false,
        menu_selected_ready: false,
        selected_graphics: None,
        selected_cache: None,
        menu_local_precompile_needed: false,
        menu_preflight_error: None,
        deferred_shader_world: None,
        network_renderer: None,
        menu_paused: false,
        #[cfg(debug_assertions)]
        staged_smoke: staged_startup_smoke_enabled().then(StagedStartupSmoke::default),
        quit_requested: false,
    };
    let _frame_watchdog = crate::diagnostics::start_frame_watchdog();
    event_loop.run_app(&mut app)?;
    let _shutdown_stage = crate::diagnostics::main_scope(crate::diagnostics::StallStage::Shutdown);
    // Closing saves already; a restart for the graphics API or a fatal error still has to.
    // Cancellation from the startup window is before gameplay and must not autosave.
    if !(app.quit_requested && app.gfx.is_none()) { app.save_on_exit(); }
    let restart = app.restart;
    let error = app.error.take();
    // Release the window, GPU and background threads before the new process claims them.
    drop(app);
    if restart {
        relaunch()?;
    }
    match error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Starts a fresh copy of the game with the same arguments, minus `--backend`: the API
/// comes from the settings file that was just saved.
#[derive(Debug, PartialEq, Eq)]
enum ChatEnter { Open, Suppress, Forward }

/// Text chat and supported world rules are available in release and debug,
/// including solo worlds. The only gate is active, focused gameplay.
const fn chat_available(focused: bool, gameplay: bool) -> bool {
    focused && gameplay
}

fn chat_enter_route(open: bool, can_open: bool, pressed: bool, repeat: bool, synthetic: bool) -> ChatEnter {
    if repeat || synthetic {
        if open { return ChatEnter::Suppress; }
        return ChatEnter::Forward;
    }
    if !open && can_open && pressed { return ChatEnter::Open; }
    ChatEnter::Forward
}

/// Whether a build with `debug_build` set handles the debug hotkeys (command console).
pub(crate) const fn debug_hotkeys_allowed(debug_build: bool) -> bool {
    debug_build
}

/// Gameplay diagnostic hotkeys exist only in debug builds; text chat is independent.
pub(crate) const fn debug_hotkeys() -> bool {
    debug_hotkeys_allowed(cfg!(debug_assertions))
}

/// X-ray through rock needs the debug hotkeys and debug flight.
pub(crate) const fn xray_requested(hotkeys: bool, fly: bool) -> bool {
    hotkeys && fly
}

fn elapsed_ms(since: Instant) -> f32 {
    since.elapsed().as_secs_f32() * 1000.0
}

fn relaunch() -> Result<()> {
    let exe = std::env::current_exe().context("locating executable to restart")?;
    let mut args = std::env::args_os().skip(1);
    let mut kept = Vec::new();
    while let Some(arg) = args.next() {
        if arg == "--backend" {
            args.next();
        } else {
            kept.push(arg);
        }
    }
    log::info!("restarting to apply the graphics API");
    std::process::Command::new(exe).args(kept).spawn().context("restarting the game")?;
    Ok(())
}

// A surface failure is a presentation problem, not an EOS failure. Avoid repeatedly
// entering a stuck driver/overlay acquisition loop. A healthy acquire clears the
// failure count; a timeout burst permits one conservative swapchain reconfigure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurfaceFault { Timeout, Outdated, Lost }

#[derive(Debug, Default)]
struct SurfaceRecovery {
    failures: u8,
    retry_at: Option<Instant>,
    reconfigure: bool,
    recreate: bool,
    safe_fifo: bool,
}

impl SurfaceRecovery {
    fn ready(&self, now: Instant) -> bool {
        self.retry_at.is_none_or(|deadline| now >= deadline)
    }

    fn presented(&mut self) {
        self.failures = 0;
        self.retry_at = None;
    }

    fn occluded(&mut self, now: Instant) {
        // Occlusion is not a GPU error; it never consumes the failure budget.
        self.retry_at = Some(now + Duration::from_millis(500));
    }

    fn failed(&mut self, fault: SurfaceFault, now: Instant) -> Result<()> {
        self.failures += 1;
        // A persistent native driver failure must reach normal shutdown/save
        // rather than keep calling acquire after every one-second driver timeout.
        anyhow::ensure!(self.failures < 5,
            "presentation failed five consecutive times ({fault:?}); stop rendering and save; check the GPU driver and disable Vulkan overlay/capture layers");
        self.retry_at = Some(now + Duration::from_millis(125u64 << self.failures));
        match fault {
            SurfaceFault::Timeout if self.failures >= 2 && !self.safe_fifo => {
                self.safe_fifo = true;
                self.reconfigure = true;
            }
            SurfaceFault::Outdated => self.reconfigure = true,
            SurfaceFault::Lost => self.recreate = true,
            SurfaceFault::Timeout => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod presentation_recovery_tests {
    use super::*;

    #[test]
    fn timeout_backoff_fifo_recovery_and_bounded_shutdown() {
        let now = Instant::now();
        let mut recovery = SurfaceRecovery::default();
        assert!(recovery.ready(now));
        recovery.failed(SurfaceFault::Timeout, now).unwrap();
        assert!(!recovery.ready(now));
        assert!(recovery.ready(now + Duration::from_millis(250)));
        assert!(!recovery.safe_fifo);
        recovery.failed(SurfaceFault::Timeout, now).unwrap();
        assert!(recovery.safe_fifo && recovery.reconfigure);
        assert!(recovery.ready(now + Duration::from_millis(500)));
        recovery.reconfigure = false;
        recovery.failed(SurfaceFault::Timeout, now).unwrap();
        assert!(!recovery.reconfigure);
        recovery.failed(SurfaceFault::Timeout, now).unwrap();
        assert!(recovery.failed(SurfaceFault::Timeout, now).is_err());
    }

    #[test]
    fn loss_recreates_surface_while_outdated_only_reconfigures() {
        let now = Instant::now();
        let mut recovery = SurfaceRecovery::default();
        recovery.failed(SurfaceFault::Outdated, now).unwrap();
        assert!(recovery.reconfigure && !recovery.recreate);
        recovery.reconfigure = false;
        recovery.failed(SurfaceFault::Lost, now).unwrap();
        assert!(recovery.recreate && !recovery.reconfigure);
    }

    #[test]
    fn occlusion_does_not_consume_failure_budget_and_success_keeps_safe_fifo() {
        let now = Instant::now();
        let mut recovery = SurfaceRecovery::default();
        for _ in 0..50 { recovery.occluded(now); }
        assert_eq!(recovery.failures, 0);
        assert!(!recovery.ready(now));
        recovery.failed(SurfaceFault::Timeout, now).unwrap();
        recovery.failed(SurfaceFault::Timeout, now).unwrap();
        recovery.presented();
        assert!(recovery.ready(now) && recovery.safe_fifo);
        assert_eq!(recovery.failures, 0);
    }
}

/// Report known presentation hooks in native dumps without changing the loader
/// environment or blocking the player's overlays. DLL presence is not proof of
/// a fault; it gives a reproducible clean-layer comparison if acquire stalls.
#[cfg(windows)]
fn log_vulkan_presentation_hooks() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    let loaded: Vec<_> = ["RTSSVkLayer64.dll", "RTSSHooks64.dll", "graphics-hook64.dll"]
        .into_iter().filter(|name| {
            let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
            // The handle is used only for a presence check, never dereferenced.
            unsafe { !GetModuleHandleW(wide.as_ptr()).is_null() }
        }).collect();
    if !loaded.is_empty() {
        log::warn!("Vulkan presentation hooks loaded: {}; for a clean comparison disable these overlays/capture hooks and use VK_LOADER_LAYERS_DISABLE=~implicit~", loaded.join(", "));
    }
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    renderer: Option<VoxelRenderer>,
    preview: StartupPreview,
    shader_warmup: Option<crate::main_menu::ShaderWarmup>,
    shader_optional_failed: bool,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    /// Set by wgpu when the submitted frame completes; input stays live while it runs.
    frame_done: Arc<AtomicBool>,
    present_modes: Vec<wgpu::PresentMode>,
    surface_recovery: SurfaceRecovery,
    window_occluded: bool,
    /// Monitor choice last applied to the window (`GraphicsSettings::monitor`).
    applied_monitor: u32,
    rt_entry_scale: crate::quality::RtEntryScale,
    software_recovery: bool,
}

/// Independent from presentation: consecutive simulation updates partition elapsed time.
fn take_game_elapsed(last: &mut Instant, now: Instant) -> f32 {
    let elapsed = now.saturating_duration_since(*last);
    *last = (*last).max(now);
    elapsed.as_secs_f32()
}

/// The `index`-th monitor of the system's list (1-based); zero and unknown indices mean "let the
/// system decide".
fn monitor_by_index(mut monitors: impl Iterator<Item = MonitorHandle>, index: u32) -> Option<MonitorHandle> {
    monitors.nth(index.checked_sub(1)? as usize)
}

/// Top-left corner that centres a window of `size` pixels on `monitor`.
fn centered_on(monitor: &MonitorHandle, size: winit::dpi::PhysicalSize<u32>) -> PhysicalPosition<i32> {
    let (origin, area) = (monitor.position(), monitor.size());
    PhysicalPosition::new(
        origin.x + (area.width.saturating_sub(size.width) / 2) as i32,
        origin.y + (area.height.saturating_sub(size.height) / 2) as i32,
    )
}

/// Menu entries of the monitor list: position in the system's list, name and resolution.
fn monitor_labels(window: &Window) -> Vec<String> {
    window.available_monitors().enumerate().map(|(index, monitor)| monitor_label(index, &monitor)).collect()
}

fn monitor_label(index: usize, monitor: &winit::monitor::MonitorHandle) -> String {
    let size = monitor.size();
    format!("{} · {} · {}×{}", index + 1, monitor.name().unwrap_or_else(|| "Monitor".to_owned()), size.width, size.height)
}

/// Label of the monitor the window is on, as in `monitor_labels`.
fn current_monitor_label(window: &Window) -> Option<String> {
    let current = window.current_monitor()?;
    window.available_monitors().enumerate().find(|(_, monitor)| *monitor == current).map(|(index, monitor)| monitor_label(index, &monitor))
}

struct App {
    main_menu: Option<crate::main_menu::MainMenu>,
    #[cfg(vi_eos)]
    lobby_worker: Option<LobbyWorker>,
    #[cfg(vi_eos)]
    eos_worker_failed: bool,
    #[cfg(vi_eos)]
    lobby_poll_error_visible: bool,
    menu_job: Option<MenuJob>,
    menu_preflight: Option<MenuPreflight>,
    menu_preflight_pending: bool,
    menu_base_ready: bool,
    menu_selected_ready: bool,
    selected_graphics: Option<GraphicsSettings>,
    selected_cache: Option<Receiver<Result<Arc<vi_render::ShaderCache>>>>,
    menu_local_precompile_needed: bool,
    menu_preflight_error: Option<String>,
    deferred_shader_world: Option<Game>,
    network_renderer: Option<NetworkRendererPreparation>,
    menu_paused: bool,
    #[cfg(debug_assertions)]
    staged_smoke: Option<StagedStartupSmoke>,
    quit_requested: bool,
    voice: crate::voice::VoiceChat,
    audio: Option<crate::audio::SuitAudio>,
    /// Action effects; the result is not drawn yet (render pass pending).
    vfx: crate::vfx::Vfx,
    game: Game,
    gfx: Option<Gfx>,
    keys: KeyboardState,
    mouse_delta: Vec2,
    primary: bool,
    secondary: bool,
    /// Wheel travel not yet turned into whole steps (touchpads scroll in fractions).
    wheel: f32,
    grabbed: bool,
    /// F3 toggles `Off` and `F3`; everything diagnostic follows this one switch.
    profiling: ProfilingMode,
    perf: PerfCollector,
    /// The FPS window closed this frame: publish a fresh snapshot to the F3 screen.
    publish_perf: bool,
    last_perf_log: Instant,
    /// Running GPU measurement for the automatic quality preset, if one is needed.
    calibration: Option<crate::quality::Calibration>,
    adaptive: crate::quality::AdaptiveScale,
    save_graphics_soon: bool,
    /// Runs only while the F3 screen is open.
    hardware_monitor: Option<crate::hardware::HardwareMonitor>,
    debug_view: DebugView,
    graphics_menu_open: bool,
    graphics_close_requested: bool,
    /// Exit the loop and start a new process (graphics API changed).
    restart: bool,
    graphics_path: PathBuf,
    frametimes_ms: VecDeque<FrameSample>,
    last_frame: Instant,
    /// A simulation update can happen between two rendered frames.
    last_game_update: Instant,
    gpu_recovery_attempted: bool,
    /// Software pacing without VSync; `None` relies on presentation or runs uncapped.
    frame_interval: Option<Duration>,
    /// Deadline of the next capped redraw.
    next_frame: Instant,
    /// Next simulation update while the window is unfocused.
    next_background_simulation: Instant,
    /// Unfocused windows continue rendering at one frame per second.
    focused: bool,
    /// FPS/TPS window: start time, frames and the game tick count at window start.
    fps_timer: (Instant, u32, u64),
    hud: HudState,
    /// F6 window for recordings (debug builds only).
    #[cfg(any(debug_assertions, test))]
    recordings: crate::recording::menu::RecordingMenu,
    /// Text chat and world rules in every build; developer commands only in debug.
    console: crate::debug_console::Console,
    /// Visible replay in progress: input is off, the recording drives the game.
    #[cfg(any(debug_assertions, test))]
    replay: Option<crate::recording::window::ReplayDriver>,
    worldgen: WorldGenPanel,
    error: Option<anyhow::Error>,
    /// The game is a placeholder until the first generated moon arrives.
    stand_in: bool,
    handover: Option<Handover>,
    loading_preview: Option<LoadingPreview>,
    started: Instant,
    first_frame_logged: bool,
    autosave: Option<AutoSaver>,
}

enum MenuJob {
    Open(Receiver<Result<Game>>),
    Delete(Receiver<Result<()>>),
}

enum MenuJobResult {
    Opened(Result<Game>),
    Deleted(Result<()>),
}

// A preflight process owns a separate GPU device. Only its persisted driver cache
// and diagnostic evidence survive; none of its GPU handles can be transferred.
fn startup_selection(settings: &GraphicsSettings, gpu: &Gpu) -> vi_render::PrecompileSelection {
    let mode = match settings.resolve_tracer(gpu.ray_tracing) {
        vi_render::RenderMode::Rt if !gpu.ray_tracing => vi_render::RenderMode::Standard,
        mode => mode,
    };
    let potato = settings.quality == crate::quality::Quality::Preset(crate::quality::Preset::Potato);
    vi_render::PrecompileSelection {
        mode,
        cached: mode != vi_render::RenderMode::Rt && (settings.gi
            || (mode == vi_render::RenderMode::Standard && settings.progressive != 1)),
        gi: settings.gi,
        hvic: settings.hvic,
        dust: settings.dust,
        taa: !potato && settings.taa,
        bloom: !potato && settings.bloom > 0.0,
    }
}

fn precompile_startup(gpu: &Gpu, format: wgpu::TextureFormat, settings: &GraphicsSettings)
    -> Option<Arc<vi_render::PrecompileProgress>>
{
    gpu.pipeline_cache.as_ref().and_then(|cache| cache.precompile_selected(
        &gpu.device, &gpu.queue, format, startup_selection(settings, gpu)))
}

// GraphicsSettings deliberately skips a few transient CLI flags in its serialization.
// Transmit the shader-selection flags explicitly, so the helper compiles the same mode.
#[derive(serde::Serialize, serde::Deserialize)]
struct ShaderPreflightRequest {
    #[serde(default)]
    failures: usize,
    #[serde(default)]
    base_only: bool,
    graphics: GraphicsSettings,
    tracer: vi_render::RenderMode,
    progressive: u32,
    hvic: bool,
}

impl ShaderPreflightRequest {
    fn new(graphics: GraphicsSettings) -> Self {
        Self { failures: 0, base_only: false, graphics, tracer: graphics.tracer, progressive: graphics.progressive, hvic: graphics.hvic }
    }

    fn settings(&self) -> GraphicsSettings {
        GraphicsSettings { tracer: self.tracer, progressive: self.progressive, hvic: self.hvic, ..self.graphics }
    }

    // Isolate interruption histories for different shader selections. The cache
    // itself is still shared, and the renderer includes driver + source provenance.
    fn scope(&self) -> String {
        let g = self.settings();
        let potato = g.quality == crate::quality::Quality::Preset(crate::quality::Preset::Potato);
        let phase = if self.base_only { "preflight-base-v1" } else { "preflight-v1" };
        format!("{phase}:{:?}:{:?}:{:?}:{}:{}:{}:{}:{}:{}",
            g.backend, g.ray_tracing, g.tracer, g.progressive, g.gi, g.hvic, g.dust,
            !potato && g.taa, !potato && g.bloom > 0.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct ShaderPreflightReceipt {
    adapter: String,
    format: String,
    device_features: String,
    ray_query: bool,
    selection: String,
    scope: String,
}

impl ShaderPreflightReceipt {
    fn of(gpu: &Gpu, format: wgpu::TextureFormat, graphics: &GraphicsSettings) -> Self {
        let info = gpu.adapter.get_info();
        let selection = startup_selection(graphics, gpu);
        Self {
            adapter: format!("{:?}:{:04x}:{:04x}:{}:{}:{}", info.backend, info.vendor,
                info.device, info.name, info.driver, info.driver_info),
            format: format!("{format:?}"),
            device_features: format!("{:?}", gpu.device.features()),
            ray_query: gpu.ray_tracing,
            selection: format!("{:?}:{}:{}:{}:{}:{}:{}", selection.mode, selection.cached,
                selection.gi, selection.hvic, selection.dust, selection.taa, selection.bloom),
            scope: ShaderPreflightRequest::new(*graphics).scope(),
        }
    }
}

static SHADER_PREFLIGHT_RECEIPT: std::sync::OnceLock<ShaderPreflightReceipt> = std::sync::OnceLock::new();

struct ShaderPreflightFallback {
    requested: GraphicsSettings,
    active: GraphicsSettings,
}

impl ShaderPreflightFallback {
    /// Persist the player's preferences, not reductions made automatically during
    /// startup. Explicit edits to compatibility fields still take precedence;
    /// unrelated graphics edits are always preserved.
    fn persist(&self, mut current: GraphicsSettings) -> GraphicsSettings {
        let before = current;
        let mut manually_changed = false;
        macro_rules! preserve {
            ($($field:ident),+ $(,)?) => {$(
                if before.$field == self.active.$field {
                    current.$field = self.requested.$field;
                } else {
                    manually_changed = true;
                }
            )+};
        }
        preserve!(tracer, ray_tracing, progressive, gi, hvic, dust, taa, bloom);
        if !manually_changed && before.quality == self.active.quality {
            current.quality = self.requested.quality;
        }
        current
    }
}

static SHADER_PREFLIGHT_FALLBACK: std::sync::OnceLock<ShaderPreflightFallback> = std::sync::OnceLock::new();
// Two parallel attempts, serial with the same cache, then journal recovery
// with an isolated cache and finally no cache on Vulkan/Windows.
const SHADER_PREFLIGHT_ATTEMPTS: usize = if cfg!(windows) { 5 } else { 3 };
const SHADER_PREFLIGHT_CHILD: &str = "--shader-preflight-child";

fn startup_gpu(instance: wgpu::Instance, surface: &wgpu::Surface<'_>, settings: &GraphicsSettings)
    -> Result<Gpu>
{
    let (forced, setting) = (settings.tracer != vi_render::RenderMode::Standard, settings.ray_tracing);
    pollster::block_on(Gpu::with_ray_tracing_where(instance, Some(surface), |info| {
        forced || setting == graphics::RayTracing::On || graphics::gpu_may_support_ray_tracing(info.device_type)
    }))
}

fn startup_surface_format(gpu: &Gpu, surface: &wgpu::Surface<'_>) -> Result<wgpu::TextureFormat> {
    surface.get_capabilities(&gpu.adapter).formats.iter().copied().find(|f| f.is_srgb())
        .context("no sRGB surface format")
}

const SHADER_STARTUP_WINDOW: &str = "--shader-startup-window";
const STARTUP_WINDOW_SIZE: LogicalSize<f64> = LogicalSize::new(560.0, 204.0);
const STARTUP_WINDOW_POLL: Duration = Duration::from_millis(100);

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct ShaderCompilerStatus {
    stage: String,
    pipeline: Option<String>,
    done: u32,
    total: u32,
}

impl ShaderCompilerStatus {
    fn phase(stage: impl Into<String>) -> Self {
        Self { stage: stage.into(), ..Self::default() }
    }

    fn from_progress(progress: &vi_render::PrecompileProgress) -> Self {
        let details = progress.details();
        let (done, total) = progress.counts();
        Self {
            stage: shader_stage_label(&details.stage).to_owned(),
            pipeline: details.pipelines.iter().rev()
                .find(|p| p.elapsed_ms.is_none()).map(|p| p.name.clone()),
            done, total,
        }
    }

    fn steps_label(&self) -> String {
        if self.total > 0 {
            format!("Этапы: {}/{}", self.done.min(self.total), self.total)
        } else {
            "Подготовка…".to_owned()
        }
    }
}

fn shader_stage_label(stage: &str) -> &str {
    match stage {
        "Base shader modules and layouts" => "Модули и схемы шейдеров",
        "World, sky and objects" => "Мир, небо и объекты",
        "Composition and history" => "Композиция и история",
        "Terrain clipmaps" => "Данные ландшафта",
        "Voxel normal cache" => "Кэш нормалей вокселей",
        "Independent pipelines" => "Параллельная компиляция",
        "World and smoke variants" => "Мир и дым",
        "Wireframe" => "Каркасная геометрия",
        "Scene shadows" => "Тени сцены",
        "TAA and bloom" => "Сглаживание и свечение",
        "Vortex" => "Вихревые эффекты",
        "glTF models" => "Модели glTF",
        "Cached geometry" => "Кэш геометрии",
        "Cached GI / HVIC" => "Непрямое освещение",
        "Hardware RT" => "Аппаратная трассировка",
        "Hardware RT GI" => "Непрямое освещение RT",
        "RT self-test" => "Проверка аппаратной трассировки",
        "Saving driver cache" => "Сохранение кэша драйвера",
        "" => "Подготовка шейдеров",
        other => other,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct ShaderStartupStatus {
    phase: String,
    compiler: ShaderCompilerStatus,
    elapsed_seconds: u64,
    failed: bool,
}

impl ShaderStartupStatus {
    fn title(&self) -> String {
        format!("Voxel Industry | {} | {} | {} с | {}",
            self.compiler.steps_label(), self.phase, self.elapsed_seconds, self.compiler.stage)
    }
}

/// Each status file has one writer. Publish a complete snapshot atomically; a
/// transient sharing violation leaves the previous complete snapshot visible.
fn write_startup_status(path: &std::path::Path, value: &impl serde::Serialize) -> Result<()> {
    let temporary = path.with_extension("tmp");
    std::fs::write(&temporary, serde_json::to_vec(value)?)?;
    std::fs::rename(temporary, path)?;
    Ok(())
}

fn read_startup_status<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Option<T> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn publish_compiler_status(path: &std::path::Path, status: &ShaderCompilerStatus) {
    // Status delivery is useful but not part of proof that a compile succeeded.
    let _ = write_startup_status(path, status);
}

fn startup_scratch(prefix: &str) -> Result<PathBuf> {
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|error| anyhow::anyhow!("shader startup nonce: {error}"))?;
    let nonce: String = nonce.iter().map(|b| format!("{b:02x}")).collect();
    let scratch = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&scratch)?;
    Ok(scratch)
}

fn startup_child_command() -> Result<std::process::Command> {
    let mut command = std::process::Command::new(std::env::current_exe()?);
    // Keep an owned pipe open for the entire subprocess lifetime. EOF signals
    // unexpected parent termination, as well as graceful splash shutdown.
    command.stdin(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    Ok(command)
}

struct StartupSplash {
    child: std::process::Child,
    scratch: PathBuf,
    started: Instant,
    last: Option<ShaderStartupStatus>,
}

impl StartupSplash {
    fn start(monitor: u32) -> Result<Option<Self>> {
        let scratch = startup_scratch("vi-shader-startup-window")?;
        let initial = ShaderStartupStatus {
            phase: "Запуск".into(),
            compiler: ShaderCompilerStatus::phase("Подготовка изолированной компиляции"),
            elapsed_seconds: 0,
            failed: false,
        };
        let started = Instant::now();
        let child = (|| {
            write_startup_status(&scratch.join("status.json"), &initial)?;
            let mut command = startup_child_command()?;
            command.arg(SHADER_STARTUP_WINDOW).arg(&scratch).arg(monitor.to_string());
            command.spawn().context("starting shader status window")
        })();
        let child = match child {
            Ok(child) => child,
            Err(error) => {
                let _ = std::fs::remove_dir_all(&scratch);
                return Err(error);
            }
        };
        let mut splash = Self { child, scratch, started, last: Some(initial) };
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if !splash.alive()? { return Ok(None); }
            if splash.scratch.join("ready").is_file() {
                log::info!("shader startup window is ready");
                return Ok(Some(splash));
            }
            anyhow::ensure!(Instant::now() < deadline, "shader startup window did not appear");
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    fn alive(&mut self) -> Result<bool> {
        match self.child.try_wait().context("polling shader status window")? {
            None => Ok(true),
            Some(status) if status.success() => Ok(false),
            Some(status) => anyhow::bail!("shader status window exited with {status}"),
        }
    }

    fn update(&mut self, phase: &str, compiler: ShaderCompilerStatus, failed: bool) {
        let status = ShaderStartupStatus {
            phase: phase.into(), compiler,
            elapsed_seconds: self.started.elapsed().as_secs(), failed,
        };
        if self.last.as_ref() != Some(&status)
            && write_startup_status(&self.scratch.join("status.json"), &status).is_ok()
        {
            self.last = Some(status);
        }
    }

    fn show_failure(&mut self, message: &str) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline && self.alive().unwrap_or(false) {
            self.update("Не удалось подготовить графику", ShaderCompilerStatus {
                stage: "Проверьте журнал игры и версию драйвера".into(),
                pipeline: Some(message.chars().take(240).collect()),
                ..Default::default()
            }, true);
            std::thread::sleep(STARTUP_WINDOW_POLL);
        }
    }
}

impl Drop for StartupSplash {
    fn drop(&mut self) {
        // Closing the pipe wakes the independent window even if the main UI
        // is not yet running. Bound the join, then terminate only our child.
        drop(self.child.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        let _ = std::fs::remove_dir_all(&self.scratch);
    }
}

static ACTIVE_STARTUP_SPLASH: std::sync::Mutex<Option<StartupSplash>> = std::sync::Mutex::new(None);

pub(crate) fn close_startup_splash() {
    // Drop outside the mutex: shutting a subprocess down may briefly block.
    let splash = ACTIVE_STARTUP_SPLASH.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(splash);
}

fn startup_splash_alive() -> Result<bool> {
    let mut active = ACTIVE_STARTUP_SPLASH.lock().unwrap_or_else(|e| e.into_inner());
    active.as_mut().map_or(Ok(true), StartupSplash::alive)
}

fn startup_splash_present() -> bool {
    ACTIVE_STARTUP_SPLASH.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

fn update_active_startup_splash(phase: &str, stage: &str) {
    if let Some(splash) = ACTIVE_STARTUP_SPLASH.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        splash.update(phase, ShaderCompilerStatus::phase(stage), false);
    }
}

struct ShaderStartupWindow {
    scratch: PathBuf,
    monitor: u32,
    parent_closed: Arc<AtomicBool>,
    started: Instant,
    window: Option<Window>,
    status: Option<ShaderStartupStatus>,
    error: Option<anyhow::Error>,
}

impl ShaderStartupWindow {
    fn refresh(&mut self) {
        let status = read_startup_status::<ShaderStartupStatus>(&self.scratch.join("status.json"))
            .or_else(|| self.status.clone()).map(|mut status| {
                // Parent updates may stop while it creates process-local GPU
                // handles. The CPU window keeps its elapsed clock live anyway.
                status.elapsed_seconds = status.elapsed_seconds.max(self.started.elapsed().as_secs());
                status
            });
        if let Some(status) = status.filter(|status| Some(status) != self.status.as_ref()) {
            if let Some(window) = &self.window {
                window.set_title(&status.title());
                window.request_redraw();
            }
            self.status = Some(status);
        }
    }

    fn redraw(&self) {
        if let (Some(window), Some(status)) = (&self.window, &self.status) {
            // The Windows window uses only GDI CPU drawing. Other desktops
            // retain the same live progress in the native title bar.
            #[cfg(windows)]
            paint_shader_startup_window(window, status);
            #[cfg(not(windows))]
            let _ = (window, status);
        }
    }
}

impl ApplicationHandler for ShaderStartupWindow {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() { return; }
        let title = self.status.as_ref().map_or_else(|| "Voxel Industry | Подготовка шейдеров".to_owned(),
            ShaderStartupStatus::title);
        let mut attributes = Window::default_attributes().with_title(title)
            .with_inner_size(STARTUP_WINDOW_SIZE).with_resizable(false).with_visible(true);
        if let Some(monitor) = monitor_by_index(event_loop.available_monitors(), self.monitor) {
            attributes = attributes.with_position(centered_on(&monitor, STARTUP_WINDOW_SIZE.to_physical(monitor.scale_factor())));
        }
        let result = event_loop.create_window(attributes).map_err(anyhow::Error::from)
            .and_then(|window| {
                self.window = Some(window);
                self.redraw();
                if let Some(window) = &self.window { window.request_redraw(); }
                std::fs::write(self.scratch.join("ready"), b"ready").context("signalling visible shader startup window")
            });
        if let Err(error) = result {
            self.error = Some(error);
            event_loop.exit();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|window| window.id() != id) { return; }
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && event.physical_key == PhysicalKey::Code(KeyCode::Escape) =>
                event_loop.exit(),
            WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.parent_closed.load(Ordering::Acquire) {
            event_loop.exit();
            return;
        }
        self.refresh();
        event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + STARTUP_WINDOW_POLL));
    }
}

/// A separate, CPU-only event loop remains responsive even while a driver call
/// in the compiler process or subsequently in the game blocks.
pub(crate) fn shader_startup_window(scratch: PathBuf, monitor: u32) -> Result<()> {
    let parent_closed = Arc::new(AtomicBool::new(false));
    let signal = parent_closed.clone();
    std::thread::Builder::new().name("shader-startup-parent-watch".into()).spawn(move || {
        use std::io::Read;
        let _ = std::io::stdin().lock().read(&mut [0u8; 1]);
        signal.store(true, Ordering::Release);
    })?;
    let status = read_startup_status(&scratch.join("status.json"));
    let event_loop = EventLoop::new()?;
    let mut handler = ShaderStartupWindow {
        scratch, monitor, parent_closed, started: Instant::now(), window: None, status, error: None,
    };
    event_loop.run_app(&mut handler)?;
    match handler.error { Some(error) => Err(error), None => Ok(()) }
}

#[cfg(windows)]
fn paint_shader_startup_window(window: &Window, status: &ShaderStartupStatus) {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::Foundation::{HWND, RECT};
    use windows_sys::Win32::Graphics::Gdi::*;
    let Ok(handle) = window.window_handle() else { return };
    let RawWindowHandle::Win32(handle) = handle.as_raw() else { return };
    let hwnd = handle.hwnd.get() as HWND;
    let size = window.inner_size();
    let (width, height) = (size.width.min(i32::MAX as u32) as i32, size.height.min(i32::MAX as u32) as i32);
    if width <= 0 || height <= 0 { return; }
    let dpi = window.scale_factor();
    let scale = |px: i32| (f64::from(px) * dpi).round() as i32;
    let color = |r: u32, g: u32, b: u32| r | (g << 8) | (b << 16);
    let margin = scale(22);
    // SAFETY: hwnd belongs to this live Winit window on its event thread.
    // Every acquired DC/temporary brush is released before returning.
    unsafe {
        let dc = GetDC(hwnd);
        if dc.is_null() { return; }
        let fill = |rect: RECT, tint: u32| {
            let brush = CreateSolidBrush(tint);
            if !brush.is_null() {
                FillRect(dc, &rect, brush);
                DeleteObject(brush);
            }
        };
        fill(RECT { left: 0, top: 0, right: width, bottom: height }, color(25, 30, 43));
        SetBkMode(dc, TRANSPARENT as i32);
        let font = GetStockObject(DEFAULT_GUI_FONT);
        let old_font = if font.is_null() { std::ptr::null_mut() } else { SelectObject(dc, font) };
        let draw = |text: &str, y: i32, h: i32, tint: u32, wrap: bool| {
            let mut rect = RECT { left: margin, top: scale(y), right: width - margin, bottom: scale(y + h) };
            let mut text: Vec<u16> = text.encode_utf16().collect();
            SetTextColor(dc, tint);
            DrawTextW(dc, text.as_mut_ptr(), text.len() as i32, &mut rect,
                DT_NOPREFIX | if wrap { DT_WORDBREAK } else { DT_SINGLELINE | DT_END_ELLIPSIS });
        };
        draw("VOXEL INDUSTRY  /  ПОДГОТОВКА ГРАФИКИ", 18, 19, color(242, 245, 249), false);
        draw(&status.phase, 43, 19, if status.failed { color(255, 139, 128) } else { color(229, 171, 83) }, false);
        draw(&status.compiler.stage, 67, 21, color(229, 234, 241), false);
        let pipeline = status.compiler.pipeline.as_deref().unwrap_or("Шейдеры компилируются в отдельном процессе");
        draw(pipeline, 88, 34, color(172, 187, 204), true);
        let left = margin;
        let right = (width - margin).max(left);
        let bar_top = scale(127);
        let bar_bottom = scale(136);
        fill(RECT { left, top: bar_top, right, bottom: bar_bottom }, color(57, 68, 87));
        if status.compiler.total > 0 {
            let done = status.compiler.done.min(status.compiler.total);
            let end = left + ((i64::from(right - left) * i64::from(done)) / i64::from(status.compiler.total)) as i32;
            fill(RECT { left, top: bar_top, right: end, bottom: bar_bottom }, color(229, 171, 83));
        } else if !status.failed {
            // No fabricated percentage during GPU discovery/initialization.
            let span = right - left;
            let block = (span / 5).max(1);
            let start = left + ((status.elapsed_seconds % 5) as i32 * (span - block).max(0) / 4);
            fill(RECT { left: start, top: bar_top, right: (start + block).min(right), bottom: bar_bottom }, color(229, 171, 83));
        }
        draw(&format!("{}  ·  Прошло {} с", status.compiler.steps_label(), status.elapsed_seconds), 146, 19,
            color(229, 234, 241), false);
        draw(if status.failed { "Закройте окно, чтобы завершить." } else { "Закрытие окна отменяет запуск игры." },
            174, 19, color(172, 187, 204), false);
        if !old_font.is_null() { SelectObject(dc, old_font); }
        ReleaseDC(hwnd, dc);
    }
}

struct ShaderPreflightApp {
    settings: GraphicsSettings,
    base_only: bool,
    progress_path: PathBuf,
    result: Option<Result<ShaderPreflightReceipt>>,
}

impl ShaderPreflightApp {
    fn run(&self, event_loop: &ActiveEventLoop) -> Result<ShaderPreflightReceipt> {
        publish_compiler_status(&self.progress_path, &ShaderCompilerStatus::phase("Выбор видеокарты и графического API"));
        // Use the ordinary presentation adapter/format, not a headless adapter that
        // may choose a different GPU on systems with integrated and discrete graphics.
        let mut attributes = Window::default_attributes()
            .with_title("Voxel Industry shader preflight").with_visible(false)
            .with_inner_size(LogicalSize::new(1600.0, 900.0));
        if let Some(monitor) = monitor_by_index(event_loop.available_monitors(), self.settings.monitor) {
            attributes = attributes.with_position(centered_on(&monitor, LogicalSize::new(1600.0, 900.0).to_physical(monitor.scale_factor())));
        }
        let window = Arc::new(event_loop.create_window(attributes)?);
        let instance = self.settings.backend.instance();
        let surface = instance.create_surface(window)?;
        let gpu = startup_gpu(instance, &surface, &self.settings)?;
        let format = startup_surface_format(&gpu, &surface)?;
        let mut receipt = ShaderPreflightReceipt::of(&gpu, format, &self.settings);
        if self.base_only {
            let mut request = ShaderPreflightRequest::new(self.settings);
            request.base_only = true;
            receipt.scope = request.scope();
        }
        log::info!("shader preflight child: {:?}", receipt);
        publish_compiler_status(&self.progress_path, &ShaderCompilerStatus::phase("Компиляция шейдера загрузочного экрана"));
        let _preview = StartupPreview::new_cached(&gpu.device, format, gpu.pipeline_cache.as_deref());
        publish_compiler_status(&self.progress_path, &ShaderCompilerStatus::phase("Компиляция шейдеров интерфейса"));
        let _egui = egui_wgpu::Renderer::new(&gpu.device, format,
            egui_wgpu::RendererOptions { dithering: false, ..Default::default() });
        let progress = if self.base_only {
            gpu.pipeline_cache.as_ref().and_then(|cache| cache.precompile_base(
                &gpu.device, &gpu.queue, format, startup_selection(&self.settings, &gpu)))
        } else { precompile_startup(&gpu, format, &self.settings) }
            .context("could not start shader preflight compiler")?;
        while !progress.is_finished() {
            publish_compiler_status(&self.progress_path, &ShaderCompilerStatus::from_progress(&progress));
            std::thread::sleep(STARTUP_WINDOW_POLL);
        }
        publish_compiler_status(&self.progress_path, &ShaderCompilerStatus::from_progress(&progress));
        let details = progress.details();
        anyhow::ensure!(details.error.is_none(), "shader preflight compiler failed: {:?}", details.error);
        anyhow::ensure!(!details.warnings.iter().any(|w| w.starts_with("RT self-test failed")),
            "shader preflight RT self-test failed: {:?}", details.warnings);
        let (done, total) = progress.counts();
        anyhow::ensure!(done == total && total > 0, "shader preflight incomplete ({done}/{total})");
        log::info!("shader preflight child finished: {done}/{total} steps");
        Ok(receipt)
    }
}

impl ApplicationHandler for ShaderPreflightApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.result.is_none() {
            self.result = Some(self.run(event_loop));
            event_loop.exit();
        }
    }

    fn window_event(&mut self, _event_loop: &ActiveEventLoop, _id: WindowId, _event: WindowEvent) {}
}

/// Internal executable invocation: no saves, audio, simulation or visible window.
pub(crate) fn shader_preflight_child(path: &std::path::Path, request: &str) -> Result<()> {
    // A hard-killed parent must not leave the compiler running. The parent
    // owns the writer of this private stdin pipe until the attempt is reaped.
    std::thread::Builder::new().name("shader-compiler-parent-watch".into()).spawn(|| {
        use std::io::Read;
        let mut command = [0u8];
        if matches!(std::io::stdin().lock().read(&mut command), Ok(1)) && command == [b'C'] {
            vi_render::exit_cancelled_preflight();
        }
        std::process::exit(2);
    })?;
    let request: ShaderPreflightRequest = serde_json::from_str(request)?;
    vi_render::set_shader_recovery_scope(&request.scope());
    vi_render::set_shader_preflight_failures(request.failures);
    let event_loop = EventLoop::new()?;
    let mut handler = ShaderPreflightApp {
        settings: request.settings(),
        base_only: request.base_only,
        progress_path: path.with_file_name("progress.json"),
        result: None,
    };
    event_loop.run_app(&mut handler)?;
    let receipt = handler.result.context("shader preflight child did not run")??;
    // Success requires both a zero exit status and a complete receipt for this attempt.
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer(&mut file, &receipt)?;
    file.sync_all()?;
    Ok(())
}

#[derive(Debug)]
enum ShaderPreflightOutcome {
    Ready(ShaderPreflightReceipt),
    Interrupted(String),
    Failed(String),
    Cancelled,
}

/// Only native exceptions or signals can justify continuing through
/// isolated-cache recovery after the serial attempt.
fn preflight_interrupted(status: std::process::ExitStatus) -> bool {
    if cfg!(windows) {
        status.code().is_some_and(|code| (code as u32 & 0x8000_0000) != 0)
    } else {
        status.code().is_none()
    }
}

/// A preflight coordinator never owns GUI resources; the optional legacy splash
/// and the ordinary menu both supply only status publication and cancellation.
trait PreflightStatus {
    fn alive(&mut self) -> Result<bool>;
    fn update(&mut self, phase: &str, compiler: ShaderCompilerStatus, failed: bool);
    fn show_failure(&mut self, message: &str);
}

impl PreflightStatus for StartupSplash {
    fn alive(&mut self) -> Result<bool> { StartupSplash::alive(self) }
    fn update(&mut self, phase: &str, compiler: ShaderCompilerStatus, failed: bool) {
        StartupSplash::update(self, phase, compiler, failed);
    }
    fn show_failure(&mut self, message: &str) { StartupSplash::show_failure(self, message); }
}

#[derive(Clone)]
struct MenuPreflightStatus {
    status: Arc<std::sync::Mutex<ShaderStartupStatus>>,
    cancelled: Arc<AtomicBool>,
    started: Instant,
}

impl MenuPreflightStatus {
    fn new() -> Self {
        Self {
            status: Arc::new(std::sync::Mutex::new(ShaderStartupStatus {
                phase: "Shader preparation".into(), compiler: ShaderCompilerStatus::phase("Starting isolated compiler"),
                elapsed_seconds: 0, failed: false,
            })),
            cancelled: Arc::new(AtomicBool::new(false)), started: Instant::now(),
        }
    }
}

impl PreflightStatus for MenuPreflightStatus {
    fn alive(&mut self) -> Result<bool> { Ok(!self.cancelled.load(Ordering::Acquire)) }
    fn update(&mut self, phase: &str, compiler: ShaderCompilerStatus, failed: bool) {
        *self.status.lock().unwrap_or_else(|e| e.into_inner()) = ShaderStartupStatus {
            phase: phase.into(), compiler, elapsed_seconds: self.started.elapsed().as_secs(), failed,
        };
    }
    fn show_failure(&mut self, message: &str) {
        self.update("Shader preparation failed", ShaderCompilerStatus::phase(message), true);
    }
}

enum MenuPreflightEvent {
    Base(Arc<vi_render::ShaderCache>),
    Selected(GraphicsSettings),
}

struct MenuPreflight {
    shared: MenuPreflightStatus,
    receiver: Receiver<Result<MenuPreflightEvent>>,
}

impl MenuPreflight {
    fn spawn(gfx: &Gfx, requested: GraphicsSettings) -> Result<Self> {
        let shared = MenuPreflightStatus::new();
        let mut status = shared.clone();
        let (sender, receiver) = mpsc::channel();
        let device = gfx.gpu.device.clone();
        let info = gfx.gpu.adapter.get_info();
        let format = gfx.config.format;
        let safe = shader_preflight_safe_settings(requested);
        let requested_receipt = ShaderPreflightReceipt::of(&gfx.gpu, format, &requested);
        let safe_receipt = ShaderPreflightReceipt::of(&gfx.gpu, format, &safe);
        std::thread::Builder::new().name("menu-shader-preflight".into()).spawn(move || {
            let result = (|| -> Result<()> {
                // The fast renderer and model handles are a separate native proof.
                // Its cache and recovery journal never overlap the selected child.
                let mut base_request = ShaderPreflightRequest::new(requested);
                base_request.base_only = true;
                let mut expected = requested_receipt.clone();
                expected.scope = base_request.scope();
                let (receipt, failures) = shader_base_preflight_run(&mut base_request, &mut status)?;
                anyhow::ensure!(receipt == expected, "GPU or base shader selection changed since isolated preflight");
                vi_render::set_shader_recovery_scope(&base_request.scope());
                vi_render::set_shader_preflight_failures(failures);
                vi_render::mark_shader_preflight_complete();
                let cache = vi_render::ShaderCache::load_base_preflight(&device, &info).context("Loading verified base shader cache")?;
                anyhow::ensure!(!cache.recovery_exhausted(), "Base shader recovery exhausted");
                sender.send(Ok(MenuPreflightEvent::Base(cache))).context("Menu closed")?;
                log::info!("verified base shader receipt ready; starting selected mode compiler independently");
                #[cfg(debug_assertions)]
                if staged_startup_smoke_enabled() {
                    let delay = std::env::var("VI_TEST_STAGED_SELECTED_DELAY_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0).min(60_000);
                    let until = Instant::now() + Duration::from_millis(delay);
                    while Instant::now() < until && status.alive()? { std::thread::sleep(Duration::from_millis(50)); }
                }
                // Now run the existing full isolated crash/retry policy on the ordinary
                // cache path. Base world rendering may proceed concurrently.
                let mut graphics = requested;
                anyhow::ensure!(shader_preflight_run(&mut graphics, &mut status)?, "Selected shader preparation cancelled");
                let fallback = ShaderPreflightRequest::new(graphics).scope() != ShaderPreflightRequest::new(requested).scope();
                let expected = if fallback { safe_receipt } else { requested_receipt };
                anyhow::ensure!(SHADER_PREFLIGHT_RECEIPT.get() == Some(&expected), "GPU or selected shader mode changed since isolated preflight");
                sender.send(Ok(MenuPreflightEvent::Selected(graphics))).context("Menu closed")?;
                Ok(())
            })();
            if let Err(error) = result { let _ = sender.send(Err(error)); }
        })?;
        Ok(Self { shared, receiver })
    }

    fn status(&self) -> ShaderStartupStatus {
        let mut value = self.shared.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
        value.elapsed_seconds = self.shared.started.elapsed().as_secs();
        value
    }
}

impl Drop for MenuPreflight {
    fn drop(&mut self) { self.shared.cancelled.store(true, Ordering::Release); }
}

fn local_shader_failed(warmup: &crate::main_menu::ShaderWarmup) -> bool {
    let details = warmup.details();
    details.error.is_some() || details.warnings.iter().any(|w| w.starts_with("RT self-test failed"))
        || (!warmup.is_running() && warmup.progress().is_none_or(|(done, total)| total == 0 || done != total))
}

fn draw_menu_preflight(ctx: &egui::Context, status: &ShaderStartupStatus, error: Option<&str>) {
    egui::Area::new(egui::Id::new("isolated_shader_warmup"))
        .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -16.0])
        .order(egui::Order::Foreground).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_width((ctx.content_rect().width() - 48.0).clamp(0.0, 360.0));
                if let Some(error) = error {
                    ui.colored_label(egui::Color32::LIGHT_RED, "Shader preparation failed");
                    ui.label(error);
                    ui.label("Restart the game or change Graphics API in Settings.");
                } else {
                    ui.strong(&status.phase);
                    let total = status.compiler.total.max(1);
                    ui.add(egui::ProgressBar::new(status.compiler.done as f32 / total as f32)
                        .text(if status.compiler.total == 0 { "Preparing...".into() } else { format!("{}/{}", status.compiler.done, total) }));
                    ui.label(format!("{} s | {}", status.elapsed_seconds, status.compiler.stage));
                    if let Some(pipeline) = &status.compiler.pipeline { ui.label(pipeline); }
                    ui.small("You can use the menu while shaders are prepared.");
                }
            });
        });
}

impl App {
    fn isolated_preflight_pending(&self) -> bool {
        (!self.menu_base_ready && (self.menu_preflight_pending || self.menu_preflight.is_some()))
            || (self.selected_cache.is_some() && self.gfx.as_ref().is_none_or(|gfx| gfx.renderer.is_none()))
    }

    /// Only the initial verified native cache is required for the local base
    /// renderer. The selected optional local pipeline worker runs during play.
    fn start_local_precompile(&mut self) {
        if !std::mem::take(&mut self.menu_local_precompile_needed) { return; }
        if let Some(gfx) = &mut self.gfx {
            gfx.shader_optional_failed = false;
            gfx.shader_warmup = precompile_startup(&gfx.gpu, gfx.config.format, &self.game.graphics)
                .map(crate::main_menu::ShaderWarmup::new);
            log::info!("world entry: preparing optional process-local shader handles in background");
        }
    }

    fn poll_menu_preflight(&mut self) {
        if self.menu_preflight_pending && self.first_frame_logged && !self.quit_requested && !self.restart {
            self.menu_preflight_pending = false;
            if let Some(gfx) = &self.gfx {
                match MenuPreflight::spawn(gfx, self.game.graphics) {
                    Ok(preflight) => self.menu_preflight = Some(preflight),
                    Err(error) => self.menu_preflight_error = Some(error.to_string()),
                }
            }
        }
        let Some(preflight) = &self.menu_preflight else { return };
        let result = match preflight.receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("Shader preparation worker disconnected")),
        };
        match result {
            Ok(MenuPreflightEvent::Base(cache)) => {
                if let Some(gfx) = &mut self.gfx { gfx.gpu.pipeline_cache = Some(cache); }
                self.menu_base_ready = true;
            }
            Ok(MenuPreflightEvent::Selected(graphics)) => {
                self.menu_preflight = None;
                self.selected_graphics = Some(graphics);
            }
            Err(error) => {
                self.menu_preflight = None;
                if self.menu_base_ready {
                    log::error!("selected native shader preparation failed; staying with verified base rendering: {error:#}");
                    if let Some(menu) = &mut self.main_menu { menu.error = Some("Selected graphics unavailable; using compatibility rendering. Restart or change Graphics API.".into()); }
                    self.hud.notify("Selected graphics unavailable; using compatibility rendering".into(), self.game.time);
                } else {
                    log::error!("base shader preparation failed: {error:#}");
                    self.menu_preflight_error = Some(format!("{error:#}"));
                }
            }
        }
    }

    /// Import the selected cache only after the base device's shader jobs settle.
    /// Both caches have different crash journals and persistent paths. The local
    /// selected registry adopts existing base handles on the same GPU device.
    fn poll_selected_cache(&mut self) {
        if let Some(receiver) = &self.selected_cache {
            let result = match receiver.try_recv() {
                Ok(result) => result,
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("Selected cache worker disconnected")),
            };
            self.selected_cache = None;
            let verified = self.selected_graphics.take().expect("selected receipt");
            match result {
                Ok(cache) => {
                    let g = &mut self.game.graphics;
                    g.tracer = verified.tracer;
                    g.ray_tracing = verified.ray_tracing;
                    g.progressive = verified.progressive;
                    g.gi = verified.gi;
                    g.hvic = verified.hvic;
                    g.dust = verified.dust;
                    g.taa = verified.taa;
                    g.bloom = verified.bloom;
                    g.quality = verified.quality;
                    if let Some(gfx) = &mut self.gfx {
                        if !self.stand_in { if let Some(renderer) = &mut gfx.renderer { renderer.use_verified_selected_cache(cache.clone()); } }
                        gfx.gpu.pipeline_cache = Some(cache);
                    }
                    self.menu_selected_ready = true;
                    self.menu_local_precompile_needed = true;
                    if !self.stand_in && self.gfx.as_ref().is_some_and(|gfx| gfx.renderer.is_some()) {
                        self.start_local_precompile();
                    }
                    log::info!("selected mode receipt/cache verified; optional effects may activate without replacing the world");
                }
                Err(error) => {
                    log::error!("selected cache could not be imported; staying with verified base rendering: {error:#}");
                    if let Some(menu) = &mut self.main_menu { menu.error = Some("Selected graphics unavailable; using compatibility rendering. Restart or change Graphics API.".into()); }
                    self.hud.notify("Selected graphics unavailable; using compatibility rendering".into(), self.game.time);
                }
            }
            return;
        }
        if self.selected_graphics.is_none() || self.handover.is_some()
            || self.network_renderer.as_ref().is_some_and(|job| job.receiver.is_some()) { return; }
        let Some(gfx) = &self.gfx else { return };
        if vi_render::pipeline_jobs_pending() || gfx.renderer.as_ref().is_some_and(VoxelRenderer::base_shader_jobs_pending) { return; }
        let device = gfx.gpu.device.clone();
        let info = gfx.gpu.adapter.get_info();
        let base = gfx.gpu.pipeline_cache.clone();
        let (sender, receiver) = mpsc::channel();
        let spawned = std::thread::Builder::new().name("selected-shader-cache".into()).spawn(move || {
            let result = (|| -> Result<Arc<vi_render::ShaderCache>> {
                let cache = vi_render::ShaderCache::load(&device, &info).context("Loading verified selected shader cache")?;
                anyhow::ensure!(!cache.recovery_exhausted(), "Selected shader recovery exhausted");
                if let Some(base) = &base { cache.adopt_base_registry(base); }
                Ok(cache)
            })();
            let _ = sender.send(result);
        });
        match spawned {
            Ok(_) => self.selected_cache = Some(receiver),
            Err(error) => { self.selected_graphics = None; log::error!("Could not start selected cache import: {error}"); }
        }

    }
}

fn shader_preflight_attempt(request: &ShaderPreflightRequest, reset: bool, splash: &mut impl PreflightStatus, phase: &str)
    -> Result<ShaderPreflightOutcome>
{
    if !splash.alive()? { return Ok(ShaderPreflightOutcome::Cancelled); }
    splash.update(phase, ShaderCompilerStatus::phase("Запуск изолированного компилятора"), false);
    let scratch = startup_scratch("vi-shader-preflight")?;
    let receipt_path = scratch.join("receipt.json");
    let progress_path = scratch.join("progress.json");
    // Unique attempt directory, with no inherited path or stale receipt.
    let result = (|| {
        let mut command = startup_child_command()?;
        command.arg(SHADER_PREFLIGHT_CHILD).arg(&receipt_path).arg(serde_json::to_string(request)?);
        if request.base_only {
            if let Some(dir) = vi_render::ShaderCache::base_preflight_cache_dir() { command.env("VI_SHADER_CACHE_DIR", dir); }
        }
        if !reset { command.env_remove("VI_SHADER_RECOVERY_RESET"); }
        let mut child = command.spawn().context("starting shader preflight subprocess")?;
        let pid = child.id();
        let timeout = std::env::var("VI_SHADER_PREFLIGHT_TIMEOUT_SECS").ok()
            .and_then(|value| value.parse::<u64>().ok()).unwrap_or(600).clamp(10, 3600);
        let deadline = Instant::now() + Duration::from_secs(timeout);
        log::info!("shader preflight: started child PID={pid}, timeout={timeout}s");
        let mut latest = ShaderCompilerStatus::phase("Инициализация изолированного процесса");
        let status = loop {
            // Window close is a cancellation, not a shader failure. An
            // unavailable UI is also a reason not to continue invisibly.
            match splash.alive() {
                Ok(true) => {}
                outcome => {
                    // Give the watchdog a chance to clear unfinished driver calls.
                    use std::io::Write;
                    if let Some(input) = child.stdin.as_mut() { let _ = input.write_all(b"C"); }
                    let until = Instant::now() + Duration::from_secs(1);
                    while Instant::now() < until && matches!(child.try_wait(), Ok(None)) {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    if !matches!(child.try_wait(), Ok(Some(_))) { let _ = child.kill(); }
                    child.wait().context("reaping cancelled shader compiler")?;
                    return match outcome {
                        Ok(false) => Ok(ShaderPreflightOutcome::Cancelled),
                        Err(error) => Err(error),
                        Ok(true) => unreachable!(),
                    };
                }
            }
            if let Some(status) = read_startup_status::<ShaderCompilerStatus>(&progress_path) {
                latest = status;
            }
            splash.update(phase, latest.clone(), false);
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() < deadline => std::thread::sleep(STARTUP_WINDOW_POLL),
                Ok(None) => {
                    let _ = child.kill();
                    child.wait().context("reaping timed-out shader preflight child")?;
                    return Ok(ShaderPreflightOutcome::Failed(format!(
                        "shader preflight child PID={pid} timed out after {timeout}s; terminated")));
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(error).context("polling shader preflight child");
                }
            }
        };
        log::info!("shader preflight child PID={pid} ended with {status}");
        if !status.success() {
            let message = format!("shader preflight child PID={pid} exited with {status}; see its diagnostic log");
            return Ok(if preflight_interrupted(status) { ShaderPreflightOutcome::Interrupted(message) }
                else { ShaderPreflightOutcome::Failed(message) });
        }
        let receipt: ShaderPreflightReceipt = serde_json::from_slice(
            &std::fs::read(&receipt_path).context("shader preflight returned no receipt")?)?;
        anyhow::ensure!(receipt.scope == request.scope(), "shader preflight receipt selection mismatch");
        Ok(ShaderPreflightOutcome::Ready(receipt))
    })();
    let _ = std::fs::remove_dir_all(&scratch);
    result
}

fn shader_preflight_safe_settings(mut graphics: GraphicsSettings) -> GraphicsSettings {
    // Change only runtime graphics for this launch, not world, saves, assets or
    // the settings file here. Custom prevents automatic quality calibration from
    // immediately re-enabling a failed optional effect.
    graphics.tracer = vi_render::RenderMode::Standard;
    graphics.ray_tracing = graphics::RayTracing::Off;
    graphics.progressive = 1;
    graphics.gi = false;
    graphics.hvic = false;
    graphics.dust = false;
    graphics.taa = false;
    graphics.bloom = 0.0;
    graphics.quality = crate::quality::Quality::Custom;
    graphics
}

/// Base rendering is a temporary presentation fallback, not a graphics preset.
/// Preserve the chosen tier's caps (particularly Potato on low-end GPUs).
fn startup_base_settings(requested: GraphicsSettings) -> GraphicsSettings {
    let mut temporary = shader_preflight_safe_settings(requested);
    temporary.quality = requested.quality;
    temporary
}

/// Native startup compiler runs first in the sacrificial process. Native errors
/// cannot unwind the main game and no known interrupted configuration is used
/// unless a subsequent isolated preflight has completed successfully.
pub(crate) fn shader_preflight_startup(settings: &mut GraphicsSettings) -> Result<bool> {
    if !menu_preflight_enabled() { return Ok(true); }
    let Some(mut splash) = StartupSplash::start(settings.monitor)? else { return Ok(false); };
    let success = shader_preflight_run(settings, &mut splash)?;
    if success {
        *ACTIVE_STARTUP_SPLASH.lock().unwrap_or_else(|e| e.into_inner()) = Some(splash);
    }
    Ok(success)
}

fn menu_preflight_enabled() -> bool { std::env::var("VI_SHADER_PREFLIGHT").as_deref() != Ok("0") }

fn shader_base_preflight_run(request: &mut ShaderPreflightRequest, status: &mut impl PreflightStatus)
    -> Result<(ShaderPreflightReceipt, usize)> {
    debug_assert!(request.base_only);
    let mut last_error = String::new();
    for attempt in 0..SHADER_PREFLIGHT_ATTEMPTS {
        request.failures = attempt;
        let phase = format!("Preparing initial world renderer ({}/{})", attempt + 1, SHADER_PREFLIGHT_ATTEMPTS);
        match shader_preflight_attempt(request, attempt == 0, status, &phase)? {
            ShaderPreflightOutcome::Ready(receipt) => return Ok((receipt, attempt)),
            ShaderPreflightOutcome::Cancelled => anyhow::bail!("Base shader preparation cancelled"),
            ShaderPreflightOutcome::Interrupted(error) => { last_error = error; }
            ShaderPreflightOutcome::Failed(error) => {
                last_error = error;
                if attempt >= 2 { break; }
            }
        }
        log::warn!("{last_error}; retrying isolated base renderer");
    }
    anyhow::bail!("No safe base renderer was prepared: {last_error}")
}

fn shader_preflight_run(settings: &mut GraphicsSettings, splash: &mut impl PreflightStatus) -> Result<bool> {
    if std::env::var("VI_SHADER_PREFLIGHT").as_deref() == Ok("0") {
        log::warn!("shader preflight disabled by VI_SHADER_PREFLIGHT=0");
        return Ok(true);
    }
    let initial = ShaderPreflightRequest::new(*settings);
    let safe = ShaderPreflightRequest::new(shader_preflight_safe_settings(*settings));
    let mut requests = vec![initial];
    if requests[0].scope() != safe.scope() { requests.push(safe); }
    let mut last_error = "no shader preflight attempted".to_owned();
    for (candidate, request) in requests.iter_mut().enumerate() {
        for attempt in 0..SHADER_PREFLIGHT_ATTEMPTS {
            request.failures = attempt;
            let phase = if candidate == 0 {
                format!("Компиляция шейдеров — попытка {}/{}", attempt + 1, SHADER_PREFLIGHT_ATTEMPTS)
            } else {
                format!("Режим совместимости — попытка {}/{}", attempt + 1, SHADER_PREFLIGHT_ATTEMPTS)
            };
            let outcome = match shader_preflight_attempt(request, candidate == 0 && attempt == 0, splash, &phase) {
                Ok(outcome) => outcome,
                Err(error) => {
                    splash.show_failure(&error.to_string());
                    return Err(error);
                }
            };
            match outcome {
                ShaderPreflightOutcome::Ready(receipt) => {
                    if candidate != 0 {
                        log::warn!("shader preflight: using verified software compatibility settings this launch after {last_error}");
                        let _ = SHADER_PREFLIGHT_FALLBACK.set(ShaderPreflightFallback {
                            requested: *settings, active: request.settings(),
                        });
                    }
                    *settings = request.settings();
                    vi_render::set_shader_recovery_scope(&request.scope());
                    vi_render::set_shader_preflight_failures(attempt);
                    vi_render::mark_shader_preflight_complete();
                    let _ = SHADER_PREFLIGHT_RECEIPT.set(receipt);
                    if !splash.alive()? { return Ok(false); }
                    splash.update("Проверка завершена", ShaderCompilerStatus::phase("Подготовка игрового окна"), false);
                    return Ok(true);
                }
                ShaderPreflightOutcome::Interrupted(message) => {
                    last_error = message;
                    log::warn!("{last_error}; isolated retry {}/{}", attempt + 1, SHADER_PREFLIGHT_ATTEMPTS);
                    splash.update("Восстановление после сбоя драйвера", ShaderCompilerStatus::phase("Подготовка следующей попытки"), false);
                }
                ShaderPreflightOutcome::Failed(message) => {
                    last_error = message;
                    log::error!("{last_error}");
                    // No native marker is required to retry a timeout or a
                    // failed compiler/self-test at the original selection.
                    if attempt >= 2 { break; }
                    splash.update("Повторная компиляция", ShaderCompilerStatus::phase("Подготовка следующей попытки"), false);
                }
                ShaderPreflightOutcome::Cancelled => {
                    log::info!("shader startup cancelled by user");
                    return Ok(false);
                }
            }
        }
    }
    splash.show_failure(&last_error);
    anyhow::bail!("Shader preflight could not prepare a safe startup configuration. {last_error}. Update the GPU driver or inspect diagnostic logs; the main renderer was not started.")
}

#[cfg(test)]
mod shader_preflight_tests {
    use super::*;

    #[test]
    fn staged_base_receipt_has_a_distinct_scope_and_request_roundtrip() {
        let selected = ShaderPreflightRequest::new(GraphicsSettings::default());
        let mut base = ShaderPreflightRequest::new(GraphicsSettings::default());
        base.base_only = true;
        assert_ne!(base.scope(), selected.scope());
        let restored: ShaderPreflightRequest = serde_json::from_str(&serde_json::to_string(&base).unwrap()).unwrap();
        assert!(restored.base_only);
        assert_eq!(restored.scope(), base.scope());
        assert_eq!(restored.settings().tracer, selected.settings().tracer);
    }

    #[test]
    fn menu_shader_progress_is_shared_and_cancelled_without_a_window() {
        let mut status = MenuPreflightStatus::new();
        let reader = status.clone();
        status.update("test", ShaderCompilerStatus { stage: "world".into(), pipeline: Some("lighting".into()), done: 3, total: 14 }, false);
        assert_eq!(reader.status.lock().unwrap().compiler.done, 3);
        assert!(status.alive().unwrap());
        reader.cancelled.store(true, Ordering::Release);
        assert!(!status.alive().unwrap());
    }


    #[test]
    fn startup_window_title_reports_real_stages_and_attempt() {
        let status = ShaderStartupStatus {
            phase: "Режим совместимости — попытка 2/5".into(),
            compiler: ShaderCompilerStatus {
                stage: shader_stage_label("Hardware RT").into(),
                pipeline: Some("primary ray pass".into()),
                done: 4, total: 14,
            },
            elapsed_seconds: 31,
            failed: false,
        };
        let title = status.title();
        assert!(title.contains("4/14") && title.contains("2/5") && title.contains("31 с"));
        assert!(title.contains("Аппаратная трассировка"));
        let decoded: ShaderStartupStatus = serde_json::from_slice(&serde_json::to_vec(&status).unwrap()).unwrap();
        assert_eq!(decoded, status);
        let unknown = ShaderCompilerStatus::phase("Выбор видеокарты");
        assert_eq!(unknown.steps_label(), "Подготовка…");
        assert_eq!(unknown.total, 0);
    }

    #[test]
    fn wire_request_preserves_transient_shader_selection() {
        let settings = GraphicsSettings {
            tracer: vi_render::RenderMode::Dda,
            progressive: 4,
            hvic: false,
            gi: true,
            dust: false,
            taa: true,
            ..Default::default()
        };
        let mut request = ShaderPreflightRequest::new(settings);
        let original_scope = request.scope();
        request.failures = 2;
        let decoded: ShaderPreflightRequest = serde_json::from_str(&serde_json::to_string(&request).unwrap()).unwrap();
        assert_eq!(original_scope, decoded.scope());
        assert_eq!(decoded.failures, 2);
        let restored = decoded.settings();
        assert_eq!(restored.tracer, settings.tracer);
        assert_eq!(restored.progressive, settings.progressive);
        assert_eq!(restored.hvic, settings.hvic);
        assert_eq!(restored.gi, settings.gi);
        assert_eq!(restored.dust, settings.dust);
        assert_eq!(restored.taa, settings.taa);
    }

    #[test]
    fn software_fallback_changes_only_shader_and_quality_settings() {
        let settings = GraphicsSettings {
            ray_tracing: graphics::RayTracing::On,
            tracer: vi_render::RenderMode::Rt,
            gi: true,
            hvic: true,
            dust: true,
            taa: true,
            bloom: 1.0,
            monitor: 2,
            ..Default::default()
        };
        let fallback = shader_preflight_safe_settings(settings);
        assert_eq!(fallback.ray_tracing, graphics::RayTracing::Off);
        assert_eq!(fallback.tracer, vi_render::RenderMode::Standard);
        assert!(!fallback.gi && !fallback.hvic && !fallback.dust && !fallback.taa);
        assert_eq!(fallback.bloom, 0.0);
        assert_eq!(fallback.progressive, 1);
        assert_eq!(fallback.monitor, settings.monitor);
        assert_eq!(fallback.ranges, settings.ranges);
        assert_eq!(fallback.backend, settings.backend);
        assert_ne!(ShaderPreflightRequest::new(fallback).scope(), ShaderPreflightRequest::new(settings).scope());
    }

    #[test]
    fn automatic_fallback_does_not_overwrite_preferences_on_exit() {
        let requested = GraphicsSettings {
            ray_tracing: graphics::RayTracing::On, gi: true, dust: true, bloom: 0.8,
            ..Default::default()
        };
        let active = shader_preflight_safe_settings(requested);
        let fallback = ShaderPreflightFallback { requested, active };
        let persisted = fallback.persist(GraphicsSettings { monitor: 3, ..active });
        assert_eq!(persisted.monitor, 3);
        assert_eq!(persisted.ray_tracing, requested.ray_tracing);
        assert_eq!(persisted.gi, requested.gi);
        assert_eq!(persisted.dust, requested.dust);
        assert_eq!(persisted.bloom, requested.bloom);
        assert_eq!(persisted.quality, requested.quality);
        let changed = fallback.persist(GraphicsSettings { bloom: 0.3, ..active });
        assert_eq!(changed.bloom, 0.3);
        assert_eq!(changed.quality, active.quality);
    }

    #[test]
    fn only_native_exit_is_retried() {
        #[cfg(windows)]
        {
            use std::os::windows::process::ExitStatusExt;
            assert!(preflight_interrupted(std::process::ExitStatus::from_raw(0xc0000005)));
            assert!(!preflight_interrupted(std::process::ExitStatus::from_raw(1)));
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert!(preflight_interrupted(std::process::ExitStatus::from_raw(11)));
            assert!(!preflight_interrupted(std::process::ExitStatus::from_raw(1 << 8)));
        }
    }
}

impl Gfx {
    fn new(event_loop: &ActiveEventLoop, game: &Game, world_visible: bool, recovering: bool, menu_only: bool) -> Result<Self> {
        let monitor = monitor_by_index(event_loop.available_monitors(), game.graphics.monitor);
        // On Windows retain the responsive status window until the real
        // renderer and its UI exist, rather than covering it with a blank window.
        let hide_until_ready = cfg!(windows) && startup_splash_present();
        let mut attributes = Window::default_attributes()
            .with_title("Voxel Industry")
            .with_inner_size(LogicalSize::new(1600.0, 900.0))
            .with_visible(!hide_until_ready)
            .with_fullscreen(game.graphics.fullscreen.then(|| Fullscreen::Borderless(monitor.clone())));
        if let Some(monitor) = monitor.as_ref().filter(|_| !game.graphics.fullscreen) {
            attributes = attributes.with_position(centered_on(monitor, LogicalSize::new(1600.0, 900.0).to_physical(monitor.scale_factor())));
        }
        let started = Instant::now();
        let window = Arc::new(event_loop.create_window(attributes)?);
        let created = started.elapsed();
        let instance = game.graphics_backend.instance();
        let surface = instance.create_surface(window.clone())?;
        let instanced = started.elapsed();
        // Use precisely the same adapter selection policy as the preflight child.
        let gpu = if recovering {
            pollster::block_on(Gpu::new(instance, Some(&surface)))?
        } else if menu_only {
            let settings = game.graphics;
            let (forced, setting) = (settings.tracer != vi_render::RenderMode::Standard, settings.ray_tracing);
            pollster::block_on(Gpu::menu_device(instance, Some(&surface), |info| {
                forced || setting == graphics::RayTracing::On || graphics::gpu_may_support_ray_tracing(info.device_type)
            }))?
        } else { startup_gpu(instance, &surface, &game.graphics)? };
        log::info!(
            "window {:.0} ms, graphics instance {:.0} ms, device {:.0} ms",
            created.as_secs_f32() * 1000.0,
            (instanced - created).as_secs_f32() * 1000.0,
            (started.elapsed() - instanced).as_secs_f32() * 1000.0
        );

        let caps = surface.get_capabilities(&gpu.adapter);
        let format = startup_surface_format(&gpu, &surface)?;
        if let Some(expected) = SHADER_PREFLIGHT_RECEIPT.get().filter(|_| !recovering) {
            let current = ShaderPreflightReceipt::of(&gpu, format, &game.graphics);
            anyhow::ensure!(*expected == current,
                "GPU or shader selection changed since preflight: expected {expected:?}; selected {current:?}");
            log::info!("shader preflight receipt matched; creating process-local GPU handles");
        }
        anyhow::ensure!(startup_splash_alive()?, "shader startup cancelled");
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: game.graphics.present_mode(&caps.present_modes),
            desired_maximum_frame_latency: 1,
            alpha_mode: caps.alpha_modes[0],
            color_space: wgpu::SurfaceColorSpace::Auto,
            view_formats: vec![],
        };
        surface.configure(&gpu.device, &config);
        #[cfg(windows)]
        log_vulkan_presentation_hooks();
        log::info!("presentation mode: {:?}, render resolution: {:.0}%", config.present_mode, game.graphics.effective_scale(config.height) * 100.0);
        let preview = StartupPreview::new_cached(&gpu.device, format, gpu.pipeline_cache.as_deref());

        let mut shader_warmup = None;
        let renderer = if world_visible {
            let built = Instant::now();
            let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, format, &game.world, gpu.pipeline_cache.clone());
            renderer.set_world_visible(true);
            game.graphics.apply_to_renderer(&mut renderer);
            renderer.render_mode = startup_selection(&game.graphics, &gpu).mode;
            renderer.prepare_active_pipelines(&gpu.device);
            log::info!("renderer built in {:.0} ms", built.elapsed().as_secs_f32() * 1000.0);
            Some(renderer)
        } else {
            if !menu_only {
                shader_warmup = precompile_startup(&gpu, format, &game.graphics)
                    .map(crate::main_menu::ShaderWarmup::new);
            }
            log::info!("deferring hidden stand-in renderer until the generated moon is ready");
            None
        };
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui_ctx.viewport_id(),
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(&gpu.device, format, egui_wgpu::RendererOptions { dithering: false, ..Default::default() });
        anyhow::ensure!(startup_splash_alive()?, "shader startup cancelled");
        if hide_until_ready { window.set_visible(true); }
        Ok(Self {
            window,
            surface,
            config,
            gpu,
            renderer,
            preview,
            shader_warmup,
            shader_optional_failed: false,
            egui_ctx,
            egui_state,
            egui_renderer,
            frame_done: Arc::new(AtomicBool::new(true)),
            present_modes: caps.present_modes,
            surface_recovery: SurfaceRecovery::default(),
            window_occluded: false,
            applied_monitor: game.graphics.monitor,
            rt_entry_scale: Default::default(),
            software_recovery: recovering,
        })
    }

    fn can_present(&self, now: Instant) -> bool {
        let size = self.window.inner_size();
        !self.window_occluded && !self.window.is_minimized().unwrap_or(false)
            && size.width != 0 && size.height != 0
            && self.surface_recovery.ready(now)
    }

    /// Called only with a drawable window, no current surface texture and
    /// after the preceding GPU frame completes.
    fn apply_graphics(&mut self, settings: &GraphicsSettings) -> Result<bool> {
        let size = self.window.inner_size();
        let (width, height) = (size.width, size.height);
        // Current native size is authoritative (a resize event may be coalesced).
        // Minimize or resize may race the preceding can_present call.
        if width == 0 || height == 0 || self.window.is_minimized().unwrap_or(false) {
            return Ok(false);
        }
        let mut configure = std::mem::take(&mut self.surface_recovery.reconfigure);
        if std::mem::take(&mut self.surface_recovery.recreate) {
            let surface = self.gpu.instance.create_surface(self.window.clone()).context("recreating lost presentation surface")?;
            let caps = surface.get_capabilities(&self.gpu.adapter);
            anyhow::ensure!(caps.formats.contains(&self.config.format) && !caps.alpha_modes.is_empty(),
                "recreated presentation surface no longer supports the renderer format");
            self.present_modes = caps.present_modes;
            self.config.alpha_mode = caps.alpha_modes[0];
            // Drop old surface before configuring the replacement's swapchain.
            self.surface = surface;
            configure = true;
        }
        if (self.config.width, self.config.height) != (width, height) {
            self.config.width = width;
            self.config.height = height;
            configure = true;
        }
        let mode = if self.surface_recovery.safe_fifo {
            wgpu::PresentMode::Fifo
        } else {
            settings.present_mode(&self.present_modes)
        };
        let latency = if self.surface_recovery.safe_fifo { 2 } else { 1 };
        if self.config.present_mode != mode || self.config.desired_maximum_frame_latency != latency {
            self.config.present_mode = mode;
            self.config.desired_maximum_frame_latency = latency;
            configure = true;
        }
        if configure {
            log::info!("configuring presentation: {mode:?}, maximum frame latency={latency}, {width}x{height}, recovery={}",
                self.surface_recovery.failures);
            self.surface.configure(&self.gpu.device, &self.config);
        }
        let monitor_changed = self.applied_monitor != settings.monitor;
        if monitor_changed {
            self.applied_monitor = settings.monitor;
        }
        let target = monitor_by_index(self.window.available_monitors(), settings.monitor);
        if self.window.fullscreen().is_some() != settings.fullscreen || (monitor_changed && settings.fullscreen) {
            self.window.set_fullscreen(settings.fullscreen.then(|| Fullscreen::Borderless(target.clone())));
        } else if monitor_changed {
            if let Some(monitor) = target {
                let size = self.window.outer_size();
                self.window.set_outer_position(centered_on(&monitor, size));
            }
        }
        // Fullscreen/monitor changes above can immediately alter the window.
        let new_size = self.window.inner_size();
        Ok(self.can_present(Instant::now()) && (new_size.width, new_size.height) == (width, height))
    }

    fn frame_ready(&self) -> Result<bool> {
        anyhow::ensure!(!self.gpu.is_lost(), "GPU device lost before frame");
        self.gpu.device.poll(wgpu::PollType::Poll).context("polling submitted frame")?;
        anyhow::ensure!(!self.gpu.is_lost(), "GPU device lost while polling frame");
        Ok(self.frame_done.load(Ordering::Acquire))
    }
}

#[cfg(vi_eos)]
#[derive(Default)]
struct LobbySaveTransfer {
    rules_override: Option<vi_core::config::WorldRules>,
    tutorial_override: Option<bool>,
    selected: Option<std::path::PathBuf>,
    resume_host_checkpoint: bool,
    start_roster: Option<crate::eos::LobbySnapshot>,
    host: Option<HostSaveTransfer>,
    incoming: Option<crate::lobby_transfer::Incoming>,
    verified: bool,
    context: Option<[u8; 32]>,
    preparation: Option<LobbyPreparation>,
    prepared_game: Option<Game>,
    generated_image: Option<std::sync::Arc<Vec<u8>>>,
    pending_ack: Option<(String, crate::lobby_transfer::Manifest)>,
    round: u64,
    preparation_failed: bool,
    ready_manifest: Option<crate::lobby_transfer::Manifest>,
    start_manifest: Option<crate::lobby_transfer::Manifest>,
}

#[cfg(vi_eos)]
struct LobbyPreparation {
    round: u64,
    reply: std::sync::mpsc::Receiver<anyhow::Result<(Game, Option<std::sync::Arc<Vec<u8>>>)>>,
    acknowledgement: Option<(String, crate::lobby_transfer::Manifest)>,
}

#[cfg(vi_eos)]
struct HostSaveTransfer {
    manifest: crate::lobby_transfer::Manifest,
    image: std::sync::Arc<Vec<u8>>,
    peers: std::collections::BTreeMap<String, (Option<usize>, bool)>,
}

#[cfg(vi_eos)]
impl LobbySaveTransfer {
    fn prepare(
        &mut self,
        image: std::sync::Arc<Vec<u8>>,
        materials: &std::sync::Arc<vi_core::MaterialRegistry>,
        acknowledgement: Option<(String, crate::lobby_transfer::Manifest)>,
    ) -> anyhow::Result<()> {
        let (sender, reply) = std::sync::mpsc::sync_channel(1);
        let materials = materials.clone();
        std::thread::Builder::new().name("lobby-world".into()).spawn(move || {
            let _ = sender.send(crate::save::prepare_lobby_game(&image, materials).map(|game| (game, None)));
        })?;
        self.preparation = Some(LobbyPreparation { round: self.round, reply, acknowledgement });
        Ok(())
    }

    fn prepare_new_world(
        &mut self,
        materials: &std::sync::Arc<vi_core::MaterialRegistry>,
    ) -> anyhow::Result<()> {
        let (sender, reply) = std::sync::mpsc::sync_channel(1);
        let materials = materials.clone();
        let rules = self.rules_override.unwrap_or_default();
        let tutorial_enabled = self.tutorial_override.unwrap_or(true);
        std::thread::Builder::new().name("lobby-new-world".into()).spawn(move || {
            let config = vi_core::config::WorldConfig {
                seed: crate::worldgen::random_seed(),
                rules,
                ..Default::default()
            };
            let result = crate::save::create_lobby_world(config, materials.clone(), tutorial_enabled)
                .and_then(|(game, image)| {
                    // Host and guests must restore through the exact same save path.
                    drop(game);
                    let game = crate::save::prepare_lobby_game(&image, materials)?;
                    Ok((game, Some(std::sync::Arc::new(image))))
                });
            let _ = sender.send(result);
        })?;
        self.preparation = Some(LobbyPreparation { round: self.round, reply, acknowledgement: None });
        Ok(())
    }

    fn tick(
        &mut self,
        client: &mut crate::eos::LobbyClient,
        lobby: &crate::eos::LobbySnapshot,
        materials: &std::sync::Arc<vi_core::MaterialRegistry>,
    ) -> anyhow::Result<()> {
        use crate::lobby_transfer::{self, Frame, Incoming, Manifest};
        use sha2::{Digest, Sha256};
        use std::io::Read;

        let ready_revision = lobby.save_revision.as_ref().filter(|_| {
            !lobby.members.is_empty() && lobby.ready_ids.len() == lobby.members.len()
        });
        let context = ready_revision.map(|revision| {
            let mut ids = lobby.members.clone();
            ids.sort_unstable();
            let mut hash = Sha256::new();
            hash.update(revision);
            hash.update(&lobby.owner_id);
            for id in ids {
                hash.update(id);
            }
            hash.finalize().into()
        });
        // A running lobby may gain waiting participants between Start being
        // sent and received. Keep the exact verified preparation roster.
        let context = if lobby.running && self.verified { self.context } else { context };
        if self.context != context {
            self.start_roster = context.map(|_| lobby.clone());
            self.host = None;
            self.incoming = None;
            self.verified = false;
            self.context = context;
            self.round = self.round.wrapping_add(1);
            self.prepared_game = None;
            self.generated_image = None;
            self.pending_ack = None;
            self.preparation_failed = false;
            self.ready_manifest = None;
            self.start_manifest = None;
        }
        if let Some(preparation) = self.preparation.take() {
            let result = match preparation.reply.try_recv() {
                Ok(result) => result,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.preparation = Some(preparation);
                    return Ok(());
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Err(anyhow::anyhow!("Поток подготовки мира завершился."))
                }
            };
            if preparation.round == self.round {
                self.preparation_failed = result.is_err();
                let (game, image) = result?;
                self.prepared_game = Some(game);
                self.generated_image = image;
                self.pending_ack = preparation.acknowledgement;
            }
        }
        if let Some((owner, manifest)) = &self.pending_ack {
            client.send(owner, &manifest.ack())?;
            self.ready_manifest = Some(*manifest);
            self.pending_ack = None;
            self.verified = true;
        }
        if self.preparation_failed {
            return Ok(());
        }
        let Some(context) = context else { return Ok(()) };
        let is_owner = lobby.local_id == lobby.owner_id;
        if is_owner && self.host.is_none() {
            let generated = lobby.save_name.is_none();
            let image = if generated {
                let Some(image) = self.generated_image.take() else {
                    self.prepare_new_world(materials)?;
                    return Ok(());
                };
                image
            } else {
                let path = self.selected.as_ref().ok_or_else(|| anyhow::anyhow!("Путь к выбранному сохранению недоступен."))?;
                let mut image = Vec::new();
                std::fs::File::open(path)?.take(lobby_transfer::MAX_SAVE as u64 + 1).read_to_end(&mut image)?;
                if self.rules_override.is_some() || self.tutorial_override.is_some() {
                    image = crate::save::rewrite_lobby_settings(&image, self.rules_override, self.tutorial_override)?;
                }
                std::sync::Arc::new(image)
            };
            let mut nonce = [0; 8];
            getrandom::fill(&mut nonce).map_err(|error| anyhow::anyhow!("{error}"))?;
            let manifest = Manifest::from_bytes(u64::from_le_bytes(nonce), &image, context)
                .ok_or_else(|| anyhow::anyhow!("Сохранение пустое или превышает 64 МиБ."))?;
            let peers = lobby.members.iter().filter(|id| *id != &lobby.local_id)
                .map(|id| (id.clone(), (None, false))).collect();
            if !generated {
                self.prepare(image.clone(), materials, None)?;
            }
            self.host = Some(HostSaveTransfer { manifest, image, peers });
            return Ok(());
        }
        for _ in 0..96 {
            let Some((sender, packet)) = client.receive()? else { break };
            match lobby_transfer::decode(&packet) {
                Some(Frame::Ack { id, hash }) if is_owner => {
                    if let Some(host) = &mut self.host {
                        if id == host.manifest.id && hash == host.manifest.hash {
                            if let Some((offset, verified)) = host.peers.get_mut(&sender) {
                                if *offset == Some(host.image.len()) {
                                    *verified = true;
                                }
                            }
                        }
                    }
                }
                Some(Frame::Start(manifest)) if !is_owner && sender == lobby.owner_id => {
                    anyhow::ensure!(self.verified && self.ready_manifest == Some(manifest) && manifest.context == context && self.prepared_game.is_some(), "Invalid lobby start");
                    self.start_manifest = Some(manifest);
                    return Ok(());
                }
                Some(Frame::Begin(manifest))
                    if !is_owner && sender == lobby.owner_id && manifest.context == context =>
                {
                    if self.ready_manifest == Some(manifest) && self.prepared_game.is_some() {
                        self.pending_ack = Some((sender, manifest));
                    } else if self.incoming.as_ref().is_none_or(|incoming| incoming.manifest != manifest) {
                        self.incoming = Some(Incoming::new(manifest));
                        self.verified = false;
                    }
                }
                Some(Frame::Chunk { id, offset, data }) if !is_owner && sender == lobby.owner_id => {
                    let Some(incoming) = &mut self.incoming else { continue };
                    if incoming.manifest.id == id && incoming.append(offset, data).map_err(anyhow::Error::msg)? {
                        let incoming = self.incoming.take().unwrap();
                        let manifest = incoming.manifest;
                        self.prepare(std::sync::Arc::new(incoming.into_bytes()), materials, Some((sender, manifest)))?;
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        if let Some(host) = self.host.as_mut().filter(|_| self.prepared_game.is_some()) {
            for (peer, (offset, _)) in &mut host.peers {
                if offset.is_none() {
                    if let Err(error) = client.send(peer, &host.manifest.begin()) {
                        log::debug!("Lobby manifest send to {peer} deferred: {error:#}");
                        continue;
                    }
                    *offset = Some(0);
                }
                for _ in 0..32 {
                    let Some((packet, next)) = host.manifest.chunk(&host.image, offset.unwrap()) else { break };
                    if let Err(error) = client.send(peer, &packet) {
                        log::debug!("Lobby image send to {peer} deferred: {error:#}");
                        break;
                    }
                    *offset = Some(next);
                }
            }
            self.verified = host.peers.values().all(|(_, verified)| *verified);
            if self.verified { self.ready_manifest = Some(host.manifest); }
        }
        Ok(())
    }
}

#[cfg(vi_eos)]
#[derive(Default)]
struct LobbyOwnerState { owner: Option<String>, reset_pending: bool }
#[cfg(vi_eos)]
impl LobbyOwnerState {
    fn observe(&mut self, snapshot: &crate::eos::LobbySnapshot) -> bool {
        let changed = self.owner.replace(snapshot.owner_id.clone()).is_some_and(|old| old != snapshot.owner_id);
        if changed { self.reset_pending = snapshot.local_id == snapshot.owner_id; }
        if snapshot.local_id != snapshot.owner_id { self.reset_pending = false; }
        // Called only outside a running GameSession. A reconnecting owner may
        // see an orphaned running flag even without a previous owner observation.
        else if snapshot.running { self.reset_pending = true; }
        changed
    }
}

// A reason is published before dropping the network bridge. All nonzero
// variants keep the EOS lobby, not the obsolete locked gameplay roster.
#[cfg(vi_eos)]
const RETURN_TO_LOBBY: u8 = 1;
#[cfg(vi_eos)]
const OWNER_MIGRATED: u8 = 2;
#[cfg(vi_eos)]
const GUEST_GAME_INTERRUPTED: u8 = 3;

/// Only world transfer and player readiness admit a session; graphics is local.
#[cfg(vi_eos)]
fn lobby_start_authorized(snapshot: &crate::eos::LobbySnapshot, verified: bool) -> bool {
    !snapshot.running && snapshot.local_id == snapshot.owner_id && verified
        && !snapshot.members.is_empty() && snapshot.members.iter().all(|id| snapshot.ready_ids.contains(id))
}

/// A transient read/action error must not implicitly call EOS LeaveLobby.
#[cfg(vi_eos)]
fn reset_lobby_platform(poisoned: bool, connect_requested: bool, client_present: bool, failed: bool) -> bool {
    poisoned || (connect_requested && !client_present && failed)
}

#[cfg(all(test, vi_eos))]
mod lobby_fault_tests {
    use super::*;
    fn snapshot(local: &str, owner: &str) -> crate::eos::LobbySnapshot {
        crate::eos::LobbySnapshot { local_id: local.into(), owner_id: owner.into(),
            members: vec!["a".into(),"b".into(),"c".into()], member_names: vec![],
            member_shaders: [2;4], save_name: Some("old world".into()),
            save_revision: Some("old revision".into()), ready_ids: vec![], running: true }
    }
    #[test]
    fn shader_diagnostics_never_admit_or_block_network_members() {
        let mut value = snapshot("a", "a");
        value.running = false;
        value.ready_ids = value.members.clone();
        value.member_shaders = [0, 1, 3, 0];
        assert!(lobby_start_authorized(&value, true));
        assert!(!lobby_start_authorized(&value, false));
        value.ready_ids.pop();
        assert!(!lobby_start_authorized(&value, true));
        value.ready_ids = vec!["a".into(), "b".into(), "not-a-member".into()];
        assert!(!lobby_start_authorized(&value, true));
    }

    #[test]
    fn ordinary_lobby_refresh_errors_never_force_a_platform_reset() {
        assert!(!reset_lobby_platform(false, false, true, true));
        assert!(!reset_lobby_platform(false, true, true, true));
        assert!(!reset_lobby_platform(false, false, false, false));
        assert!(reset_lobby_platform(true, false, true, true));
        assert!(reset_lobby_platform(false, true, false, true));
    }

    #[test]
    fn reconnecting_owner_repairs_orphaned_running_lobby_without_local_game() {
        let mut owner = LobbyOwnerState::default();
        assert!(!owner.observe(&snapshot("b","b")));
        assert!(owner.reset_pending);
        let mut reset = snapshot("b","b");
        reset.running = false;
        assert!(!owner.observe(&reset));
        assert!(owner.reset_pending, "selection update still needs acknowledgment");
        owner.reset_pending = false;
        assert!(!owner.observe(&reset));
        assert!(!owner.reset_pending);
    }

    #[test]
    fn lobby_migration_requires_only_successor_to_reset_old_readiness() {
        let mut successor = LobbyOwnerState::default();
        let mut other = LobbyOwnerState::default();
        assert!(!successor.observe(&snapshot("b","a")));
        assert!(!other.observe(&snapshot("c","a")));
        assert!(successor.observe(&snapshot("b","b")));
        assert!(other.observe(&snapshot("c","b")));
        assert!(successor.reset_pending);
        assert!(!other.reset_pending);
        assert!(!successor.observe(&snapshot("b","b")));
        assert!(successor.reset_pending, "retry reset until EOS acknowledged it");
        successor.reset_pending = false;
        let mut reset = snapshot("b","b");
        reset.running = false;
        assert!(!successor.observe(&reset));
        assert!(!successor.reset_pending);
        assert!(successor.observe(&snapshot("b","c")));
        assert!(!successor.reset_pending);
    }
}

#[cfg(vi_eos)]
struct LobbyWorker {
    requests: Option<std::sync::mpsc::Sender<crate::main_menu::Action>>,
    thread: Option<std::thread::JoinHandle<()>>,
    returning_to_lobby: std::sync::Arc<std::sync::atomic::AtomicU8>,
    updates: std::sync::mpsc::Receiver<LobbyWorkerUpdate>,
    chat_requests: std::sync::mpsc::SyncSender<(String, String)>,
    chat_updates: std::sync::mpsc::Receiver<(String, String, String)>,
    probes: std::sync::mpsc::Receiver<(crate::main_menu::ReconnectTicket, Instant, anyhow::Result<bool>)>,
    starts: std::sync::mpsc::Receiver<Game>,
}

#[cfg(vi_eos)]
struct LobbyWorkerUpdate {
    completed_request: bool,
    completed_selection: bool,
    session_reset: bool,
    lobby: anyhow::Result<Option<crate::main_menu::LobbyView>>,
}

#[cfg(vi_eos)]
impl Drop for LobbyWorker {
    fn drop(&mut self) {
        // Disconnect before joining, so all EOS callbacks/platform destruction finish
        // on the worker, including the final irreversible global SDK shutdown.
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            if thread.join().is_err() { log::error!("EOS lobby worker panicked"); }
        }
    }
}

#[cfg(vi_eos)]
impl LobbyWorker {
    fn send(&self, action: crate::main_menu::Action) -> std::result::Result<(), std::sync::mpsc::SendError<crate::main_menu::Action>> {
        self.requests.as_ref().expect("active lobby worker").send(action)
    }

    fn spawn(materials: std::sync::Arc<vi_core::MaterialRegistry>) -> std::io::Result<Self> {
        let (requests, requests_rx) = std::sync::mpsc::channel();
        let (updates_tx, updates) = std::sync::mpsc::channel();
        let (chat_requests, chat_rx) = std::sync::mpsc::sync_channel::<(String, String)>(crate::lobby_transfer::MAX_CHAT_PENDING);
        let (chat_tx, chat_updates) = std::sync::mpsc::sync_channel::<(String, String, String)>(crate::lobby_transfer::MAX_CHAT_PENDING);
        let (probes_tx, probes) = std::sync::mpsc::channel();
        let (starts_tx, starts) = std::sync::mpsc::channel();
        let returning_to_lobby = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
        let returning = returning_to_lobby.clone();
        let thread = std::thread::Builder::new().name("eos-lobby".into()).spawn(move || {
            use crate::main_menu::{Action, LobbyMember, LobbyShaders, LobbyView};
            use std::sync::atomic::Ordering;
            use std::sync::mpsc::RecvTimeoutError;
            // Declared first, dropped last: platform release and SDK shutdown
            // both occur on the thread that initialized EOS.
            let _sdk = crate::eos::SdkLifetime;
            let mut client: Option<crate::eos::LobbyClient> = None;
            let mut code = String::new();
            let mut transfer = LobbySaveTransfer::default();
            let mut session: Option<crate::lobby_transfer::SessionBridge> = None;
            let mut next_roster_check = Instant::now();
            let mut observed_running = false;
            let mut owner_state = LobbyOwnerState::default();
            let mut lobby_chat = crate::lobby_transfer::LobbyChat::default();
            // One background recovery attempt per failed session. A later explicit
            // create/join can always retry, without replaying a possibly completed request.
            let mut reconnect_at: Option<Instant> = None;
            loop {
                let request = match requests_rx.recv_timeout(std::time::Duration::from_millis(if session.is_some() { 8 } else { 100 })) {
                    Ok(request) => Some(request),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => {
                        if let Some(client) = client.as_mut() {
                            let _ = crate::eos::LobbyClient::leave(client);
                        }
                        break;
                    }
                };
                if let Some(bridge) = &session {
                    // A UI action queued during the lobby-to-game handoff is not
                    // a world message and must never leak into a later lobby.
                    for _ in 0..crate::lobby_transfer::MAX_CHAT_PENDING { if chat_rx.try_recv().is_err() { break; } }
                    let requested_leave = matches!(&request, Some(Action::LeaveLobby));
                    let mut return_reason = 0u8;
                    let result = (|| -> anyhow::Result<()> {
                        if requested_leave { anyhow::bail!("Game session ended"); }
                        let client = client.as_mut().context("EOS session missing")?;
                        if let Some(Action::ResumeLobbyFromCheckpoint { path, name }) = request.as_ref() {
                            let snapshot = client.snapshot()?.context("Lobby ended")?;
                            anyhow::ensure!(snapshot.local_id == snapshot.owner_id, "Only the host can return the world to the lobby");
                            client.select_save(name)?;
                            client.set_running(false)?;
                            transfer = LobbySaveTransfer { selected: Some(path.clone()), resume_host_checkpoint: true, ..Default::default() };
                            return_reason = RETURN_TO_LOBBY;
                            return Ok(());
                        }
                        if Instant::now() >= next_roster_check {
                            let snapshot = match client.snapshot() {
                                Ok(Some(snapshot)) => snapshot,
                                Ok(None) => anyhow::bail!("Lobby ended"),
                                Err(error) if !client.needs_reset() => {
                                    log::warn!("Transient roster refresh failure: {error:#}");
                                    next_roster_check = Instant::now() + Duration::from_millis(250);
                                    return bridge.pump(client);
                                }
                                Err(error) => return Err(error),
                            };
                            if bridge.roster.first() != Some(&snapshot.owner_id) {
                                // A new EOS owner cannot issue grants for the old
                                // world. Keep the same lobby; reset its launch
                                // selection in the next idle iteration.
                                transfer = LobbySaveTransfer::default();
                                return_reason = OWNER_MIGRATED;
                                return Ok(());
                            }
                            // Transport reachability may change mid-match. Only the
                            // host's next grant can retire an actor; new lobby
                            // arrivals wait and cannot join this lockstep.
                            bridge.update_presence(&snapshot.members);
                            if snapshot.running { observed_running = true; }
                            if snapshot.local_id != snapshot.owner_id && observed_running && !snapshot.running {
                                transfer = LobbySaveTransfer::default();
                                return_reason = RETURN_TO_LOBBY;
                                return Ok(());
                            }
                            next_roster_check = Instant::now() + Duration::from_secs(2);
                        }
                        bridge.pump(client)
                    })();
                    if return_reason != 0 {
                        bridge.record_end_reason(requested_leave, true);
                        // Set the reason before dropping the bridge so the app
                        // returns to this lobby rather than issuing LeaveLobby.
                        returning.store(return_reason, Ordering::Release);
                        session = None;
                        observed_running = false;
                        continue;
                    }
                    if let Err(error) = result {
                        let guest = !bridge.is_host();
                        if !requested_leave && guest && client.as_ref().is_some_and(|client|
                            !client.needs_reset() && client.current_lobby_id().is_ok()) {
                            log::warn!("Guest gameplay interrupted; retaining EOS lobby: {error:#}");
                            bridge.record_end_reason(false, true);
                            returning.store(GUEST_GAME_INTERRUPTED, Ordering::Release);
                            session = None;
                            transfer = LobbySaveTransfer::default();
                            observed_running = false;
                            continue;
                        }
                        bridge.record_end_reason(requested_leave, false);
                        log::warn!("Multiplayer session ended: {error:#}");
                        // Drop the bridge first so the game observes disconnection. Never
                        // continue the old lockstep with a new platform or stale peer roster.
                        session = None;
                        if let Some(mut old) = client.take() { let _ = old.leave(); }
                        transfer = LobbySaveTransfer::default();
                        code.clear();
                        owner_state = LobbyOwnerState::default();
                        reconnect_at = Some(Instant::now() + Duration::from_secs(1));
                        let lobby = if requested_leave { Ok(None) } else { Err(error) };
                        if updates_tx.send(LobbyWorkerUpdate {
                            completed_request: requested_leave, completed_selection: false,
                            session_reset: true, lobby,
                        }).is_err() { break; }
                    }
                    continue;
                }
                // Exact-ID discovery is read only and has its own reply channel.
                // It never drives lobby loading state or replays a JOIN request.
                if let Some(Action::ProbeReconnect(ticket)) = request.as_ref() {
                    let result = (|| -> anyhow::Result<bool> {
                        if client.is_none() {
                            reconnect_at = None;
                            client = Some(crate::eos::LobbyClient::start()?);
                        }
                        client.as_mut().unwrap().probe_reconnect(ticket)
                    })();
                    if client.as_ref().is_some_and(|client| client.needs_reset()) {
                        client.take(); // Timeout: release the poisoned platform before the next probe.
                        reconnect_at = None;
                    }
                    if probes_tx.send((ticket.clone(), Instant::now(), result)).is_err() { break; }
                    continue;
                }
                if request.is_none() && client.is_none() {
                    if reconnect_at.is_some_and(|at| Instant::now() >= at) {
                        reconnect_at = None;
                        match crate::eos::LobbyClient::start() {
                            Ok(recovered) => {
                                client = Some(recovered);
                                log::info!("EOS platform automatically recovered; ready for a new lobby");
                            }
                            Err(error) => {
                                // Do not hammer EOS while offline. Next create/join retries.
                                log::warn!("EOS automatic recovery failed: {error:#}");
                            }
                        }
                    }
                    continue;
                }
                let completed_request = request.is_some();
                let connect_requested = matches!(&request, Some(Action::CreateLobby(_) | Action::JoinLobby(_, _) | Action::ReconnectLobby(_, _)));
                let start_requested = matches!(&request, Some(Action::StartLobbyGame));
                let completed_selection = matches!(&request, Some(Action::SelectLobbySave(..) | Action::SelectLobbyNewWorld(..)));
                let result = (|| {
                    if let Some(request) = request {
                        if client.is_none() {
                            if matches!(&request, Action::LeaveLobby) { return Ok(None); }
                            // Only a new lobby can initialize a missing platform; stale
                            // selection/ready requests from a failed session are rejected.
                            anyhow::ensure!(connect_requested, "EOS session ended; create or join a new lobby");
                            reconnect_at = None;
                            client = Some(crate::eos::LobbyClient::start()?);
                        }
                        let client = client.as_mut().unwrap();
                        match request {
                            Action::CreateLobby(name) => {
                                let mut random = [0; 8];
                                getrandom::fill(&mut random).map_err(|error| anyhow::anyhow!("{error}"))?;
                                let mut number = u64::from_le_bytes(random);
                                let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
                                let new_code: String = (0..6).map(|_| {
                                    let symbol = char::from(alphabet[(number % 36) as usize]);
                                    number /= 36;
                                    symbol
                                }).collect();
                                client.create(&new_code)?;
                                code = new_code;
                                owner_state = LobbyOwnerState::default();
                                transfer = LobbySaveTransfer::default();
                                client.select_new_world()?;
                                if !name.is_empty() { client.set_name(&name)?; }
                            }
                            Action::JoinLobby(new_code, name) => {
                                client.join(&new_code)?;
                                code = new_code;
                                owner_state = LobbyOwnerState::default();
                                transfer = LobbySaveTransfer::default();
                                if !name.is_empty() { client.set_name(&name)?; }
                            }
                            Action::ReconnectLobby(ticket, name) => {
                                // Re-resolve the exact immutable id/owner at click time.
                                client.join_reconnect(&ticket)?;
                                code = ticket.code;
                                owner_state = LobbyOwnerState::default();
                                transfer = LobbySaveTransfer::default();
                                if !name.is_empty() { client.set_name(&name)?; }
                                client.ready(false)?;
                            }
                            Action::StartLobbyGame => {},
                            Action::SetLobbyName(name) => client.set_name(&name)?,
                            Action::LeaveLobby => {
                                client.leave()?;
                                owner_state = LobbyOwnerState::default();
                                transfer = LobbySaveTransfer::default();
                            }
                            Action::KickLobbyMember(id) => client.kick(&id)?,
                            Action::ToggleLobbyReady(ready) => client.ready(ready)?,
                            Action::SelectLobbyNewWorld(rules, tutorial_enabled) => {
                                anyhow::ensure!(rules.valid(), "Invalid world rules");
                                client.select_new_world()?;
                                transfer = LobbySaveTransfer { rules_override: Some(rules), tutorial_override: Some(tutorial_enabled), ..Default::default() };
                            }
                            Action::SelectLobbySave(entry, rules, tutorial_override) => {
                                anyhow::ensure!(rules.is_none_or(|r| r.valid()), "Invalid world rules");
                                client.select_save(&entry.name)?;
                                transfer = LobbySaveTransfer { selected: Some(entry.path), rules_override: rules, tutorial_override, ..Default::default() };
                            }
                            // A queued action may outlive the gameplay session. It
                            // must never panic and kill the reusable EOS worker.
                            _ => anyhow::bail!("Lobby action is no longer applicable; retry from the current lobby"),
                        }
                    }
                    let Some(client) = client.as_mut() else { return Ok(None) };
                    // A read error is not proof of leaving the lobby. The
                    // platform is reset only if EOS reports it is poisoned.
                    let snapshot = client.snapshot()?;
                    let Some(mut snapshot) = snapshot else {
                        owner_state = LobbyOwnerState::default();
                        transfer = LobbySaveTransfer::default();
                        lobby_chat.observe("", &[]);
                        for _ in 0..crate::lobby_transfer::MAX_CHAT_PENDING { if chat_rx.try_recv().is_err() { break; } }
                        return Ok(None);
                    };
                    let lobby_id = client.current_lobby_id()?;
                    lobby_chat.observe(&lobby_id, &snapshot.members);
                    // Lobby chat is pumped even while no save is ready or a
                    // staging transfer is busy. Its bounded channel is independent.
                    for _ in 0..8 {
                        let Ok((expected, text)) = chat_rx.try_recv() else { break; };
                        if expected != lobby_id { continue; }
                        match lobby_chat.prepare(&snapshot, &text, Instant::now()) {
                            Ok((packet, name)) => {
                                let mut failed = false;
                                for peer in snapshot.members.iter().filter(|id| *id != &snapshot.local_id) {
                                    if let Err(error) = client.send_chat(peer, &packet) {
                                        failed = true;
                                        log::debug!("Lobby chat send to {peer} failed: {error:#}");
                                    }
                                }
                                let _ = chat_tx.try_send((lobby_id.clone(), name, text.trim().to_owned()));
                                if failed {
                                    let _ = chat_tx.try_send((lobby_id.clone(), "Система".into(),
                                        "Не удалось доставить сообщение всем игрокам".into()));
                                }
                            }
                            Err(error) => {
                                let _ = chat_tx.try_send((lobby_id.clone(), "Система".into(), error.to_string()));
                            }
                        }
                    }
                    for _ in 0..16 {
                        let (sender, packet) = match client.receive_chat() {
                            Ok(Some(frame)) => frame,
                            Ok(None) => break,
                            Err(error) => { log::debug!("Lobby chat receive failed: {error:#}"); break; }
                        };
                        if let Some((name, text)) = lobby_chat.receive(&snapshot, &sender, &packet, Instant::now()) {
                            let _ = chat_tx.try_send((lobby_id.clone(), name, text));
                        }
                    }
                    if owner_state.observe(&snapshot) {
                        log::info!("EOS lobby owner migrated; invalidating old world preparation");
                        transfer = LobbySaveTransfer::default();
                    }
                    if owner_state.reset_pending {
                        // The previous owner's on-disk save is not accessible to
                        // the successor. Retain the lobby, explicitly clear its
                        // launch readiness, and do not start a replacement world.
                        client.set_running(false)?;
                        client.select_new_world()?;
                        owner_state.reset_pending = false;
                        snapshot.running = false;
                        snapshot.save_name = None;
                        snapshot.save_revision = None;
                        snapshot.ready_ids.clear();
                        transfer = LobbySaveTransfer::default();
                        anyhow::ensure!(!start_requested, "Lobby owner changed; select a world and ready again");
                    }
                    anyhow::ensure!(!client.needs_reset(), "EOS request timed out; recovering connection");
                    if !snapshot.running || transfer.verified {
                        transfer.tick(client, &snapshot, &materials)?;
                    }
                    if start_requested {
                        anyhow::ensure!(lobby_start_authorized(&snapshot, transfer.verified),
                            "Не все игроки готовы к запуску");
                        let manifest = transfer.ready_manifest.context("Подготовленный мир недоступен")?;
                        let frozen = transfer.start_roster.as_ref().context("Подготовленный состав игроков недоступен")?;
                        client.set_running(true)?;
                        for peer in frozen.members.iter().filter(|id| *id != &frozen.local_id) {
                            // A departure in the start window cannot cancel a
                            // game for the host and the remaining players.
                            if let Err(error) = client.send(peer, &manifest.start()) {
                                log::warn!("Could not start peer {peer}: {error:#}");
                            }
                        }
                        transfer.start_manifest = Some(manifest);
                    }
                    if let Some(manifest) = transfer.start_manifest.take() {
                        let mut game = transfer.prepared_game.take().context("Подготовленный мир недоступен")?;
                        let frozen = transfer.start_roster.as_ref().context("Подготовленный состав игроков недоступен")?;
                        let (game_session, bridge) = crate::lobby_transfer::GameSession::new(manifest, frozen)?;
                        game.start_multiplayer(game_session, transfer.resume_host_checkpoint)?;
                        returning.store(0, Ordering::Release);
                        observed_running = snapshot.running || snapshot.local_id == snapshot.owner_id;
                        starts_tx.send(game).map_err(|_| anyhow::anyhow!("Поток игры завершился"))?;
                        session = Some(bridge);
                        next_roster_check = Instant::now();
                        return Ok(None);
                    }
                    let member_shaders = snapshot.member_shaders;
                    Ok(Some(LobbyView {
                        code: code.clone(),
                        lobby_id,
                        running: snapshot.running,
                        selected_save_path: if snapshot.local_id == snapshot.owner_id { transfer.selected.clone() } else { None },
                        local_id: snapshot.local_id,
                        owner_id: snapshot.owner_id,
                        save_name: snapshot.save_name,
                        save_verified: transfer.verified,
                        members: snapshot.members.into_iter().zip(snapshot.member_names).enumerate().map(|(index, (id, name))| LobbyMember {
                            ready: snapshot.ready_ids.contains(&id),
                            shaders: match member_shaders[index] {
                                1 => LobbyShaders::Preparing,
                                2 => LobbyShaders::Ready,
                                3 => LobbyShaders::Failed,
                                _ => LobbyShaders::Unknown,
                            },
                            id,
                            name: if name.is_empty() { format!("Игрок {}", index + 1) } else { name },
                        }).collect(),
                    }))
                })();
                // Timeout can occur in any native call. Never reuse a poisoned platform or its callbacks.
                let poisoned = client.as_ref().is_some_and(|client| client.needs_reset());
                let session_reset = reset_lobby_platform(poisoned, connect_requested, client.is_some(), result.is_err());
                if session_reset {
                    if let Some(mut old) = client.take() { let _ = old.leave(); }
                    transfer = LobbySaveTransfer::default();
                    code.clear();
                    owner_state = LobbyOwnerState::default();
                    reconnect_at = Some(Instant::now() + Duration::from_secs(1));
                }
                let result = if poisoned && result.is_ok() {
                    Err(anyhow::anyhow!("EOS request timed out; recovering connection"))
                } else { result };
                if updates_tx.send(LobbyWorkerUpdate { completed_request, completed_selection, session_reset, lobby: result }).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self { requests: Some(requests), thread: Some(thread), returning_to_lobby, updates, chat_requests, chat_updates, probes, starts })
    }
}

impl App {
    fn lobby_action(&mut self, action: crate::main_menu::Action) {
        if let crate::main_menu::Action::SendLobbyChat { lobby_id, text } = &action {
            #[cfg(vi_eos)]
            let sent = self.lobby_worker.as_ref().is_some_and(|worker|
                worker.chat_requests.try_send((lobby_id.clone(), text.clone())).is_ok());
            #[cfg(not(vi_eos))]
            let sent = false;
            if !sent {
                if let Some(menu) = &mut self.main_menu {
                    menu.error = Some("Чат лобби пока недоступен или очередь заполнена".into());
                }
            }
            let _ = (lobby_id, text);
            return;
        }
        let is_probe = matches!(&action, crate::main_menu::Action::ProbeReconnect(_));
        if matches!(&action, crate::main_menu::Action::LeaveLobby) {
            if let Some(menu) = &mut self.main_menu { menu.forget_reconnect(); }
        }
        if self.game.is_multiplayer() {
            if matches!(&action, crate::main_menu::Action::LeaveLobby) { self.end_multiplayer_with_intent("Вы вышли из сетевой игры".into(), true); }
            else if matches!(&action, crate::main_menu::Action::ReturnToLobby) { self.return_world_to_lobby(); }
            else if let Some(menu) = &mut self.main_menu { menu.error = Some("Сначала выйдите из текущей сетевой игры".into()); }
            return;
        }
        let selects_world = matches!(&action, crate::main_menu::Action::SelectLobbySave(..) | crate::main_menu::Action::SelectLobbyNewWorld(..));
        #[cfg(vi_eos)]
        let result = (|| -> anyhow::Result<()> {
            anyhow::ensure!(!self.eos_worker_failed, "Поток EOS аварийно завершился. Перезапустите игру.");
            if self.lobby_worker.is_none() {
                let worker = LobbyWorker::spawn(self.game.materials.clone())?;
                self.lobby_worker = Some(worker);
            }
            if self.lobby_worker.as_ref().unwrap().send(action).is_err() {
                self.eos_worker_failed = true;
                self.lobby_worker = None;
                anyhow::bail!("Поток EOS аварийно завершился. Перезапустите игру.");
            }
            Ok(())
        })();
        #[cfg(not(vi_eos))]
        let result: anyhow::Result<()> = {
            use crate::main_menu::Action;
            match action {
                Action::CreateLobby(name) | Action::SetLobbyName(name) | Action::KickLobbyMember(name) => drop(name),
                Action::JoinLobby(code, name) => drop((code, name)),
                Action::ProbeReconnect(ticket) => drop(ticket),
                Action::ReconnectLobby(ticket, name) => drop((ticket, name)),
                Action::ToggleLobbyReady(ready) => { let _ = ready; }
                Action::SelectLobbySave(entry, ..) => drop(entry),
                Action::ResumeLobbyFromCheckpoint { path, name } => drop((path, name)),
                _ => {}
            }
            Err(anyhow::anyhow!("Мультиплеер недоступен: эта сборка не содержит EOS SDK."))
        };
        if let Some(menu) = &mut self.main_menu {
            if is_probe {
                if let Err(error) = result {
                    log::warn!("Reconnect discovery failed: {error:#}");
                    menu.reconnect_probe_failed();
                }
                return;
            }
            match result {
                Ok(()) => {
                    menu.error = None;
                    if selects_world {
                        menu.lobby_selection_pending = true;
                    } else {
                        menu.loading = Some("Связь с Epic Online Services…".into());
                    }
                }
                Err(error) => menu.error = Some(error.to_string()),
            }
        }
    }

    #[cfg(vi_eos)]
    fn poll_lobby(&mut self) {
        let start = self.lobby_worker.as_ref().and_then(|worker| worker.starts.try_recv().ok());
        if let Some(game) = start {
            if let Some(worker) = &self.lobby_worker {
                for _ in 0..crate::lobby_transfer::MAX_CHAT_PENDING {
                    if worker.chat_updates.try_recv().is_err() { break; }
                }
            }
            if let Some(menu) = &mut self.main_menu { menu.loading = Some("Готовим общую игру…".into()); }
            self.begin_handover(game);
            return;
        }
        if self.game.is_multiplayer() && self.lobby_worker.as_ref().is_some_and(|worker|
            worker.returning_to_lobby.load(std::sync::atomic::Ordering::Acquire) != 0) {
            self.end_multiplayer("Хост вернул мир в лобби".into());
        }
        if self.game.is_multiplayer() || self.handover.is_some() { return; }
        let (Some(worker), Some(menu)) = (&self.lobby_worker, &mut self.main_menu) else { return };
        let chat: Vec<_> = worker.chat_updates.try_iter().take(crate::lobby_transfer::MAX_CHAT_PENDING).collect();
        while let Ok((ticket, observed, result)) = worker.probes.try_recv() {
            if let Err(error) = &result { log::warn!("Reconnect discovery failed: {error:#}"); }
            menu.reconnect_probed(&ticket, result.unwrap_or(false), observed);
        }
        loop {
            let update = match worker.updates.try_recv() {
                Ok(update) => update,
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    menu.loading = None;
                    menu.lobby_selection_pending = false;
                    menu.update_lobby(None);
                    menu.reconnect_probe_failed();
                    menu.error = Some("Поток EOS аварийно завершился. Перезапустите игру.".into());
                    self.eos_worker_failed = true;
                    self.lobby_worker = None;
                    break;
                }
            };
            if (update.completed_request && !update.completed_selection) || update.session_reset {
                menu.loading = None;
            }
            if update.completed_selection || update.session_reset {
                menu.lobby_selection_pending = false;
            }
            if update.session_reset {
                menu.update_lobby(None);
            }
            match update.lobby {
                Ok(lobby) => {
                    if self.lobby_poll_error_visible { menu.error = None; }
                    self.lobby_poll_error_visible = false;
                    menu.update_lobby(lobby);
                }
                Err(error) => {
                    self.lobby_poll_error_visible = !update.completed_request && !update.session_reset;
                    menu.error = Some(format!("Ошибка лобби: {error}"));
                }
            }
        }
        for (lobby_id, name, text) in chat {
            menu.receive_lobby_chat(&lobby_id, name, text);
        }
    }

    fn menu_action(&mut self, action: crate::main_menu::Action) {
        use crate::main_menu::Action;
        match action {
            Action::Resume => {
                if let Some(menu) = &mut self.main_menu {
                    menu.enter_game();
                }
                self.game.paused = self.menu_paused;
                self.reset_frame_input();
                self.set_grab(self.focused);
            }
            Action::Settings => self.toggle_graphics_menu(),
            Action::ChangeWorldRules(rules) => {
                if let Err(error) = self.game.queue_world_rules(rules) {
                    if let Some(menu) = &mut self.main_menu { menu.error = Some(error.to_string()); }
                }
            },
            Action::Exit => self.quit_requested = true,
            action @ (Action::CreateLobby(_)
            | Action::JoinLobby(_, _)
            | Action::ProbeReconnect(_)
            | Action::ReconnectLobby(_, _)
            | Action::ReturnToLobby
            | Action::ResumeLobbyFromCheckpoint { .. }
            | Action::SetLobbyName(_)
            | Action::SendLobbyChat { .. }
            | Action::LeaveLobby
            | Action::ToggleLobbyReady(_)
            | Action::KickLobbyMember(_)
            | Action::SelectLobbySave(..)
            | Action::SelectLobbyNewWorld(..)
            | Action::StartLobbyGame) => self.lobby_action(action),
            Action::Delete { root, entry } => {
                if self.menu_job.is_some() || self.handover.is_some() {
                    return;
                }
                if entry
                    .header
                    .as_ref()
                    .is_some_and(|header| header.save_id == self.game.save_id)
                {
                    if let Some(menu) = &mut self.main_menu {
                        menu.error = Some("Нельзя удалить сохранение текущего прохождения.".into());
                    }
                    return;
                }
                let (sender, receiver) = mpsc::channel();
                let task = std::thread::Builder::new()
                    .name("save-delete".into())
                    .spawn(move || {
                        let _ = sender.send(crate::save::delete_save(&root, &entry));
                    });
                match task {
                    Ok(_) => {
                        self.menu_job = Some(MenuJob::Delete(receiver));
                        if let Some(menu) = &mut self.main_menu {
                            menu.error = None;
                            menu.loading = Some("Удаляем сохранение…".into());
                        }
                    }
                    Err(error) => {
                        if let Some(menu) = &mut self.main_menu {
                            menu.error = Some(format!("Не удалось начать удаление: {error}"));
                        }
                    }
                }
            }
            action => {
                if self.game.is_multiplayer() {
                    if let Some(menu) = &mut self.main_menu { menu.error = Some("Сначала выйдите из сетевой игры".into()); }
                    return;
                }
                if self.menu_job.is_some() || self.handover.is_some() {
                    return;
                }
                if self.main_menu.as_ref().is_some_and(|m| m.in_game) {
                    if let Some(saver) = &mut self.autosave {
                        if let Err(e) = saver.save_now(&mut self.game) {
                            if let Some(menu) = &mut self.main_menu {
                                menu.error =
                                    Some(format!("Не удалось сохранить текущую игру: {e:#}"));
                            }
                            return;
                        }
                    }
                }
                let materials = self.game.materials.clone();
                let (sender, receiver) = mpsc::channel();
                let task = std::thread::Builder::new()
                    .name("save-selection".into())
                    .spawn(move || {
                        let result = background::run(|| -> Result<Game> {
                            match action {
                                Action::Load(entry, rules) => crate::save::load_game_with_rules(&entry, materials, rules),
                                Action::Create { name, config } => {
                                    let mut game = Game::new(config, materials)?;
                                    game.save_name = name;
                                    game.install_starting_capsule();
                                    Ok(game)
                                }
                                _ => unreachable!(),
                            }
                        });
                        let _ = sender.send(result);
                    });
                match task {
                    Ok(_) => {
                        self.menu_job = Some(MenuJob::Open(receiver));
                        if let Some(menu) = &mut self.main_menu {
                            menu.error = None;
                            menu.loading = Some("Подготавливаем мир…".into());
                        }
                    }
                    Err(e) => {
                        if let Some(menu) = &mut self.main_menu {
                            menu.error = Some(format!("Не удалось начать загрузку: {e}"));
                        }
                    }
                }
            }
        }
    }
    /// Single switch for diagnostics: Off stops GPU timestamp work, the hardware monitor and
    /// CPU timers at once. Rendering and simulation parameters never depend on it.
    fn set_profiling(&mut self, mode: ProfilingMode) {
        if self.profiling == mode {
            return;
        }
        self.profiling = mode;
        self.perf.clear();
        self.publish_perf = false;
        self.hud.perf = PerfSnapshot::default();
        self.hud.perf_page = Default::default();
        if mode.hardware_monitor() {
            if self.hardware_monitor.is_none() {
                self.hardware_monitor = crate::hardware::HardwareMonitor::start().map_err(|error| {
                    log::warn!("hardware telemetry unavailable: {error}");
                    error
                }).ok();
            }
        } else {
            self.hardware_monitor = None;
            self.hud.hardware = Default::default();
        }
    }
    #[cfg(any(debug_assertions, test))]
    fn handle_recording_action(&mut self, action: crate::recording::menu::Action) {
        use crate::recording::menu::Action;
        match action {
            Action::Start(mode) => {
                let mut system = std::collections::BTreeMap::new();
                let mut window = (0, 0);
                if let Some(gfx) = &self.gfx {
                    let info = gfx.gpu.adapter.get_info();
                    system.insert("gpu".to_owned(), info.name.clone());
                    system.insert("graphics_api".to_owned(), format!("{:?} {:?}", info.backend, info.device_type));
                    system.insert("driver".to_owned(), format!("{} {}", info.driver, info.driver_info).trim().to_owned());
                    window = (gfx.config.width, gfx.config.height);
                }
                #[cfg(windows)]
                system.insert("cpu".to_owned(), crate::diagnostics::cpu_name());
                system.insert("os".to_owned(), std::env::consts::OS.to_owned());
                system.insert("build".to_owned(), crate::diagnostics::build_id().to_owned());
                match self.game.start_recording(mode, crate::recording::StartContext { window, system }) {
                    Ok(()) => self.recordings.say(format!("Запись идёт ({})", mode.label()), false),
                    Err(error) => self.recordings.say(format!("Не удалось начать запись: {error:#}"), true),
                }
            }
            Action::Stop => match self.game.stop_recording() {
                Ok(Some(s)) => self.recordings.say(format!("Сохранено {}: {} тиков, {} кадров", s.name, s.ticks, s.frames), false),
                Ok(None) => {}
                Err(error) => self.recordings.say(format!("{error:#}"), true),
            },
            Action::Delete(name) => self.recordings.delete(&name),
            Action::Replay(name) => self.recordings.replay(&name),
        }
    }

    /// A recording is being replayed in this window (always `false` in release builds).
    fn replaying(&self) -> bool {
        #[cfg(any(debug_assertions, test))]
        { self.replay.is_some() }
        #[cfg(not(any(debug_assertions, test)))]
        { false }
    }

    /// Ends a visible replay: writes the report (partial after Esc) and asks the loop to exit.
    #[cfg(any(debug_assertions, test))]
    fn end_replay(&mut self) {
        if let Some(replay) = &mut self.replay {
            replay.interrupt();
        }
        self.quit_requested = true;
    }

    /// The F6 recordings window is open (always `false` in release builds).
    fn recordings_open(&self) -> bool {
        #[cfg(any(debug_assertions, test))]
        { self.recordings.open }
        #[cfg(not(any(debug_assertions, test)))]
        { false }
    }

    fn recording_active(&self) -> bool {
        #[cfg(any(debug_assertions, test))]
        { self.game.recorder.is_some() }
        #[cfg(not(any(debug_assertions, test)))]
        { false }
    }

    fn console_open(&self) -> bool { self.console.open }

    fn set_grab(&mut self, grab: bool) {
        let grab = grab && !self.replaying() && !self.graphics_menu_open && !self.worldgen.open && !self.recordings_open() && !self.console_open()
            && !self.main_menu.as_ref().is_some_and(|m| m.active);
        let Some(gfx) = &self.gfx else { return };
        if grab {
            // Lock first (Wayland requires it), then place the locked pointer at the window center.
            if gfx.window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                return;
            }
            let size = gfx.window.inner_size();
            let _ = gfx.window.set_cursor_position(PhysicalPosition::new(
                size.width / 2,
                size.height / 2,
            ));
            gfx.window.set_cursor_visible(false);
        } else {
            let _ = gfx.window.set_cursor_grab(CursorGrabMode::None);
            gfx.window.set_cursor_visible(true);
            self.primary = false;
            self.secondary = false;
        }
        self.grabbed = grab;
    }

    /// Reconcile menu resets and preset changes before rendering the next frame.
    fn sync_quality(&mut self) {
        if self.replaying() {
            return;
        }
        let Some(gfx) = &self.gfx else { return };
        // Temporary software recovery must not replace the saved Auto preset.
        if gfx.software_recovery { return; }
        let info = gfx.gpu.adapter.get_info();
        crate::quality::sync_calibration(
            &mut self.game.graphics,
            &mut self.calibration,
            crate::quality::adapter_key(&info),
            crate::quality::Preset::for_device(info.device_type),
        );
    }

    fn save_graphics(&mut self) {
        // Recorded settings must never overwrite the player's file.
        if self.replaying() {
            return;
        }
        let graphics = SHADER_PREFLIGHT_FALLBACK.get().map_or(self.game.graphics, |fallback|
            fallback.persist(self.game.graphics));
        if let Err(error) = graphics.save(&self.graphics_path) {
            log::warn!("could not save graphics settings: {error:#}");
            self.hud.notify(format!("Could not save graphics settings: {error}"), self.game.time);
        }
    }

    fn toggle_graphics_menu(&mut self) {
        self.graphics_close_requested = false;
        if self.graphics_menu_open {
            self.save_graphics();
            self.graphics_menu_open = false;
        } else {
            self.worldgen.open = false;
            self.graphics_menu_open = true;
        }
        self.reset_frame_input();
        self.wheel = 0.0;
        self.set_grab(!self.graphics_menu_open && self.focused);
        self.next_frame = Instant::now();
        if let Some(gfx) = &self.gfx {
            gfx.window.request_redraw();
        }
    }

    fn key(&self, code: KeyCode) -> f32 {
        if self.keys.contains(&code) {
            1.0
        } else {
            0.0
        }
    }

    fn on_key_pressed(&mut self, code: KeyCode) {
        if self.main_menu.as_ref().is_some_and(|m| m.active) && !self.graphics_menu_open {
            if code == KeyCode::Escape {
                let action = self.main_menu.as_mut().and_then(|m| m.back());
                if let Some(action) = action {
                    self.menu_action(action);
                }
            }
            return;
        }
        #[cfg(any(debug_assertions, test))]
        if code == KeyCode::Escape && self.recordings.open {
            self.recordings.open = false;
            self.set_grab(self.focused && !self.game.menu_open());
            return;
        }
        if code == KeyCode::Escape && !self.graphics_menu_open && !self.game.menu_open() {
            if self.game.controlled_rig().is_some() {
                self.game.toggle_rig();
                self.reset_frame_input();
                return;
            }
            if matches!(self.game.tools.tool, Tool::Build(_) | Tool::Rail(_)) {
                self.game.tools.select(Tool::Empty);
                self.game.cancel_remove();
                return;
            }
        }
        if code == KeyCode::Escape
            && !self.graphics_menu_open
            && self.main_menu.is_some()
            && !self.game.menu_open()
        {
            self.menu_paused = self.game.paused;
            self.game.paused = true;
            self.main_menu.as_mut().unwrap().open();
            self.reset_frame_input();
            self.set_grab(false);
            return;
        }
        if code == KeyCode::Escape {
            if self.game.menu_open() {
                self.game.build_menu_open = false;
                self.game.rocket_menu_open = false;
                self.game.research_menu_open = false;
                self.game.drone_menu_open = false;
                self.game.machine_menu_cell = None;
                self.game.rail_depot_menu = None;
                self.set_grab(self.focused);
                return;
            }
            if self.graphics_menu_open {
                // Let egui consume pending text edits before saving and closing.
                self.graphics_close_requested = true;
                self.next_frame = Instant::now();
                if let Some(gfx) = &self.gfx {
                    gfx.window.request_redraw();
                }
            } else {
                self.toggle_graphics_menu();
            }
            return;
        }
        if self.graphics_menu_open {
            return;
        }
        #[cfg(any(debug_assertions, test))]
        if self.game.cataclysm.is_some() && !matches!(code, KeyCode::F3) {
            match code {
                KeyCode::KeyP => self.game.paused = !self.game.paused,
                KeyCode::KeyR => {
                    self.game.cataclysm.as_mut().unwrap().restart();
                    self.game.time = 0.0;
                    self.game.tick_count = 0;
                    self.game.paused = false;
                    self.fps_timer = (Instant::now(), 0, 0);
                }
                _ => {}
            }
            return;
        }
        if self.game.controlled_rig().is_some() && code != KeyCode::KeyE && code != KeyCode::KeyP {
            return;
        }
        if code == KeyCode::Tab && !self.keys.alt_pressed() && (self.game.build_menu_open || !self.game.menu_open()) {
            self.game.build_menu_open = !self.game.build_menu_open;
            self.game.cancel_remove();
            self.reset_frame_input();
            self.set_grab(!self.game.build_menu_open && self.focused);
            return;
        }
        if code == KeyCode::KeyI && self.game.machine_menu_cell.take().is_some() {
            self.set_grab(self.focused);
            return;
        }
        if code == KeyCode::KeyI && !self.game.menu_open() && self.game.toggle_machine_menu() {
            self.set_grab(false);
            return;
        }
        if code == KeyCode::KeyE {
            if self.game.menu_open() {
                self.game.build_menu_open = false;
                self.game.rocket_menu_open = false;
                self.game.research_menu_open = false;
                self.game.drone_menu_open = false;
                self.game.machine_menu_cell = None;
                self.game.rail_depot_menu = None;
                self.set_grab(self.focused);
                return;
            }
            if !matches!(self.game.tools.tool, Tool::Build(_) | Tool::Rail(_)) && self.game.toggle_rig() {
                self.reset_frame_input();
                return;
            }
            if self.game.open_drone_menu() { self.reset_frame_input(); self.set_grab(false); return; }
            if self.game.pickup_reward() { return; }
            if self.game.toggle_research_menu() { self.set_grab(false); return; }
            if self.game.toggle_rail_depot_menu() { self.set_grab(false); return; }
            if self.game.toggle_carry() { return; }
            if self.game.toggle_rocket_menu() || self.game.toggle_machine_menu() {
                self.set_grab(false);
                return;
            }
        }
        if self.game.menu_open() { return; }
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
        if let Some(i) = digits.iter().position(|&d| d == code) {
            self.game.tools.select_slot(i);
            return;
        }
        if self.game.tools.tool == Tool::Rail(crate::tools::RailTool::Track) && code == KeyCode::KeyR {
            self.game.tools.toggle_build_mode();
            return;
        }
        if matches!(self.game.tools.tool, Tool::Build(_)) {
            let held = self.game.tools.pose.is_held();
            let camera = self.game.camera();
            let flat = (camera.forward - camera.up * camera.forward.dot(camera.up)).normalize_or_zero();
            let right = flat.cross(camera.up).normalize_or_zero();
            match code {
                KeyCode::KeyH => {
                    let plan = self.game.build_plan();
                    self.game.tools.toggle_hold(plan.as_ref());
                    return;
                }
                KeyCode::KeyR if self.game.tools.supports_modes() => {
                    self.game.tools.toggle_build_mode();
                    return;
                }
                KeyCode::PageUp | KeyCode::PageDown => {
                    let direction = if code == KeyCode::PageUp { 1.0 } else { -1.0 };
                    self.game.tools.nudge_height(direction, self.keys.control_pressed());
                    return;
                }
                KeyCode::ArrowUp if held => { self.game.tools.nudge_held(flat); return; }
                KeyCode::ArrowDown if held => { self.game.tools.nudge_held(-flat); return; }
                KeyCode::ArrowRight if held => { self.game.tools.nudge_held(right); return; }
                KeyCode::ArrowLeft if held => { self.game.tools.nudge_held(-right); return; }
                _ => {}
            }
        }
        let fine = self.keys.alt_pressed();
        // Rotation is always about local gravity; Alt selects the fine step.
        let rotation = match code {
            KeyCode::ArrowLeft => Some((RotateAxis::Yaw, 1.0)),
            KeyCode::ArrowRight | KeyCode::KeyR => Some((RotateAxis::Yaw, -1.0)),
            KeyCode::KeyQ | KeyCode::KeyE => {
                let sign = if code == KeyCode::KeyQ { -1.0 } else { 1.0 };
                Some((RotateAxis::Yaw, sign))
            }
            _ => None,
        };
        if let Some((axis, direction)) = rotation {
            let on_grid = self.game.build_plan().is_some_and(|plan| plan.grid_aligned);
            self.game.tools.rotate(axis, direction, fine, on_grid);
            return;
        }
        match code {
            KeyCode::KeyX => self.game.tools.select(Tool::Empty),
            KeyCode::KeyF if self.grabbed => self.game.press_remove(),
            KeyCode::KeyB if self.grabbed => self.game.flashlight = !self.game.flashlight,
            KeyCode::KeyG => self.game.tools.reset_rotation(),
            KeyCode::KeyP => self.game.paused = !self.game.paused,
            KeyCode::F2 => {
                if self.game.is_multiplayer() { return; }
                self.worldgen.open = !self.worldgen.open;
                if self.worldgen.open {
                    self.set_grab(false);
                }
            }
            #[cfg(any(debug_assertions, test))]
            KeyCode::F3 if self.keys.alt_pressed() => {
                self.debug_view = self.debug_view.next();
            }
            KeyCode::F3 => {
                self.set_profiling(self.profiling.toggled_f3());
            }
            KeyCode::F4 if !self.keys.alt_pressed() => {
                if cfg!(debug_assertions) && self.profiling == ProfilingMode::F3
                    && (self.keys.modifiers.shift_key() || self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight)) {
                    self.hud.perf_page = self.hud.perf_page.next();
                } else {
                    self.hud.show_details = !self.hud.show_details;
                }
            }
            KeyCode::F1 => {
                self.game.graphics.player_model_visible = !self.game.graphics.player_model_visible;
            }
            KeyCode::F5 => {
                self.game.cycle_view();
                self.game.tools.message = Some(self.game.view_name().into());
            }
            KeyCode::F11 => {
                self.game.graphics.fullscreen = !self.game.graphics.fullscreen;
            }
            _ => {}
        }
    }

    /// Wheel selects tools or rotates the building; Alt selects cargo to pour.
    fn on_wheel(&mut self, steps: i32) {
        #[cfg(any(debug_assertions, test))]
        if let Some(scene) = &mut self.game.cataclysm {
            scene.zoom(steps as f32);
            return;
        }
        if self.game.menu_open() || self.game.controlled_rig().is_some() { return; }
        if self.game.tools.tool == Tool::Build(vi_machines::MachineKind::TunnelDrill)
            && (self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight))
        {
            self.game.tools.tilt_drill(steps);
            return;
        }
        if matches!(self.game.tools.tool, Tool::Build(_) | Tool::Rail(_)) {
            // The wheel turns the building about local gravity; Alt selects the fine step.
            let on_grid = self.game.build_plan().is_some_and(|plan| plan.grid_aligned);
            let fine = self.keys.alt_pressed();
            for _ in 0..steps.unsigned_abs() {
                self.game.tools.rotate(RotateAxis::Yaw, steps.signum() as f32, fine, on_grid);
            }
        } else if self.game.tools.pours() && self.keys.alt_pressed() {
            self.game.tools.cycle_resource(-steps);
        } else {
            self.game.tools.cycle(-steps);
        }
    }

    /// Passes a freshly generated moon to a background thread that starts its simulation and
    /// builds its renderer (pipelines and terrain upload). All of that is slow, so the
    /// window keeps drawing the current moon until [`Self::finish_handover`] swaps the result in.
    fn begin_handover(&mut self, mut game: Game) {
        if self.stand_in && self.main_menu.is_some() {
            if game.is_multiplayer() {
                self.admit_network_world(game);
                return;
            }
            // World generation/loading was already requested and completed; the
            // local base renderer cannot safely be built until the isolated
            // native compiler has returned its verified cache. Optional handle
            // compilation is not part of this wait.
            if self.isolated_preflight_pending() {
                self.deferred_shader_world = Some(game);
                return;
            }
            if let Some(error) = &self.menu_preflight_error {
                if let Some(menu) = &mut self.main_menu {
                    menu.loading = None;
                    menu.error = Some(format!("Renderer unavailable: {error}"));
                }
                return;
            }
            self.start_local_precompile();
        }
        let Some(gfx) = &self.gfx else { return };
        self.loading_preview = Some(LoadingPreview {
            camera: game.camera(),
            scene: game.scene_params(false),
            center: game.world.center(),
            radius: game.world.radius(),
        });
        game.graphics_backend = self.game.graphics_backend;
        game.sim_budget = self.game.sim_budget;
        game.graphics = self.game.graphics;
        let device = gfx.gpu.device.clone();
        let queue = gfx.gpu.queue.clone();
        let format = gfx.config.format;
        let base_only = !self.menu_selected_ready;
        let graphics = if base_only { startup_base_settings(game.graphics) } else { game.graphics };
        let render_mode = startup_selection(&graphics, &gfx.gpu).mode;
        let pipeline_cache = gfx.gpu.pipeline_cache.clone();
        let (sender, receiver) = mpsc::channel();
        let progress = Arc::new(crate::warmup::Progress::default());
        let thread_progress = progress.clone();
        let spawned = std::thread::Builder::new().name("moon-handover".into()).spawn(move || {
            let prepared = background::run(|| {
                game.start_background_simulation()?;
                let mut renderer = VoxelRenderer::new_cached(&device, &queue, format, &game.world, pipeline_cache);
                graphics.apply_to_renderer(&mut renderer);
                renderer.startup_base_only = base_only;
                renderer.render_mode = render_mode;
                renderer.prepare_model_pipelines(&device);
                #[cfg(any(debug_assertions, test))]
                if game.cataclysm.is_some() {
                    game.configure_scenario_renderer(&mut renderer);
                    renderer.set_models(&device, &queue, &game.model_instances())?;
                }
                renderer.prepare_active_pipelines(&device);
                // NOTE: the loading screen stays up while the zone around the spawn is uploaded.
                if crate::warmup::enabled() {
                    game.warmup = Some(crate::warmup::run(&mut game, &mut renderer, &device, &queue, &thread_progress));
                }
                Ok((game, renderer))
            });
            let _ = sender.send(prepared);
        });
        match spawned {
            Ok(_) => self.handover = Some(Handover { receiver, started: Instant::now(), progress }),
            Err(e) => self.error = Some(e.into()),
        }
    }

    /// Admit the EOS session immediately. Shader selection is presentation-only,
    /// so slow GPUs must not stall canonical rounds or other players. The cheap
    /// loading preview remains visible until a safe renderer can draw terrain.
    fn admit_network_world(&mut self, mut game: Game) {
        game.graphics_backend = self.game.graphics_backend;
        game.sim_budget = self.game.sim_budget;
        game.graphics = self.game.graphics;
        game.set_arrival_visible(false);
        if let Err(error) = game.start_background_simulation() {
            if let Some(menu) = &mut self.main_menu {
                menu.loading = None;
                menu.error = Some(format!("Could not start world simulation: {error:#}"));
            }
            return;
        }
        self.loading_preview = None;
        if let Some(gfx) = &mut self.gfx {
            if let Some(renderer) = gfx.renderer.take() { std::thread::spawn(move || drop(renderer)); }
            gfx.rt_entry_scale = Default::default();
        }
        self.console.reset_session();
        let old = std::mem::replace(&mut self.game, game);
        std::thread::spawn(move || drop(old));
        self.stand_in = false;
        self.worldgen.set_current(self.game.config.clone());
        if let Some(autosave) = &mut self.autosave {
            autosave.reset();
            if self.game.is_multiplayer_host() { autosave.checkpoint_soon(); }
        }
        self.reset_frame_input();
        self.set_grab(false);
        self.network_renderer = Some(NetworkRendererPreparation { receiver: None, started: Instant::now() });
        log::info!("multiplayer world admitted before local renderer; network ticks remain active");
        self.poll_network_renderer();
    }

    fn poll_network_renderer(&mut self) {
        if self.network_renderer.is_none() { return; }
        if !self.game.is_multiplayer() { self.network_renderer = None; return; }
        if self.network_renderer.as_ref().is_some_and(|job| job.receiver.is_none()) {
            if self.isolated_preflight_pending() { return; }
            if let Some(error) = &self.menu_preflight_error {
                if let Some(menu) = &mut self.main_menu {
                    menu.loading = None;
                    menu.error = Some(format!("Renderer unavailable: {error}"));
                }
                // Do not tear down the shared game on a local graphics failure.
                self.network_renderer = None;
                return;
            }
            self.start_local_precompile();
            let Some(gfx) = &self.gfx else { return };
            let device = gfx.gpu.device.clone();
            let queue = gfx.gpu.queue.clone();
            let pipeline_cache = gfx.gpu.pipeline_cache.clone();
            let format = gfx.config.format;
            let base_only = !self.menu_selected_ready;
            let graphics = if base_only { startup_base_settings(self.game.graphics) } else { self.game.graphics };
            let render_mode = startup_selection(&graphics, &gfx.gpu).mode;
            // Only immutable starting metadata/residency is consumed by construction.
            // First live sync uses the current world and its still-unconsumed dirty queue.
            let world = self.game.world.simulation_snapshot();
            let (sender, receiver) = mpsc::channel();
            let spawned = std::thread::Builder::new().name("network-world-renderer".into()).spawn(move || {
                let prepared = background::run(|| {
                    let mut renderer = VoxelRenderer::new_cached(&device, &queue, format, &world, pipeline_cache);
                    graphics.apply_to_renderer(&mut renderer);
                    renderer.startup_base_only = base_only;
                    renderer.render_mode = render_mode;
                    renderer.prepare_model_pipelines(&device);
                    renderer.prepare_active_pipelines(&device);
                    Ok(renderer)
                });
                let _ = sender.send(prepared);
            });
            match spawned {
                Ok(_) => self.network_renderer.as_mut().unwrap().receiver = Some(receiver),
                Err(error) => {
                    self.network_renderer = None;
                    if let Some(menu) = &mut self.main_menu { menu.loading = None; menu.error = Some(error.to_string()); }
                }
            }
            return;
        }
        let job = self.network_renderer.as_ref().unwrap();
        let prepared = match job.receiver.as_ref().unwrap().try_recv() {
            Ok(prepared) => prepared,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("renderer worker stopped unexpectedly")),
        };
        let seconds = job.started.elapsed().as_secs_f32();
        self.network_renderer = None;
        match prepared {
            Ok(renderer) => {
                if let Some(gfx) = &mut self.gfx { gfx.renderer = Some(renderer); }
                self.game.set_arrival_visible(true);
                if let Some(menu) = &mut self.main_menu { menu.enter_game(); }
                self.reset_frame_input();
                self.set_grab(self.focused);
                log::info!("multiplayer base renderer available after {seconds:.2}s; optional effects can prepare during play");
            }
            Err(error) => {
                log::error!("local multiplayer renderer preparation failed: {error:#}");
                if let Some(menu) = &mut self.main_menu { menu.loading = None; menu.error = Some(format!("Renderer unavailable: {error:#}")); }
            }
        }
    }

    #[cfg(debug_assertions)]
    fn drive_staged_startup_smoke(&mut self) {
        if self.staged_smoke.as_ref().is_none_or(|smoke| smoke.requested.is_some()) || !self.first_frame_logged { return; }
        if !self.stand_in || self.main_menu.is_none() { return; }
        let smoke = self.staged_smoke.as_mut().unwrap();
        smoke.requested = Some(Instant::now());
        smoke.requested_mode = self.gfx.as_ref().map(|gfx| startup_selection(&self.game.graphics, &gfx.gpu).mode);
        smoke.requested_gi = self.game.graphics.gi;
        let mut config = crate::worldgen::config_for_seed(12345);
        config.radius_voxels = 2048;
        config.heightmap_resolution = Some(crate::worldgen::heightmap_for_radius(config.radius_voxels));
        log::info!("STAGED_SMOKE requesting ordinary New World action");
        self.menu_action(crate::main_menu::Action::Create { name: "Staged startup smoke".into(), config });
    }

    #[cfg(debug_assertions)]
    fn observe_staged_startup_smoke_frame(&mut self) {
        let Some(smoke) = &mut self.staged_smoke else { return };
        let Some(requested) = smoke.requested else { return };
        let now = Instant::now();
        if let Some(renderer) = self.gfx.as_ref().and_then(|gfx| gfx.renderer.as_ref())
            .filter(|_| !self.stand_in && !self.main_menu.as_ref().is_some_and(|menu| menu.active)) {
            let ticks = self.game.completed_ticks();
            if smoke.first_world.is_none() {
                smoke.first_world = Some(now);
                smoke.base_visible = renderer.startup_base_only;
                log::info!("STAGED_SMOKE first interactive world frame after {:.2}s, base_only={}, ticks={ticks}",
                    requested.elapsed().as_secs_f32(), smoke.base_visible);
            }
            if renderer.startup_base_only { smoke.last_pending_tick = ticks; }
            let rt_active = renderer.rt_status().active;
            let rt_gi_active = renderer.rt_gi_active();
            let requested_mode_drawn = smoke.requested_mode.is_none_or(|mode| renderer.render_mode == mode
                && (mode != vi_render::RenderMode::Rt || (rt_active && (!smoke.requested_gi || rt_gi_active))));
            if self.menu_selected_ready && !renderer.preparing() && !renderer.rt_pending() && requested_mode_drawn
                && !self.gfx.as_ref().is_some_and(|gfx| gfx.shader_warmup.is_some()) && ticks >= 15 {
                log::info!("STAGED_SMOKE full selected rendering after {:.2}s, base_visible={}, ticks_while_selected_pending={}, current_ticks={ticks}, mode={:?}, rt_active={rt_active}, rt_gi_active={rt_gi_active}",
                    requested.elapsed().as_secs_f32(), smoke.base_visible, smoke.last_pending_tick, renderer.render_mode);
                self.quit_requested = true;
                return;
            }
        }
        if requested.elapsed().as_secs() > 300 {
            self.error = Some(anyhow::anyhow!("STAGED_SMOKE timed out before selected mode became ready"));
        }
    }

    /// Picks up a finished moon and swaps in a prepared one; cheap enough to call every frame.
    fn poll_background(&mut self) {
        self.poll_menu_preflight();
        #[cfg(debug_assertions)]
        self.drive_staged_startup_smoke();
        self.poll_selected_cache();
        // Consume completion once, not every frame: detailed reports copy all pipeline
        // names. Keep failures render-local; a missing effect does not affect EOS.
        if let Some(gfx) = &mut self.gfx {
            if gfx.shader_warmup.as_ref().is_some_and(|warmup| !warmup.is_running()) {
                let warmup = gfx.shader_warmup.take().unwrap();
                gfx.shader_optional_failed = local_shader_failed(&warmup);
                if gfx.shader_optional_failed { log::error!("local optional shader preparation failed: {:?}", warmup.details()); }
                else { log::info!("selected local optional shaders prepared"); }
            }
        }
        if !self.isolated_preflight_pending() {
            if let Some(game) = self.deferred_shader_world.take() { self.begin_handover(game); }
        }
        self.poll_network_renderer();
        if let Some(job) = &self.menu_job {
            let result = match job {
                MenuJob::Open(receiver) => match receiver.try_recv() {
                    Ok(result) => Some(MenuJobResult::Opened(result)),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => Some(MenuJobResult::Opened(Err(
                        anyhow::anyhow!("Подготовка мира прервана"),
                    ))),
                },
                MenuJob::Delete(receiver) => match receiver.try_recv() {
                    Ok(result) => Some(MenuJobResult::Deleted(result)),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => Some(MenuJobResult::Deleted(Err(
                        anyhow::anyhow!("Удаление сохранения прервано"),
                    ))),
                },
            };
            if let Some(result) = result {
                self.menu_job = None;
                match result {
                    MenuJobResult::Opened(Ok(game)) => {
                        if let Some(menu) = &mut self.main_menu {
                            menu.loading = Some("Готовим графику…".into());
                        }
                        self.begin_handover(game);
                    }
                    MenuJobResult::Opened(Err(error)) => {
                        if let Some(menu) = &mut self.main_menu {
                            menu.loading = None;
                            menu.error = Some(format!("Не удалось открыть мир: {error:#}"));
                        }
                    }
                    MenuJobResult::Deleted(result) => {
                        if let Some(menu) = &mut self.main_menu {
                            menu.delete_finished(result);
                        }
                    }
                }
            }
        }
        if let Some(game) = self.worldgen.take_generated() {
            let mut game = game;
            // In-game regeneration replaces the selected playthrough, rather than creating seed folders.
            if !self.stand_in {
                game.save_id = self.game.save_id.clone();
                game.save_name = self.game.save_name.clone();
                game.save_created_unix = self.game.save_created_unix;
                #[cfg(debug_assertions)]
                {
                    game.playtime = crate::game::Playtime::from_elapsed(self.game.playtime.elapsed(Instant::now()));
                }
                #[cfg(not(debug_assertions))]
                { game.saved_playtime_ms = self.game.saved_playtime_ms; }
            }
            self.begin_handover(game);
        }
        self.finish_handover();
        if let (Some(handover), Some(menu)) = (&self.handover, &mut self.main_menu) {
            if let Some(text) = handover.progress.text().filter(|_| menu.loading.is_some()) {
                menu.loading = Some(text);
            }
        }
    }

    /// Swaps in the moon prepared by [`Self::begin_handover`] once it is ready.
    fn finish_handover(&mut self) {
        let Some(handover) = &self.handover else { return };
        let prepared = match handover.receiver.try_recv() {
            Ok(prepared) => prepared,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("moon preparation stopped unexpectedly")),
        };
        let seconds = handover.started.elapsed().as_secs_f32();
        self.handover = None;
        match prepared {
            Ok((mut game, renderer)) => {
                // These can change while the new moon is being prepared.
                game.graphics = self.game.graphics;
                self.loading_preview = None;
                // Publish the playthrough before replacing the currently displayed world.
                if let Some(autosave) = self.autosave.as_mut().filter(|_| !game.is_multiplayer()) {
                        if let Err(error) = self.worldgen.persist_generated(&mut game, autosave) {
                            log::error!("could not save generated moon: {error:#}");
                        if let Some(menu) = &mut self.main_menu {
                            menu.active = true;
                            menu.loading = None;
                            menu.error = Some(format!("Не удалось сохранить мир: {error:#}"));
                        } else {
                            self.hud.notify(format!("Не удалось сохранить мир: {error:#}"),
                                self.game.time);
                        }
                        self.set_grab(false);
                        std::thread::spawn(move || drop((game, renderer)));
                        return;
                    }
                }
                if let Some(gfx) = &mut self.gfx {
                    gfx.renderer = Some(renderer);
                    gfx.rt_entry_scale = Default::default();
                }
                // Dropping a game joins its simulation worker; keep that wait off the frame.
                // Local rule/command history is also scoped to a single world.
                self.console.reset_session();
                let old = std::mem::replace(&mut self.game, game);
                std::thread::spawn(move || drop(old));
                self.stand_in = false;
                if let Some(menu) = &mut self.main_menu {
                    menu.enter_game();
                }
                self.worldgen.set_current(self.game.config.clone());
                if let Some(autosave) = &mut self.autosave {
                    autosave.reset();
                    if self.game.is_multiplayer_host() { autosave.checkpoint_soon(); }
                }
                self.reset_frame_input();
                self.set_grab(self.focused);
                log::info!(
                    "moon on screen {:.0} ms after the window loop started (renderer and upload took {seconds:.2} s in the background)",
                    self.started.elapsed().as_secs_f32() * 1000.0
                );
            }
            Err(error) => {
                if let Some(menu) = &mut self.main_menu {
                    menu.loading = None;
                    menu.active = true;
                    menu.error = Some(format!("Не удалось подготовить графику: {error:#}"));
                } else {
                    self.error = Some(error);
                }
            }
        }
    }

    #[cfg(debug_assertions)]
    fn sync_playtime(&mut self) {
        let running = self.gfx.is_some()
            && !self.stand_in
            && !self.game.paused
            && self.handover.is_none()
            && !self.replaying()
            && !self.main_menu.as_ref().is_some_and(|menu| menu.active);
        self.game.playtime.set_running(running, Instant::now());
    }

    fn return_world_to_lobby(&mut self) {
        #[cfg(vi_eos)]
        let result = (|| -> anyhow::Result<()> {
            anyhow::ensure!(self.game.is_multiplayer_host(), "Только хост может вернуть мир в лобби");
            let worker = self.lobby_worker.as_ref().context("EOS session missing")?;
            let autosave = self.autosave.as_mut().context("Сохранение мира недоступно")?;
            // Stop admitting new local rounds before the final host capture;
            // otherwise gameplay could advance while EOS changes lobby state.
            self.game.set_multiplayer_return_pending(true);
            let result = (|| {
                let path = autosave.save_multiplayer_now(&mut self.game)?;
                let name = self.game.save_name.clone();
                worker.send(crate::main_menu::Action::ResumeLobbyFromCheckpoint { path, name })
                    .map_err(|_| anyhow::anyhow!("Поток EOS завершился"))?;
                Ok(())
            })();
            if result.is_err() { self.game.set_multiplayer_return_pending(false); }
            result
        })();
        #[cfg(not(vi_eos))]
        let result: anyhow::Result<()> = Err(anyhow::anyhow!("EOS unavailable"));
        if let Some(menu) = &mut self.main_menu {
            match result {
                Ok(()) => menu.loading = Some("Возвращаем сохранённый мир в лобби…".into()),
                Err(error) => menu.error = Some(format!("Не удалось вернуться в лобби: {error:#}")),
            }
        }
    }

    fn end_multiplayer(&mut self, reason: String) { self.end_multiplayer_with_intent(reason, false); }

    fn end_multiplayer_with_intent(&mut self, mut reason: String, intentional: bool) {
        #[cfg(vi_eos)]
        let returning = self.lobby_worker.as_ref().map_or(0, |worker|
            worker.returning_to_lobby.swap(0, std::sync::atomic::Ordering::AcqRel));
        #[cfg(not(vi_eos))]
        let returning = 0u8;
        let preserve_lobby = !intentional && (returning != 0 || !self.game.is_multiplayer_host());
        #[cfg(vi_eos)]
        match returning {
            OWNER_MIGRATED => { reason = "Владелец лобби сменился. Текущий мир остановлен; лобби сохранено.".into(); }
            GUEST_GAME_INTERRUPTED => { reason = "Связь с миром прервалась. Лобби сохранено.".into(); }
            _ => {}
        }
        // Do this while the canonical actor inventory and accepted round are
        // still accessible, even if the network bridge has already failed.
        if self.game.is_multiplayer_host() && returning == 0 {
            if let Some(autosave) = &mut self.autosave {
                match autosave.save_multiplayer_now(&mut self.game) {
                    Ok(path) => {
                        log::info!("multiplayer world checkpoint saved: {}", path.display());
                        reason.push_str(&format!("\nМир сохранён: {}", self.game.save_name));
                    }
                    Err(error) => {
                        log::error!("multiplayer final checkpoint failed: {error:#}");
                        reason.push_str(&format!("\nНе удалось сохранить последний раунд: {error:#}. Предыдущее сохранение не удалено."));
                    }
                }
            }
        }
        self.network_renderer = None;
        self.game.end_multiplayer();
        self.console.reset_session();
        #[cfg(vi_eos)]
        {
            if let Some(worker) = self.lobby_worker.as_ref().filter(|_| !preserve_lobby) {
                // Keep the worker alive across gameplay disconnects. Its leave is
                // idempotent if the session has already been torn down.
                while worker.updates.try_recv().is_ok() {}
                let _ = worker.send(crate::main_menu::Action::LeaveLobby);
            }
        }
        self.stand_in = true;
        if let Some(menu) = &mut self.main_menu {
            if preserve_lobby { menu.open_multiplayer_lobby(); }
            else { menu.open(); }
            menu.in_game = false; menu.loading = None;
            menu.network_host = false;
            menu.lobby_selection_pending = false;
            #[cfg(vi_eos)]
            menu.update_lobby(None);
            menu.error = Some(reason);
        }
        self.reset_frame_input(); self.set_grab(false);
    }

    /// Runs the periodic save while a real moon is being played.
    fn update_autosave(&mut self) {
        if !self.game.can_save_world() || self.stand_in || self.handover.is_some()
            || (!self.game.is_multiplayer_host() && self.main_menu.as_ref().is_some_and(|m| m.active)) {
            return;
        }
        let Some(autosave) = &mut self.autosave else { return };
        crate::diagnostics::main_stage(crate::diagnostics::StallStage::Autosave);
        if self.game.take_multiplayer_roster_changed() { autosave.checkpoint_soon(); }
        if let Some(error) = autosave.update(&mut self.game) {
            self.hud.notify(format!("Autosave failed: {error}"), self.game.time);
        }
    }

    /// Final save before the window closes; blocks until the file is written. Runs once.
    fn save_on_exit(&mut self) {
        #[cfg(debug_assertions)]
        self.game.playtime.set_running(false, Instant::now());
        if self.stand_in || !self.game.can_save_world() {
            return;
        }
        let Some(mut autosave) = self.autosave.take() else { return };
        let started = Instant::now();
        match autosave.save_now(&mut self.game) {
            Ok(()) => log::info!("saved on exit in {:.0} ms", started.elapsed().as_secs_f32() * 1000.0),
            Err(error) => log::error!("save on exit failed: {error:#}"),
        }
    }

    fn reset_frame_input(&mut self) {
        self.keys.clear();
        self.mouse_delta = Vec2::ZERO;
        self.primary = false;
        self.secondary = false;
        self.last_frame = Instant::now();
        self.last_game_update = self.last_frame;
        self.fps_timer = (Instant::now(), 0, self.game.completed_ticks());
    }

    fn sample_frame_input(&mut self, now: Instant, menu_open: bool) -> FrameInput {
        let fly = self.game.player.noclip;
        let movement = PlayerInput {
            forward: if menu_open { 0.0 } else { self.key(KeyCode::KeyW) - self.key(KeyCode::KeyS) },
            right: if menu_open { 0.0 } else { self.key(KeyCode::KeyD) - self.key(KeyCode::KeyA) },
            up: if fly {
                if menu_open { 0.0 } else { self.key(KeyCode::Space) - self.key(KeyCode::ControlLeft) }
            } else {
                0.0
            },
            jump: !menu_open && self.keys.contains(&KeyCode::Space),
            sprint: !menu_open && (self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight)),
            crouch: !menu_open && (self.keys.contains(&KeyCode::ControlLeft) || self.keys.contains(&KeyCode::ControlRight)),
            // Set by the game from the mouse and the held tool.
            using_tool: false,
            look: if menu_open { Vec2::ZERO } else { self.mouse_delta * MOUSE_SENSITIVITY * self.game.graphics.mouse_sensitivity },
        };
        self.mouse_delta = Vec2::ZERO;
        self.game.tools.grid_align = !menu_open && self.keys.control_pressed();
        FrameInput {
            movement,
            movement_timing: Some(self.keys.movement_timing(now)),
            primary: self.grabbed && !menu_open && self.primary && !self.stand_in,
            secondary: self.grabbed && !menu_open && self.secondary && !self.stand_in,
        }
    }

    fn multiplayer_update_dt(&mut self, now: Instant) -> f32 {
        take_game_elapsed(&mut self.last_game_update, now)
    }

    /// Service the real held input and network while a submitted frame is still
    /// running. The next rendered frame uses the same clock, not the elapsed
    /// time since the last presentation (which would double-count the ticks).
    fn tick_multiplayer_while_gpu_pending(&mut self, now: Instant) -> Result<()> {
        if now < self.next_background_simulation { return Ok(()); }
        self.next_background_simulation = now + BACKGROUND_SIMULATION_INTERVAL;
        #[cfg(vi_eos)]
        self.poll_lobby();
        if !self.game.is_multiplayer() || self.stand_in || self.handover.is_some()
            || self.replaying() || !self.focused
            || now.saturating_duration_since(self.last_game_update) < BACKGROUND_SIMULATION_INTERVAL {
            return Ok(());
        }
        let menu_open = self.main_menu.as_ref().is_some_and(|menu| menu.active) || self.game.menu_open() || self.console_open();
        let input = self.sample_frame_input(now, menu_open);
        let dt = self.multiplayer_update_dt(now);
        crate::diagnostics::main_stage(crate::diagnostics::StallStage::GameUpdate);
        self.game.update(dt, &input)
    }

    /// Actual device loss invalidates all GPU handles; a swapchain retry cannot
    /// repair them. Keep the CPU game and EOS connection, recreate presentation
    /// once on a fresh non-ray-query device, and never overwrite saved settings.
    fn recover_multiplayer_gpu(&mut self, event_loop: &ActiveEventLoop) -> bool {
        if !self.gfx.as_ref().is_some_and(|gfx| gfx.gpu.is_lost()) { return false; }
        if self.quit_requested || self.restart { return false; }
        if self.gpu_recovery_attempted || !self.game.is_multiplayer() || self.handover.is_some() {
            self.error = Some(anyhow::anyhow!("GPU device lost; recovery unavailable or already attempted"));
            return false;
        }
        crate::diagnostics::main_stage(crate::diagnostics::StallStage::GraphicsSettings);
        self.gpu_recovery_attempted = true;
        self.menu_preflight = None;
        self.menu_preflight_pending = false;
        self.selected_cache = None;
        self.selected_graphics = None;
        self.network_renderer = None;
        self.menu_base_ready = true;
        self.menu_selected_ready = true;
        self.menu_local_precompile_needed = false;
        log::warn!("runtime GPU recovery: creating fresh software-tracing device; retaining world and multiplayer session");
        self.set_grab(false);
        self.calibration = None;
        let recovered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.gfx = None;
            Gfx::new(event_loop, &self.game, true, true, false)
        }));
        match recovered {
            Ok(Ok(gfx)) => {
                crate::gpu_grains::register_device(&gfx.gpu.device, &gfx.gpu.queue);
                self.focused = gfx.window.has_focus();
                self.gfx = Some(gfx);
                self.game.set_arrival_visible(true);
                if let Some(menu) = self.main_menu.as_mut().filter(|menu| menu.loading.is_some()) { menu.enter_game(); }
                self.error = None;
                self.reset_frame_input();
                self.next_frame = Instant::now();
                self.next_background_simulation = self.next_frame;
                self.set_grab(self.focused);
                self.hud.notify("GPU device recreated: restarting renderer in software mode".to_owned(), self.game.time);
                log::info!("runtime GPU recovery: new device ready");
                true
            }
            Ok(Err(error)) => { self.error = Some(error.context("recreating lost GPU device")); false }
            Err(_) => { self.error = Some(anyhow::anyhow!("GPU recovery failed during resource allocation")); false }
        }
    }

    fn frame(&mut self) {
        use crate::diagnostics::{main_stage, StallStage};
        let _frame_stage = crate::diagnostics::main_scope(StallStage::Lobby);
        #[cfg(vi_eos)]
        self.poll_lobby();
        self.sync_quality();
        let console_open = self.console_open();
        let recordings_open = self.recordings_open();
        let Some(gfx) = &mut self.gfx else { return };
        if !gfx.can_present(Instant::now()) { return; }
        crate::diagnostics::main_stage(crate::diagnostics::StallStage::GpuPoll);
        match gfx.frame_ready() {
            Ok(true) => {}
            Ok(false) => return,
            Err(error) => { self.error = Some(error); return; }
        }
        main_stage(StallStage::GraphicsSettings);
        match gfx.apply_graphics(&self.game.graphics) {
            Ok(true) => {}
            Ok(false) => return,
            Err(error) => { self.error = Some(error); return; }
        }
        main_stage(StallStage::SurfaceAcquire);
        // Acquire before sampling input: the swapchain may wait for presentation/vsync.
        let frame = match gfx.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                if gfx.surface_recovery.failures != 0 {
                    log::info!("presentation recovered after {} failures", gfx.surface_recovery.failures);
                    self.last_frame = Instant::now();
                }
                gfx.surface_recovery.presented();
                frame
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                gfx.surface_recovery.occluded(Instant::now());
                self.last_frame = Instant::now();
                return;
            }
            other => {
                let fault = match other {
                    wgpu::CurrentSurfaceTexture::Timeout => SurfaceFault::Timeout,
                    wgpu::CurrentSurfaceTexture::Outdated => SurfaceFault::Outdated,
                    wgpu::CurrentSurfaceTexture::Lost => SurfaceFault::Lost,
                    _ => {
                        self.error = Some(anyhow::anyhow!("presentation validation failure: {other:?}"));
                        return;
                    }
                };
                log::warn!("surface error: {fault:?}; consecutive failure {}; mode={:?}",
                    gfx.surface_recovery.failures + 1, gfx.config.present_mode);
                #[cfg(windows)]
                if gfx.surface_recovery.failures == 0 { log_vulkan_presentation_hooks(); }
                let now = Instant::now();
                if let Err(error) = gfx.surface_recovery.failed(fault, now) {
                    self.error = Some(error);
                }
                self.last_frame = now;
                return;
            }
        };
        let now = Instant::now();
        #[allow(unused_mut)]
        let mut dt = (now - self.last_frame).as_secs_f32();
        // Waiting for the worker's ticks is replay machinery, not frame cost.
        #[cfg(any(debug_assertions, test))]
        if let Some(replay) = &self.replay {
            dt = (dt - replay.last_step_ms() / 1000.0).max(0.0);
        }
        self.last_frame = now;
        self.fps_timer.1 += 1;
        let elapsed = (now - self.fps_timer.0).as_secs_f32();
        if elapsed > 0.5 {
            self.publish_perf = true;
            self.hud.fps = self.fps_timer.1 as f32 / elapsed;
            self.hud.tps = self.game.completed_ticks().saturating_sub(self.fps_timer.2) as f32 / elapsed;
            self.fps_timer = (now, 0, self.game.completed_ticks());
            log::debug!("{:.1} FPS", self.hud.fps);
        }

        if std::mem::take(&mut self.save_graphics_soon) {
            self.save_graphics();
        }
        let menu_open = self.main_menu.as_ref().is_some_and(|menu| menu.active) || self.game.menu_open() || console_open;
        let input = self.sample_frame_input(now, menu_open);
        // A recording needs the F3 measurements even while the screen is off.
        let timing = self.profiling.gpu_timers() || self.recording_active() || self.replaying();
        let mut frame_cpu = FrameCpu::default();
        main_stage(StallStage::GameUpdate);
        let started = timing.then(Instant::now);
        #[cfg(any(debug_assertions, test))]
        if let Some(replay) = &mut self.replay {
            let (quiet, rt_pending) = self.gfx.as_ref().and_then(|g| g.renderer.as_ref()).map_or((false, false), |r| {
                let u = r.upload_stats();
                (u.dirty_regions == 0 && u.deferred_regions == 0, r.rt_pending())
            });
            if let Err(error) = replay.advance(&mut self.game, quiet, rt_pending) {
                self.error = Some(error);
                return;
            }
        }
        if !self.replaying() && self.focused && !self.stand_in && (self.game.is_multiplayer() || !self.main_menu.as_ref().is_some_and(|m| m.active)) {
            let game_dt = if self.game.is_multiplayer() { self.multiplayer_update_dt(now) } else { dt };
            if let Err(error) = self.game.update(game_dt, &input) {
                if self.game.is_multiplayer() { self.end_multiplayer(format!("Сетевая игра остановлена: {error:#}")); }
                else { self.error = Some(error); }
                return;
            }
        }
        let sim_log = std::mem::take(&mut self.game.sim_timing_log);
        #[cfg(any(debug_assertions, test))]
        let recorded_sim_ticks = sim_log.clone();
        frame_cpu.world_apply_ms = std::mem::take(&mut self.game.world_apply_ms);
        if let Some(started) = started {
            frame_cpu.game_update_ms = (elapsed_ms(started) - frame_cpu.world_apply_ms).max(0.0);
            for tick in sim_log {
                self.perf.sim_tick(tick);
            }
        }

        main_stage(StallStage::AudioVoice);
        let replaying = self.replaying();
        if let Some(audio) = &mut self.audio {
            let active = self.focused && !self.game.paused && !self.stand_in && self.handover.is_none() && !replaying;
            let moving = !self.graphics_menu_open && !self.worldgen.open && !menu_open
                && !self.game.player.noclip
                && (!self.game.player.grounded || self.game.player.walk_amount > 0.03);
            let signal = audio.update(active, moving, dt, self.game.graphics.sound_volume, &self.game, input.primary, input.secondary);
            self.hud.sound_captions.update(&self.game, &signal, moving, active, dt);
        }
        let voice = self.game.graphics.voice;
        let connected = voice.enabled && self.game.is_multiplayer() && self.focused
            && !self.stand_in && !replaying && self.handover.is_none() && !self.game.paused;
        let transmit = connected && voice.microphone && !menu_open && !self.graphics_menu_open
            && !self.console.open && !self.worldgen.open
            && (!voice.push_to_talk || self.keys.contains(&voice.key.code()));
        let mixer = self.audio.as_ref().map(|audio| audio.mixer());
        let room = self.audio.as_ref().map(|audio| audio.room).unwrap_or_default();
        self.voice.update(&mut self.game, mixer, connected && !voice.muted, transmit, voice.volume, room);
        if !self.game.paused && !replaying {
            self.vfx.update(&self.game, input.primary, input.secondary, dt);
        }

        let Some(gfx) = &mut self.gfx else { return };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let size = (gfx.config.width, gfx.config.height);
        let mut encoder = gfx
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        main_stage(StallStage::ScenePrepare);
        let camera = self.game.render_camera();
        let mut scene = self.game.scene_params_for_camera(self.debug_view == DebugView::ActiveChunks, &camera);
        let sky_level = gfx.renderer.as_ref().and_then(|renderer| renderer.sky_level_at(camera.position));
        self.game.update_exposure(dt, camera.position, sky_level, scene.sun_visibility);
        scene.exposure = self.game.exposure();
        if let Some(renderer) = gfx.renderer.as_mut() {
            use crate::quality::{Preset, Quality};
            let settings = &self.game.graphics;
            let adaptive = settings.adaptive_low && self.calibration.is_none()
                && (settings.quality == Quality::Preset(Preset::Low)
                    || (settings.quality == Quality::Auto && settings.auto_preset == Some(Preset::Low)));
            let base_only = renderer.startup_base_only;
            let mode = if gfx.software_recovery || base_only { vi_render::RenderMode::Standard }
                else { self.game.graphics.resolve_tracer(gfx.gpu.ray_tracing) };
            let large_rt_entry = cfg!(windows) && gfx.gpu.ray_tracing
                && mode == vi_render::RenderMode::Rt && crate::quality::RtEntryScale::initial_ceiling(size) < 1.0;
            renderer.track_frame_time = adaptive || large_rt_entry;
            renderer.set_profiling(timing || self.calibration.is_some());
            let lap = timing.then(Instant::now);
            main_stage(StallStage::GpuUploads);
            // Before `sync`: backend, budget and LOD cell size decide what the sync keeps resident.
            let active_graphics = if base_only { startup_base_settings(self.game.graphics) } else { self.game.graphics };
            active_graphics.apply_to_renderer(renderer);
            renderer.defer_unready_effects = base_only || gfx.shader_optional_failed || gfx.shader_warmup.is_some();
            self.game.world.set_cache_budget_bytes(self.game.graphics.world_ram_bytes());
            renderer.render_mode = mode;
            renderer.rt_split = self.game.graphics.rt_split;
            renderer.exact_voxels = self.game.graphics.exact_voxels;
            renderer.set_focus(camera.position);
            renderer.set_extra_lights(&self.game.light_cube_emitters());
            renderer.set_xray(xray_requested(debug_hotkeys(), self.game.player.noclip));
            renderer.sync(&gfx.gpu.device, &gfx.gpu.queue, &mut self.game.world);
            if gfx.gpu.is_lost() { return; }
            if let Some(lap) = lap {
                frame_cpu.gpu_upload_prep_ms = elapsed_ms(lap);
            }
            renderer.wireframe = !base_only && self.debug_view == DebugView::Wireframe;
            renderer.surface_grid = !base_only && self.debug_view == DebugView::SurfaceGrid;
            renderer.light_debug = if base_only { 0 } else { self.debug_view.light_channel() };
            renderer.normals_debug = !base_only && (self.debug_view == DebugView::Normals || renderer.light_debug != 0);
            renderer.structure_debug = if base_only { 0 } else { match self.debug_view {
                #[cfg(any(debug_assertions, test))]
                DebugView::TraversalTree => 1,
                #[cfg(any(debug_assertions, test))]
                DebugView::Residency => 2,
                _ => 0,
            } };
            renderer.hvic_debug = !base_only && self.debug_view == DebugView::Hvic;
            if self.debug_view == DebugView::ActiveChunks {
                renderer.set_flagged_chunks(
                    &gfx.gpu.queue,
                    self.game.active_sim_chunks().iter().copied(),
                );
            }
            main_stage(StallStage::Models);
            renderer.set_objects(
                &gfx.gpu.device,
                &gfx.gpu.queue,
                &self.game.overlay_instances(),
            );
            renderer.set_debris(&gfx.gpu.queue, &self.game.debris_bodies());
            let lap = timing.then(Instant::now);
            if let Err(error) = renderer.set_models(&gfx.gpu.device, &gfx.gpu.queue, &self.game.model_instances()) {
                if gfx.gpu.is_lost() { return; }
                log::error!("glTF rendering: {error:#}");
                self.game.scene.clear_imports();
            }
            if let Some(lap) = lap {
                frame_cpu.model_prepare_ms = elapsed_ms(lap);
            }
            renderer.set_vortices(self.game.suction_funnels(), crate::suction::settings());
            let ceiling = self.game.graphics.effective_scale(size.1);
            self.game.graphics.scale_in_use = if adaptive {
                let gpu = renderer.gpu_timings();
                let active = self.focused && !self.menu_paused && !self.stand_in && self.handover.is_none()
                    && self.debug_view == DebugView::Normal && !renderer.rt_pending() && !renderer.preparing();
                self.adaptive.update(ceiling, gpu.measured, gpu.latest.filter(|_| active).map(|p| p.budget_ms()))
            } else {
                self.adaptive = Default::default();
                ceiling
            };
            let requested = self.game.graphics.scale_in_use;
            if large_rt_entry {
                let timing = renderer.gpu_timings();
                self.game.graphics.scale_in_use = gfx.rt_entry_scale.update(size, requested, timing.measured,
                    timing.latest.filter(|_| !renderer.preparing() && !renderer.rt_pending()).map(|p| p.budget_ms()));
            } else if gfx.software_recovery {
                self.game.graphics.scale_in_use = requested.min(crate::quality::RtEntryScale::initial_ceiling(size));
            } else { gfx.rt_entry_scale = Default::default(); }
            let entry_scale_changed = large_rt_entry && (renderer.render_scale - self.game.graphics.scale_in_use).abs() > 0.0001;
            if entry_scale_changed {
                log::info!("RT entry resolution guard: scale {:.3}, requested {:.3}, surface {}x{}",
                    self.game.graphics.scale_in_use, requested, size.0, size.1);
            }
            renderer.render_scale = self.game.graphics.scale_in_use;
            renderer.ray_cost = !base_only && self.debug_view == DebugView::RayTraversal;
            #[cfg(any(debug_assertions, test))]
            self.game.configure_scenario_renderer(renderer);
            let lap = timing.then(Instant::now);
            main_stage(StallStage::RenderEncode);
            renderer.render(
                &gfx.gpu.device,
                &gfx.gpu.queue,
                &mut encoder,
                &view,
                size,
                &camera,
                &scene,
            );
            if let Some(lap) = lap {
                frame_cpu.render_encode_ms = elapsed_ms(lap);
            }
            if !self.stand_in && self.handover.is_none() {
                // Lazy pipelines can still leave RT, GI, dust or other effects
                // temporarily absent. Do not select a preset from those cheaper
                // fallback frames, and restart this round's warmup if interrupted.
                // Restart the measurement window on a resolution change, not
                // forever when safety deliberately keeps a lower resolution.
                let preparing = renderer.rt_pending() || renderer.preparing() || entry_scale_changed;
                if let Some(calibration) = self.calibration.as_mut().filter(|_| preparing) {
                    calibration.defer_until_ready(renderer.gpu_timings().measured);
                }
                if let Some(calibration) = self.calibration.as_mut().filter(|_| !preparing) {
                    let timings = renderer.gpu_timings();
                    let done = if self.game.graphics.quality == crate::quality::Quality::Auto {
                        calibration.step(&mut self.game.graphics, size.1, timings.supported, timings.measured, timings.latest.map(|times| times.budget_ms()))
                    } else {
                        self.calibration = None;
                        None
                    };
                    if let Some(done) = done {
                        self.calibration = None;
                        self.save_graphics_soon = true;
                        log::info!("automatic quality: {} ({})", done.preset.label(), done.note);
                        self.hud.notify(format!("Graphics quality set to {} ({})", done.preset.label(), done.note), self.game.time);
                    }
                }
            }
        } else {
            let preview = self.loading_preview.unwrap_or(LoadingPreview {
                camera,
                scene,
                center: self.game.world.center(),
                radius: self.game.world.radius(),
            });
            main_stage(StallStage::RenderEncode);
            gfx.preview.render(
                &gfx.gpu.queue,
                &mut encoder,
                &view,
                size,
                &preview.camera,
                &preview.scene,
                preview.center,
                preview.radius,
            );
        }

        main_stage(StallStage::Ui);
        // UI pass.
        if let Some(sample) = self.hardware_monitor.as_ref().and_then(|monitor| monitor.poll()) {
            self.hud.hardware = sample;
        }
        if self.profiling == ProfilingMode::F3 {
            if self.hud.gpu_name.is_empty() {
                let info = gfx.gpu.adapter.get_info();
                self.hud.gpu_name = info.name.clone();
                self.hud.gpu_api = format!("{:?} · {:?}", info.backend, info.device_type);
                self.hud.gpu_driver = format!("{} {}", info.driver, info.driver_info).trim().to_owned();
            }
        }
        self.hud.debug_view = self.debug_view.name();
        self.hud.cache = gfx.renderer.as_ref().map(VoxelRenderer::cache_stats).unwrap_or_default();
        let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
        let upload = gfx.renderer.as_ref().map(VoxelRenderer::upload_stats).unwrap_or_default();
        self.hud.upload_detail = upload;
        self.hud.ranges = gfx.renderer.as_ref().map(VoxelRenderer::range_report).unwrap_or_default();
        self.hud.upload_prep = gfx.renderer.as_ref().map(|r| r.upload_prep).unwrap_or_default();
        self.hud.rt_build = gfx.renderer.as_ref().map(VoxelRenderer::rt_build_stats).unwrap_or_default();
        let mut actions = hud::HudActions::default();
        #[cfg(any(debug_assertions, test))]
        let live_recording = self.game.recorder.as_ref().map(|r| crate::recording::menu::Live {
            name: r.name.clone(), mode: r.mode, elapsed_s: r.elapsed_s(), ticks: r.ticks(), bytes: r.bytes(),
        });
        let console = &mut self.console;
        let mut console_action = None;
        let tutorial_input_allowed = self.focused && !console_open && !self.graphics_menu_open && !recordings_open && !self.game.menu_open();
        let game = &mut self.game;
        let hud_state = &mut self.hud;
        let worldgen = &mut self.worldgen;
        let main_menu = &mut self.main_menu;
        let mut menu_action = None;
        #[cfg(any(debug_assertions, test))]
        let mut recording_action = None;
        #[cfg(any(debug_assertions, test))]
        let recordings = &mut self.recordings;
        #[cfg(any(debug_assertions, test))]
        let replay_overlay = self.replay.as_ref();
        let grabbed = self.grabbed;
        let show_debug = self.profiling == ProfilingMode::F3;
        let frametimes_ms = &self.frametimes_ms;
        let microphone = (transmit && game.voice_session().is_some()).then(||
            self.voice.capture_error().unwrap_or("Микрофон включён").to_owned());
        let show_graphics = self.graphics_menu_open;
        let monitors = if show_graphics { monitor_labels(&gfx.window) } else { Vec::new() };
        let current_monitor = if show_graphics { current_monitor_label(&gfx.window) } else { None };
        let backend = format!("{:?}", gfx.gpu.adapter.get_info().backend);
        let can_disable_vsync = [wgpu::PresentMode::Immediate, wgpu::PresentMode::Mailbox]
            .iter().any(|mode| gfx.present_modes.contains(mode));
        let mut close_graphics = false;
        let generating = if !self.stand_in {
            if worldgen.generating() || self.handover.is_some() || self.network_renderer.is_some() {
                Some("Generating a new moon… [F2]".to_string())
            } else {
                None
            }
        } else if let Some(handover) = &self.handover {
            Some(handover.progress.text().unwrap_or_else(|| format!("Готовим графику… {:.0} с", handover.started.elapsed().as_secs_f32())))
        } else if worldgen.generating() {
            #[cfg(any(debug_assertions, test))]
            let scenario = worldgen.scenario_loading_status();
            #[cfg(not(any(debug_assertions, test)))]
            let scenario: Option<String> = None;
            Some(scenario.unwrap_or_else(|| format!("Создаём планету… {:.0} с", self.started.elapsed().as_secs_f32())))
        } else {
            Some(worldgen.generation_error().unwrap_or("Не удалось подготовить планету. Подробности — в генераторе [F2]").to_owned())
        };
        let ui_lap = timing.then(Instant::now);
        let calibration_status = self.calibration.as_ref().map(|calibration| {
            if self.stand_in || self.handover.is_some() {
                "Ожидание загрузки мира".to_owned()
            } else if gfx.renderer.as_ref().is_some_and(|renderer| renderer.rt_pending()) {
                "Ожидание готовности аппаратной трассировки".to_owned()
            } else if gfx.renderer.as_ref().is_some_and(|renderer| renderer.preparing()) {
                "Ожидание подготовки шейдеров".to_owned()
            } else {
                calibration.progress()
            }
        });
        let isolated_status = self.menu_preflight.as_ref().map(MenuPreflight::status)
            .or_else(|| self.menu_preflight_pending.then(|| ShaderStartupStatus {
                phase: "Shader preparation".into(), compiler: ShaderCompilerStatus::phase("Waiting for first menu frame"),
                elapsed_seconds: 0, failed: false,
            }));
        if let Some(menu) = main_menu.as_mut() {
            menu.network_active = game.is_multiplayer();
            menu.network_host = game.is_multiplayer_host();
            menu.live_rules = game.desired_world_rules();
            menu.live_physics = game.config.physics.clone();
        }
        let mut output = gfx.egui_ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            if let Some(menu) = main_menu.as_mut().filter(|m| m.active) {
                hud::reset_tutorial_skip_hold(&ctx);
                // Keep bounded chat receive draining while the pause/menu UI is open.
                console.receive(game);
                #[cfg(debug_assertions)]
                { menu.playtime = game.playtime.elapsed(Instant::now()); }
                menu_action = menu.draw(ui);
                // Status is informational only and disappears on completion.
                // Admission controls never depend on this card.
                if let Some(status) = isolated_status.as_ref().filter(|_| self.network_renderer.is_none() && !game.is_multiplayer()) {
                    draw_menu_preflight(&ctx, status, None);
                } else if let Some(warmup) = gfx.shader_warmup.as_ref().filter(|w| w.is_running()) {
                    if let Some(counts) = warmup.progress() { crate::main_menu::ShaderWarmup::draw(&ctx, counts, &warmup.details(), true); }
                }
            } else {
                actions = hud::draw(
                    &ctx,
                game,
                hud_state,
                upload,
                grabbed,
                generating.as_deref(),
                show_debug,
                frametimes_ms,
            );
            if !tutorial_input_allowed || ctx.egui_wants_keyboard_input() {
                hud::reset_tutorial_skip_hold(&ctx);
                actions.skip_tutorial = false;
            }
            #[cfg(vi_eos)]
            game.draw_network_names(ui, &camera);
            console_action = console.draw(&ctx, game);
            worldgen.draw(&ctx);
            #[cfg(any(debug_assertions, test))]
            { recording_action = recordings.draw(&ctx, live_recording.as_ref()); }
            #[cfg(any(debug_assertions, test))]
            if let Some(replay) = replay_overlay { replay.draw(&ctx); }
            }
            if let Some(message) = &microphone {
                egui::Area::new(egui::Id::new("voice status"))
                    .anchor(egui::Align2::CENTER_TOP, [0., 12.])
                    .interactable(false)
                    .show(&ctx, |ui| { egui::Frame::popup(ui.style()).show(ui, |ui| { ui.label(message); }); });
            }
            crate::main_menu::draw_game_version(&ctx);
            if show_graphics {
                close_graphics = graphics::draw(
                    &ctx, &mut game.graphics, &graphics::MenuEnv {
                    calibration_status: calibration_status.as_deref(),
                    shader_preparing: isolated_status.is_some() || self.selected_graphics.is_some() || self.selected_cache.is_some(),
                    window: size,
                    monitors: &monitors,
                    can_disable_vsync,
                    ray_tracing_support: graphics::hardware_ray_tracing_support(gfx.gpu.adapter.get_info().device_type, gfx.gpu.ray_tracing),
                    backend: &backend,
                    current_monitor: current_monitor.as_deref(),
                });
            }
        });
        if timing {
            if let Some(lap) = ui_lap {
                frame_cpu.ui_ms = elapsed_ms(lap);
            }
            let render_stats = gfx.renderer.as_ref().map(VoxelRenderer::frame_stats).unwrap_or_default();
            self.perf.frame(dt * 1000.0, frame_cpu, render_stats);
            #[cfg(any(debug_assertions, test))]
            if let Some(mut recorder) = self.game.recorder.take() {
                recorder.on_frame(&self.game, crate::recording::FrameInput {
                    dt_ms: dt * 1000.0, camera, lmb: input.primary, rmb: input.secondary, cpu: frame_cpu,
                    sim_ticks: &recorded_sim_ticks, renderer: gfx.renderer.as_ref(),
                });
                self.game.recorder = Some(recorder);
            }
            #[cfg(any(debug_assertions, test))]
            if let Some(replay) = &mut self.replay {
                replay.record_frame(&self.game, dt * 1000.0, frame_cpu, gfx.renderer.as_ref());
            }
            if std::mem::take(&mut self.publish_perf) {
                self.hud.display_hz = gfx.window.current_monitor()
                    .and_then(|monitor| monitor.refresh_rate_millihertz())
                    .map(|millihertz| millihertz as f32 / 1000.0);
                let gpu = gfx.renderer.as_ref().map(VoxelRenderer::gpu_timings).unwrap_or_default();
                self.perf.publish(gpu, render_stats);
                self.hud.perf = self.perf.snapshot.clone();
                // Reuse already-enabled F3 samples; never enable GPU timers or
                // add queries merely for logging. A bounded two-second report
                // correlates FPS, machine cost and GPU uploads with EOS logs.
                if !self.stand_in && self.profiling.gpu_timers() && !replaying
                    && now.saturating_duration_since(self.last_perf_log) >= std::time::Duration::from_secs(2) {
                    self.last_perf_log = now;
                    self.hud.perf.log_sample(self.game.completed_ticks(), self.hud.fps, self.hud.tps);
                }
            }
        } else {
            self.publish_perf = false;
        }
        gfx.egui_state
            .handle_platform_output(&gfx.window, output.platform_output);
        let mut primitives = gfx
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);
        // egui-wgpu 0.32.3 slices one GPU buffer range per mesh. An empty mesh
        // produces an invalid `start..start` range and panics in `wgpu::Buffer::slice`.
        primitives.retain(|primitive| match &primitive.primitive {
            egui::epaint::Primitive::Mesh(mesh) => {
                !mesh.vertices.is_empty() && !mesh.indices.is_empty()
            }
            egui::epaint::Primitive::Callback(_) => true,
        });
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.0, size.1],
            pixels_per_point: output.pixels_per_point,
        };
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                gfx.egui_renderer
                    .update_texture(&gfx.gpu.device, &gfx.gpu.queue, *id, delta);
            }
        }
        let extra = gfx.egui_renderer.update_buffers(
            &gfx.gpu.device,
            &gfx.gpu.queue,
            &mut encoder,
            &primitives,
            &screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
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
            gfx.egui_renderer
                .render(&mut pass.forget_lifetime(), &primitives, &screen);
        }
        for id in &output.textures_delta.free {
            gfx.egui_renderer.free_texture(id);
        }
        // Every delta is applied above; egui asserts that none is dropped unhandled.
        output.textures_delta.clear();
        // Keep all curves on the same history axis. CPU excludes acquire/present waits;
        // GPU is the latest asynchronous timestamp result, never a sum of pass timers.
        let gpu_ms = if timing {
            gfx.renderer.as_ref().and_then(|renderer| renderer.gpu_timings().latest)
                .map(|times| times.frame).filter(|ms| *ms > 0.0)
        } else { None };
        let sample = FrameSample {
            frame_ms: dt * 1000.0,
            cpu_ms: timing.then(|| now.elapsed().as_secs_f32() * 1000.0),
            gpu_ms,
        };
        if self.frametimes_ms.len() == FRAMETIME_HISTORY {
            self.frametimes_ms.pop_front();
        }
        self.frametimes_ms.push_back(sample);
        main_stage(StallStage::GpuSubmit);
        gfx.frame_done.store(false, Ordering::Release);
        gfx.gpu
            .queue
            .submit(extra.into_iter().chain([encoder.finish()]));
        let frame_done = Arc::clone(&gfx.frame_done);
        gfx.gpu.queue.on_submitted_work_done(move || frame_done.store(true, Ordering::Release));
        main_stage(StallStage::GpuPresent);
        gfx.gpu.queue.present(frame);
        main_stage(StallStage::WindowEvent);
        if !self.first_frame_logged {
            self.first_frame_logged = true;
            log::info!("first frame presented {:.0} ms after the window loop started", self.started.elapsed().as_secs_f32() * 1000.0);
        }
        #[cfg(debug_assertions)]
        self.observe_staged_startup_smoke_frame();

        #[cfg(any(debug_assertions, test))]
        {
            if let Some(action) = recording_action { self.handle_recording_action(action); }
            // A write error ends the recording at once, so the window shows it.
            if self.game.recorder.as_ref().is_some_and(|r| r.error.is_some()) {
                self.handle_recording_action(crate::recording::menu::Action::Stop);
            }
        }
        #[cfg(debug_assertions)]
        if let Some(crate::debug_console::LocalCommand::Recordings) = console_action {
            self.console.open = false;
            self.recordings.open = true;
            self.recordings.refresh();
        }
        if console_open && !self.console.open && console_action.is_none() {
            self.set_grab(self.focused && !self.game.menu_open());
        }
        if !self.graphics_menu_open && !self.console_open() {
            for index in actions.reward_toggles.drain(..) {
                self.game.queue_reward_toggle(index);
            }
            if actions.close_rocket_menu || actions.close_build_menu {
                self.game.build_menu_open = false;
                self.game.rocket_menu_open = false;
                self.game.research_menu_open = false;
                self.game.drone_menu_open = false;
                self.game.machine_menu_cell = None;
                self.game.rail_depot_menu = None;
                self.set_grab(self.focused);
            }
            for action in actions.inventory_actions.drain(..) { self.game.queue_inventory_action(action); }
            if actions.skip_tutorial {
                self.game.skip_tutorial();
            }
            if let Some(tool) = actions.select_tool {
                self.game.select_tool(tool);
            }
            if let Some(material) = actions.select_resource {
                self.game.tools.select_material(material);
            }

        }
        if close_graphics || self.graphics_close_requested {
            self.toggle_graphics_menu();
        }
        if self.game.graphics.backend != self.game.graphics_backend {
            self.save_graphics();
            self.restart = true;
        }
        let interval = self.game.graphics.frame_interval();
        if self.frame_interval != interval {
            self.frame_interval = interval;
            self.next_frame = Instant::now();
        }
        if let Some(action) = menu_action {
            self.menu_action(action);
        }
        self.poll_background();
        #[cfg(debug_assertions)]
        self.sync_playtime();
        self.update_autosave();
        // Messages are shown once by the HUD; clear so the same text can repeat later.
        self.game.tools.message = None;
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        match startup_splash_alive() {
            Ok(true) => {}
            Ok(false) => {
                self.quit_requested = true;
                event_loop.exit();
                return;
            }
            Err(error) => {
                self.error = Some(error);
                event_loop.exit();
                return;
            }
        }
        update_active_startup_splash("Запуск игры", "Создание графического устройства и игрового окна");
        let menu_only = self.stand_in && self.main_menu.is_some() && menu_preflight_enabled();
        let result = Gfx::new(event_loop, &self.game, !self.stand_in, false, menu_only);
        let splash_result = startup_splash_alive();
        // Keep the splash until the actual game window and its UI exist, not
        // merely until the isolated compiler reports a successful cache warmup.
        close_startup_splash();
        match splash_result {
            Ok(true) => {}
            Ok(false) => {
                self.quit_requested = true;
                event_loop.exit();
                return;
            }
            Err(error) => {
                self.error = Some(error);
                event_loop.exit();
                return;
            }
        }
        match result {
            Ok(gfx) => {
                // A window opened behind other windows must not lock the pointer: the grab
                // follows focus (Focused(true)) or the first click.
                let focused = gfx.window.has_focus();
                log::info!(
                    "ray tracing: {:?} on a GPU {} ray query, drawing with {:?}",
                    self.game.graphics.ray_tracing,
                    if gfx.gpu.ray_tracing { "with" } else { "without" },
                    self.game.graphics.resolve_tracer(gfx.gpu.ray_tracing),
                );
                #[cfg(any(debug_assertions, test))]
                if let Some(replay) = &mut self.replay {
                    replay.set_adapter(gfx.gpu.adapter.get_info().name);
                    if !gfx.gpu.ray_tracing && self.game.graphics.ray_tracing != graphics::RayTracing::Off {
                        replay.notes.push("На этом GPU нет аппаратной трассировки (ray query): рисует программный трассировщик,                             числа записей с RT несопоставимы с исходными".to_owned());
                        if self.game.graphics.ray_tracing == graphics::RayTracing::On {
                            self.game.graphics.ray_tracing = graphics::RayTracing::Auto;
                        }
                    }
                }
                crate::gpu_grains::register_device(&gfx.gpu.device,&gfx.gpu.queue);
                // Do not invoke the expensive driver compiler before the first normal menu frame is presented.
                self.menu_preflight_pending = menu_only;
                self.menu_base_ready = !menu_only;
                self.menu_selected_ready = !menu_only;
                self.gfx = Some(gfx);
                if self.focused && focused {
                    self.set_grab(true);
                }
            }
            Err(e) if self.game.graphics.backend != GraphicsBackend::Auto => {
                // A saved API that cannot start must not lock the player out.
                log::error!("graphics API {:?} failed: {e:#}; resetting to Auto", self.game.graphics.backend);
                self.game.graphics.backend = GraphicsBackend::Auto;
                self.save_graphics();
                self.restart = true;
                event_loop.exit();
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
        self.last_frame = Instant::now();
        #[cfg(debug_assertions)]
        self.sync_playtime();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let _event_stage = crate::diagnostics::main_scope(crate::diagnostics::StallStage::WindowEvent);
        if self.gfx.as_ref().is_some_and(|gfx| gfx.window.id() != id) { return; }
        if let WindowEvent::KeyboardInput { event: key, is_synthetic, .. } = &event {
            // Menus can consume the release after a gameplay push-to-talk press.
            let talk = self.game.graphics.voice.key.code();
            if key.physical_key == PhysicalKey::Code(talk) && key.state == ElementState::Released {
                self.keys.set(talk, false, Instant::now());
            }
            if matches!(key.physical_key, PhysicalKey::Code(KeyCode::Enter | KeyCode::NumpadEnter)) {
                let gameplay = !self.replaying() && !self.game.menu_open() && !self.graphics_menu_open
                    && !self.recordings_open() && !self.worldgen.open
                    && !self.main_menu.as_ref().is_some_and(|menu| menu.active);
                let can_open = chat_available(self.focused, gameplay);
                match chat_enter_route(self.console.open, can_open, key.state == ElementState::Pressed, key.repeat, *is_synthetic) {
                    ChatEnter::Open => {
                        self.console.open = true;
                        self.reset_frame_input();
                        self.game.release_remove();
                        self.set_grab(false);
                        return;
                    }
                    ChatEnter::Suppress => return,
                    ChatEnter::Forward => {}
                }
            }
        }
        let Some(gfx) = &mut self.gfx else { return };
        let egui_response = gfx.egui_state.on_window_event(&gfx.window, &event);
        let egui_wants_pointer = gfx.egui_ctx.egui_wants_pointer_input();

        match event {
            WindowEvent::CloseRequested => {
                #[cfg(any(debug_assertions, test))]
                if let Some(replay) = &mut self.replay {
                    replay.interrupt();
                }
                self.save_graphics();
                self.save_on_exit();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                // Never reconfigure from a window event while a prior GPU
                // submission is in flight. apply_graphics observes native size.
                if size.width != 0 && size.height != 0 {
                    self.last_frame = Instant::now();
                }
            }
            WindowEvent::Occluded(occluded) => {
                gfx.window_occluded = occluded;
                if !occluded {
                    self.last_frame = Instant::now();
                    gfx.window.request_redraw();
                }
            }
            WindowEvent::Focused(false) => {
                self.voice.suspend();
                if let Some(audio) = &mut self.audio { audio.pause(); }
                self.focused = false;
                self.keys.clear();
                self.game.cancel_remove();
                self.mouse_delta = Vec2::ZERO;
                self.set_grab(false);
                let now = Instant::now();
                self.next_background_simulation = now;
                self.next_frame = now + BACKGROUND_RENDER_INTERVAL;
            }
            WindowEvent::Focused(true) => {
                self.focused = true;
                gfx.window.request_redraw();
                self.set_grab(true);
                // Restart pacing, so the first frame neither waits nor sees the idle gap as dt.
                self.next_frame = Instant::now();
                self.next_background_simulation = self.next_frame;
                self.last_frame = Instant::now();
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.keys.modifiers = modifiers.state();
            }
            WindowEvent::KeyboardInput { event, is_synthetic, .. } => {
                // Focus restoration synthesizes presses for keys still held (including Tab).
                // They may restore movement state, but must never trigger one-shot actions.
                if !self.focused {
                    return;
                }
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                // A replay plays alone: only Esc (exit) and the performance overlay react.
                #[cfg(any(debug_assertions, test))]
                if self.replaying() {
                    if event.state == ElementState::Pressed && !event.repeat && !is_synthetic {
                        match code {
                            KeyCode::Escape => self.end_replay(),
                            KeyCode::F3 | KeyCode::F4 if !self.keys.alt_pressed() => self.on_key_pressed(code),
                            _ => {}
                        }
                    }
                    return;
                }
                if event.state == ElementState::Pressed && !event.repeat && !is_synthetic
                    && self.console.open && code == KeyCode::Escape
                {
                    self.console.cancel();
                    self.set_grab(self.focused && !self.game.menu_open());
                    return;
                }
                // While typing, no gameplay hotkeys (including debug hotkeys)
                // may consume chat text. Egui already received the input event.
                if self.console.open { return; }
                if code == KeyCode::Escape && event.state == ElementState::Pressed && !event.repeat && !is_synthetic {
                    self.on_key_pressed(code);
                    #[cfg(debug_assertions)]
                    self.sync_playtime();
                    return;
                }
                if self.graphics_menu_open {
                    return;
                }
                if code == self.game.graphics.voice.key.code() && event.state == ElementState::Pressed
                    && (is_synthetic || event.repeat) { return; }
                self.keys.set(code, event.state == ElementState::Pressed, Instant::now());
                if code == KeyCode::KeyF && event.state == ElementState::Released {
                    self.game.release_remove();
                }
                if event.state == ElementState::Pressed && !event.repeat && !is_synthetic
                    && (self.grabbed || !egui_response.consumed || (code == KeyCode::Tab && self.game.build_menu_open))
                {
                    self.on_key_pressed(code);
                }
            }
            WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. } if self.replaying() => {}
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                if !self.grabbed {
                    if pressed && button == MouseButton::Left && !self.graphics_menu_open && !self.game.menu_open() && !egui_wants_pointer {
                        self.set_grab(true);
                    }
                    return;
                }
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
            WindowEvent::MouseWheel { delta, .. } => {
                if self.grabbed {
                    self.wheel += match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                    };
                    let steps = self.wheel.trunc() as i32;
                    self.wheel -= steps as f32;
                    if steps != 0 {
                        self.on_wheel(steps);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                // A wgpu mapped-at-creation allocation can panic after the driver
                // loses its device. Do not mask unrelated programmer panics.
                let frame = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.frame()));
                if let Err(panic) = frame {
                    if !self.gfx.as_ref().is_some_and(|gfx| gfx.gpu.is_lost()) {
                        std::panic::resume_unwind(panic);
                    }
                    self.error = Some(anyhow::anyhow!("GPU device lost during frame allocation"));
                }
                self.recover_multiplayer_gpu(event_loop);
            },
            _ => {}
        }
        #[cfg(debug_assertions)]
        self.sync_playtime();
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.grabbed {
                self.mouse_delta += Vec2::new(delta.0 as f32, delta.1 as f32);
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let _background_stage = crate::diagnostics::main_scope(crate::diagnostics::StallStage::Background);
        self.recover_multiplayer_gpu(event_loop);
        if self.error.is_some() || self.restart || self.quit_requested {
            event_loop.exit();
            return;
        }
        if self.gfx.is_none() {
            return;
        }
        // Continue simulation/autosave and lobby work even if the compositor or
        // driver is temporarily blocking presentation while the window has focus.
        let drawable = self.gfx.as_ref().is_some_and(|gfx| gfx.can_present(Instant::now()));
        if !self.focused || !drawable {
            #[cfg(vi_eos)]
            self.poll_lobby();
            self.poll_background();
            #[cfg(debug_assertions)]
            self.sync_playtime();
            self.update_autosave();
            let now = Instant::now();
            if now >= self.next_background_simulation {
                if !self.stand_in && self.handover.is_none() && !self.replaying() {
                    let dt = if self.game.is_multiplayer() { self.multiplayer_update_dt(now) }
                        else { BACKGROUND_SIMULATION_INTERVAL.as_secs_f32() };
                    crate::diagnostics::main_stage(crate::diagnostics::StallStage::GameUpdate);
                    if let Err(error) = self.game.update(
                        dt,
                        &FrameInput::default(),
                    ) {
                        if self.game.is_multiplayer() { self.end_multiplayer(format!("Сетевая игра остановлена: {error:#}")); }
                        else { self.error = Some(error); event_loop.exit(); }
                        return;
                    }
                }
                self.next_background_simulation = now + BACKGROUND_SIMULATION_INTERVAL;
            }
            if now >= self.next_frame {
                if let Some(gfx) = &self.gfx {
                    if gfx.can_present(now) {
                        gfx.window.request_redraw();
                    }
                }
                self.next_frame = now + if drawable { BACKGROUND_RENDER_INTERVAL } else { BACKGROUND_POLL_INTERVAL };
            }
            if !drawable { self.last_frame = now; }
            let busy = self.worldgen.generating() || self.handover.is_some();
            let background_poll = if busy { BACKGROUND_POLL_INTERVAL } else { BACKGROUND_RENDER_INTERVAL };
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                self.next_background_simulation.min(self.next_frame).min(now + background_poll),
            ));
            return;
        }
        let Some(gfx) = &self.gfx else { return };
        crate::diagnostics::main_stage(crate::diagnostics::StallStage::GpuPoll);
        match gfx.frame_ready() {
            Ok(true) => {}
            Ok(false) => {
                // Do not wait inside acquire/submit with stale keys or queue old camera frames.
                // EOS simulation has an independent opportunity to advance while polling.
                if let Err(error) = self.tick_multiplayer_while_gpu_pending(Instant::now()) {
                    self.end_multiplayer(format!("Network game stopped: {error:#}"));
                }
                event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + GPU_POLL_INTERVAL));
                return;
            }
            Err(error) => {
                self.error = Some(error);
                if !self.recover_multiplayer_gpu(event_loop) { event_loop.exit(); }
                return;
            }
        }
        let Some(interval) = self.frame_interval else {
            event_loop.set_control_flow(ControlFlow::Poll);
            gfx.window.request_redraw();
            return;
        };
        // Idle between frames so the GPU (shared with the desktop compositor) gets slack.
        // Deadlines advance by whole intervals, so late wake-ups from the coarse OS timer
        // do not lower the average rate; after a long stall the schedule restarts from now.
        let now = Instant::now();
        if now >= self.next_frame {
            self.next_frame += interval;
            if self.next_frame < now {
                self.next_frame = now + interval;
            }
            gfx.window.request_redraw();
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
    }
}

#[cfg(test)]
mod input_tests {
    use super::*;

    #[cfg(debug_assertions)]
    #[test]
    fn debug_playtime_counts_only_running_intervals() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut playtime = crate::game::Playtime::from_elapsed(Duration::from_secs(60));

        playtime.set_running(true, at(10));
        playtime.set_running(true, at(20));
        playtime.set_running(false, at(40));
        playtime.set_running(false, at(100));
        assert_eq!(playtime.elapsed(at(120)), Duration::from_secs(90));

        playtime.set_running(true, at(120));
        assert_eq!(playtime.elapsed(at(150)), Duration::from_secs(120));
    }

    #[test]
    fn gpu_wait_updates_and_rendered_frame_do_not_double_count_elapsed_time() {
        let start = Instant::now();
        let mut last = start;
        let mut sum = 0.0;
        for ms in [16, 32, 48, 64, 80, 96, 100] {
            sum += take_game_elapsed(&mut last, start + Duration::from_millis(ms));
        }
        assert!((sum - 0.1).abs() < 0.000001);
        assert_eq!(take_game_elapsed(&mut last, start + Duration::from_millis(100)), 0.0);
        assert!((take_game_elapsed(&mut last, start + Duration::from_millis(116)) - 0.016).abs() < 0.000001);
    }

    #[test]
    fn debug_hotkeys_follow_the_build_configuration() {
        assert!(debug_hotkeys_allowed(true));
        assert!(!debug_hotkeys_allowed(false), "release must not enable debugging commands");
        assert_eq!(debug_hotkeys(), cfg!(debug_assertions));
    }

    #[test]
    fn xray_needs_hotkeys_and_fly_mode() {
        assert!(xray_requested(true, true));
        assert!(!xray_requested(true, false));
        assert!(!xray_requested(debug_hotkeys_allowed(false), true), "no X-ray in release");
    }

    #[test]
    fn alt_chord_uses_window_modifiers_and_both_physical_keys() {
        let mut keys = KeyboardState::new();
        assert!(!keys.alt_pressed());
        keys.modifiers = ModifiersState::ALT;
        assert!(keys.alt_pressed());
        keys.clear();
        assert!(!keys.alt_pressed());
        for code in [KeyCode::AltLeft, KeyCode::AltRight] {
            keys.set(code, true, Instant::now());
            assert!(keys.alt_pressed());
            keys.set(code, false, Instant::now());
            assert!(!keys.alt_pressed());
        }
    }

    #[test]
    fn new_keys_are_not_held_for_the_preceding_frame() {
        let start = Instant::now();
        let mut keys = KeyboardState::new();
        keys.set(KeyCode::KeyW, true, start + Duration::from_millis(98));
        assert!(keys.contains(&KeyCode::KeyW));
        let age = keys.movement_timing(start + Duration::from_millis(100)).forward;
        assert!((age - 0.002).abs() < 0.00001, "press age {age}");
    }

    #[test]
    fn repeats_and_unrelated_hotkeys_preserve_held_time() {
        let start = Instant::now();
        let mut keys = KeyboardState::new();
        keys.set(KeyCode::KeyW, true, start);
        keys.set(KeyCode::KeyW, true, start + Duration::from_millis(40));
        keys.set(KeyCode::Digit2, true, start + Duration::from_millis(80));
        assert!((keys.movement_timing(start + Duration::from_millis(100)).forward - 0.1).abs() < 0.00001);
    }

    #[test]
    fn chords_keep_each_keys_own_press_time() {
        let start = Instant::now();
        let mut keys = KeyboardState::new();
        keys.set(KeyCode::KeyW, true, start);
        keys.set(KeyCode::KeyD, true, start + Duration::from_millis(98));
        keys.set(KeyCode::ShiftLeft, true, start + Duration::from_millis(99));
        let timing = keys.movement_timing(start + Duration::from_millis(100));
        assert!((timing.forward - 0.1).abs() < 0.00001);
        assert!((timing.right - 0.002).abs() < 0.00001);
        assert!((timing.sprint - 0.001).abs() < 0.00001);
        keys.set(KeyCode::KeyD, false, start + Duration::from_millis(100));
        assert!(keys.contains(&KeyCode::KeyW));
        assert!(!keys.contains(&KeyCode::KeyD));
    }

    #[test]
    fn release_and_focus_loss_clear_movement_after_a_stall() {
        let start = Instant::now();
        let mut keys = KeyboardState::new();
        keys.set(KeyCode::KeyW, true, start);
        keys.set(KeyCode::KeyW, false, start + Duration::from_millis(200));
        assert!(!keys.contains(&KeyCode::KeyW));
        keys.set(KeyCode::KeyD, true, start + Duration::from_millis(201));
        keys.clear();
        assert!(!keys.contains(&KeyCode::KeyD));
        assert!(keys.movement_timing(start + Duration::from_millis(204)).right.is_infinite());
    }
}

#[cfg(test)]
mod chat_input_tests {
    use super::*;
    #[test]
    fn chat_availability_depends_on_play_focus_not_build_or_network() {
        assert!(chat_available(true, true));
        assert!(!chat_available(false, true));
        assert!(!chat_available(true, false));
        assert!(!chat_available(false, false));
    }

    #[test]
    fn opening_enter_is_suppressed_and_subsequent_submit_is_forwarded_once() {
        assert_eq!(chat_enter_route(false, true, true, false, false), ChatEnter::Open);
        assert_eq!(chat_enter_route(true, false, true, true, false), ChatEnter::Suppress);
        assert_eq!(chat_enter_route(true, false, true, false, true), ChatEnter::Suppress);
        assert_eq!(chat_enter_route(true, false, true, false, false), ChatEnter::Forward);
        assert_eq!(chat_enter_route(false, false, true, false, false), ChatEnter::Forward);
    }
}
